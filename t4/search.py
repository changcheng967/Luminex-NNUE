"""Leela's search over all positions of whole games: what each of them was worth, which move was the best one and what the move was worth that was played.

    python t4/search.py [--visits 400] [--trees 256] [--length 12] [--begin 0] [--minutes 165] [--package ask]

The games come from the store, package `ask`, file games.tsv.gz: a line with the names of the columns, of which `start` (a FEN) and `moves` (as UCI writes them) are read. The answers go into the
package `answers`, file answers.tsv.gz, with the columns of HEAD: game (its line, from 0 on), ply (0 is the start), side to move, visits, W, D and L for the side to move after the search, the
same three as the network gives them at one look, then for the best move, the second one and the one that was played: the move, its visits, its share of them, W, D and L for the side
that makes it, and its chance by the network alone. At last the main line and the position. nan stands where a move got no visit.

The tree is search.cpp's. Each position is seen with the game's moves before it. Two groups of trees take turns, so the card never waits for the processor."""
import argparse
import ctypes
import gzip
import io
import os
import sys
import tempfile
import time

import numpy as np

import feed
import store

HEAD = "game ply side visits W D L look_W look_D look_L".split() + [f"{a}{b}" for a in ("best", "second", "played") for b in ("", "_visits", "_share", "_W", "_D", "_L", "_chance")] + ["line", "fen"]
SOFT = 1.359   # the policy's temperature

_LIB = None


def library():
    global _LIB
    if _LIB is None:
        lib = feed.built("search.cpp")
        p, i, n = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64
        for name, res, args in (("search_open", p, [ctypes.c_char_p, i, i, i, i]), ("search_ask", i, [p, p, p, p, p]), ("search_tell", None, [p, p, p, p]), ("search_lines", n, [p, p, n, p]),
                                ("search_close", None, [p]), ("search_widest", i, []), ("search_perft", n, [ctypes.c_char_p, i]), ("search_games", n, [p, ctypes.c_uint32, p, n]), ("search_row", i, [p, p]),
                                ("feed_error", ctypes.c_char_p, [])):
            f = getattr(lib, name)
            f.restype, f.argtypes = res, args
        _LIB = lib
    return _LIB


class Side:
    """A group of trees and the memory that it shares with the network"""

    def __init__(self, lines, visits, trees, length, begin, make=np.empty):
        self.lib, wide = library(), library().search_widest()
        self.h = self.lib.search_open("\n".join(lines).encode(), visits, trees, length, begin)
        if not self.h:
            raise RuntimeError(self.lib.feed_error().decode())
        self.mask, self.clock, self.dark, self.move = make((trees, 112), np.int64), make(trees, np.float32), make(trees, np.uint8), make((trees, wide), np.int16)
        self.q, self.d, self.p = make(trees, np.float32), make(trees, np.float32), make((trees, wide), np.float32)
        self.about = np.zeros(4, np.int64)

    def ask(self):
        """The number of leaves that wait for the network, 0 when all positions have their answer"""
        n = self.lib.search_ask(self.h, *(x.ctypes.data for x in (self.mask, self.clock, self.dark, self.move)))
        if n < 0:
            raise RuntimeError(self.lib.feed_error().decode())
        return n

    def tell(self):
        self.lib.search_tell(self.h, *(x.ctypes.data for x in (self.q, self.d, self.p)))

    def lines(self):
        """The answers that are new"""
        out, buf = [], ctypes.create_string_buffer(1 << 20)
        while (n := self.lib.search_lines(self.h, buf, len(buf), self.about.ctypes.data)):
            out.append(buf.raw[:n])
        return b"".join(out).decode()


class Turn:
    """What the card owes to a group of trees"""

    def __init__(self, side):
        import torch
        self.side, self.over, self.done = side, False, None
        self.at = {k: torch.from_numpy(getattr(side, k)) for k in ("mask", "clock", "dark", "move", "q", "d", "p")}

    def go(self, judge):
        import torch
        s = self.side
        if self.done is not None:
            self.done.synchronize()
            s.tell()
            self.done = None
        n = 0 if self.over else s.ask()
        self.over = n == 0
        if self.over:
            return
        mask, clock, dark, move = (self.at[k][:n].cuda(non_blocking=True) for k in ("mask", "clock", "dark", "move"))
        v, way = judge.look(mask, clock)
        like = way.gather(1, judge.places(move, dark[:, None].bool())).masked_fill(move < 0, -torch.inf)
        for k, x in (("q", v[:, 0] - v[:, 2]), ("d", v[:, 1]), ("p", (like / SOFT).softmax(1))):
            self.at[k][:n].copy_(x, non_blocking=True)
        self.done = torch.cuda.Event()
        self.done.record()


def pinned(shape, kind):
    import torch
    return torch.from_numpy(np.empty(shape, kind)).pin_memory().numpy()


def search(lines, judge, visits, trees, length, begin, until, tell=30):
    """The answers as text, for as many positions as there is time for"""
    import torch
    turns = [Turn(Side(lines[k::2], visits, trees, length, begin, pinned)) for k in (0, 1) if lines[k::2]]
    out, t0, last = [], time.time(), time.time()
    number = lambda text, k: "".join(f"{len(turns) * int(x.split(chr(9), 1)[0]) + k}\t{x.split(chr(9), 1)[1]}\n" for x in text.splitlines())   # the game's place in the whole list
    with torch.inference_mode():
        while not all(t.over and t.done is None for t in turns) and time.time() < until:
            for t in turns:
                if not t.over or t.done is not None:
                    t.go(judge)
            if time.time() - last > tell:
                last = time.time()
                out += [number(t.side.lines(), k) for k, t in enumerate(turns)]
                a = sum(t.side.about for t in turns)
                print(f"[search] {last - t0:.0f} s: {a[0]} of {a[1]} stretches begun, {a[2]:,} looks, {a[2] / (last - t0):,.0f} a second, {a[3]:,} visits came with the move before", flush=True)
    out += [number(t.side.lines(), k) for k, t in enumerate(turns)]
    a = sum(t.side.about for t in turns)
    text = "".join(out)
    print(f"[search] {text.count(chr(10)):,} positions in {time.time() - t0:.0f} s, {a[2]:,} looks, {a[3]:,} visits came with the move before", flush=True)
    return text


def main():
    import leela
    a = argparse.ArgumentParser()
    for name, x in (("visits", 400), ("trees", 256), ("length", 12), ("begin", 0), ("minutes", 165)):
        a.add_argument("--" + name, type=int, default=x)
    a.add_argument("--package", default="ask")
    a = a.parse_args()
    folder = tempfile.mkdtemp()
    number = store.steps(a.package)[0][0]
    with gzip.open(store.get(a.package, number, "games.tsv.gz", os.path.join(folder, "games.tsv.gz")), "rt") as f:
        head, *rows = [x.rstrip("\n").split("\t") for x in f]
    lines = [r[head.index("start")] + "\t" + r[head.index("moves")] for r in rows]
    judge = leela.Judge(leela.fetch(tempfile.gettempdir()), batch=a.trees)
    text = search(lines, judge, a.visits, a.trees, a.length, a.begin, store.began() + 60 * a.minutes)
    path = os.path.join(folder, "answers.tsv.gz")
    with gzip.open(path, "wt") as f:
        f.write("\t".join(HEAD) + "\n" + text)
    store.put("answers", int(os.environ.get("CI_JOB_ID", 1)), "answers.tsv.gz", path)
    print(f"[search] OVER: {text.count(chr(10)):,} positions of {len(lines)} games", flush=True)


if __name__ == "__main__":
    sys.exit(main())
