"""Lets Leela's network score positions that no public set holds, and puts them into the project's store, where the trainer finds them.

    python t4/score.py NAME [--minutes M] [--rows N]

A job takes stretches of 16 MB from random places of Leela's games of all years. offpath.cpp picks one position of 64 there, makes a quiet move by chance and keeps what is quiet behind it.
leela.py gives each its value and the best answer. What a game's own label said is not used, so the older games are as good as the newer ones here, although their labels are not. The held-out
part of January 2026 is never read, see feed.py.

The store gets files of rows as xushawn's t80-randmove has them: a binpack in which each row stands alone, 34 bytes with the ply 9999, Leela's value as the score and her best move. A row whose
best move takes a man is no quiet position, the feeder leaves it out. Every file is a version of the package NAME, and a job writes one about every forty minutes, so little is lost with it."""
import argparse
import ctypes
import os
import queue
import sys
import tempfile
import threading
import time

import numpy as np

import feed
import store

STRETCH, SHARE = 16 << 20, 1 / 64
CHUNK = (1 << 20) // 34   # rows in a chunk
SAVE = 40 * 60

_LIB = None


def library():
    global _LIB
    if _LIB is None:
        lib = feed.built("offpath.cpp")
        p, n, u = ctypes.c_void_p, ctypes.c_int64, ctypes.c_uint64
        lib.off_rows.restype, lib.off_rows.argtypes = n, [p, u, u, ctypes.c_uint32, p, p, p, n]
        lib.feed_pull.restype, lib.feed_pull.argtypes = n, [ctypes.c_char_p, u, u, p, n, p]
        lib.feed_error.restype = ctypes.c_char_p
        _LIB = lib
    return _LIB


def off(chunks, seed, share):
    """Rows, their legal moves and what the position before was worth to the side that is to move now, out of chunks with their headers. share: the part of the games' positions that gives a row"""
    lib = library()
    room = int(len(chunks) * share) + 1000   # a byte of games holds less than half a position
    rows, moves, before = np.empty((room, 34), np.uint8), np.empty((room, lib.off_most()), np.int16), np.empty(room, np.int16)
    n = lib.off_rows(chunks.ctypes.data, len(chunks), seed, int(share * 2 ** 32), rows.ctypes.data, moves.ctypes.data, before.ctypes.data, room)
    if n < 0:
        raise RuntimeError("a chunk of games is broken")
    return rows[:n], moves[:n], before[:n]


def pull(f, k, room=STRETCH + (4 << 20)):
    """The chunks, with their headers, that begin in the k-th stretch of a file out of feed.files()"""
    out, info = np.empty(room, np.uint8), np.zeros(5, np.int64)
    n = library().feed_pull(feed.line(f).encode(), k * STRETCH, (k + 1) * STRETCH, out.ctypes.data, room, info.ctypes.data)
    if n < 0:
        raise RuntimeError(f"{f[1]}, stretch {k}: {library().feed_error().decode()}")
    return out[:n]


class Games:
    """Rows from random stretches of all games, made ahead by two threads"""

    def __init__(self, seed):
        listed = [f for f in feed.files(older=1e13) if f[0] == "games"]
        every = [(f, k) for f in listed for k in range(f[4] // STRETCH)]
        self.order = [every[i] for i in np.random.default_rng(seed).permutation(len(every))]
        print(f"[score] {len(listed)} files, {len(every):,} stretches", flush=True)
        self.seed, self.at, self.turn, self.ready, self.over = seed, 0, threading.Lock(), queue.Queue(4), False
        for _ in range(2):
            threading.Thread(target=self.work, daemon=True).start()

    def work(self):
        while not self.over:
            with self.turn:
                k, self.at = self.at, self.at + 1
            f, stretch = self.order[k]
            try:
                self.ready.put(off(pull(f, stretch), self.seed + k, SHARE))
            except RuntimeError as e:   # another stretch does as well
                print(f"[score] {str(e)[:200]}", flush=True)


def finished(rows, moves, q, best):
    """The rows, on the card, with Leela's value and move in the words of the format"""
    import torch

    import leela
    cp = leela.centipawns(q).round().clamp(-30000, 30000).int()
    word = torch.where(cp < 0, -2 * cp - 1, 2 * cp)
    m = moves.gather(1, best[:, None])[:, 0].int()
    kind = m >> 12
    way = kind << 14 | (m & 63) << 8 | (m >> 6 & 63) << 2
    for at, x in ((24, way), (26, word)):
        rows[:, at], rows[:, at + 1] = (x >> 8 & 255).byte(), (x & 255).byte()
    return rows


class File:
    """A binpack that grows by whole chunks"""

    def __init__(self, folder):
        self.path = os.path.join(folder, "rows.binpack")
        self.f, self.rows, self.wait, self.begun = open(self.path, "wb"), 0, [], time.time()

    def add(self, rows, last=False):
        self.wait.append(rows)
        have = np.concatenate(self.wait)
        n = len(have) if last else len(have) // CHUNK * CHUNK
        for at in range(0, n, CHUNK):
            part = have[at:min(at + CHUNK, n)]
            self.f.write(b"BINP" + (34 * len(part)).to_bytes(4, "little") + part.tobytes())
        self.rows += n
        self.wait = [have[n:]]

    def close(self):
        self.add(np.empty((0, 34), np.uint8), last=True)
        self.f.close()


def main():
    import torch

    import leela
    a = argparse.ArgumentParser()
    a.add_argument("name")
    a.add_argument("--minutes", type=float, default=168)
    a.add_argument("--rows", type=int, default=10 ** 12)
    a = a.parse_args()
    until, job = store.began() + 60 * a.minutes, int(os.environ.get("CI_JOB_ID", 0))
    games = Games(job)
    judge = leela.Judge(leela.fetch(tempfile.gettempdir()))
    folder = tempfile.mkdtemp()
    out, part, done, t0 = File(folder), 0, 0, None
    change, takes = 0.0, 0
    while time.time() < until and done < a.rows:
        rows, moves, before = games.ready.get(timeout=900)
        n = min(len(rows), a.rows - done)
        r, m = (torch.from_numpy(x[:n]).pin_memory().cuda(non_blocking=True) for x in (rows, moves))
        q, _, best = judge(r, m)
        men = r[:, :8]
        r = finished(r, m, q, best).cpu().numpy()
        out.add(r)
        if t0 is None:   # the first pass builds the kernels
            t0, done0 = time.time(), done + n
        done += n
        old = torch.from_numpy(before[:n].astype(np.float32)).cuda()
        change += float((torch.sigmoid(leela.centipawns(q) / 400) - torch.sigmoid(old / 400)).sum())
        if time.time() - out.begun > SAVE:
            part += 1
            out.close()
            store.put(a.name, 100 * job + part, "rows.binpack", out.path)
            out = File(folder)
        if done // 1_000_000 != (done - n) // 1_000_000 or done >= a.rows:
            print(f"[score] {done:,} rows, {(done - done0) / max(1e-9, time.time() - t0):,.0f} a second, a move costs {change / done:.4f} of expected score in the mean", flush=True)
    games.over = True
    out.close()
    if out.rows:
        store.put(a.name, 100 * job + part + 1, "rows.binpack", out.path)
    print(f"[score] OVER: {done:,} rows in {part + 1} files", flush=True)
    os._exit(0)   # the threads may stand in a download


if __name__ == "__main__":
    sys.exit(main())
