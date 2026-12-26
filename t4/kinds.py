"""How far a network is from Leela on positions of different origin, from public sets that say how each position came to be. Held out from training is all of the first set and what is read of
nnue-candidate-data and sibling-groups-bt4, as long as no run asks for them. The positions after a random move from games are among those that runs train on, the ones from other parents are not.

    python t4/kinds.py [NAME ...] [--data FOLDER]        the shipped network, then these runs: the newest saved state, or the finished file of one that has saved none. Needs g++ and libcurl's
                                                         headers as the feeder does. FOLDER holds the two held-out sets, which are read as well then

THE RULER. One number a network: the mean square of its distance to Leela on positions with 13 to 25 men, as many of every kind, with the best straight line through each readout's values taken
out. On 2026-12-26 it put the fourteen networks that were on main since November, 382 Elo apart by their matches, in their places with a mean miss of 10, and Stockfish 19's within 22. A percent
is worth 5 to 6 Elo. Positions after a random move from games stay out, since runs train on them. It has not yet been held against networks of different recipes.

For every kind: positions, the mean cube of the error (the training's loss, in millionths), the mean error in points of 100 of expected score and its sign for the side to move. Then the loss
by the number of men. For a run also its loss over the shipped network's.

The positions are xushawn's with Leela's values (BT4), under the Open Database License: sf-searchtree-moveidx, nnue-candidate-data, sibling-groups-bt4 and t80-randmove."""
import argparse
import ctypes
import math
import os
import sys
import tempfile
import urllib.request

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import feed   # noqa: E402
import heldout   # noqa: E402
import net as files   # noqa: E402
import state   # noqa: E402
import store   # noqa: E402
from step import Step   # noqa: E402

OVER = 0.9685   # the size of the shipped file's values, and of every finished one, over that of the run which made it
SITE, PART = "https://huggingface.co/datasets/xushawn", 17 << 20   # half a million rows of a file are enough
SETS = (("inside Stockfish's search", "sf-searchtree-moveidx/resolve/main/heldout/sf-searchtree-moveidx-n200k.heldout.relabel-BT4-tf13tune.binpack", 40 << 20),
        ("random move, from games", "t80-randmove/resolve/main/t80-randmove.000.relabel-BT4-tf13tune.binpack", PART),
        ("random move, from other parents", "nnue-candidate-data/resolve/main/parents/one-random-move-ltc-and-tree-parents.binpack", PART),
        ("random move, then the best answer", "nnue-candidate-data/resolve/main/parents/random-move-then-best-reply.binpack", PART),
        ("two random moves", "nnue-candidate-data/resolve/main/games/two-random-moves-bt4.binpack", PART),
        ("second to fifth best quiet move", "nnue-candidate-data/resolve/main/moves/rank2-5-quiet-move.binpack", PART),
        ("one of the three best quiet moves", "sibling-groups-bt4/resolve/main/sibling-groups-3cand-quiet.0.binpack", PART),
        ("inside a search of Stockfish's games", "nnue-candidate-data/resolve/main/tree/tree-nodes-ltc-roots.binpack", PART),
        ("Leela's older games", "nnue-candidate-data/resolve/main/parents/old-game-rows-depth6-filtered.binpack", PART))
LED = ("no move, the root", "first move", "moves 2 and 3", "moves 4 to 8", "move 9 and later", "null move", "ProbCut's move")


def fetch(path, size):
    with urllib.request.urlopen(urllib.request.Request(f"{SITE}/{path}", headers={"Range": f"bytes=0-{size - 1}"}), timeout=120) as r:
        return np.frombuffer(r.read(), np.uint8)


def positions(raw):
    """Records [n, 32] and the plies that stand beside them, from the whole chunks of a file's beginning. Its rows are single positions of 34 bytes"""
    lib, odds, recs, plies, at = feed.library(), feed.table(), [], [], 0
    while at + 8 <= len(raw):
        n = int(raw[at + 4:at + 8].view("<u4")[0])
        if raw[at:at + 4].tobytes() != b"BINP" or n % 34:
            raise ValueError(f"no chunk of single positions at byte {at:,}")
        if at + 8 + n > len(raw):
            break
        row = raw[at + 8:at + 8 + n].reshape(-1, 34)
        out, counts, seed = np.empty((len(row), 32), np.uint8), np.zeros(4, np.int64), ctypes.c_uint64(1)
        chunk = row.copy()
        kept = lib.feed_decode(chunk.ctypes.data, n, odds, ctypes.addressof(seed), 2, 0, out.ctypes.data, out.ctypes.data, len(row), counts.ctypes.data)
        if kept != len(row) or row[:, 32:].any():
            raise ValueError(f"{kept:,} records of {len(row):,} rows")
        recs.append(out)
        plies.append((row[:, 28].astype(np.int64) << 8 | row[:, 29]) & 0x3FFF)
        at += 8 + n
    return torch.from_numpy(np.concatenate(recs)).cuda(), torch.from_numpy(np.concatenate(plies)).cuda()


def kinds():
    """(name, records) of every kind"""
    for name, path, size in SETS:
        rec, ply = positions(fetch(path, size))
        yield name, rec
        if name == SETS[0][0]:
            x = ply - 9000
            for k, led in enumerate(LED):
                for took in (0, 1):
                    m = (x >> 3 == k) & (x & 1 == took)
                    if int(m.sum()) > 3000:
                        yield f"  after {led}{', a capture' if took else ''}", rec[m]
            for site, where in enumerate(("the main search", "the captures search")):
                yield f"  in {where}", rec[(x >> 2 & 1) == site]


def read(rec, p):
    t, kind = heldout.labels(rec)
    quiet, men = kind == 0, rec[:, 27]
    e = (torch.sigmoid(p / heldout.SCALE) - torch.sigmoid(t / heldout.SCALE)).double()
    of = lambda m: float((e[m].abs() ** 3).mean()) * 1e6 if int(m.sum()) > 500 else float("nan")   # noqa: E731
    return dict(n=int(quiet.sum()), loss=of(quiet), error=100 * float(e[quiet].abs().mean()), bias=100 * float(e[quiet].mean()),
                men=[of(quiet & m) for m in (men >= 26, (men >= 13) & (men < 26), men < 13)])


def main():
    a = argparse.ArgumentParser()
    a.add_argument("names", nargs="*")
    a.add_argument("--data")
    a = a.parse_args()
    work = tempfile.gettempdir()
    first = files.scale(files.read(files.fetch(work)), 1 / OVER)
    S, sets, was, held = Step(first, 131072), list(kinds()), {}, heldout.load(a.data) if a.data else {}
    pool = torch.cat([rec[heldout.labels(rec)[1] == 0][:100000] for name, rec in sets if name not in (SETS[0][0], SETS[1][0]) and not name.startswith("  in ")])
    ruled = {}
    for name in [None, *a.names]:   # one after the other, since a network takes 200 MB of the machine's memory
        if name is None:
            who, net = "the shipped network", first
        elif saved := store.steps(name):
            step = saved[0][0]
            who, net = f"{name} at step {step:,}", state.held(state.read(store.get(name, step, "state.bin", os.path.join(work, "state.bin")))[1], first)
        elif over := store.steps(f"{name}-net"):
            who, net = f"{name}, its finished file", files.scale(files.read(store.get(f"{name}-net", over[0][0], f"{name}.nnue", os.path.join(work, "net.nnue"))), 1 / OVER)
        else:
            print(f"{name} has saved nothing yet")
            continue
        S.load_net(net)
        t, men = heldout.labels(pool)[0], pool[:, 27]
        ruled[who] = heldout.knowledge(S.values(pool), t, men, 2, (men >= 13) & (men < 26))
        more = ruled[who] / ruled["the shipped network"]
        print(f"\nRULER {who}: {1e6 * ruled[who]:.1f}, {more:.4f} of the shipped network's, so about {-550 * math.log(more):+.0f} Elo, {len(pool):,} positions", flush=True)
        for tag, rec in held.items():
            print(heldout.text(f"{tag}, {who}", heldout.measure(rec, S.values(rec))))
        print(f"\n{who}\n{'':44}{'positions':>10} {'loss':>6} {'error':>6} {'sign':>6} | loss with 26 men and more, 13 to 25, 12 and fewer", flush=True)
        for name, rec in sets:
            r = read(rec, S.values(rec))
            more = f" | {r['loss'] / was[name]:.3f} of the shipped network's" if name in was else ""
            was.setdefault(name, r["loss"])
            print(f"{name:44}{r['n']:10,} {r['loss']:6.0f} {r['error']:6.2f} {r['bias']:+6.2f} | " + " ".join(f"{x:6.0f}" for x in r["men"]) + more, flush=True)


if __name__ == "__main__":
    main()
