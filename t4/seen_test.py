"""How much of what it learned a network knows by heart: positions that every run trains on against others of the same games that none does.

    python t4/seen_test.py NAME [NAME ...]        runs with a finished file in the store. The others are held against the first. Needs g++ and libcurl's headers as the feeder does

No run reads the last 36 MB of January 2026. They stand against stretches of the same size that all runs read, thinned with the same chances. One set is harder than another by itself, so a single
network's numbers say nothing. But where a network is better than the first one by more on what both have read than on what neither has, the rest of it is learned by heart.

For each set the logarithm of the mean square as heldout.ruler() has it, in percent over the first network's, by the number of men too. The errors are those of the differences, position by position."""
import math
import os
import sys
import tempfile
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import feed   # noqa: E402
import heldout   # noqa: E402
import net as files   # noqa: E402
import store   # noqa: E402
from ref import Reference   # noqa: E402

MB, LONG, DRAW = 1 << 20, 36, (0.6, 0.6, 0.6, 1, 1, 1, 1.9, 1.9)   # as the runs since V44 draw the games
PLACES = (("January's end, never read", "t91_2026-01", None), ("the stretch before it", "t91_2026-01", 1.0), ("January's middle", "t91_2026-01", 0.5), ("December's middle", "t91_2025-12", 0.5), ("April 2024", "t80_2024-04", 0.5))


def stretch(name, where):
    """Records of LONG MB of a file of games: of its part that no run reads, or as far into the other part as `where` says"""
    f, lib = next(x for x in feed.files() if x[1] == name), feed.library()
    if where is None:
        a, b, f = f[4], f[3], (*f[:4], f[3], "")
    else:
        a = int((f[4] - LONG * MB) * where)
        b = a + LONG * MB
    raw, info = np.empty(b - a + 3 * MB, np.uint8), np.zeros(8, np.int64)
    n = lib.feed_pull(feed.line(f).encode(), a, b, raw.ctypes.data, raw.nbytes, info.ctypes.data)
    if n < 0:
        raise RuntimeError(f"{name}: {lib.feed_error().decode()}")
    odds, state, counts, out, few, recs, at = feed.table(draw=DRAW), np.array([7], np.uint64), np.zeros(4, np.int64), np.empty((1 << 20, 32), np.uint8), np.empty((1 << 20, 32), np.uint8), [], 0
    while at < n:
        size = int(raw[at + 4:at + 8].view("<u4")[0])
        k = lib.feed_decode(raw[at + 8:].ctypes.data, size, odds, state.ctypes.data, 1, 0, out.ctypes.data, few.ctypes.data, len(out), counts.ctypes.data)
        if k < 0:
            raise RuntimeError(f"{name}: a broken chunk at byte {at:,}")
        recs.append(out[:k].copy())
        at += 8 + size
    return torch.from_numpy(np.concatenate(recs)).cuda()


def chance(rec):
    """Leela's expected score from -1 to 1, by turning 660.6 q / (1 - 0.9751875 q^10) around"""
    cp = rec[:, 24:26].contiguous().view(torch.int16).view(-1).double()
    low, high = -torch.ones_like(cp), torch.ones_like(cp)
    for _ in range(40):
        q = (low + high) / 2
        less = 660.6 * q / (1 - 0.9751875 * q ** 10) < cp
        low, high = torch.where(less, q, low), torch.where(less, high, q)
    return q


def squares(v, want):
    """Each position's squared distance in points behind the best slope and offset"""
    apart = lambda s: (e := 100 * torch.sigmoid(v / s) - want) - e.mean()   # noqa: E731
    a, b = 100.0, 900.0
    while b - a > 0.1:
        c, d = (2 * a + b) / 3, (a + 2 * b) / 3
        a, b = (a, d) if float(apart(c).square().mean()) < float(apart(d).square().mean()) else (c, b)
    return apart((a + b) / 2).square()


def main():
    t0, work, sets = time.time(), tempfile.mkdtemp(), {}
    for tag, name, where in PLACES:
        rec = stretch(name, where)
        q = chance(rec)
        phase = (rec[:, 27] < 26).int() + (rec[:, 27] < 13).int()
        sets[tag] = rec, [((q.abs() < 0.9) & (phase == k)).nonzero().view(-1) for k in range(3)], 50 * (1 + q)
        print(f"[SEEN] {tag}: {len(rec):,} positions of {name}", flush=True)
    first = {}
    for run in sys.argv[1:]:
        R = Reference(files.read(store.get(f"{run}-net", store.steps(f"{run}-net")[0][0], f"{run}.nnue", os.path.join(work, "net.nnue"))))
        more, text = {}, []
        for tag, (rec, parts, want) in sets.items():
            v, total, var, each = R.values(rec, "engine").double(), 0.0, 0.0, []
            for k, share in enumerate(heldout.PHASES):
                e = squares(v[parts[k]], want[parts[k]])
                was = first.setdefault((tag, k), e.float()).double()
                d, size = e - was, float(was.mean())
                each.append(100 * math.log(float(e.mean()) / size))
                total, var = total + share * each[-1], var + (share * 100 * float(d.std()) / math.sqrt(len(d)) / size) ** 2
            more[tag] = total, var
            text.append(f"{tag} {total:+.2f} +- {math.sqrt(var):.2f} (" + " ".join(f"{x:+.2f}" for x in each) + ")")
        new, *read = more.values()
        print(f"[SEEN] {run} over {sys.argv[1]}, percent: " + " | ".join(text), flush=True)
        for what, some in (("the stretch before it", read[:1]), ("all that was read", read)):
            print(f"[SEEN] {run}: {sum(x for x, _ in some) / len(some) - new[0]:+.2f} +- {math.sqrt(new[1] + sum(x for _, x in some) / len(some) ** 2):.2f} percent on {what} beyond what it has on January's end", flush=True)
        del R
    print(f"[SEEN] OVER in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
