"""Counts the shapes of pawns on two neighbouring files in the positions that a run trains on, and puts the most frequent ones into the store, for runs that say "shapes": NAME.

    python t4/shapes.py t4/runs/Z19.json NAME --data FOLDER [--many 9092] [--batches 100]        FOLDER holds the held-out sets

Both views of a position count, as often as the run draws it. The package has keys.npy, int64 in ascending order as two_files() in rows.h makes them, and others.npy, the keys of all other shapes that
came up in one row and how often each did in the other, from which the coarse rows get their first values."""
import argparse
import os
import sys
import tempfile

import numpy as np
import torch

import store
from cuda import Module
from rows import SOURCE, TWO_FILES

MANY = 9092   # with the coarse rows and all others they are 131,068, and a list can name 131,071

KERNEL = """
extern "C" __global__ void windows(const u64* rec, int* out, int n) {   // [2n, 7]: a view's windows of two files as window << 24 | its own pawns << 12 | the other side's, White's views first
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const Board b = board_of(rec + (u64)i * 4);
    const u64 wp = b.occ & ~(b.c0 | b.c1 | b.c2 | b.c3), bp = ~b.c3 & b.c2 & b.c1 & ~b.c0;
    for (int p = 0; p < 2; ++p) {
        u64 own = p ? swap64(bp) : wp, other = p ? swap64(wp) : bp;
        if ((king_of(b, p) & 7) < 4) { own = mirror(own); other = mirror(other); }
        for (int w = 0; w < 7; ++w) out[(u64)(p * n + i) * 7 + w] = w << 24 | (int)window12(own, w) << 12 | (int)window12(other, w);
    }
}
"""


class Shapes:
    def __init__(self, dev="cuda"):
        self.kernel, self.dev = Module(SOURCE + KERNEL, name="shapes.py").kernel("windows"), dev
        self.many = torch.zeros(7 << 24, dtype=torch.int32, device=dev)

    def windows(self, rec):
        n = len(rec)
        out = torch.empty((2 * n, 7), dtype=torch.int32, device=self.dev)
        self.kernel(rec.contiguous(), out, n, grid=(n + 127) // 128, block=128)
        return out

    def add(self, rec):
        w = self.windows(rec).view(-1)
        self.many.index_add_(0, w, torch.ones_like(w))

    def best(self, many):   # the most frequent ones in ascending order, as windows() gives them
        seen = self.many.nonzero().view(-1)
        return seen[self.many[seen].argsort(descending=True, stable=True)[:many]].sort().values

    def others(self, many):   # what the best ones leave: int64 [2, .], keys and how often they came
        seen = self.many.nonzero().view(-1)
        rest = seen[~torch.isin(seen, self.best(many))]
        return torch.stack((keys(rest), self.many[rest].long())).cpu()


def keys(best):
    return TWO_FILES + ((best >> 24) << 36) | (best >> 12 & 4095) << 18 | best & 4095


def main():
    from train import Job, read_run, say
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("run")
    a.add_argument("name")
    a.add_argument("--data", required=True)
    a.add_argument("--many", type=int, default=MANY)
    a.add_argument("--batches", type=int, default=100)
    a = a.parse_args()
    work = tempfile.mkdtemp()
    job, shapes = Job(read_run(a.run), a.data, work, None), Shapes()
    job.start_feeding(0)
    job.feeding.join()
    if job.dead:
        raise job.dead
    job.rings.fill_up(0.25, say=say)
    for _ in range(a.batches):
        job.rings.take_in()
        shapes.add(job.rings.batch())
    best = shapes.best(a.many)
    say(f"{int(shapes.many.sum()):,} windows of two files have {int((shapes.many > 0).sum()):,} shapes. The {len(best):,} most frequent ones hold {int(shapes.many[best].sum()) / int(shapes.many.sum()):.2%}, "
        f"the rarest of them came {int(shapes.many[best].min())} times")
    for tag, rec in {**job.sets, **job.ours}.items():
        out = (~torch.isin(shapes.windows(rec), best)).float().mean(1).view(2, -1).mean(0)
        say(f"{tag}: outside are {float(out.mean()):.2%}, " + ", ".join(f"{float(out[(rec[:, 27] >= lo) & (rec[:, 27] <= hi)].mean()):.2%} with {lo} to {hi} men" for lo, hi in ((26, 32), (13, 25), (2, 12))))
    for name, x in (("others.npy", shapes.others(a.many)), ("keys.npy", keys(best.long()))):
        path = os.path.join(work, name)
        np.save(path, x.cpu().numpy())
        store.put(a.name, 1, name, path)
    job.close()
    sys.stdout.flush()
    os._exit(0)   # threads may still sit in the feeder


if __name__ == "__main__":
    main()
