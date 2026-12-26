"""How a training batch uses the board table's rows: how many rows have no view at all, how many come back after a pause, and how much of the work lies in rows that
many views of a block share. Then the time of the small parts around the kernels.
    python t4/use_stats.py"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import net as files   # noqa: E402
import sample   # noqa: E402
from board import BLOCKS, ROWS   # noqa: E402
from cuda import Timer   # noqa: E402
from step import Step   # noqa: E402

dev = "cuda"
net = files.scale(files.read(files.fetch("/tmp/net")), 1 / 0.9685)


def uses(S, rec):
    """[BLOCKS, ROWS] how many views use each row, [BLOCKS] a block's views"""
    _, o = S.lay_out(rec)
    at = o.view_slot.long()
    block = torch.searchsorted(o.bg.contiguous(), (at >> 4).int().contiguous(), right=True) - 1
    row = (S.lists[at].int() & 0xFFFF) >> 6
    n = torch.bincount((block.view(-1, 1) * ROWS + row).view(-1), minlength=BLOCKS * ROWS).view(BLOCKS, ROWS)
    n[:, 0] = 0
    return n, torch.bincount(block, minlength=BLOCKS)


for N in (131072, 32768):
    S = Step(net, N)
    all_ = sample.batch(N * 4)
    got = [uses(S, all_[i * N:(i + 1) * N]) for i in range(4)]
    n, views = got[1]
    before = got[0][0]
    used, fresh = int((n > 0).sum()), int(((n > 0) & (before == 0)).sum())
    ever = int((sum(g[0] for g in got) > 0).sum())
    print(f"batch {N:,}: {float(n.sum()) / 2 / N:.2f} rows a view without the king, {used:,} of {BLOCKS * ROWS:,} rows in use ({used / BLOCKS / ROWS:.1%}), {fresh:,} of them not in the batch before, {ever:,} in four batches")
    few = [int(((n > 0) & (n <= k)).sum()) for k in (1, 2, 4, 8)]
    print(f"   rows with at most 1, 2, 4, 8 views: {few}")
    big = torch.sort(views, descending=True).values
    print(f"   views of the largest blocks: {big[:12].tolist()}, blocks without a view {int((views == 0).sum())}")
    work = float(n.sum())
    for bar in (16, 12, 24):   # a row shared by more than 1 view of `bar` costs views / bar when it goes over the tensor cores
        dense = n.float() > views.float().view(-1, 1) / bar
        cost = float(torch.where(dense, views.float().view(-1, 1) / bar, n.float()).sum())
        per = dense.sum(1).float()
        print(f"   rows that more than one view of {bar} has: {float((per * views).sum() / views.sum()):.0f} a block on average, they hold {float(n[dense].sum()) / work:.1%} of the uses, all work becomes {cost / work:.2f} of today's")
    del S
    torch.cuda.empty_cache()

N = 131072
S = Step(net, N)
rec = sample.batch(N)
S.choose(rec)
S.schedule(lr=1e-9, steps=10 ** 9)
one = torch.ones(N, device=dev)
T = Timer()
for i in range(44):
    T.on = i >= 4
    r, o = S.lay_out(rec)
    S.board.relations(o, S.rhi, S.hot, S.hcnt, S.cold, S.ccnt)
    S.board.forward(o, S.lists)
    with T("weights of the loss"):
        wn, kn = S.shares(rec, one)
    with T("small layers forward and back"):
        gz, value, l1, l2, grads = S.tail.run(r, o.view_slot, S.board.zs, wn, kn)
    with T("units"):
        S.board.scales(gz, (rec[:, 27].long() - 1) >> 2)
    with T("backward"):
        dw2, dbias = S.board.backward(o, S.lists, gz, o.view_slot.view(2, N), 1e-12, 0.9, 0.999, 2e-7, 1.0, i)
    with T("their gradients"):
        S.tail.set_grads(grads, dw2, dbias)
    with T("their optimizer"):
        S.opt.step()
    with T("their weights for the kernels"):
        S.refresh()
print("milliseconds: " + ", ".join(f"{k} {v:.2f}" for k, v in T.report().items()), flush=True)
sys.stdout.flush()
os._exit(0)
