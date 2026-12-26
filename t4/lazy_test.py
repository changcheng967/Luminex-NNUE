"""The board table with rows skipped that a batch does not use, against the same steps with every row, on batches that change from step to step.
    python t4/lazy_test.py"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import net as files   # noqa: E402
import sample   # noqa: E402
from cuda import Timer   # noqa: E402
from step import BETAS, EPS, Step   # noqa: E402

N, dev, LR, STEPS, FULL = 131072, "cuda", 4.4e-4, 1000, 60   # the first FULL steps take every row
net = files.scale(files.read(files.fetch("/tmp/net")), 1 / 0.9685)
rec = sample.batch(N * 8)
one = torch.ones(N, device=dev)


def run(lazy, steps, timer):
    S = Step(net, N)
    S.schedule(lr=LR, steps=STEPS)
    S.choose(rec[:N])
    B = S.board
    for i in range(steps):
        timer.on = i >= FULL + 20
        part = rec[(i * 5 % 8) * N // 2:][:N] if i % 2 else rec[(i * 3 % 7) * N:][:N]
        r, o = S.lay_out(part)
        some = lazy and i >= FULL
        if some:
            with timer("catching up"):
                B.catch_up(i, LR, STEPS, *BETAS, EPS, o, S.lists)
        B.relations(o, S.rhi, S.hot, S.hcnt, S.cold, S.ccnt)
        B.forward(o, S.lists)
        wn, kn = S.shares(part, one)
        gz, value, l1, l2, grads = S.tail.run(r, o.view_slot, B.zs, wn, kn)
        if i % 8 == 0:
            B.scales(gz, (part[:, 27].long() - 1) >> 2)
        f, t = S.factor(), i + 1
        with timer("backward"):
            B.backward(o, S.lists, gz, o.view_slot.view(2, N), LR * f / (1 - BETAS[0] ** t), *BETAS, EPS, (1 - BETAS[1] ** t) ** -0.5, i, done=i, lazy=some)
        S.done = t
    if lazy:
        behind = int((B.last < steps).sum())
        B.catch_up(steps, LR, STEPS, *BETAS, EPS)
        print(f"{behind:,} rows were behind at the end, {int((B.used.view(-1, 1) >> torch.arange(32, device=dev) & 1).sum()):,} in use by the last batch")
    return S.tables()[0], B.mo.clone(), B.ve.clone(), B.mx.clone(), float(l1.sum())


T = Timer()
start = Step(net, N).tables()[0]
full = run(False, 200, T)
print("every row: " + ", ".join(f"{k} {v:.2f} ms" for k, v in T.report().items()), flush=True)
lazy = run(True, 200, T)
print("rows in use alone: " + ", ".join(f"{k} {v:.2f} ms" for k, v in T.report().items()), flush=True)
way, apart = (full[0] - start).double(), (lazy[0] - full[0]).double()
share = float(apart.norm() / way.norm())
again = run(False, 200, Timer())
noise = float((again[0] - full[0]).double().norm() / way.norm())
wide = lambda k: torch.where(k == 0, 0, (k + 65536) << 13).int().view(torch.float32)                                        # noqa: E731
v = [torch.stack((wide(x[2] & 0xFFFF), wide(x[2] >> 16 & 0xFFFF))).double() for x in (lazy, full)]
print(f"weights: the two ways end {share:.2e} of the way apart, two runs with every row {noise:.2e}. Second moments {float((v[0] - v[1]).norm() / v[1].norm()):.2e} apart, last losses {lazy[4]:.7f} and {full[4]:.7f}")
ok = share < max(2 * noise, 1e-3)
print("ALL CHECKS PASS" if ok else "FAILED: the rows left out do not end where the others do", flush=True)
sys.stdout.flush()
os._exit(not ok)
