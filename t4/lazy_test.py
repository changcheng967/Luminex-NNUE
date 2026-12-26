"""Rows of the board table that wait until a batch uses them, against the same steps with every row moved in each, on batches that change from step to step.
    python t4/lazy_test.py                needs g++ and libcurl's headers as the feeder does"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import net as files   # noqa: E402
import sample   # noqa: E402
import step   # noqa: E402

N, dev, STEPS = 131072, "cuda", 300
net = files.scale(files.read(files.fetch("/tmp/net")), 1 / 0.9685)
rec, one = sample.batch(N * 8), torch.ones(N, device="cuda")


def run(full):
    """STEPS steps of which the first `full` ones move every row"""
    step.FULL = full
    S = step.Step(net, N)
    S.schedule(lr=4.4e-4, steps=1000)
    S.choose(rec[:N])
    for i in range(STEPS):
        first = (i * 5 % 8) * N // 2 if i % 2 else (i * 3 % 7) * N
        loss = S.train(rec[first:first + N], one, seed=1)
    if S.behind:
        print(f"{int((S.board.last < STEPS).sum()):,} rows wait after the last step")
    w = S.tables()[0]   # brings them up to date
    return w, S.board.ve.clone(), float(loss)


start = step.Step(net, N).tables()[0]
every, again, some = run(STEPS), run(STEPS), run(60)
way = (every[0] - start).double().norm()
apart, noise = (float((x[0] - every[0]).double().norm() / way) for x in (some, again))
print(f"the weights with rows that wait end {apart:.2e} of the way from those without, two runs without {noise:.2e}. The last losses are {some[2]:.7f}, {every[2]:.7f} and {again[2]:.7f}")
good = apart < max(2 * noise, 1e-3)
print("ALL CHECKS PASS" if good else "FAILED: rows that wait do not end where the others do", flush=True)
sys.stdout.flush()
os._exit(not good)
