"""parts.h's step against the same rule in plain PyTorch, over three steps from random numbers, and what each takes on the card

    python t4/parts_test.py"""
import sys
import time

import torch

from parts import Parts

STEP, SHAPE = Parts(), (36, 32, 768, 32)
torch.manual_seed(1)
draw = lambda size: torch.randn(SHAPE, device="cuda") * size   # noqa: E731
mine = dict(w=draw(0.05), m=draw(1e-6), v=draw(1e-6).square(), x=draw(1e-6).square())
theirs, words, bad = {k: x.clone() for k, x in mine.items()}, torch.zeros((*SHAPE[:3], 16), dtype=torch.int32, device="cuda"), 0
for t in range(1, 4):
    g = draw(1e-6) * (torch.rand(SHAPE, device="cuda") < 0.5)
    how = 3e-3, 0.9, 0.999, 5e-8, (1 - 0.999 ** (t + 100)) ** -0.5
    rate, b1, b2, eps, root = how
    theirs["m"].mul_(b1).add_(g, alpha=1 - b1)
    theirs["v"].mul_(b2).addcmul_(g, g, value=1 - b2)
    torch.maximum(theirs["x"], theirs["v"], out=theirs["x"])
    theirs["w"].addcdiv_(theirs["m"], theirs["x"].sqrt().mul_(root).add_(eps), value=-rate)
    STEP.step(mine, g, words, *how)
    q = (mine["w"] * 2048).round().int()
    off = {k: float((mine[k] - theirs[k]).abs().max() / theirs[k].abs().max()) for k in mine}
    same = torch.equal(words, (q[..., 1::2] << 16) + q[..., 0::2]) and not bool(g.any())
    good = max(off.values()) < 1e-6 and same
    bad += not good
    print("ok  " if good else "FAIL", f"step {t}: the largest differences over the largest numbers " + ", ".join(f"{k} {x:.1e}" for k, x in off.items()) + f", the words and the empty gradients {'as they should be' if same else 'WRONG'}")
torch.cuda.synchronize()
start = time.time()
for _ in range(50):
    STEP.step(mine, g, words, *how)
torch.cuda.synchronize()
print(f"{20 * (time.time() - start):.2f} milliseconds for 36 blocks of parts")
sys.exit(f"{bad} steps are off" if bad else 0)
