"""pairs.h against plain PyTorch: the views' sums, the rows' gradients and the optimizer's step, on a batch as a run draws it. Then its times.
    python t4/pairs_test.py               needs g++ and libcurl's headers as the feeder does"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import net as files   # noqa: E402
import sample   # noqa: E402
from cuda import Timer   # noqa: E402
from pairs import HOT, MID, ROWS, TILES   # noqa: E402
from step import Step   # noqa: E402

N, dev, bad = 131072, "cuda", []


def check(name, ok, text=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {text}", flush=True)
    if not ok:
        bad.append(name)


low = lambda p: p << 16 >> 16                                                                   # noqa: E731
lanes = lambda w: torch.stack((low(w), (w - low(w)) >> 16), -1).flatten(-2)                      # noqa: E731   words to numbers
wide = lambda k: torch.where(k == 0, 0, (k + 65536) << 13).int().view(torch.float32)             # noqa: E731
code = lambda f: (((f.contiguous().view(torch.int32) + 0x1000) >> 13) - 65536).clamp(0, 65535)   # noqa: E731
pair = lambda k: (k[..., 0::2] & 0xFFFF | (k[..., 1::2] << 16)).int().contiguous()               # noqa: E731
apart = lambda p: torch.stack((p & 0xFFFF, (p >> 16) & 0xFFFF), -1).flatten(-2)                  # noqa: E731

S = Step(files.scale(files.read(files.fetch("/tmp/net")), 1 / 0.9685), N)
P, L = S.relation, S.lists
rec = sample.batch(N)
w = P.weights()
many = S.choose(rec)
check("weights after a new order", torch.equal(P.weights(), w))
_, o = S.lay_out(rec)
rel, cnt = (torch.full((S.board.slots, *x.shape[1:]), 0, dtype=torch.int32, device=dev) for x in S.rows(rec)[1:3])
rel[o.view_slot.long()], cnt[o.view_slot.long()] = S.rows(rec)[1:3]   # the same rows by the plain kernel, by slot
total = int(cnt.sum())
print(f"{total / 2 / N:.1f} rows a view, {float(many[P.place < HOT].sum()) / total:.1%} of the uses in shared memory, {float(many[P.place >= MID].sum()) / total:.1%} from place {MID} on, {int((many > 0).sum()):,} rows in use")

xr = S.board.xr
P.sums(o, L.uses, L.counts, xr)
some = o.view_slot[torch.randperm(2 * N, device=dev)[:20000]].long()
want, upper = torch.zeros((len(some), 256), dtype=torch.int32, device=dev), ((w + (1 << 19)) >> 20).int()   # the engine's steps of 1/128
for j in range(int(cnt.max())):
    want += torch.where((j < cnt[some]).view(-1, 1), upper[rel[some, j].long().clamp(0, ROWS - 1)], 0)   # what stands behind a list's end is no row
want = want.clamp(-511, 511) * 16
got = lanes(xr[:, some]).transpose(0, 1).reshape(len(some), 256)
check("the views' sums", torch.equal(got, want) and int((want != 0).sum()) > 1e6, f"{int((got != want).sum())} of {want.numel():,} differ")

g = torch.randn((TILES, S.board.slots, 32), device=dev, generator=torch.Generator(dev).manual_seed(5))
g = torch.round(g * torch.exp(torch.rand((1, S.board.slots, 1), device=dev) * 3 - 1) * 4).clamp(-2047, 2047).int()
gx = ((g[..., 1::2] << 16) + g[..., 0::2]).int().contiguous()
P.add(gx, o, L.uses, L.counts)
on = torch.arange(rel.shape[1], device=dev) < cnt.view(-1, 1)
rows, slots = rel[on].long(), torch.arange(rel.shape[0], device=dev).view(-1, 1).expand_as(on)[on]
want = torch.zeros((TILES, ROWS, 32), dtype=torch.int32, device=dev)
for t in range(TILES):
    for i in range(0, len(rows), 1 << 20):
        want[t].index_add_(0, rows[i:i + (1 << 20)], g[t][slots[i:i + (1 << 20)]])
del g, on, rows, slots
got = lanes(P.far)
got[:, :HOT] = P.near
row = torch.nonzero(P.place < MID).view(-1)
got = got[:, P.place[row].long()]
check(f"the gradients of the rows below place {MID}", torch.equal(got, want[:, row]) and int((got != 0).sum()) > 1e6,
      f"{int((got != want[:, row]).sum())} of {got.numel():,} sums differ, the largest is {int(want.abs().max()):,}, outside shared memory {int(want[:, P.place.long() >= HOT].abs().max()):,}")

# the optimizer against the plain formula, from made up moments
gen = torch.Generator(dev).manual_seed(11)
gain = torch.exp(torch.randn(256, device=dev, generator=gen) * 0.3) * 1e-9
G = want.transpose(0, 1).reshape(ROWS, 256).float() * gain
mb = ((torch.randn((ROWS, 256), device=dev, generator=gen) * 1e-7).view(torch.int32) >> 16) & 0xFFFF
v0 = code(torch.rand((ROWS, 256), device=dev, generator=gen) * 1e-13)
x0 = v0 + (torch.rand((ROWS, 256), device=dev, generator=gen) * 300).int()
for part, x in ((P.mo, mb), (P.ve, v0), (P.mx, x0)):
    part.copy_(P.by_place(pair(x)))
rate, b1, b2, eps, root = 4.4e-4 / (1 - 0.9 ** 50), 0.9, 0.999, 2e-7, (1 - 0.999 ** 50) ** -0.5
P.move(gx, gain, rate, b1, b2, eps, root, 777)
m1 = b1 * (mb << 16).view(torch.float32) + (1 - b1) * G
v1 = b2 * wide(v0) + (1 - b2) * G * G
mk, vk, xk = (apart(P.by_row(x)) for x in (P.mo, P.ve, P.mx))
offm = int((((mk << 16).view(torch.float32) - m1).abs() > (m1.abs() * 2 ** -7 * 1.01).clamp(min=1e-37)).sum())
lowest = ((v1.view(torch.int32) >> 13) - 65536).clamp(0, 65535)
offv = int(((vk < lowest - 1) | (vk > lowest + 2)).sum()) + int((xk != torch.maximum(x0, vk)).sum())
way = m1 * rate / (wide(xk).sqrt() * root + eps) * 2.0 ** 27
off = (P.weights().double() - (w.double() - way.double()).clamp(-(127 << 20), 127 << 20)).abs()
eight = P.eight.clone()   # the optimizer has kept what the forward pass reads in step with the weights
P.round()
check("the weights in the engine's steps", torch.equal(eight, P.eight) and int((eight[:, 1:] != -0x7F7F7F80).sum()) > 1e6, f"{int((eight != P.eight).sum())} of {eight.numel():,} words differ")
offw, empty = int((off > 2 + way.abs() * 1e-4).sum()), not P.far.any() and not P.near.any() and not P.users.any()
check("the optimizer's step", offw == 0 and offm + offv < 1e-5 * off.numel() and empty, f"{offw} weights, {offm} and {offv} moments of {off.numel():,} off, largest difference {float(off.max()):.1f} "
      f"steps of 2^-27 of ways up to {float(way.abs().max()):.0f}, the sums are {'empty' if empty else 'NOT empty'} again")
del G, m1, v1, mk, vk, xk, lowest, way, off, want, got, mb, v0, x0
T = Timer()
for i in range(24):
    T.on = i >= 4
    with T("the views' sums"):
        P.sums(o, L.uses, L.counts, xr)
    with T("adding the gradients"):
        P.add(gx, o, L.uses, L.counts)
    with T("the optimizer"):
        P.move(gx, gain, 1e-12, b1, b2, eps, root, i)
print("milliseconds: " + ", ".join(f"{k} {v:.2f}" for k, v in T.report().items()), flush=True)
print("ALL CHECKS PASS" if not bad else "FAILED: " + ", ".join(bad), flush=True)
sys.stdout.flush()
os._exit(bool(bad))
