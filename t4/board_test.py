"""board.h against plain PyTorch on made up positions: the sums, the activations and the second layer, then the gradients, the tile sums and the optimizer's
step. Then the time of both kernels at full size.
    python t4/board_test.py [positions]"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from board import BLOCKS, LANES, OUTS, ROWS, TILES, Board, Order   # noqa: E402
from cuda import Timer   # noqa: E402
from made_up import NREL, RS, Made   # noqa: E402

dev = "cuda"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 131072
R = 2 * N
bad = []


def check(name, ok, text=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name} {text}", flush=True)
    if not ok:
        bad.append(name)


gen = torch.Generator(device=dev)
gen.manual_seed(7)
rnd = lambda *s: torch.rand(*s, device=dev, generator=gen)   # noqa: E731
print(torch.cuda.get_device_name(0), "| torch", torch.__version__, "| positions", N, flush=True)

B = Board(N, out=32)   # every tile's gradients come out, so that they can be compared
print(B.kr, "|", B.kf, "|", B.kb, f"| compiled in {B.mod.seconds:.1f} s", flush=True)
D = Made(N, B.slots)
o, key, bucket, lists, rel, srows, sb = D.order, D.key, D.bucket, D.lists, D.rel, D.srows, D.sblock
parts = D.split(B.most_used(D.many))
print(f"{float(D.rcnt.float().sum() / R):.1f} relation rows a view, {float(parts[3].float().sum() / R):.1f} of them not among the most used")
sv = o.slot_view.long()
filled = sv >= 0
check("slots", int(filled.sum()) == R and torch.equal(o.slot_view[o.view_slot.long()], torch.arange(R, device=dev).int()), f"{int(o.bg[-1])} groups of {B.slots // 16}, {int(o.ustart[-1])} blocks for forward")

w = (torch.randn((BLOCKS * ROWS, LANES), device=dev, generator=gen) * 0.06 * 2 ** 27).int()                       # rows by block, lanes in order
tiles = lambda x: x.view(BLOCKS, ROWS, TILES, -1).transpose(1, 2).reshape(BLOCKS * TILES, ROWS, -1).contiguous()   # noqa: E731
hi, lo = Board.pack(w)
check("weights packed", torch.equal(Board.unpack(hi, lo), w))
B.hi, B.lo = tiles(hi), tiles(lo)
wr = (torch.randn((NREL + 1, 256), device=dev, generator=gen) * 0.02 * 2 ** 27).int()
wr[NREL] = 0
rhi, _ = Board.pack(wr)
bias = (torch.randn(LANES, device=dev, generator=gen) * 0.2 * 2048 + 800).int()
bw = ((bias[1::2].long() << 16) + bias[0::2]) & 0xFFFFFFFF
B.bias = torch.where(bw > 0x7FFFFFFF, bw - 0x100000000, bw).int().view(TILES, 16).contiguous()
W2, draw = torch.randn((8, 8, 2048), device=dev, generator=gen) * 0.1, torch.randn((8, 2048), device=dev, generator=gen) * 0.05
B.second_layer(W2, draw)

B.relations(o, rhi, *parts)
B.forward(o, lists)
wh, wrh = ((w.long() + 32768) >> 16).int(), ((wr.long() + 32768) >> 16).int()
pick = torch.nonzero(filled).view(-1)
pick = pick[torch.randperm(len(pick), device=dev, generator=gen)[:6000]]
x = bias.view(1, -1).repeat(len(pick), 1)
for j in range(32):
    r = srows[pick, j]
    x += torch.where((r > 0).view(-1, 1), wh[sb[pick] * ROWS + r], 0)
for j in range(RS):
    x[:, :256] += wrh[rel[pick, j].long()]
c = x.clamp(0, 2048).float() / 2048
cc = B.roots()[pick].int()
want = torch.where(x <= 0, 0, ((x * 255 + 1024) >> 11).clamp(0, 255))
live = float(((want > 0) & (want < 255)).float().mean())
off = (cc - want).abs()   # a sum of just one half lies between two steps, and either is right
check("activations", int(off[x != 1024].max()) == 0 and int(off.max()) <= 1 and live > 0.3, f"{live:.0%} of the lanes between their limits, {int((off > 0).sum())} differ by a step, all at one half")
h = torch.round(c * c * 127) / 127
kind = o.gkind[pick >> 4].long()
z = torch.einsum("nl,nlk->nk", h, B.w2[kind][:, :, :OUTS])
err = (B.zs[pick, :OUTS] - z).abs().max() / z.abs().max()
check("second layer", float(err) < 2e-3 and float(z.abs().max()) > 0.1, f"largest difference {float(err):.1e} of the largest sum")

# backwards from a made up dL/dz with a few large values
gz = torch.randn((N, OUTS), device=dev, generator=gen) * 1e-6 * torch.exp(rnd(N, 1) * 4)
slots_of = o.view_slot.view(2, N)
B.scales(gz, bucket)
w0 = w.clone()
m0 = torch.randn((BLOCKS * TILES, ROWS, 32), device=dev, generator=gen) * 1e-7
mb = (m0.view(torch.int32) >> 16) & 0xFFFF
m0 = (mb << 16).view(torch.float32)
code = lambda f: (((f.view(torch.int32) + 0x1000) >> 13) - 65536).clamp(0, 65535)   # noqa: E731
wide = lambda k: torch.where(k == 0, 0, (k + 65536) << 13).int().view(torch.float32)   # noqa: E731
v0c = code((torch.rand((BLOCKS * TILES, ROWS, 32), device=dev, generator=gen) * 1e-13).contiguous())
x0c = v0c + (torch.rand(v0c.shape, device=dev, generator=gen) * 300).int()
pair = lambda k: (k[..., 0::2] & 0xFFFF | (k[..., 1::2] << 16)).int().contiguous()   # noqa: E731
apart = lambda p: torch.stack((p & 0xFFFF, (p >> 16) & 0xFFFF), -1).flatten(-2)   # noqa: E731
B.mo, B.ve, B.mx = pair(mb), pair(v0c), pair(x0c)
rate, b1, b2, eps, root = 4.4e-4 / (1 - 0.9 ** 50), 0.9, 0.999, 2e-7, (1 - 0.999 ** 50) ** -0.5
dw2, dbias = B.backward(o, lists, gz, slots_of, rate, b1, b2, eps, root, 12345)
gxs = B.gx
low = lambda p: ((p & 0xFFFF) ^ 0x8000) - 0x8000   # noqa: E731
pos = torch.where(filled, sv % N, 0)
gzs = torch.where(filled.view(-1, 1), gz[pos], 0.0)
stat = [0.0, 0.0, 0.0, 0]
badsum, badw, badm, badv, tot, used, worst = 0, 0, 0, 0, 0, 0, 0
dw2_ref, db_ref = torch.zeros((16, LANES, OUTS), dtype=torch.float64, device=dev), torch.zeros(LANES, device=dev)
skind = o.gkind.repeat_interleave(16).long()
glob = torch.where(srows > 0, sb.view(-1, 1) * ROWS + srows, BLOCKS * ROWS)
new = Board.unpack(B.hi, B.lo)
roots = B.roots()
square, plane, kr = torch.arange(ROWS, device=dev) & 63, torch.arange(ROWS, device=dev) >> 6, 31 - torch.arange(BLOCKS, device=dev) % 32
r0 = (~((plane < 2) & ((square < 8) | (square >= 56)))).repeat(BLOCKS, 1)   # rows that a view can have: no pawn stands on the first or the last rank,
r0 &= (plane != 10) | (torch.arange(ROWS, device=dev).view(1, -1) == (640 + (kr >> 2) * 8 + 4 + (kr & 3)).view(-1, 1))   # and a block's own king on one square
r0 = r0.view(BLOCKS, ROWS, 1)
for t in range(TILES):
    g = torch.stack((low(gxs[t]), (gxs[t] - low(gxs[t])) >> 16), -1).flatten(1)                                # [slots, 32]
    ct = roots[:, t * 32:t * 32 + 32].int()
    e = torch.einsum("nk,nlk->nl", gzs, B.w2[:, t * 32:t * 32 + 32, :OUTS][skind])
    v = e * torch.where(ct == 255, 0, ct) * 2 / 255 / B.gain[t * 32:t * 32 + 32]
    d = torch.where(v.abs() < 2000, g - v, 0)[filled]                                                         # those beyond are cut off on purpose
    stat[0] += float(d.sum()); stat[1] = max(stat[1], float((d.abs() - 2e-3 * v[filled].abs()).max())); stat[2] += float((g[filled].float() ** 2).sum()); stat[3] += d.numel()
    hs = (ct.float() / 255) ** 2
    for k in range(16):
        q = skind == k
        dw2_ref[k, t * 32:t * 32 + 32] += hs[q].double().T @ gzs[q].double()
    db_ref[t * 32:t * 32 + 32] = (g.sum(0)).float() * B.gain[t * 32:t * 32 + 32]
    acc = torch.zeros((BLOCKS * ROWS + 1, 32), dtype=torch.int32, device=dev)
    for j in range(32):
        acc.index_add_(0, glob[:, j], g)
    acc = acc[:-1].view(BLOCKS, ROWS, 32)
    used += int((acc != 0).sum())
    sel = torch.arange(BLOCKS, device=dev) * TILES + t
    G = acc.float() * B.gain[t * 32:t * 32 + 32]
    m1 = b1 * m0[sel] + (1 - b1) * G
    v1 = b2 * wide(v0c[sel]) + (1 - b2) * G * G
    mc, vc, xc = apart(B.mo[sel]), apart(B.ve[sel]), apart(B.mx[sel])
    mk = (mc << 16).view(torch.float32)
    ulp = (m1.abs() * 2 ** -7 * 1.01).clamp(min=1e-37)
    badm += int((((mk - m1).abs() > ulp) & r0).sum())
    lowest = ((v1.view(torch.int32) >> 13) - 65536).clamp(0, 65535)
    badv += int((((vc < lowest - 1) | (vc > lowest + 2)) & r0).sum()) + int(((xc != torch.maximum(x0c[sel], vc)) & r0).sum())
    step = m1 * rate / (wide(xc).sqrt() * root + eps)
    old = w0.view(BLOCKS, ROWS, LANES)[:, :, t * 32:t * 32 + 32]
    dev_ = (new[sel] - old + (step * 2.0 ** 27)).abs()
    tol = 2 + step.abs() * 2.0 ** 27 * 1e-4
    badw += int(((dev_ > tol) & r0).sum())
    worst = max(worst, float((dev_ * r0).max()))
    badsum += int(((new[sel] != old) & ~r0).sum())
    tot += acc.numel()
rms = (stat[2] / stat[3]) ** 0.5
check("gradients rounded", abs(stat[0] / stat[3]) < 2e-3 and stat[1] < 1.1 and 1 < rms < 30, f"mean error {stat[0] / stat[3]:.1e}, largest {stat[1]:.3f}, typical size {rms:.1f} units")
check("moments", badm + badv < 1e-5 * tot, f"{badm} and {badv} of {tot} off")
check("weights", badw == 0 and badsum == 0 and used > tot // 4, f"{badw} of {tot} off, largest {worst:.1f} steps of 2^-27, {used / tot:.0%} of the weights had a gradient, rows that no view has changed {badsum} times")
e = float((dw2.double() - dw2_ref).abs().max() / dw2_ref.abs().max())
check("second layer's gradient", e < 3e-3, f"largest difference {e:.1e} of the largest")
e = float((dbias - db_ref).abs().max() / db_ref.abs().max())
check("bias's gradient", e < 1e-4, f"{e:.1e}")

del gxs, new, w0, m0, v0c, x0c, w, wr, wh, roots
torch.cuda.empty_cache()
for bw, win in ((16, 1024), (24, 1024), (12, 1024), (16, 128)):
    try:
        P = Board(N, bw=bw, win=win)
        for k in ("hi", "lo", "mo", "ve", "mx", "bias", "hot_rows"):
            setattr(P, k, getattr(B, k))
        P.second_layer(W2, draw)
        P.scales(gz, bucket)
        T = Timer()
        for i in range(24):
            T.on = i >= 4
            with T("all"):
                with T("order"):
                    oo = Order(key, P.slots)
                with T("second layer's weights"):
                    P.second_layer(W2, draw)
                with T("relations"):
                    P.relations(oo, rhi, *parts)
                with T("forward"):
                    P.forward(oo, lists)
                with T("backward"):
                    P.backward(oo, lists, gz, slots_of, 1e-9, b1, b2, eps, root, i)
        print(f"{bw} warps, sums moved after {win} groups: " + ", ".join(f"{k} {v:.2f}" for k, v in T.report().items()) + f" ms | {P.kb}", flush=True)
        del P, oo
    except Exception as ex:   # one shape that does not fit does not end the others
        print(f"{bw} warps: {type(ex).__name__} {str(ex)[:300]}", flush=True)
    torch.cuda.empty_cache()
print("memory at most", torch.cuda.max_memory_allocated() // 2 ** 20, "MiB")
print("ALL CHECKS PASS" if not bad else "FAILED: " + ", ".join(bad), flush=True)
sys.exit(bool(bad))
