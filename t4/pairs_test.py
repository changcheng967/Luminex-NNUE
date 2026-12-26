"""pairs.h against plain PyTorch on real positions, then its times.
    python t4/pairs_test.py FOLDER        the folder with the two held-out sets"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import heldout   # noqa: E402
import net as files   # noqa: E402
import sample   # noqa: E402
from cuda import Timer   # noqa: E402
from pairs import HOT, ROWS, TILES, Pairs, compact   # noqa: E402
from step import NREL, Step   # noqa: E402

N, dev, bad = 131072, "cuda", []
SRC = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "pairs.h"), encoding="utf-8").read()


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

net = files.scale(files.read(files.fetch("/tmp/net")), 1 / 0.9685)
S = Step(net, N)
sets = heldout.load(sys.argv[1])
rec = torch.cat((sets["TREE"], sets["DISJOINT"]))
rec = rec[torch.randperm(len(rec), device=dev, generator=torch.Generator(dev).manual_seed(3))[:N]]
del sets
batches = {"held-out positions": rec, "a training batch": sample.batch(N)}
P = Pairs(S.board.slots)
print(P.k_sums, "|", P.k_add, "|", P.k_step, f"| compiled in {P.mod.seconds:.1f} s", flush=True)
w = torch.round(net.rel.to(dev).float() * (1 if net.rel.is_floating_point() else 1 / 128) * 2.0 ** 27).int()
P.load(w)
check("weights go in and out", torch.equal(P.weights(), w))


def uses_of(rec):
    """Step's own lists of a batch: its order, how often each row is used, and slots without a view emptied"""
    many = S.choose(rec)
    _, o = S.lay_out(rec)
    S.cnt[o.slot_view < 0] = 0
    return o, many


def plain_sums(rel, cnt, gx):
    """The rows' gradients in 32 bits, [TILES, ROWS, 32] by row"""
    on = torch.arange(rel.shape[1], device=dev) < cnt.view(-1, 1)
    rows, slots = rel[on].long(), torch.arange(rel.shape[0], device=dev).view(-1, 1).expand_as(on)[on]
    out = torch.zeros((TILES, ROWS, 32), dtype=torch.int32, device=dev)
    for t in range(TILES):
        g = lanes(gx[t])
        for i in range(0, len(rows), 1 << 20):
            out[t].index_add_(0, rows[i:i + (1 << 20)], g[slots[i:i + (1 << 20)]])
    return out


for name, r in batches.items():
    o, many = uses_of(r)
    P.arrange(many)
    check(f"{name}, weights after a new order", torch.equal(P.weights(), w))
    uses, counts = compact(S.rel, S.cnt, P.place)
    total = int(S.cnt.sum())
    top = torch.sort(many, descending=True).values
    print(f"{name}: {total / 2 / N:.1f} rows a view, {float(top[:HOT - 1].sum()) / total:.1%} of the uses in shared memory, {float(top[65535:].sum()) / total:.2%} beyond place 65,535, {int((many > 0).sum()):,} rows in use, "
          f"at most {int((counts >> 16).max())} entries in a list", flush=True)
    S.board.relations(o, S.rhi, S.hot, S.hcnt, S.cold, S.ccnt)
    xr = torch.empty_like(S.board.xr)
    P.sums(o, uses, counts, xr)
    at = o.slot_view >= 0
    check(f"{name}, the views' sums", torch.equal(xr[:, at], S.board.xr[:, at]) and int((xr[:, at] != 0).sum()) > at.sum() * 8, f"{int((xr[:, at] != S.board.xr[:, at]).sum())} of {xr[:, at].numel():,} words differ")

    g = torch.randn((TILES, S.board.slots, 32), device=dev, generator=torch.Generator(dev).manual_seed(5))
    g = torch.round(g * torch.exp(torch.rand((1, S.board.slots, 1), device=dev) * 3 - 1) * 4).clamp(-2047, 2047).int()
    gx = ((g[..., 1::2] << 16) + g[..., 0::2]).int().contiguous()
    del g
    P.add(gx, o, uses, counts)
    want = plain_sums(S.rel, S.cnt, gx)
    got = lanes(P.far)
    got[:, :HOT] = P.near
    got = got[:, P.place.long()]
    check(f"{name}, the rows' gradients", torch.equal(got, want) and int((want != 0).sum()) > 1e6, f"{int((got != want).sum())} of {want.numel():,} sums differ, the largest is {int(want.abs().max()):,}, outside shared memory {int(want[:, P.place.long() >= HOT].abs().max()):,}")

    # the optimizer against the plain formula, from made up moments
    gen = torch.Generator(dev).manual_seed(11)
    G, gain = want.transpose(0, 1).reshape(ROWS, 256).float(), torch.exp(torch.randn(256, device=dev, generator=gen) * 0.3) * 1e-9
    G = G * gain
    mb = ((torch.randn((ROWS, 256), device=dev, generator=gen) * 1e-7).view(torch.int32) >> 16) & 0xFFFF
    v0 = code(torch.rand((ROWS, 256), device=dev, generator=gen) * 1e-13)
    x0 = v0 + (torch.rand((ROWS, 256), device=dev, generator=gen) * 300).int()
    P.mo.copy_(P.by_place(pair(mb))); P.ve.copy_(P.by_place(pair(v0))); P.mx.copy_(P.by_place(pair(x0)))
    rate, b1, b2, eps, root = 4.4e-4 / (1 - 0.9 ** 50), 0.9, 0.999, 2e-7, (1 - 0.999 ** 50) ** -0.5
    P.k_step(P.hi, P.lo, P.mo, P.ve, P.mx, P.far, P.near, gain, rate, b1, b2, eps, root, 777, grid=640, block=256)
    m1 = b1 * (mb << 16).view(torch.float32) + (1 - b1) * G
    v1 = b2 * wide(v0) + (1 - b2) * G * G
    mk, vk, xk = (apart(P.by_row(getattr(P, k))) for k in ("mo", "ve", "mx"))
    offm = int((((mk << 16).view(torch.float32) - m1).abs() > (m1.abs() * 2 ** -7 * 1.01).clamp(min=1e-37)).sum())
    lowest = ((v1.view(torch.int32) >> 13) - 65536).clamp(0, 65535)
    offv = int(((vk < lowest - 1) | (vk > lowest + 2)).sum()) + int((xk != torch.maximum(x0, vk)).sum())
    way = m1 * rate / (wide(xk).sqrt() * root + eps) * 2.0 ** 27
    off = (P.weights() - (w - way).clamp(-(127 << 20), 127 << 20)).abs()
    offw = int((off > 2 + way.abs() * 1e-4).sum())
    n = ROWS * 256
    check(f"{name}, the optimizer's step", offw == 0 and offm + offv < 1e-5 * n and int(P.far.abs().max()) + int(P.near.abs().max()) == 0,
          f"{offw} weights, {offm} and {offv} moments of {n:,} off, largest difference {float(off.max()):.1f} steps of 2^-27 of ways up to {float(way.abs().max()):.0f}, the sums are {'empty' if not P.far.any() and not P.near.any() else 'NOT empty'} again")
    del G, m1, v1, mk, vk, xk, lowest, way, off, want, got, mb, v0, x0
    P.load(w)
    torch.cuda.empty_cache()

    T = Timer()
    for i in range(24):
        T.on = i >= 4
        with T("the views' sums before"):
            S.board.relations(o, S.rhi, S.hot, S.hcnt, S.cold, S.ccnt)
        with T("the views' sums"):
            P.sums(o, uses, counts, xr)
        with T("adding the gradients"):
            P.add(gx, o, uses, counts)
        with T("the optimizer"):
            P.k_step(P.hi, P.lo, P.mo, P.ve, P.mx, P.far, P.near, gain, 1e-12, b1, b2, eps, root, i, grid=640, block=256)
    print(f"TIME {name}: " + ", ".join(f"{k} {v:.2f}" for k, v in T.report().items()) + " ms", flush=True)

FAR = ("                    } else if (j + 2 * i < e.middle) {\n                        atomicAdd(ftile", "                    } else if (tid < 0) {\n                        atomicAdd(ftile")
NEAR = ("                    if (j + 2 * i < e.hot) {", "                    if (j + 2 * i < e.hot && tid < 0) {")
REST = ("            for (int i = e.middle; i < e.all; ++i) {\n                u32* const r", "            for (int i = e.middle; i < 0; ++i) {\n                u32* const r")
ZERO = ("            if (x.x | x.y | x.z | x.w) far[i] = make_uint4(0u, 0u, 0u, 0u);\n", "")
FARR = ("            else if (j + k < m) add_far(a, tab, w[k]);", "")
RESTR = ("    for (int k = e.middle; k < e.all; ++k) {", "    for (int k = e.middle; k < 0; ++k) {")
NEARR = ("            if (j + k < h) add_near(a, tile, w[k]);", "            if (j + k < h) a.x += w[k];")
for what, kernel, shape, cuts in (("16 warps", "add", dict(aw=16), ()), ("24 warps", "add", dict(aw=24), ()), ("without rows outside shared memory", "add", {}, (FAR, REST)), ("without places beyond 65,535", "add", {}, (REST,)),
                                  ("without hot rows", "add", {}, (NEAR,)), ("without both", "add", {}, (FAR, NEAR, REST)), ("16 warps", "sums", dict(sw=16), ()), ("without rows outside shared memory", "sums", {}, (FARR, RESTR)),
                                  ("without hot rows", "sums", {}, (NEARR,)), ("without both", "sums", {}, (FARR, NEARR, RESTR))):
    src = SRC
    for a, b in cuts:
        if a not in src:
            raise SystemExit(f"FAIL: pairs.h has no line {a[:80]!r}")
        src = src.replace(a, b)
    q = Pairs(S.board.slots, source=src, **shape)
    for k in ("hi", "lo", "mo", "ve", "mx", "far", "near", "place"):
        setattr(q, k, getattr(P, k))
    T = Timer()
    for i in range(24):
        T.on = i >= 4
        with T("x"):
            if kernel == "add":
                q.add(gx, o, uses, counts)
            else:
                q.sums(o, uses, counts, xr)
    print(f"PART {kernel} {what}: {T.report()['x']:.2f} ms", flush=True)
    P.far.zero_(); P.near.zero_()
    del q
print("memory at most", torch.cuda.max_memory_allocated() // 2 ** 20, "MiB")
print("ALL CHECKS PASS" if not bad else "FAILED: " + ", ".join(bad), flush=True)
sys.stdout.flush()
os._exit(bool(bad))
