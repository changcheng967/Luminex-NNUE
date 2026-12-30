"""The shared parts of the relation table's rows (KIN in pairs.h) against plain PyTorch: what the forward pass reads of them, their gradient, their step, and what they cost.
    python t4/kin_test.py               needs g++ and libcurl's headers as the feeder does"""
import copy
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import net as files   # noqa: E402
import sample   # noqa: E402
from cuda import Timer   # noqa: E402
from pairs import TILES   # noqa: E402
from rows import attack_table   # noqa: E402
from step import Step   # noqa: E402

N, dev, bad = 131072, "cuda", []


def check(name, ok, text=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {text}", flush=True)
    if not ok:
        bad.append(name)


net, rec = files.scale(files.read(files.fetch("/tmp/net")), 1 / 0.9685), sample.batch(N)
apart = lambda p: torch.stack((p & 0xFFFF, (p >> 16) & 0xFFFF), -1).flatten(-2)   # noqa: E731
usual = dict(one=90, tops=(1.3, 125 / 90), margin=0.25, push=0, over=1000)
touching = files.with_touch(net, attack_table())
for net, form, kind in ((net, None, True), (net, usual, True), (net, None, "all"), (touching, usual, "all")):
    tag = ("bytes, " if form else "") + (f"{kind}, " if kind == "all" else "") + ("tiles, " if net is touching else "")
    S, U = Step(net, N, bytes=form, kin=kind), Step(net, N, bytes=form)
    P, L = S.relation, S.lists
    print(f"{tag}{len(P.dkin):,} parts for {int((P.parts[0] >= 0).sum()):,} of {P.rows:,} rows", flush=True)
    P.kin["w"].copy_(torch.randn(P.kin["w"].shape, device=dev, generator=torch.Generator(dev).manual_seed(4)) * 0.05)
    P.round()
    S.choose(rec)
    U.choose(rec)
    both = copy.copy(net)
    both.board, both.rel = (x.cpu() for x in S.tables())
    T = Step(both, N, bytes=form)
    T.choose(rec)
    a, b, plain = S.values(rec), T.values(rec), U.values(rec)
    check(tag + "a network of the sums says the same", torch.equal(a, b) and float((a - plain).abs().mean()) > 5, f"{float((a - b).abs().max())} centipawns apart at the most, {float((a - plain).abs().mean()):.0f} from the one without")

    _, o = S.lay_out(rec)
    U.lay_out(rec)
    g = torch.randn((TILES, S.board.slots, 32), device=dev, generator=torch.Generator(dev).manual_seed(5))
    g = torch.round(g * torch.exp(torch.rand((1, S.board.slots, 1), device=dev) * 3 - 1) * 4).clamp(-2047, 2047).int()
    gx = ((g[..., 1::2] << 16) + g[..., 0::2]).int().contiguous()
    gain = torch.exp(torch.randn(256, device=dev, generator=torch.Generator(dev).manual_seed(11)) * 0.3) * 1e-9
    rate, b1, b2, eps, root = 4.4e-4 / (1 - 0.9), 0.9, 0.999, 2e-7, (1 - 0.999) ** -0.5
    for one, lists in ((P, L), (U.relation, U.lists)):
        one.add(gx, o, lists.uses, lists.counts)
        one.move(gx, gain, rate, b1, b2, eps, root, 777)
    check(tag + "the rows' own step is that of a table without parts", torch.equal(P.weights(), U.relation.weights()) and torch.equal(P.by_row(P.mo), U.relation.by_row(U.relation.mo)))
    G = (apart(P.by_row(P.mo)) << 16).int().view(torch.float32) / (1 - b1)   # the rows' gradients to seven bits, since these moments began at nought
    want = torch.zeros_like(P.dkin)
    for of in P.parts:
        some = torch.nonzero(of >= 0).view(-1)
        want.index_add_(0, of[some].long(), G[some])
    far = float((P.dkin - want).norm() / want.norm())
    check(tag + "the parts' gradient", far < 0.01 and float((want != 0).float().mean()) > 0.5, f"{far:.1e} of its size away, {float((want != 0).float().mean()):.0%} of them have one")
    was, grad = P.kin["w"].clone(), P.dkin.clone()
    P.move_kin(rate, b1, b2, eps, root)
    step = (1 - b1) * grad * rate / (((1 - b2) * grad * grad).sqrt() * root + eps)
    off = float((was - P.kin["w"] - step).abs().max())
    eight = P.eight.clone()
    P.round()
    check(tag + "the parts' step", off < 1e-6 and not bool(P.dkin.any()), f"{off:.1e} away at the most, steps up to {float(step.abs().max()):.1e}")
    check(tag + "what the forward pass reads after it", torch.equal(eight, P.eight), f"{int((eight != P.eight).sum())} of {eight.numel():,} words differ")
    kept = {k: v.clone() for k, v in P.kin.items()}
    order = torch.randperm(P.rows, device=dev)
    P.arrange(order)   # another order of the rows changes nothing
    L.arrange(P.place)
    check(tag + "another order", all(torch.equal(kept[k], P.kin[k]) for k in kept) and torch.equal(P.eight, (P.round(), P.eight)[1]))

    for who, one in (("with parts", S), ("without", U)):
        t = Timer()
        one.choose(rec)
        for i in range(24):
            t.on = i >= 4
            _, o = one.lay_out(rec)
            with t("both"):
                one.relation.step(gx, o, one.lists.uses, one.lists.counts, gain, 1e-12, b1, b2, eps, root, i)
        print(f"{tag}milliseconds {who}: " + ", ".join(f"{k} {v:.2f}" for k, v in t.report().items()), flush=True)
    del S, U, T, P, L, one, lists, g, gx, G, want, grad, step, was, eight, kept
    torch.cuda.empty_cache()
print("ALL CHECKS PASS" if not bad else "FAILED: " + ", ".join(bad), flush=True)
sys.stdout.flush()
os._exit(bool(bad))
