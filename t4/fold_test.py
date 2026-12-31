"""The shared parts that move in every eighth step (fold.h) against plain PyTorch, inside whole steps of a run, and what they cost beside the older way.

    python t4/fold_test.py [NETWORK]      a network of three tables, and with NETWORK, a file of one table for all numbers of men, that one too. Needs g++ and libcurl's headers as the feeder does

A network learns eight batches. Around the pass that the eighth step makes, both tables have to change by the parts' steps and by nothing else, and those are worked out here from the rows' first
moments, on what the run's rate should be at that step."""
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import net as files   # noqa: E402
import sample   # noqa: E402
from board import BLOCKS, LANES, ROWS, Board   # noqa: E402
from cuda import Timer   # noqa: E402
from rows import attack_table   # noqa: E402
from rows import kin as kin_rows   # noqa: E402
from step import Step, both_tables   # noqa: E402

N, K, FROM, LR, RELATION, PARTS, EPS, B1, B2, dev, bad = 131072, 8, 1000, 8.8e-4, 4.0, 0.5, 5e-8, 0.9, 0.999, "cuda", []
usual = dict(one=90, tops=(1.3, 125 / 90), margin=0.25, push=4, over=1)


def check(name, ok, text=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {text}", flush=True)
    if not ok:
        bad.append(name)


def halves(words):   # the two numbers of a word, each the upper half of one in single precision
    return (torch.stack((words & 0xFFFF, (words >> 16) & 0xFFFF), -1).flatten(-2) << 16).int().view(torch.float32)


class Watched:
    """The pass of a step, with what it finds and what it leaves"""
    def __init__(self, step):
        self.step, self.fold, self.every, step.fold = step, step.fold, step.fold.every, self

    def look(self):
        b, p = self.step.board, self.step.relation
        return both_tables(b.hi, b.lo, p.by_row(p.hi), p.by_row(p.lo), p.rows)

    def __call__(self, t, *how):
        b, p = self.step.board, self.step.relation
        self.t, self.waits, self.before = t, (t - b.last).view(BLOCKS, ROWS), self.look()
        self.m, self.rm = halves(b.mo.view(BLOCKS, 32, ROWS, 16).transpose(1, 2).reshape(BLOCKS, ROWS, 512)), halves(p.by_row(p.mo))
        self.fold(t, *how)
        self.after = self.look()


def way(sums, t):
    """What a part whose rows' first moments add up to sums has moved in K steps, from nothing"""
    some = (1 - B1) ** 2 * sum(B1 ** (2 * j) for j in range(K))   # the squares of the last gradients' weights
    second = sums.double().square() / some * (1 - B2 ** K)
    f = 0.5 * (1 + math.cos(math.pi * (t - 1) / 10000))
    return K * LR * f * PARTS / (1 - B1 ** t) * sums.double() / ((second / (1 - B2 ** t)).sqrt() + EPS)


batch, table = sample.batch(N), attack_table()
three = files.with_touch(files.scale(files.read(files.fetch("/tmp/net")), 1 / 0.9685), table)
nets = [("three tables", three, "tree")] + [("one table", files.read(x), "all") for x in sys.argv[1:]]
for tag, net, kind in nets:
    form = dict(bytes=usual)
    S = Step(net, N, common=kind, kin="all", fold=K, **form)
    S.schedule(LR, 10000, relation=RELATION, done=FROM, eps=EPS, parts=PARTS)
    S.choose(batch)
    seen, t = Watched(S), FROM + K
    for i in range(K):
        S.train(batch, torch.ones(N, device=dev), 7)
    S.fold, waits, (w0, r0), (w1, r1) = seen.fold, seen.waits, seen.before, seen.after
    check(f"{tag}, rows that wait", seen.t == t and bool((waits > 0).any()), f"{float((waits > 0).float().mean()):.0%} of the rows had no view in the last batch")
    m, rm = seen.m * (B1 ** waits.clamp(min=0).double()).float().unsqueeze(-1), seen.rm
    parts, many = kin_rows(S.rows.many, net)
    shared = Board.shared_rows(36 if kind == "tree" else 1, dev)   # [parts, 96, 768]
    want = torch.zeros((BLOCKS * ROWS, LANES), dtype=torch.float64, device=dev)
    for of in shared[:, :32] if kind == "all" else shared:
        some = m[:len(of)]
        sums = torch.zeros((int(of.max()) + 1, LANES), device=dev).index_add_(0, of.reshape(-1), some.reshape(-1, LANES))
        want[:of.numel()] += way(sums, t)[of.reshape(-1)]
    dead = torch.arange(ROWS, device=dev)
    dead = (dead < 128) & ((dead % 64 < 8) | (dead % 64 >= 56)) & (not getattr(net, "counts", False))   # no pawn ever stands there
    want.view(BLOCKS, ROWS, LANES)[:, dead] = 0
    most, got = 127 / 90 - 2e-6, (w0 - w1).double() / 2 ** 27
    free = (w0.abs().double() / 2 ** 27 < most - 0.1) & (w1.abs().double() / 2 ** 27 < most - 0.1)   # a weight at the limit of a byte goes no farther
    off = ((got - want).abs() * free).max()
    check(f"{tag}, the board table", float(off) < 2e-5 and float(want.abs().max()) > 1e-3, f"the parts have moved their rows by {float(want.abs().mean()):.1e} in the mean and {float(want.abs().max()):.1e} at the most, {float(off):.1e} of which is off")
    want = torch.zeros((S.rows.many, 256), dtype=torch.float64, device=dev)
    for of in parts.to(dev):
        some = torch.nonzero(of >= 0).view(-1)
        sums = torch.zeros((many, 256), device=dev)
        for all_of in parts.to(dev):
            these = torch.nonzero(all_of >= 0).view(-1)
            sums.index_add_(0, all_of[these].long(), rm[these])
        want[some] += RELATION * way(sums, t)[of[some].long()]
    got, free = (r0 - r1).double() / 2 ** 27, (r0.abs() < 120 << 20) & (r1.abs() < 120 << 20)
    off = ((got - want).abs() * free).max()
    check(f"{tag}, the relation table", float(off) < 5e-5 and float(want.abs().max()) > 1e-3, f"moved by {float(want.abs().mean()):.1e} in the mean and {float(want.abs().max()):.1e} at the most, {float(off):.1e} of which is off")
    eight = S.relation.eight.clone()
    S.relation.round()
    check(f"{tag}, what the forward pass reads", torch.equal(eight, S.relation.eight))
    del seen, m, rm, w0, r0, w1, r1, want, got, free, sums, some, shared, eight
    torch.cuda.empty_cache()
    for who, one in (("in every eighth step", S), ("in every step, the older way", Step(net, N, common=kind, kin="all", **form) if kind == "tree" else None), ("none", Step(net, N, **form))):
        if one is None:
            continue
        one.schedule(LR, 10000, relation=RELATION, done=FROM, eps=EPS)
        one.choose(batch)
        T = one.timer = one.relation.timer = Timer()
        for i in range(8 + 48):
            T.on = i >= 8
            with T("a step"):
                one.train(batch, torch.ones(N, device=dev), 7)
        took = T.report()
        print(f"{tag}, shared parts {who}: {took.pop('a step'):.1f} milliseconds a step, of these " + ", ".join(f"{k} {v / (K if k == 'shared parts' else 1):.2f}" for k, v in took.items()), flush=True)
        del one
        torch.cuda.empty_cache()
    del S
    torch.cuda.empty_cache()
print("ALL CHECKS PASS" if not bad else "FAILED: " + ", ".join(bad), flush=True)
sys.stdout.flush()
os._exit(bool(bad))
