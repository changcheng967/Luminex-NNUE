"""The finishing run's trainer, Step(net, engine=True), on real positions: its forward pass has to be the engine's arithmetic to the last bit, its gradients have to be the plain
reference's, its tables have to stand still, and a network has to come through the runs' files unchanged.

    python t4/engine_test.py FOLDER [plain | bytes] [sides]        the folder with the two held-out sets. plain: for the engine whose activation is a lane times itself. bytes: for the one that keeps
                                                                   its lanes in bytes. The network was not trained for them, so its values are poor there, but the same on both sides. sides: with a
                                                                   third layer that also reads the second one's sums below nought, by weights that are drawn

A failure in the middle says where to look: the readouts' numbers come first, then the first layer's activation, the second layer's sums, and the values made of them."""
import math
import os
import sys
import tempfile
import time
import types

import numpy as np
import torch

import heldout
import net as files
from board import levels
from ref import bag, plain_steps, Reference, steps
from state import held, network, read, save, state
from step import BETAS, EPS, Step
from tail import whole

PLAIN = "plain" in sys.argv[2:]
BYTES = dict(one=40, tops=[2.0, 2.4], margin=0.25, push=4, over=1000) if "bytes" in sys.argv[2:] else None
STEPS = levels(BYTES["one"]) if BYTES else 128 if PLAIN else 127   # of the activations that the second layer reads
N, WORK, START, BAD = 131072, os.path.join(tempfile.gettempdir(), "t4run"), time.time(), []
ONES = torch.ones(N, device="cuda")


def check(good, what):
    print(f"{'ok  ' if good else 'FAIL'}  {what}", flush=True)
    if not good:
        BAD.append(what)


def title(text):
    print(f"\n== {text} ({time.time() - START:.0f} s)", flush=True)


def near(a, b):
    """The distance of two gradients over the size of the second"""
    a, b = a.double().flatten(), b.double().flatten()
    return float((a - b).norm() / b.norm()) if float(b.norm()) > 0 else math.inf


def same_values(S, R, sets, who):
    """Every position's value by the trainer and by the reference in the engine's arithmetic"""
    for tag, rec in sets.items():
        mine, want = S.values(rec), R.values(rec, "engine")
        off, size = (mine - want).abs(), float(want.abs().mean())
        check(torch.equal(mine, want) and size > 50, f"{who}, {tag}: {int((off == 0).sum()):,} of {len(rec):,} values are the same to the last bit, the largest difference is {float(off.max()):.3g} "
              f"centipawns, a value has {size:.0f} on average")


def the_readouts(S, mine):
    """tail.whole() on the card against what net.write() puts into the file and what the engine makes of that"""
    title("the readouts in whole numbers")
    dice = torch.Generator().manual_seed(5)
    made = {name: torch.randn(rows, ins, generator=dice) * torch.rand(rows, 1, generator=dice) for name, rows, ins in (("W2", 40000, 16), ("W3", 100000, 8), ("Wo", 40000, 32))}
    for who, net in (("the network", mine), ("made up weights", types.SimpleNamespace(**made, kept={}))):
        rows = wrong = 0
        for name, (q, s) in files.tail8(net).items():
            its = STEPS if name == "W2" else 127
            number, scale, worth = (x.cpu() for x in whole(getattr(net, name).cuda(), float(its)))
            engine = torch.from_numpy(np.float32(1) / (s.numpy() * np.float32(its)))
            wrong += int(((number != q).any(-1) | (scale != s) | (worth != engine)).sum())
            rows += s.numel()
        check(wrong == 0 and rows >= 328, f"{who}: {rows - wrong:,} of {rows:,} rows have the file's whole numbers and scale, and a step of their sums has the engine's worth")


def the_sums(S, R, few):
    title("the first two layers")
    if BYTES:
        want = R.shares(R.lanes(few, "engine"), few, "engine")[:, :files.L2]
        got = S.board.zs[S.forward(few, ONES[:len(few)])[1].view_slot.long()][:, :files.L2].double() * STEPS
        return check(torch.equal(got.round(), want) and float(want.abs().mean()) > 100, f"{int((got.round() == want).all(1).sum()):,} of {len(want):,} views have the engine's sums in the second layer")
    k = torch.arange(2049, device="cuda")
    whole_ones = ((k * k + (1 << 14)) >> 15).clamp(max=127) if PLAIN else (k * k * 127 + (1 << 21)) >> 22
    check(torch.equal((plain_steps if PLAIN else steps)(k.float() / 2048).long(), whole_ones), "the reference's activation of all sums from 0 to 2,048 is the rounding in whole numbers")
    x, (_, rel, many, _) = R.lanes(few, "engine"), R.rows(few)
    cut = bag(R.rel, rel, many).abs() > 511 / 128   # where the engine does not take the whole sum of the relation rows
    want = R.shares(x, few, "engine")[:, :files.L2]
    _, o, _ = S.forward(few, ONES[:len(few)])
    got = S.board.zs[o.view_slot.long()][:, :files.L2].double() * STEPS
    right, some = (got.round() == want).all(1), cut.any(1)
    count = lambda m: f"{int(right[m].sum()):,} of {int(m.sum()):,}"   # noqa: E731
    check(bool(right.all()) and int(cut.sum()) > 100 and float(want.abs().mean()) > 100,
          f"{count(right | ~right)} views have the engine's sums in the second layer, whole numbers of up to {int(want.abs().max()):,}, and before rounding the kernel's lie at most "
          f"{float((got - got.round()).abs().max()):.3f} from one")
    check(bool(right[some].all()), f"{count(some)} views that have one of the {int(cut.sum()):,} sums of relation rows beyond 511 steps, which the engine cuts off there, and {count(~some)} others. "
          "If only the first number falls short, the kernels do not cut")


def the_gradients(S, R, few):
    title("the gradients")
    n, w = len(few), torch.rand(len(few), device="cuda", generator=torch.Generator("cuda").manual_seed(4)) + 0.5
    S.schedule(lr=2e-5, steps=1000, tail=4.0)
    loss, g = R.grads(few, w, "engine")
    _, o, (gz, _, part, draw, small) = S.forward(few, w)
    mine = float(part.sum() + draw.sum())
    check(loss > 0 and abs(mine / loss - 1) < 1e-4, f"the loss is {mine:.9f}, the reference's {loss:.9f}")
    S.board.scales(gz, (few[:, 27].long() - 1) >> 2)
    was = S.tables()
    dw2, dbias = S.board.backward(o, S.lists.lists, gz, o.view_slot.view(2, n), 0.0, *BETAS, EPS, 1.0, 99)
    W2 = torch.cat((dw2[:8], dw2[8:]), 1)
    worth = R.unit["W2"][(few[:, 27].long() - 1) >> 2]   # the reference's sums are whole numbers here, and the kernel's gradient is by what they are worth
    pairs = [("the second layer's sums", gz[:, :8], g["z"][:, :8] / worth, 1e-3), ("the draw head's", gz[:, 8], g["z"][:, 8], 1e-2)]
    pairs += [(k, small[k], g[its], 1e-3) for k, its in dict(b2="b2", W3="W3", b3="b3", Wo="Wo", bo="bo").items()] + [(k, small[k], g[its], 1e-2) for k, its in dict(draw_b="bd", draw_p="pd").items()]
    # the way back through the second layer takes the activations' roots in steps of 1/255, and the bias's gradient is rounded in every view
    pairs += [("W2", W2[:, :, :8].transpose(1, 2), g["W2"], 1e-2), ("the draw head's weights", W2[:, :, 8], g["Wd"], 1e-2), ("the first layer's bias", dbias, g["x"].sum(0), 3e-2)]
    far = {name: near(a, b) for name, a, b, _ in pairs}
    wrong = [name for name, _, _, most in pairs if not far[name] < most]
    check(not wrong, "distance from the reference's gradients over their size: " + ", ".join(f"{name} {x:.1e}" for name, x in far.items()) + (f". Too far: {', '.join(wrong)}" if wrong else ""))
    check(all(torch.equal(a, b) for a, b in zip(was, S.tables())), "the way back leaves both tables alone")


def the_steps(S, rec):
    title("steps")
    many = 64
    S.schedule(lr=2e-5, steps=many, tail=4.0)
    S.choose(rec)
    was, W2, bias, lost = S.tables(), S.tail.W2.clone(), S.board.bias.clone(), []
    for i in range(many):
        S.timer.on = i >= 4
        with S.timer("a step"):
            lost.append(S.train(rec, ONES))
    times = S.timer.report()
    S.timer.on = False
    lost = [float(x) for x in lost]
    print("      milliseconds: " + ", ".join(f"{k} {v:.2f}" for k, v in times.items()) + f" | {1000 / times['a step']:.1f} steps a second")
    check(lost[-1] < lost[0] and all(map(math.isfinite, lost)), f"{many} steps on one batch bring its loss from {lost[0]:.9f} to {lost[-1]:.9f}, the highest was {max(lost):.9f}")
    moved = float((S.tail.W2 != W2).float().mean())
    check(moved > 0.5 and not torch.equal(S.board.bias, bias), f"they move {moved:.0%} of the second layer's weights and the first layer's bias")
    for name, a, b in zip(("board", "relation"), was, S.tables()):
        check(torch.equal(a, b) and int((a != 0).sum()) > a.numel() // 4, f"the {name} table stands still, {float((a != 0).float().mean()):.0%} of its weights are not zero")


def the_handover(net, rec, sets):
    """What the finishing run does with the last state of the run before it"""
    title("from a run's last state to the finishing run")
    F = Step(net, N, bytes=BYTES)
    F.schedule(lr=4.4e-4, steps=100, tail=0.5)
    F.choose(rec)
    for _ in range(5):
        F.train(rec, ONES)
    path = save(os.path.join(WORK, "engine_test.state"), state(F, {"name": "made up"}))
    there = network(net, *F.tables(), {k: v.clone() for k, v in F.tail.state().items()})
    there.bytes = F.in_steps()
    del F
    torch.cuda.empty_cache()
    _, arrays = read(path)
    got = held(arrays, net)
    os.remove(path)
    parts = ("board", "rel", "bias", "W2", "b2", "W3", "b3", "Wo", "bo", "Wd", "bd", "pd")
    other = [k for k in parts if not torch.equal(getattr(got, k), getattr(there, k).cpu())]
    fine = float((got.board & 0xFFFF != 0).float().mean())
    check(not other and fine > 0.1, f"the network in a saved state is the trainer's own, {fine:.0%} of the board's weights lie between two of the engine's steps"
          + (f". Not the same: {', '.join(other)}" if other else ""))
    path = os.path.join(WORK, "engine_test.nnue")
    files.write(path, there)
    Q = Step(got, N, engine=True, plain=PLAIN, bytes=BYTES)
    Q.choose(rec)
    same_values(Q, Reference(files.read(path), rows=Q.rows, plain=PLAIN), sets, "a finishing run at its first step against the file of the run before it")
    os.remove(path)


def main():
    sets = heldout.load(sys.argv[1])
    net = files.scale(files.read(files.fetch(WORK)), 1 / 0.9685)   # the shipped file's values are smaller than the run's that made it
    if "sides" in sys.argv[2:]:
        net = files.with_sides(net)
        net.W3[:, :, files.L2:] = torch.randn(net.W3[:, :, files.L2:].shape, generator=torch.Generator().manual_seed(8)) * net.W3.std()
    S = Step(net, N, engine=True, plain=PLAIN, bytes=BYTES)
    print(S.board.kf, "|", S.board.kb, "|", S.tail.k, flush=True)
    rec = torch.cat((sets["TREE"], sets["DISJOINT"]))
    rec = rec[torch.randperm(len(rec), device="cuda", generator=torch.Generator("cuda").manual_seed(3))[:N]]
    S.choose(rec)
    mine = network(net, *S.tables(), S.tail.state())
    mine.bytes = S.in_steps()
    R = Reference(mine, rows=S.rows, plain=PLAIN)
    the_readouts(S, mine)
    the_sums(S, R, rec[:20000])
    title("the values")
    same_values(S, R, sets, "the shipped network")
    the_gradients(S, R, rec[:20000])
    the_steps(S, rec)
    path = os.path.join(WORK, "engine_test.nnue")
    now = network(net, *S.tables(), S.tail.state())
    now.bytes = S.in_steps()
    clipped = files.write(path, now)
    same_values(S, Reference(files.read(path), rows=S.rows, plain=PLAIN), sets, f"after these steps against the file written then ({sum(clipped.values())} weights clipped)")
    os.remove(path)
    del S, R
    torch.cuda.empty_cache()
    the_handover(net, rec, sets)
    print(f"\n{torch.cuda.max_memory_allocated() / 1e9:.1f} GB of the card at most, {time.time() - START:.0f} s")
    print("ENGINE_TEST FAILED: " + "; ".join(BAD) if BAD else "ENGINE_TEST PASSED", flush=True)
    return bool(BAD)


if __name__ == "__main__":
    sys.exit(main())
