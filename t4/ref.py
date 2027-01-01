"""The reference: what one training step computes, in plain PyTorch and fp32, slow and simple. The trainer's kernels are compared with it.

    ref = Reference(net)                     net as net.read() gives it, or with tables in any form that net.write() takes
    x = ref.lanes(rec)                       [2n, 1024] the first layer's sums: White's views of all records, then Black's
    zs = ref.shares(x, rec)                  [2n, 9] each view's part of the second layer's sums, the draw head's in the last column
    p, draw = ref.tail(zs, rec)              [n] the values in centipawns for the side to move and the draw head's logits
    ref.loss(p, draw, rec, w)                the batch's loss, w [n] each record's own weight or None
    value, grads = ref.grads(rec, w)         the loss and its gradient by "x" [2n, 1024], "z" [n, 9], W2, b2, W3, b3, Wo, bo, Wd, bd and pd
    p = ref.values(rec)                      the values of any number of records

rec is uint8 [n, 32] on the card: the occupied squares, a code of four bits for each man, the label at byte 24, the flags at 26, the number of men at 27.

The network. x is the bias plus the view's rows of the board table, and on the first 256 lanes also its rows of the relation table, whose sum is cut off at 511 steps of 1/128. h = c * c in whole steps of 1/127
with c = clamp(x, 0, 1). The number of men picks one of eight readouts, four numbers of men to each. z is the second layer over the lanes of the side to move's view and of
the other one (its weights 0 to 1,023 and 1,024 to 2,047), then come clamp(z, 0, 1) squared (and clamp(-z, 0, 1) squared behind it where the third layer has sixteen inputs), 8 to 32, the same activation, 32 to 1 and the factor 300. The draw head has 2,048
weights for each bucket too, and pd times the value's size over 400 is added to its logit (the value gets no gradient from it).

The loss is the mean cube of the distance between s(p / 400) and s(t / 400), s the logistic function and t the label cut at 1,500, over the quiet positions, each with its
weight, plus 1e-3 times the draw head's cross entropy over the positions whose result is known.

lanes, shares, tail, grads and values take `rounding`:
    "float"     the training step: h in steps of 1/127 with a gradient that passes the rounding as if it were not there, everything after it in fp32. Where a sum is exactly 1
                the activation's slope counts as 2, as the former trainer had it
    "steps"     the same with whole steps of 1/127 after the small layers' activations too (STEPS127 of tail.h)
    "engine"    the engine's arithmetic on the file that net.write() makes: readouts in int8 with a scale a row, whole steps of 1/127
                after every activation, one rounding for a product and its bias. The value is what the engine rounds to a whole centipawn. Gradients pass every rounding
    "bf16"      how the gates of the former trainer read a network (evaluate_disjoint under autocast): the board table and its sums rounded to bf16, the relation rows added in fp32,
                h in steps of 1/127, then every input, weight, activation and output of the small layers in bf16, the value too. The readouts are the float ones"""
import numpy as np
import torch
import torch.nn.functional as F

import heldout
import net as N
from board import GATES, levels, relation_lanes
from rows import Rows

DRAW = 1e-3   # the draw head's share of the loss
READOUTS = ("W2", "b2", "W3", "b3", "Wo", "bo", "Wd", "bd", "pd")


class Through(torch.autograd.Function):
    """The second argument's numbers with the first one's gradient"""

    @staticmethod
    def forward(ctx, x, y):
        ctx.kind = x.dtype
        return y.clone()

    @staticmethod
    def backward(ctx, g):
        return g.to(ctx.kind), None


through = Through.apply


def bf16(x):
    return x.to(torch.bfloat16).to(x.dtype)


def square(x):   # the activation of every layer
    c = x.clamp(0, 1)
    return c * c


def sides(act, z, W3):
    """What the third layer reads of the second one's sums z, in both directions if it has the weights for that"""
    return torch.cat((act(z), act(-z)), 1) if W3.shape[2] == 2 * N.L2 else act(z)


def steps(x):
    """The activation in whole steps of 1/127, halves to the even step, as numbers from 0 to 127"""
    a = square(x) * 127
    return through(a, a.detach().round())


def plain_steps(x):
    """The activation in whole steps of 1/128, halves upward and 127 of them at the most: a lane times itself as the engine's rounding multiplication gives it"""
    a = square(x) * 128
    return through(a, (a.detach() + 0.5).floor().clamp(max=127))


def byte_steps(x, most, one, says=None):
    """What a lane in a byte with so many steps to 1.0 says to the second layer in steps of 1 / most, halves away from nought, see SAYS in board.h"""
    c = x * one / 128 if says == "turn" else x.clamp(-1, 1) if says else x.clamp(0, 1)
    a = c * (c.abs() if says == "signed" else c) * most
    b = a.detach()
    return through(a, (b.abs() + 0.5).floor() * b.sign())


def one_rounding(product, factor, bias):
    """product * factor + bias rounded once to fp32, as the engine's fused multiply and add gives it. product is a whole number in fp64, which the engine first turns into fp32."""
    return (product.float().double() * factor.double() + bias.double()).float()


def pairs(x):
    """The second layer's inputs of a network with a gate for each value, [n, 512] numbers from -64 to 64 in whole steps, halves upward, from the lanes [n, 1024]: of each 32 the first 16, cut off at -1 and 1, times
    the other 16, cut off at 0 and 1"""
    v, g = x.view(-1, 32, 2, 16).unbind(2)
    p = (v.clamp(-1, 1) * g.clamp(0, 1) * 64).reshape(len(x), -1)
    return through(p, (p.detach() + 0.5).floor())


def fours(x):
    """Those of a network with a gate for three values, [n, 1024] numbers from 0 to 128 in whole steps, halves upward, from the lanes [n, 1024]: of each 32 the last 8 are the gates, cut off at 0 and
    1. The others, cut off at -1 and 1, give (1 + value) / 2 times their gate, and the gates stand for themselves"""
    v, g = x.view(-1, 32, 4, 8).clamp(-1, 1).split((3, 1), 2)
    g = g.clamp(0, 1)
    p = (torch.cat(((1 + v) / 2 * g, g), 2) * 128).reshape(len(x), -1)
    return through(p, (p.detach() + 0.5).floor())


def bag(table, rows, count):
    """The first count [m] rows of rows [m, S] of a table added up for each of the m views"""
    count = count.long()
    used = torch.arange(rows.shape[1], device=rows.device) < count[:, None]
    return F.embedding_bag(rows[used].long(), table, torch.cumsum(count, 0) - count, mode="sum")


def weights(rec, w=None):
    """[n] and [n]: what each record weighs in the value's loss (nothing unless its best move is quiet) and in the draw head's (whether the result is known)"""
    quiet, known = ((rec[:, 26] >> 1) & 3) == 0, (rec[:, 26] >> 3) & 1
    return quiet.float() if w is None else quiet * w.float(), known.float()


def terms(p, draw, rec):
    """[n] and [n]: each record's cubed error of the value and cross entropy of the draw head"""
    t, _ = heldout.labels(rec)
    drawn = ((rec[:, 26] >> 4) & 3) == 1
    return ((torch.sigmoid(p / heldout.SCALE) - torch.sigmoid(t / heldout.SCALE)).abs() ** 3, F.binary_cross_entropy_with_logits(draw, drawn.to(draw.dtype), reduction="none"))


class Reference:
    def __init__(self, net, device="cuda", rows=None, plain=False, bytes=None, says=None):
        """rows: another reference's rows for the same vocabularies, which saves compiling their kernel again. plain: the second layer reads plain_steps(). bytes: (steps to 1.0, the window
        of the board's sums as its upper end and its width, that of the relation table's), see BYTES in board.h, and says SAYS there"""
        def table(t, one):   # in fp32 with 1.0 at the top of the activation. Sums of whole steps are exact there. one: how many of the engine's steps that is
            t = t.to(device)
            if t.dtype == torch.int32:   # the trainer's weights, of which a forward pass reads the engine's steps
                t = (t + (1 << 26) // one) >> 27 - one.bit_length() + 1
            return t.float() if t.is_floating_point() else t.float() / one
        self.board, self.rel = table(net.board, 2048), table(net.rel, 128)
        self.bias = net.bias.to(device).float() / (1 if net.bias.is_floating_point() else 2048)
        if not bytes and getattr(net, "bytes", None):   # a file says it itself
            bytes = (net.bytes[0], *(((abs(top) - 0.5) / net.bytes[0], 256 / net.bytes[0]) for top in net.bytes[1:]))
            says = "turn" if not net.bytes[1] else "signed" if net.bytes[2] < 0 else None
        self.bytes, self.says = bytes, says
        if bytes:
            one, self.levels = bytes[0], levels(bytes[0], says)
            self.board, self.rel = ((x * one + 0.5).floor().clamp(-127, 127) / one for x in (self.board, self.rel))
            self.bias = (self.bias.abs() * one + 0.5).floor() * self.bias.sign() / one
        self.P = {k: getattr(net, k).detach().to(device).float() for k in READOUTS}
        self.whole, self.scales, self.unit = {}, {}, {}   # the engine's readouts: whole numbers, scales, and what one step of a sum of products is worth
        for name, (q, s) in N.tail8(net).items():
            self.whole[name], self.scales[name] = q.to(device).float(), s.to(device)
            self.unit[name] = torch.from_numpy(np.float32(1) / (s.numpy() * np.float32(127 if name != "W2" else self.levels if self.bytes else 128 if plain else 127))).to(device)
        self.plain, self.rows = plain, rows or Rows(net.pawn, net.baln, device, getattr(net, "regions", None), getattr(net, "counts", False), getattr(net, "touch", False), getattr(net, "shelter", 0), getattr(net, "cells", None), getattr(net, "told", 0))
        self.gates = getattr(net, "gates", None)
        self.shared = relation_lanes(self.gates, device)

    def lanes(self, rec, rounding="float"):
        board, rel, cnt, _ = self.rows(rec)
        men, table = (board >= 0).sum(1), self.board
        x = bag(table, board, men) if rounding != "bf16" else bf16(bag(bf16(table), board, men))
        r = bag(self.rel, rel, cnt)
        r = r if self.bytes else r.clamp(-511 / 128, 511 / 128)
        x = x + self.bias
        if self.bytes:
            both = torch.zeros_like(x)
            both[:, self.shared] = r
            self.straight = x, both
            if self.says == "turn":
                x, turn = x + both, 256 / self.bytes[0]
                return x - turn * (x / turn).round()
            x, r = (y - wide * (((y - top) / wide).floor() + 1) for y, (top, wide) in zip((x, r), self.bytes[1:]))
        x[:, self.shared] += r
        return x

    def eight(self, name, P):
        """A layer's int8 weights in fp64 with the gradient of its float weights"""
        return through(P[name] * self.scales[name][..., None], self.whole[name]).double()

    def shares(self, x, rec, rounding="float", P=None):
        """With "engine" the first eight columns are the whole numbers that the engine adds up, steps of 1/127 times int8 weights"""
        P, n = P or self.P, len(rec)
        white, bucket = (rec[:, 26] & 1).bool(), ((rec[:, 27].long() - 1) >> 2).repeat(2)
        half = torch.cat((~white, white)).long()   # 0 for the side to move's view
        h, most = (byte_steps(x, self.levels, self.bytes[0], self.says), self.levels) if self.bytes else (pairs(x), 64) if GATES[self.gates] == 1 else (fours(x), 128) if self.gates else (plain_steps(x), 128) if self.plain else (steps(x), 127)
        each = h.shape[1]
        if rounding == "engine":
            h, W2, Wd = h.double(), self.eight("W2", P), P["Wd"].double() / most
        elif rounding == "bf16":
            h, W2, Wd = bf16(h / most), bf16(P["W2"]), P["Wd"]
        else:
            h, W2, Wd = h / most, P["W2"], P["Wd"]
        W = torch.cat((W2, Wd[:, None]), 1)   # [8, 9, 2048]
        out = h.new_zeros(2 * n, W.shape[1])
        for b in range(N.BUCKETS):
            for s in (0, 1):
                m = ((bucket == b) & (half == s)).nonzero().view(-1)
                if len(m):
                    out = out.index_put((m,), h[m] @ W[b, :, s * each:(s + 1) * each].T)
        return out

    def tail(self, zs, rec, rounding="float", P=None):
        P, n = P or self.P, len(rec)
        b = (rec[:, 27].long() - 1) >> 2
        z = zs[:n] + zs[n:]
        by = lambda W, a: (W @ a[:, :, None])[:, :, 0]   # noqa: E731   each record's own matrix times its vector
        if rounding == "engine":
            a = sides(steps, one_rounding(z[:, :N.L2], self.unit["W2"][b], P["b2"][b]), P["W3"]).double()
            a = steps(one_rounding(by(self.eight("W3", P)[b], a), self.unit["W3"][b], P["b3"][b])).double()
            o = one_rounding((self.eight("Wo", P)[b] * a).sum(1), self.unit["Wo"][b], P["bo"][b])
        else:
            r = bf16 if rounding == "bf16" else (lambda v: v)
            act = (lambda v: steps(v) / 127) if rounding == "steps" else (lambda v: r(square(v)))
            a = sides(act, r(z[:, :N.L2] + r(P["b2"])[b]), P["W3"])
            a = act(r(by(r(P["W3"])[b], a) + r(P["b3"])[b]))
            o = r((r(P["Wo"])[b] * a).sum(1) + r(P["bo"])[b])
        p = o * 300
        return p, z[:, N.L2].to(p.dtype) + P["bd"][b] + P["pd"][b] * p.detach().abs() / 400

    def loss(self, p, draw, rec, w=None):
        (weight, known), (cube, cross) = weights(rec, w), terms(p, draw, rec)
        return (weight * cube).sum() / weight.sum() + DRAW * (known * cross).sum() / known.sum().clamp(min=1)

    def grads(self, rec, w=None, rounding="float", part=4096, nest=None):
        """The gradient by a view's part of z is that by z itself, so "z" has one row a record. nest: (from, to, share, floor, Q) adds the loss of a quick look, small layers Q that get the
        sums of these lanes alone and have the whole network's value for a label (floor: see FLOOR in tail.h). "value" is without it, "first" has the quick look's values, and the gradients of Q's numbers have a "quick." before their names"""
        n, P = len(rec), {k: v.detach().clone().requires_grad_() for k, v in self.P.items()}
        begin, end, share, floor, Q = nest or (0, 0, 0, 0, {})
        Q, first = {k: v.detach().clone().requires_grad_() for k, v in Q.items()}, []
        lane = torch.arange(P["W2"].shape[2], device=rec.device) % (P["W2"].shape[2] // 2)
        inside = (lane >= begin) & (lane < end)
        weight, known = weights(rec, w)
        whole, results = weight.sum(), known.sum().clamp(min=1)
        gx, gz, value = torch.empty(2 * n, N.L1, device=rec.device), torch.empty(n, N.L2 + 1, device=rec.device), 0.0
        for a in range(0, n, part):
            r = rec[a:a + part]
            m = len(r)
            x = self.lanes(r, rounding).requires_grad_()
            zs = self.shares(x, r, rounding, P)
            zs.retain_grad()
            cube, cross = terms(*self.tail(zs, r, rounding, P), r)
            loss = (weight[a:a + part] * cube).sum() / whole + DRAW * (known[a:a + part] * cross).sum() / results
            value += float(loss)
            if Q:
                p, own = self.tail(zs, r, rounding, P)[0].detach().round().clamp(-heldout.CLIP, heldout.CLIP), {**P, "W2": P["W2"] * inside, "Wd": P["Wd"] * 0}
                q = self.tail(self.shares(x, r, rounding, own), r, rounding, {**P, **Q})[0]
                e = torch.sigmoid(q / heldout.SCALE) - torch.sigmoid(p / heldout.SCALE)
                each = torch.where(e > 0, 1 - floor, floor) * F.huber_loss(e, torch.zeros_like(e), delta=0.01, reduction="none") / 0.01 if floor else e.abs() ** 3
                loss = loss + share * (weight[a:a + part] * each).sum() / whole
                first.append(q.detach())
            loss.backward()
            gx[a:a + m], gx[n + a:n + a + m], gz[a:a + m] = x.grad[:m], x.grad[m:], zs.grad[:m]
        return value, {"x": gx, "z": gz, **{k: v.grad for k, v in P.items()}, **{f"quick.{k}": v.grad for k, v in Q.items()}, "first": torch.cat(first) if Q else None}

    @torch.no_grad()
    def values(self, rec, rounding="float", part=8192):
        out = [self.tail(self.shares(self.lanes(r, rounding), r, rounding), r, rounding)[0] for r in (rec[a:a + part] for a in range(0, len(rec), part))]
        return torch.cat(out).float()
