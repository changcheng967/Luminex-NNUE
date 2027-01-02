"""One training step: records in, every weight of the network moved once. The two tables are updated inside their kernels, the small layers by PyTorch's AdamW.

    s = Step(net, 131072)                   net as net.read() gives it
    s.schedule(lr=4.4e-4, steps=150000)
    loss = s.train(rec, weight)             rec uint8 [n, 32] on the card, weight fp32 [n]

Step(net, 131072, engine=True) is for the end of a run, when the network is fitted to the engine's whole numbers. The forward pass is the engine's own arithmetic then, to the last bit, on
the numbers that net.write() puts into the file. Both tables are rounded once and stand still, and the small layers and the first layer's bias learn to live with all the rounding: their
gradients pass it as if it were not there.

Step(net, 131072, without=("pairs",)) leaves families of relation rows out, by their names in rows.FAMILIES: no view has them and their weights are nought. small names a form of the small layers
that smalls.py knows, for experiments: such a network has no file for the engine yet. decided is Tail's, a loss that cares less for positions that are won or lost anyway, and so
are uneven, which weighs a value that is too high more than one that is too low, level, which weighs even positions less, and held, which keeps large errors from pulling harder than others. A network with
gates, as net.gated() makes one, and one with regions of the king's places, as net.joined() does, say so themselves. plain: the second layer reads a lane times itself in steps of 1/128, see PLAIN in board.h.

bytes={"one": 64, "tops": [2, 2], "margin": 0.25, "push": 4, "over": 20000} is for an engine that keeps its lanes in bytes with so many steps to 1.0, see BYTES in board.h. tops: the upper ends
of the windows of the board's sums and of the relation table's. A network that has never known them has many a sum outside. So the windows reach from -16 to 16 in the beginning, get to their places
after so many steps, and in between each end moves by the same factor in every step. leak: a lane that is off counts on the way back as one that is on by so many 255ths, fewer as the rate falls. inward: (16, 255) does that for wishes upward alone, and a lane at its limit hears wishes downward. A run with engine=True has them at their places from the start and pushes nothing.
says: what a lane tells the second layer in place of its square between 0 and 1, see SAYS in board.h: "turn", which needs no windows (tops 0 and 0), or "signed", whose windows lie evenly about 0.

Step(net, 131072, common="both"): a block of the board table has rows of its own and parts that it shares with others, see COMMON in board.h. kin: the same for the relation table's rows of attacks, or "all" of its rows, see rows.kin(). tables() gives the sums.
Step(net, 131072, school=(2, 12)) learns from positions with so many men alone. Their board rows and readouts are their own, the relation table is not, so that and the other readouts stay as they are"""
import copy
import math
import os
import types

import torch

from board import BLOCKS, LANES, OUTS, ROWS, TILES, Board, Order, levels
from cuda import Module, Timer
from lists import Lists
from net import rounded
from pairs import USES, Pairs
from rows import FAMILIES, SOURCE, Rows, attack_table
from rows import kin as kin_parts
from scout import Scout
from smalls import Small
from tail import L2, QUICK, B, Tail, whole

HERE = os.path.dirname(os.path.abspath(__file__))
DRAW, BETAS, EPS = 1e-3, (0.9, 0.999), 2e-7
LEAST = 0.1   # what a scout's guess counts at least, in parts of the mean one, so that no position comes with a weight of a thousand when the guess was wrong
FULL = 200   # so many steps move every row of the board table, then a row waits until a batch uses it
STILL = ("-DTABLES=0",)   # what board.h leaves out when the tables stand still


def words(x):
    """int [..., 2k] to summable words [..., k]: the odd place * 65536 plus the even one"""
    v = ((x[..., 1::2].long() << 16) + x[..., 0::2].long()) & 0xFFFFFFFF
    return torch.where(v > 0x7FFFFFFF, v - 0x100000000, v).int().contiguous()


def fine(t, step):
    """A table in steps of 1 / 2^27: from fp32, from such steps, or from the file's whole numbers, whose step is so many of them"""
    return torch.round(t * 2.0 ** 27).int() if t.is_floating_point() else t if t.dtype == torch.int32 else t.int() * step


def kin_rows(rows, net=None):
    """rows.kin() for a relation table of so many rows, those of attacks alone or with net all of them"""
    return kin_parts(attack_table(), rows, net)


def both_tables(hi, lo, rhi, rlo, rows):
    """The board table [73728, 1024] and the relation table [rows, 256] as int32 in steps of 1 / 2^27 out of the 16-bit parts that the kernels work on"""
    w = Board.unpack(hi, lo).view(BLOCKS, TILES, ROWS, 32).transpose(1, 2).reshape(BLOCKS * ROWS, LANES)
    return w, Board.unpack(rhi[:rows], rlo[:rows])


def drawn(pull, n):
    """n places out of all, each with the chance min(1, pull / t), where t makes just n of them. Evenly spaced marks over the sum of the chances draw them, so nothing waits for the card. Gives the places,
    all chances, how many of them are 1, and t. A part of the places is enough to find t to half a percent. What is missing then the chances make up for, all by one factor, so they are still what
    the draw goes by"""
    every = max(1, len(pull) // 131072)
    some, part = pull[::every], n / every
    t = some.sum() / part
    for _ in range(12):
        sure = some >= t
        t = (some * ~sure).sum() / (part - sure.sum()).clamp(min=1)
    chance = (pull / t.clamp(min=1e-30)).clamp(max=1.0)
    ends = chance.double().cumsum(0)
    more = n / ends[-1]
    marks = (torch.arange(n, device=pull.device) + torch.rand((), device=pull.device, dtype=torch.float64)) / more
    return torch.searchsorted(ends, marks, right=True).clamp(max=len(pull) - 1), chance * more.float(), (pull >= t).sum(), t


class Step:
    def __init__(self, net, positions=131072, steps127=False, dev="cuda", engine=False, without=(), small=None, decided=None, nest=None, uneven=0, level=None, seam=0.0, plain=False, held=0, power=3, bytes=None, common=None, spared=False, kin=False, school=None, pick=0, scout=None):
        """nest: (from, to, share[, floor]): these lanes, whole tiles of 32, also give a quick look of their own, through small layers that foretell the whole network's value, or with a floor a number
        that the value passes in all but this part of the cases. What that adds to the loss weighs this share. Their sums are a part of the whole network's, so a quick look that does not settle a position is no work lost. Networks whose parts answer alone: Yu and others 2018,
        Kusupati and others 2022"""
        self.N, self.dev, self.timer, self.engine, self.seam = positions, dev, Timer(), engine, seam
        self.timer.on, self.bytes, self.at_last = False, bytes, engine
        self.lift = None   # with pick(): 1 over the chance of each position of this batch to be in it
        self.scout = Scout(scout, dev) if scout else None
        joined, counts = bool(getattr(net, "regions", None)), bool(getattr(net, "counts", False))
        rows = Rows(net.pawn, net.baln, dev, net.regions if joined else None, counts, bool(getattr(net, "touch", False)), getattr(net, "shelter", 0), getattr(net, "cells", None), getattr(net, "told", 0))
        mixed = joined and len({(k // (len(net.regions[1]) // 3), b) for k, b in enumerate(net.regions[1])}) > len(set(net.regions[1]))   # whether two phases share a block
        self.k_cells = Module(SOURCE + open(os.path.join(HERE, "prep.h"), encoding="utf-8").read(), rows.defines, "prep.h").kernel("view_cells")
        self.board = Board(positions, dev, nest=nest[:2] if nest else None, plain=plain, joined=joined, counts=counts, mixed=mixed, bytes=bytes["one"] if bytes else 0, inward=bool(bytes and "inward" in bytes and not engine), says=bytes.get("says") if bytes else None, common=None if engine else common, looks=pick, **(dict(out=0, options=STILL) if engine else dict(gates=getattr(net, "gates", None))))
        inputs = 2 * len(self.board.read)
        self.tail = Small(small, dev, inputs) if small else Tail(dev, steps127, engine, decided, inputs, uneven=uneven, level=level, plain=plain, held=held, power=power, read=levels(bytes["one"], bytes.get("says")) if bytes else None, spared=spared, sides=net.W3.shape[2] // L2)
        self.nest, self.quick = nest, Tail(dev, engine=engine, inputs=0, floor=nest[3] if len(nest) > 3 else 0, plain=plain) if nest else None
        if nest:
            self.quick.W2 = self.tail.W2   # for the scales of its whole numbers
        S = self.board.slots
        self.rows, self.lists, self.relation = rows, Lists(rows, S, dev, joined), Pairs(S, self.timer, bytes=bytes["one"] if bytes else 0, rows=rows.many, kin=kin_rows(rows.many, net if kin == "all" else None) if kin else None)
        self.lists.none = torch.cat([torch.arange(*FAMILIES[f], device=dev) for f in without]) if without else self.lists.none
        self.lists.arrange(self.relation.place)
        self.done, self.fresh, self.behind, self.open, self.school, self.others = 0, True, False, None, school, None
        if bytes:
            self.board.push, self.board.margin = (0.0, -math.inf) if engine else (bytes["push"], bytes["margin"])
            if any(abs(top * bytes["one"] - round(top * bytes["one"])) > 1e-6 for top in bytes["tops"]):
                raise ValueError(f"a window has to end at a whole step: {bytes}")
        self.load_net(net)

    # ---- weights
    def load_net(self, net):
        """The tables from a network file's whole numbers (or fp32 ones, or the trainer's own), moments at zero"""
        if self.engine:
            net = copy.copy(net)
            net.bytes = self.in_steps()
            net = rounded(net)
        w = fine(net.board.to(self.dev), 65536).view(BLOCKS * ROWS, LANES)
        most = int(127 * 2 ** 27 / self.bytes["one"]) if self.bytes else 0
        hi, lo = Board.pack(w.clamp(-most, most) if self.bytes else w)
        for part, x in ((self.board.hi, hi), (self.board.lo, lo)):
            part.copy_(x.view(BLOCKS, ROWS, TILES, 16).transpose(1, 2).reshape(BLOCKS * TILES, ROWS, 16))
        for part in (self.board.mo, self.board.ve, self.board.mx, self.board.last, *((*self.board.common.values(), self.board.common_words, self.board.dcommon) if self.board.common else ())):
            part.zero_()
        self.behind = False
        self.relation.load(fine(net.rel.to(self.dev), 16 * 65536).index_fill(0, self.lists.none, 0))   # the file's step is 1/128
        bias = net.bias.to(self.dev)
        self.tail.load(dict(W2=net.W2, b2=net.b2, W3=net.W3, b3=net.b3, Wo=net.Wo, bo=net.bo, draw=net.Wd, draw_b=net.bd, draw_p=net.pd, bias=bias.float() / (1.0 if bias.is_floating_point() else 2048.0)))
        self.refresh()
        known = getattr(net, "quick", None) if self.quick else None
        for k in QUICK if known else ():
            getattr(self.quick, k).copy_(known[k])
        self.quick_new = bool(self.quick) and not known   # the first forward pass finds where it begins

    def tables(self):
        """Both tables as int32 in steps of 1 / 2^27: [73728, 1024] and [rows.many, 256]"""
        self.settle()
        w, rel = both_tables(self.board.hi, self.board.lo, self.relation.by_row(self.relation.hi), self.relation.by_row(self.relation.lo), self.rows.many)
        if self.relation.kin:
            rel = Pairs.folded(rel, self.relation.kin["w"], self.relation.parts)
        return Board.folded(w, self.board.common["w"]) if self.board.common else w, rel

    def in_steps(self):
        """With bytes: what a network's file says of them, see net.py. None without"""
        if not self.bytes:
            return self.bytes
        one, top, other = (round(x) for x in (self.bytes["one"], *(top * self.bytes["one"] for top in self.bytes["tops"])))
        return one, top, -other if self.bytes.get("says") == "signed" else other

    def settle(self):
        """Every row of the board table as if it had been moved in each step. Before anybody reads the whole table"""
        if self.behind:
            self.board.catch_up(self.done, self.lr, self.steps, *self.betas, self.eps, all_rows=True)
            self.behind = False

    def refresh(self):
        """What the kernels read of the small weights, after each change of them"""
        t, board = self.tail, self.board
        if self.engine:   # forward() adds up the file's whole numbers, the way back takes what they are worth
            q, s, _ = whole(t.W2)
            board.second_layer(q, t.draw)
            numbers = board.w2f
            board.second_layer(q / s.unsqueeze(-1), t.draw)
            board.w2f = numbers
        else:
            board.second_layer(t.W2, t.draw)
        b, one = t.bias.double() * (self.bytes["one"] if self.bytes else 2048.0), 32 if self.bytes else 1   # a step of a byte is 32 of the sums' units
        board.bias.copy_(words(((b.abs() + 0.5).floor() * b.sign()).clamp(-32768 // one, 32767 // one).int() * one).view(TILES, 16))   # halves go away from zero, as net.write() has them

    # ---- fewer lanes
    def narrow(self, lanes, rec):
        """Leaves so many lanes to the second layer, see narrow.py, by what they add to its sums over the quiet ones of the positions rec. The relation table's lanes stay. A closed lane keeps its rows,
        but nothing reads them any more, so an engine's file could do without them"""
        from narrow import close_lanes
        t, off, rec, size = self.tail, 0.0, rec[(rec[:, 26] & 6) == 0], 2 * LANES + 1
        C, M, many = (torch.zeros((B, *k), dtype=torch.float64, device=self.dev) for k in ((size, size), (OUTS, OUTS), (1, 1)))
        for x in rec.split(self.N):
            n = len(x)
            _, o, (gz, *_) = self.forward(x, torch.ones(n, device=self.dev))
            a = (self.board.roots()[o.view_slot.long()].float() / 255.0).square().view(2, n, LANES)
            z, white, bucket = self.board.zs[o.view_slot.view(2, n).long()].sum(0)[:, :L2], (x[:, 26] & 1).bool().view(n, 1), (x[:, 27].long() - 1) >> 2
            a = torch.cat((torch.where(white, a[0], a[1]), torch.where(white, a[1], a[0]), torch.ones((n, 1), device=self.dev)), 1)
            for b in range(B):
                at, g = a[bucket == b], n * gz[bucket == b]
                off = max(off, float((at[:, :-1] @ t.W2[b].T - z[bucket == b]).abs().mean()))
                C[b] += (at.T @ at).double()
                M[b] += (g.T @ g).double()
                many[b] += len(at)
        if off > 0.02:
            raise RuntimeError(f"the sums made here are {off:.3f} from the second layer's in the mean")
        W = torch.cat((torch.cat((t.W2, t.draw[:, None]), 1), torch.cat((t.b2, t.draw_b[:, None]), 1)[:, :, None]), 2).double()
        W, closed, costs = close_lanes(C / many + 1e-6 * torch.eye(size, device=self.dev), M[:, :L2, :L2], W, LANES - lanes, self.board.shared)
        t.W2.copy_(W[:, :L2, :-1])
        t.b2.copy_(W[:, :L2, -1])
        t.draw.copy_(W[:, L2, :-1])
        t.draw_b.copy_(W[:, L2, -1])
        self.close()
        self.refresh()
        return closed, costs

    def close(self):
        """Lanes without any weight in the second layer stay so"""
        self.open = ((self.tail.W2 != 0).flatten(0, 1).any(0).view(2, LANES).any(0)).float().repeat(2)

    # ---- forward
    def lay_out(self, rec):
        """A batch's views in order, and their lists"""
        n, r = rec.shape[0], rec.contiguous().view(torch.int64).view(-1, 4)
        key = torch.empty(2 * n, dtype=torch.int16, device=self.dev)
        self.k_cells(r, key, n, grid=(n + 127) // 128, block=128)
        o = Order(key, self.board.slots)
        self.lists(rec, o.view_slot)
        return r, o

    def choose(self, rec):
        """How the kernels share out the rows, by how often a batch uses each: which ones they read from shared memory and which ones go over the tensor cores. The results
        depend on it only as far as Board.choose() says. Gives the relation rows' numbers of uses"""
        _, o = self.lay_out(rec)
        L, at = self.lists, o.view_slot.long()
        block = torch.searchsorted(o.bg, (at >> 4).int().contiguous(), right=True) - 1
        row = (L.lists[at].int() & 0xFFFF) >> 6
        many = torch.bincount((block.view(-1, 1) * ROWS + row).view(-1), minlength=BLOCKS * ROWS).view(BLOCKS, ROWS)
        many[:, 0] = 0   # row 0 fills up the lists
        if not self.engine:
            self.board.choose(many, torch.bincount(block, minlength=BLOCKS))
        e, c, j = L.uses[at].int() & 0xFFFF, L.counts[at].view(-1, 1), torch.arange(USES, device=self.dev)
        place = torch.where(j < (c & 255), e >> 6, torch.where(j < (c >> 16 & 255), e, torch.where(j < (c >> 24 & 255), e + 65536, 0)))
        many = torch.bincount(place.view(-1), minlength=self.rows.many + 1)[self.relation.place.long()]
        self.relation.arrange(many)
        L.arrange(self.relation.place)
        return many

    def shares(self, rec, weight):
        """A position's part of both losses: its weight over the sum of all, and the draw head's"""
        flag = rec[:, 26]
        w = weight * ((flag & 6) == 0)   # quiet positions alone
        known = ((flag >> 3) & 1).float()
        if self.lift is not None:
            known = known * self.lift
        return w / w.sum().clamp(min=1e-20), known * DRAW / known.sum().clamp(min=1.0)

    def forward(self, rec, weight, laid=None, spared=None, shares=None):
        """laid: what lay_out() has given for this batch already, by this network or by one with the same `lists`. spared: see SPARED in tail.h. shares: what shares() would give"""
        T, L = self.timer, self.lists
        with T("lists"):
            r, o = laid or self.lay_out(rec)
            self.board.sort_out(o, L.lists)
        if self.behind:
            with T("rows that waited"):
                self.board.catch_up(self.done, self.lr, self.steps, *self.betas, self.eps)
        with T("relation rows"):
            self.relation.sums(o, L.uses, L.counts, self.board.xr)
        if self.bytes:
            self.board.windows = self.windows(self.at_last)
            if {"leak", "inward"} & set(self.bytes) and not self.engine:
                part = (1 + math.cos(math.pi * self.done / self.steps)) / 2
                leak = round(self.bytes.get("leak", 0) * part)
                self.board.leak = leak if leak > 4 else 0   # smaller ones are marks
                self.board.inward = tuple(x * part for x in self.bytes.get("inward", (0, 0)))
        with T("forward"):
            self.board.forward(o, L.lists)
        with T("tail"):
            wn, kn = shares or self.shares(rec, weight)
            out = self.tail.run(r, o.view_slot, self.board.zs, wn, kn, **({} if spared is None else dict(spared=spared)))
            if self.quick:
                if self.quick_new:   # what the other lanes add to the sums in the mean, for each number of men
                    v, b = o.view_slot.view(2, -1).long(), (rec[:, 27].long() - 1) >> 2
                    rest = (self.board.zs[v] - self.board.early[v]).sum(0)[:, :L2]
                    self.quick.begin_as(self.tail, torch.zeros(B, L2, device=self.dev).index_add_(0, b, rest) / torch.bincount(b, minlength=B).clamp(min=1)[:, None])
                    self.quick_new = False
                q = r.clone()   # the label of the quick look is what the whole network says
                q[:, 3] = (q[:, 3] & ~0xFFFF) | (out[1].round().clamp(-32000, 32000).long() & 0xFFFF)
                self.first = self.quick.run(q, o.view_slot, self.board.early, wn * self.nest[2], torch.zeros_like(kn))
        return r, o, out

    def values(self, rec):
        """Centipawns for any number of records. All rows are added up one by one here, since half precision rounds a weight of 1.0 and more, and what is read should hang on the network alone"""
        self.settle()
        b, out, first = self.board, [], []
        kept, b.sets, b.dplace = (b.sets, b.dplace), torch.zeros_like(b.sets), torch.zeros_like(b.dplace)
        for i in range(0, rec.shape[0], self.N):
            x = rec[i:i + self.N]
            out.append(self.forward(x, torch.ones(x.shape[0], device=self.dev))[2][1])
            first += [self.first[1]] if self.quick else []
        b.sets, b.dplace = kept
        self.quick_values = torch.cat(first) if first else None   # what the quick look says of them
        return torch.cat(out)

    def windows(self, last=False):
        """With bytes: the two windows as (upper end, width) at this step, or at last. The end lies half a step below the first number outside, so no rounding decides"""
        part, wide, half, out = 1.0 if last else min(1.0, self.done / self.bytes["over"]), 256 / self.bytes["one"], 0.5 / self.bytes["one"], []
        for top in self.bytes["tops"]:
            above, below = (16.0 * (x / 16.0) ** part for x in (top, wide - top))
            out.append((above - half, above + below))
        return tuple(out)

    def beyond(self, rec):
        """With bytes: how many lanes of a view have a sum of board rows outside its last window, and how many one of relation rows"""
        if self.bytes.get("says") == "turn":
            return 0.0, 0.0
        x, kept = rec[:self.N], (self.at_last, self.board.margin)
        self.at_last, self.board.margin = True, 0.0
        o = self.forward(x, torch.ones(x.shape[0], device=self.dev))[1]
        self.at_last, self.board.margin = kept
        c = self.board.roots()[o.view_slot.long()]
        many = lambda *marks: sum(int((c == k).sum()) for k in marks) / len(c)   # noqa: E731
        return many(1, 2, 251, 252), many(3, 4, 253, 254)

    def opened(self, rec):
        """With a gate for three values: the share of the gates that are open for these records' views. So much of the second layer's work is left for the engine"""
        x = rec[:self.N]
        o = self.forward(x, torch.ones(x.shape[0], device=self.dev))[1]
        return float((self.board.roots()[o.view_slot.long()].view(-1, TILES, 4, 8)[:, :, 3] > 0).float().mean())   # in steps of 1/255. A gate counts from 1/256 on

    # ---- training
    def pick(self, recs, weights):
        """Out of several batches as many positions as one has, those that teach most. A forward look at each gives its gradient g at the second layer's outputs. It stays with the chance min(1, |g| / t), where
        t makes just one batch of it, and counts 1 over that chance. So the mean gradient is that of all batches and its noise nearly so, while the dear way back is gone once. Evenly spaced marks over the sum of
        the chances draw them, so nothing waits for the card. Known: Katharopoulos and Fleuret 2018. With a scout (scout.py) there are more batches than looks: its guess of the pull gives every position a first
        chance in the same way, and only those drawn by it get a look, with 1 over that chance as weight. Gives the records and what the looks know of them, for train(): `places` (Board.gather), `gz` with 1 over
        the chance in it, `value`, the mean `loss` of all batches and their mean gradients of the small layers, and for a second forward pass `weight` and `lift`, 1 over the whole chance"""
        n, many, own, seen = recs[0].shape[0], len(self.board.looks), self.board.cc, []
        rec, weight, first, shares = torch.cat(recs), torch.cat(weights), None, None
        if len(recs) > many:
            with self.timer("scout"):
                flag = rec[:, 26]
                w, known = weight * ((flag & 6) == 0), ((flag >> 3) & 1).float()
                guess = self.scout(rec)
                at, chance, *_ = drawn((w / w.mean() + 0.05) * torch.maximum(guess, guess.mean() * LEAST), many * n)
                first = 1.0 / chance[at]
                shares = w[at] * first * (many / w.sum()), known[at] * first * (many * DRAW / known.sum().clamp(min=1.0))
                rec, weight = rec.view(torch.int64)[at].view(torch.uint8), weight[at] * first
        for k in range(many):
            part = slice(k * n, (k + 1) * n)
            self.board.cc = self.board.looks[k]
            _, o, out = self.forward(rec[part], weight[part], shares=shares and tuple(x[part] for x in shares))
            seen.append((o.view_slot.view(2, n) + k * self.board.slots, *out))
        self.board.cc = own
        places, gz, value, loss, loss2, grads = zip(*seen)
        gz = torch.cat(gz)
        pull = gz.norm(dim=1)
        at, chance, sure, t = drawn(pull, n)
        each = pull.square() if first is None else pull.square() / first
        self.news = (sure, each.sum() / torch.maximum(pull.square(), pull * t).sum())   # how many go back for sure, and the part of all positions that would be as noisy
        lift = 1.0 / chance[at]
        whole = lift if first is None else lift * first[at]
        # A plain step's push counts once for each view, in units of the gradients' size. Here a position stands for `whole` out of len(recs) batches, and the units are smaller by the root of what these are worth
        stands = (whole / len(recs) * (self.news[1] * len(recs)).sqrt()).clamp(max=16.0)
        return rec.view(torch.int64)[at].view(torch.uint8), types.SimpleNamespace(places=torch.cat(places, 1)[:, at].view(-1), gz=gz[at] * (lift / many)[:, None], value=torch.cat(value)[at],
                                                                                             loss=sum(x.sum() for x in loss + loss2) / many, grads={k: sum(g[k] for g in grads) / many for k in grads[0]},
                                                                                             weight=weight[at] * lift, lift=whole, stands=stands)

    def over_the_seams(self, rec):
        """This share of the positions right at a seam, where one man less or more means another readout, goes to that neighbour, and half of it one man farther away. So two readouts have learned the
        same where the engine changes from one to the other. It asks no more than one of them"""
        men, lot = rec[:, 27].long(), torch.rand(rec.shape[0], device=self.dev)
        place = (men - 1) & 3
        down = (men > 4) & (lot < self.seam * ((place == 0) + 0.5 * (place == 1)))
        up = (men < 29) & (lot < self.seam * ((place == 3) + 0.5 * (place == 2)))
        rec = rec.clone()
        rec[:, 26] |= down.byte() << 6 | up.byte() << 7
        return rec

    def schedule(self, lr, steps, tail=1.0, relation=1.0, decay=1e-2, done=0, warm=0, betas=BETAS, eps=EPS, parts=1.0):
        self.lr, self.steps, self.tail_mult, self.rel_mult, self.done, self.warm, self.betas, self.eps, self.parts_mult = lr, steps, tail, relation, done, warm, tuple(betas), eps, parts
        self.opt = self.tail.optimizer(lr, tail, decay, self.betas, eps)
        if self.quick:
            q = self.quick
            self.opt.add_param_group(dict(params=[q.W3, q.Wo], lr=lr * tail, weight_decay=decay))
            self.opt.add_param_group(dict(params=[q.b2, q.b3, q.bo], lr=lr, weight_decay=0.0))
        self.base = [g["lr"] for g in self.opt.param_groups]
        self.fresh = True

    def factor(self):
        f = 0.5 * (1.0 + math.cos(math.pi * min(1.0, self.done / max(1, self.steps))))
        return f * min(1.0, (self.done + 1) / self.warm) if self.warm else f

    def train(self, rec, weight, seed=0, laid=None, spared=None, picked=None):
        """picked: what pick() knows of these records, which makes the forward pass needless, and the weights too"""
        T, f, t = self.timer, self.factor(), self.done + 1
        rec = self.over_the_seams(rec) if self.seam else rec
        if self.school:
            low, high = self.school
            inside = (rec[:, 27] >= low) & (rec[:, 27] <= high)
            here, own = inside.nonzero().view(-1), torch.arange(rec.shape[0], device=self.dev)
            rec, weight = rec[torch.where(inside, own, here[own % len(here)])], weight * inside   # without a weight a position would still push its sums back into the lanes' windows, so it is not looked at
            if self.others is None:   # a readout has four numbers of men. One that has others too stands still, 25 to 28 for example
                self.shut = [b for b in range(8) if max(4 * b + 1, 2) < low or 4 * b + 4 > high]
                self.others = {k: getattr(self.tail, k)[self.shut].clone() for k in self.tail.NAMES[:-1]}
        if picked:
            with T("lists"):
                _, o = self.lay_out(rec)
                self.board.sort_out(o, self.lists.lists)
            with T("gather"):
                self.board.gather(o.view_slot, picked.places)
            gz, value, loss, grads = picked.gz, picked.value, picked.loss, picked.grads
        else:
            _, o, (gz, value, loss, loss2, grads) = self.forward(rec, weight, laid, spared)
            loss = loss.sum() + loss2.sum()
        n, self.value = rec.shape[0], value
        rate, root, how = self.lr * f / (1.0 - self.betas[0] ** t), (1.0 - self.betas[1] ** t) ** -0.5, (*self.betas, self.eps)
        first = gz + self.first[0] if self.quick else None   # the lanes of the quick look learn from both answers
        if self.fresh or t % 8 == 0:   # the lanes' units change slowly, and any of about their size will do
            with T("units"):
                self.board.scales(gz, (rec[:, 27].long() - 1) >> 2, first)
            self.fresh = False
        with T("backward"):
            lazy = self.done >= max(FULL, self.warm) and not self.engine   # catch_up() knows the rate of the cosine alone
            dw2, dbias = self.board.backward(o, self.lists.lists, gz, o.view_slot.view(2, n), rate, *how, root, seed * 1000003 + t, self.done, lazy, first, picked and picked.stands)
            self.behind = self.behind or lazy
            if self.board.common:
                self.board.step_common(rate * self.parts_mult, *how, root)
        if not self.engine and not self.school:
            self.relation.step(self.board.gx, o, self.lists.uses, self.lists.counts, self.board.gain[self.board.shared], rate * self.rel_mult, *how, root, seed * 1000003 + t, parts=self.parts_mult)
        with T("small layers"):
            self.tail.set_grads(grads, dw2, dbias)
            for k in QUICK if self.quick else ():
                getattr(self.quick, k).grad = self.first[4][k]
            for g, b in zip(self.opt.param_groups, self.base):
                g["lr"] = b * f
            self.opt.step()
            for k, x in (self.others or {}).items():   # nobody has taught them, but the decay has made them smaller
                getattr(self.tail, k)[self.shut] = x
            if self.open is not None:
                self.tail.W2 *= self.open
                self.tail.draw *= self.open
            self.refresh()
        self.done = t
        return loss
