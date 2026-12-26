"""One training step: records in, every weight of the network moved once. The two tables are updated inside their kernels, the small layers by PyTorch's AdamW.

    s = Step(net, 131072)                   net as net.read() gives it
    s.schedule(lr=4.4e-4, steps=150000)
    loss = s.train(rec, weight)             rec uint8 [n, 32] on the card, weight fp32 [n]

Step(net, 131072, engine=True) is for the end of a run, when the network is fitted to the engine's whole numbers. The forward pass is the engine's own arithmetic then, to the last bit, on
the numbers that net.write() puts into the file. Both tables are rounded once and stand still, and the small layers and the first layer's bias learn to live with all the rounding: their
gradients pass it as if it were not there.

Step(net, 131072, without=("pairs",)) leaves families of relation rows out, by their names in rows.FAMILIES: no view has them and their weights are nought. small names a form of the small layers
that smalls.py knows, for experiments: such a network has no file for the engine yet. decided is Tail's, a loss that cares less for positions that are won or lost anyway. A network with
gates, as net.gated() makes one, says so itself."""
import math
import os

import torch

from board import BLOCKS, LANES, ROWS, TILES, Board, Order
from cuda import Module, Timer
from feed import GROUP
from lists import Lists
from net import rounded
from pairs import ROWS as NREL
from pairs import USES, Pairs
from rows import FAMILIES, SOURCE, Rows
from smalls import Small
from tail import Tail, whole

HERE = os.path.dirname(os.path.abspath(__file__))
DRAW, BETAS, EPS = 1e-3, (0.9, 0.999), 2e-7
FULL = 200   # so many steps move every row of the board table, then a row waits until a batch uses it
STILL = ("-DTABLES=0",)   # what board.h leaves out when the tables stand still


def words(x):
    """int [..., 2k] to summable words [..., k]: the odd place * 65536 plus the even one"""
    v = ((x[..., 1::2].long() << 16) + x[..., 0::2].long()) & 0xFFFFFFFF
    return torch.where(v > 0x7FFFFFFF, v - 0x100000000, v).int().contiguous()


def fine(t, step):
    """A table in steps of 1 / 2^27: from fp32, from such steps, or from the file's whole numbers, whose step is so many of them"""
    return torch.round(t * 2.0 ** 27).int() if t.is_floating_point() else t if t.dtype == torch.int32 else t.int() * step


def both_tables(hi, lo, rhi, rlo):
    """The board table [73728, 1024] and the relation table [121724, 256] as int32 in steps of 1 / 2^27 out of the 16-bit parts that the kernels work on"""
    w = Board.unpack(hi, lo).view(BLOCKS, TILES, ROWS, 32).transpose(1, 2).reshape(BLOCKS * ROWS, LANES)
    return w, Board.unpack(rhi[:NREL], rlo[:NREL])


class Step:
    def __init__(self, net, positions=131072, steps127=False, dev="cuda", engine=False, without=(), small=None, decided=None):
        self.N, self.dev, self.timer, self.engine = positions, dev, Timer(), engine
        self.timer.on = False
        rows = Rows(net.pawn, net.baln, dev)
        self.k_cells = Module(SOURCE + open(os.path.join(HERE, "prep.h"), encoding="utf-8").read(), rows.defines, "prep.h").kernel("view_cells")
        self.board = Board(positions, dev, out=0, options=STILL) if engine else Board(positions, dev, gates=getattr(net, "gates", None))
        inputs = 2 * len(self.board.read)
        self.tail = Small(small, dev, inputs) if small else Tail(dev, steps127, engine, decided, inputs)
        S = self.board.slots
        self.rows, self.lists, self.relation = rows, Lists(rows, S), Pairs(S, self.timer)
        self.lists.none = torch.cat([torch.arange(*FAMILIES[f], device=dev) for f in without]) if without else self.lists.none
        self.lists.arrange(self.relation.place)
        self.done, self.fresh, self.behind = 0, True, False
        self.load_net(net)

    # ---- weights
    def load_net(self, net):
        """The tables from a network file's whole numbers (or fp32 ones, or the trainer's own), moments at zero"""
        if self.engine:
            net = rounded(net)
        hi, lo = Board.pack(fine(net.board.to(self.dev), 65536).view(BLOCKS * ROWS, LANES))
        for part, x in ((self.board.hi, hi), (self.board.lo, lo)):
            part.copy_(x.view(BLOCKS, ROWS, TILES, 16).transpose(1, 2).reshape(BLOCKS * TILES, ROWS, 16))
        for part in (self.board.mo, self.board.ve, self.board.mx, self.board.last):
            part.zero_()
        self.behind = False
        self.relation.load(fine(net.rel.to(self.dev), 16 * 65536).index_fill(0, self.lists.none, 0))   # the file's step is 1/128
        bias = net.bias.to(self.dev)
        self.tail.load(dict(W2=net.W2, b2=net.b2, W3=net.W3, b3=net.b3, Wo=net.Wo, bo=net.bo, draw=net.Wd, draw_b=net.bd, draw_p=net.pd, bias=bias.float() / (1.0 if bias.is_floating_point() else 2048.0)))
        self.refresh()

    def tables(self):
        """Both tables as int32 in steps of 1 / 2^27: [73728, 1024] and [121724, 256]"""
        self.settle()
        return both_tables(self.board.hi, self.board.lo, self.relation.by_row(self.relation.hi), self.relation.by_row(self.relation.lo))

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
        b = t.bias.double() * 2048.0
        board.bias.copy_(words(((b.abs() + 0.5).floor() * b.sign()).clamp(-32768, 32767).int()).view(TILES, 16))   # halves go away from zero, as net.write() has them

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
        many = torch.bincount(place.view(-1), minlength=NREL + 1)[self.relation.place.long()]
        self.relation.arrange(many)
        L.arrange(self.relation.place)
        return many

    def shares(self, rec, weight):
        """A position's part of both losses: its weight over the sum of all, below nought where the label is a bound, and the draw head's"""
        flag = rec[:, 26]
        w = weight * ((flag & 6) == 0)   # quiet positions alone
        known = ((flag >> 3) & 1).float()
        return w / w.abs().sum().clamp(min=1e-20), known * DRAW / known.sum().clamp(min=1.0)

    def forward(self, rec, weight, groups=None):
        """groups: records of a batch, a slice, in which GROUP neighbours come from moves of one and the same position. Only the one that the network rates highest for the side that has moved
        counts then, for that is the one that a search takes"""
        T, L = self.timer, self.lists
        with T("lists"):
            r, o = self.lay_out(rec)
            self.board.sort_out(o, L.lists)
        if self.behind:
            with T("rows that waited"):
                self.board.catch_up(self.done, self.lr, self.steps, *self.betas, self.eps)
        with T("relation rows"):
            self.relation.sums(o, L.uses, L.counts, self.board.xr)
        with T("forward"):
            self.board.forward(o, L.lists)
        with T("tail"):
            wn, kn = self.shares(rec, weight)
            out = self.tail.run(r, o.view_slot, self.board.zs, wn, kn)
            if groups:
                rated = out[1][groups].view(-1, GROUP)   # for the side that is to move now
                counts = torch.ones_like(weight)
                counts[groups] = torch.zeros_like(rated).scatter_(1, rated.argmin(1, keepdim=True), 1.0).view(-1)
                wn, kn = self.shares(rec, weight * counts)
                out = self.tail.run(r, o.view_slot, self.board.zs, wn, kn)
        return r, o, out

    def values(self, rec):
        """Centipawns for any number of records. All rows are added up one by one here, since half precision rounds a weight of 1.0 and more, and what is read should hang on the network alone"""
        self.settle()
        b, out = self.board, []
        kept, b.sets, b.dplace = (b.sets, b.dplace), torch.zeros_like(b.sets), torch.zeros_like(b.dplace)
        for i in range(0, rec.shape[0], self.N):
            x = rec[i:i + self.N]
            out.append(self.forward(x, torch.ones(x.shape[0], device=self.dev))[2][1])
        b.sets, b.dplace = kept
        return torch.cat(out)

    def opened(self, rec):
        """With a gate for three values: the share of the gates that are open for these records' views. So much of the second layer's work is left for the engine"""
        x = rec[:self.N]
        o = self.forward(x, torch.ones(x.shape[0], device=self.dev))[1]
        return float((self.board.roots()[o.view_slot.long()].view(-1, TILES, 4, 8)[:, :, 3] > 0).float().mean())   # in steps of 1/255. A gate counts from 1/256 on

    # ---- training
    def schedule(self, lr, steps, tail=1.0, relation=1.0, decay=1e-2, done=0, warm=0, betas=BETAS, eps=EPS):
        self.lr, self.steps, self.tail_mult, self.rel_mult, self.done, self.warm, self.betas, self.eps = lr, steps, tail, relation, done, warm, tuple(betas), eps
        self.opt = self.tail.optimizer(lr, tail, decay, self.betas, eps)
        self.base = [g["lr"] for g in self.opt.param_groups]
        self.fresh = True

    def factor(self):
        f = 0.5 * (1.0 + math.cos(math.pi * min(1.0, self.done / max(1, self.steps))))
        return f * min(1.0, (self.done + 1) / self.warm) if self.warm else f

    def train(self, rec, weight, seed=0, groups=None):
        T, f, t = self.timer, self.factor(), self.done + 1
        r, o, (gz, value, loss, loss2, grads) = self.forward(rec, weight, groups)
        n = rec.shape[0]
        rate, root, how = self.lr * f / (1.0 - self.betas[0] ** t), (1.0 - self.betas[1] ** t) ** -0.5, (*self.betas, self.eps)
        if self.fresh or t % 8 == 0:   # the lanes' units change slowly, and any of about their size will do
            with T("units"):
                self.board.scales(gz, (rec[:, 27].long() - 1) >> 2)
            self.fresh = False
        with T("backward"):
            lazy = self.done >= max(FULL, self.warm) and not self.engine   # catch_up() knows the rate of the cosine alone
            dw2, dbias = self.board.backward(o, self.lists.lists, gz, o.view_slot.view(2, n), rate, *how, root, seed * 1000003 + t, self.done, lazy)
            self.behind = self.behind or lazy
        if not self.engine:
            self.relation.step(self.board.gx, o, self.lists.uses, self.lists.counts, self.board.gain[self.board.shared], rate * self.rel_mult, *how, root, seed * 1000003 + t)
        with T("small layers"):
            self.tail.set_grads(grads, dw2, dbias)
            for g, b in zip(self.opt.param_groups, self.base):
                g["lr"] = b * f
            self.opt.step()
            self.refresh()
        self.done = t
        return loss.sum() + loss2.sum()
