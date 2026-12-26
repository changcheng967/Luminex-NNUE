"""One training step: records in, every weight of the network moved once. The two tables are updated inside their kernels, the small layers by PyTorch's AdamW.

    s = Step(net, 131072)                   net as net.read() gives it
    s.schedule(lr=4.4e-4, steps=150000)
    loss = s.train(rec, weight)             rec uint8 [n, 32] on the card, weight fp32 [n]

Step(net, 131072, engine=True) is for the end of a run, when the network is fitted to the engine's whole numbers. The forward pass is the engine's own arithmetic then, to the last bit, on
the numbers that net.write() puts into the file. Both tables are rounded once and stand still, and the small layers and the first layer's bias learn to live with all the rounding: their
gradients pass it as if it were not there."""
import math
import os

import torch

from board import BLOCKS, LANES, ROWS, TILES, Board, Order
from cuda import Module, Timer
from net import rounded
from rows import SOURCE, Rows
from tail import Tail, whole

HERE = os.path.dirname(os.path.abspath(__file__))
ALL, RS, RH, NREL, DRAW = 96, 64, 64, 121724, 1e-3
BETAS, EPS = (0.9, 0.999), 2e-7
# what board.h leaves out when the tables stand still, and where the engine cuts a lane's sum of relation rows off: 511 steps of 1/128
STILL = ("-DTABLES=0", f"-DRELMAX={511 * 16}")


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
    def __init__(self, net, positions=131072, relation=None, steps127=False, dev="cuda", engine=False):
        self.N, self.dev, self.timer, self.engine = positions, dev, Timer(), engine
        self.timer.on = False
        self.rows = Rows(net.pawn, net.baln, dev)
        self.prep = Module(SOURCE + open(os.path.join(HERE, "prep.h")).read(), dict(self.rows.defines, RS=RS, RH=RH, NREL=NREL), "prep.h")
        self.k_cells, self.k_lists = self.prep.kernel("view_cells"), self.prep.kernel("fill_lists")
        self.board, self.tail = Board(positions, dev, out=0, options=STILL) if engine else Board(positions, dev), Tail(dev, steps127, engine)
        S = self.board.slots
        z = lambda t, *s: torch.zeros(s, dtype=t, device=dev)   # noqa: E731
        # a slot without a view keeps an older batch's list, but its count is zero
        self.lists, self.rel, self.cnt = z(torch.int16, S, 32), z(torch.int32, S, ALL), z(torch.int32, S)
        self.hot, self.hcnt, self.cold, self.ccnt = z(torch.int16, S, RH), z(torch.uint8, S), z(torch.int32, S, RS), z(torch.uint8, S)
        self.place = z(torch.int16, NREL)   # which relation rows lie in shared memory, see choose()
        self.relation = relation(self) if relation is not None else None
        self.rhi = self.relation.hi if self.relation is not None else torch.zeros((NREL + 1, 128), dtype=torch.int32, device=dev)
        self.done, self.fresh = 0, True
        self.load_net(net)

    # ---- weights
    def load_net(self, net):
        """The tables from a network file's whole numbers (or fp32 ones, or the trainer's own), moments at zero"""
        if self.engine:
            net = rounded(net)
        hi, lo = Board.pack(fine(net.board.to(self.dev), 65536).view(BLOCKS * ROWS, LANES))
        for part, x in ((self.board.hi, hi), (self.board.lo, lo)):
            part.copy_(x.view(BLOCKS, ROWS, TILES, 16).transpose(1, 2).reshape(BLOCKS * TILES, ROWS, 16))
        for part in (self.board.mo, self.board.ve, self.board.mx):
            part.zero_()
        hi, lo = Board.pack(fine(net.rel.to(self.dev), 16 * 65536))   # the file's step is 1/128
        self.rhi[:NREL] = hi
        self.rhi[NREL] = 0
        if self.relation is not None:
            self.relation.load(lo)
        bias = net.bias.to(self.dev)
        self.tail.load(dict(W2=net.W2, b2=net.b2, W3=net.W3, b3=net.b3, Wo=net.Wo, bo=net.bo, draw=net.Wd, draw_b=net.bd, draw_p=net.pd, bias=bias.float() / (1.0 if bias.is_floating_point() else 2048.0)))
        self.refresh()

    def tables(self):
        """Both tables as int32 in steps of 1 / 2^27: [73728, 1024] and [121724, 256]"""
        return both_tables(self.board.hi, self.board.lo, self.rhi, self.relation.lo if self.relation is not None else torch.zeros_like(self.rhi))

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
        """Order, lists and counts of a batch"""
        n, r = rec.shape[0], rec.contiguous().view(torch.int64).view(-1, 4)
        key = torch.empty(2 * n, dtype=torch.int16, device=self.dev)
        self.k_cells(r, key, n, grid=(n + 127) // 128, block=128)
        o = Order(key, self.board.slots)
        self.cnt.zero_()   # else the slots behind this batch's last group would bring an older batch's rows and gradients to the relation table once more
        self.k_lists(r, self.rows.shapes, self.rows.balances, self.rows.attacks, self.place, o.view_slot, self.lists, self.rel, self.cnt, self.hot, self.hcnt, self.cold, self.ccnt,
                     n, grid=(n + 127) // 128, block=128)
        return r, o

    def choose(self, rec):
        """Which relation rows are used most, from a batch: they are read from shared memory from here on. The results do not depend on it"""
        _, o = self.lay_out(rec)
        at = o.view_slot.long()
        rows, on = self.rel[at], torch.arange(ALL, device=self.dev) < self.cnt[at].view(-1, 1)
        many = torch.zeros(NREL + 1, dtype=torch.int64, device=self.dev).index_add_(0, torch.where(on, rows, NREL).view(-1).long(), torch.ones_like(rows, dtype=torch.int64).view(-1))[:NREL]
        self.place = self.board.most_used(many)
        return many

    def shares(self, rec, weight):
        """A position's part of both losses: its weight over the sum of all, and the draw head's"""
        flag = rec[:, 26]
        w = weight * ((flag & 6) == 0)   # quiet positions alone
        known = ((flag >> 3) & 1).float()
        return w / w.sum().clamp(min=1e-20), known * DRAW / known.sum().clamp(min=1.0)

    def forward(self, rec, weight):
        T = self.timer
        with T("lists"):
            r, o = self.lay_out(rec)
        with T("relation rows"):
            self.board.relations(o, self.rhi, self.hot, self.hcnt, self.cold, self.ccnt)
        with T("forward"):
            self.board.forward(o, self.lists)
        with T("tail"):
            wn, kn = self.shares(rec, weight)
            out = self.tail.run(r, o.view_slot, self.board.zs, wn, kn)
        return r, o, out

    def values(self, rec):
        """Centipawns for any number of records"""
        out = []
        for i in range(0, rec.shape[0], self.N):
            x = rec[i:i + self.N]
            out.append(self.forward(x, torch.ones(x.shape[0], device=self.dev))[2][1])
        return torch.cat(out)

    # ---- training
    def schedule(self, lr, steps, tail=1.0, relation=1.0, decay=1e-2, done=0, warm=0):
        self.lr, self.steps, self.tail_mult, self.rel_mult, self.done, self.warm = lr, steps, tail, relation, done, warm
        self.opt = self.tail.optimizer(lr, tail, decay, BETAS, EPS)
        self.base = [g["lr"] for g in self.opt.param_groups]
        self.fresh = True

    def factor(self):
        f = 0.5 * (1.0 + math.cos(math.pi * min(1.0, self.done / max(1, self.steps))))
        return f * min(1.0, (self.done + 1) / self.warm) if self.warm else f

    def train(self, rec, weight, seed=0):
        T, f, t = self.timer, self.factor(), self.done + 1
        r, o, (gz, value, loss, loss2, grads) = self.forward(rec, weight)
        n = rec.shape[0]
        rate, root = self.lr * f / (1.0 - BETAS[0] ** t), (1.0 - BETAS[1] ** t) ** -0.5
        if self.fresh or t % 8 == 0:   # the lanes' units change slowly, and any of about their size will do
            with T("units"):
                self.board.scales(gz, (rec[:, 27].long() - 1) >> 2)
            self.fresh = False
        with T("backward"):
            dw2, dbias = self.board.backward(o, self.lists, gz, o.view_slot.view(2, n), 0.0 if self.engine else rate, *BETAS, EPS, root, seed * 1000003 + t)
        if self.relation is not None and not self.engine:
            with T("relation"):
                self.relation.step(self.board.gx, self.rel, self.cnt, self.board.gain[:256], rate * self.rel_mult, *BETAS, EPS, root, seed * 1000003 + t)
        with T("small layers"):
            self.tail.set_grads(grads, dw2, dbias)
            for g, b in zip(self.opt.param_groups, self.base):
                g["lr"] = b * f
            self.opt.step()
            self.refresh()
        self.done = t
        return loss.sum() + loss2.sum()
