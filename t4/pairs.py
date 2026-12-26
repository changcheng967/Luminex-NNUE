"""The relation table on the card in the order of use: pairs.h's kernels, the arrays they work on, and the way between that order and the rows' own numbers.

    p = Pairs(slots)                      slots: the board's number of places for views
    p.load(w)                             weights int32 [ROWS, 256] in 1 / 2^27 by row, moments at zero
    p.arrange(many)                       a new order by how often each row was used, int [ROWS]. Any order gives the same results, only the time depends on it
    p.place                               int32 [ROWS]: a row's place, 1 for the most used one. What lists the views' rows needs it
    p.sums(o, uses, counts, xr)           the views' sums of their rows, for the forward pass
    p.step(gx, o, uses, counts, gain, rate, b1, b2, eps, root, seed)      one step from the views' gradients in words
    p.weights(), p.state(), p.load_state(d)                               by row again"""
import os

import torch

from cuda import Module, Timer

HERE = os.path.dirname(os.path.abspath(__file__))
ROWS, TILES, HOT, MID, USES, SMS = 121724, 8, 1016, 32768, 96, 40
RARE = 1 << 21   # places for the uses of rows from MID on, four times what a batch of 131,072 has
PARTS = ("hi", "lo", "mo", "ve", "mx")


def compact(rel, cnt, place):
    """The lists that pairs.h reads, from rows' numbers rel int [slots, k] of which the first cnt [slots] count, in plain PyTorch (the trainer's own kernel writes them at once):
    uses int16 [slots, 96], counts int32 [slots]"""
    dev, S = rel.device, rel.shape[0]
    on = torch.arange(rel.shape[1], device=dev) < cnt.view(-1, 1)
    p = torch.where(on, place[rel.clamp(max=ROWS - 1).long()], 0)
    hot, middle, far = on & (p < HOT), on & (p >= HOT) & (p < 65536), on & (p >= 65536)
    slot = torch.arange(S, device=dev).view(-1, 1)
    late = ((p ^ slot ^ (slot >> 1)) & 1) == 1   # hot rows of the other parity come second
    key = torch.where(hot, late.int(), torch.where(middle, 3, torch.where(far, 5, 6)))
    a, b, c = hot.sum(1), middle.sum(1), far.sum(1)
    fill = torch.arange(3, device=dev).view(1, -1)   # up to three entries fill each of the first two parts up to a multiple of four
    key = torch.cat((key, torch.where(fill < (-a % 4).view(-1, 1), 2, 6), torch.where(fill < (-b % 4).view(-1, 1), 4, 6)), 1)
    entry = torch.where(hot, p * 64, torch.where(far, p - 65536, p))
    entry = torch.cat((entry, entry.new_zeros(S, 6)), 1)
    entry = torch.gather(entry, 1, torch.sort(key, dim=1, stable=True).indices)[:, :USES]
    a, b = a + -a % 4, b + -b % 4
    counts = a | (a + b) << 8 | (a + b + c).clamp(max=USES) << 16
    return torch.where(entry > 32767, entry - 65536, entry).to(torch.int16).contiguous(), counts.int().contiguous()


class Pairs:
    def __init__(self, slots, timer=None, dev="cuda", sw=32, aw=32, mid=MID):
        self.slots, self.dev, self.sw, self.aw, self.mid = slots, dev, sw, aw, mid
        if timer is None:
            timer = Timer()
            timer.on = False
        self.timer = timer
        self.mod = Module(open(os.path.join(HERE, "pairs.h"), encoding="utf-8").read(), dict(SLOTS=slots, NREL=ROWS, HOT=HOT, MID=mid, SMS=SMS, SW=sw, AW=aw), "pairs.h")
        self.k_sums, self.k_add, self.k_step = self.mod.kernel("sums", HOT * 64, "shared"), self.mod.kernel("add_uses", HOT * 64, "shared"), self.mod.kernel("step_rows", carveout="cache")
        self.k_place = self.mod.kernel("place_uses", carveout="cache")
        zero = lambda *s: torch.zeros(s, dtype=torch.int32, device=dev)   # noqa: E731
        self.hi, self.lo, self.mo, self.ve, self.mx = (zero(TILES, ROWS + 1, 16) for _ in range(5))
        self.far, self.rare, self.many = zero(TILES, mid, 16), zero(RARE, 2), zero(1)
        self.users, self.start, self.ent = zero(ROWS + 2 - mid), zero(ROWS + 2 - mid), zero(RARE)
        self.near = zero(TILES, HOT, 32)
        self.place = torch.arange(1, ROWS + 1, dtype=torch.int32, device=dev)

    # ---- the order
    def arrange(self, many):
        rank = torch.argsort(many[:ROWS], descending=True, stable=True)
        old = torch.cat((rank.new_zeros(1), self.place[rank].long()))   # where the row of each new place lies now
        for k in PARTS:
            getattr(self, k).copy_(getattr(self, k)[:, old])
        self.place = torch.empty_like(self.place)
        self.place[rank] = torch.arange(1, ROWS + 1, dtype=torch.int32, device=self.dev)

    def by_row(self, part):
        """A part of the table by the rows' own numbers, words [ROWS, 128]"""
        return part[:, self.place.long()].transpose(0, 1).reshape(ROWS, 128)

    def by_place(self, words):
        out = torch.zeros((TILES, ROWS + 1, 16), dtype=torch.int32, device=self.dev)
        out[:, self.place.long()] = words.to(self.dev).view(ROWS, TILES, 16).transpose(0, 1)
        return out

    # ---- weights
    def load(self, w32):
        w = w32.to(self.dev)
        hi = (w + 32768) >> 16
        lo = w - (hi << 16)
        self.hi.copy_(self.by_place(((hi[:, 1::2] << 16) + hi[:, 0::2]).int()))
        self.lo.copy_(self.by_place((lo[:, 0::2] & 0xFFFF | lo[:, 1::2] << 16).int()))
        self.forget()

    def forget(self):
        for t in (self.mo, self.ve, self.mx, self.far, self.near):
            t.zero_()

    def weights(self):
        """int32 [ROWS, 256] in 1 / 2^27 by row"""
        hi, lo = self.by_row(self.hi), self.by_row(self.lo)
        low = lambda x: x << 16 >> 16   # noqa: E731
        a, b = low(hi), (hi - low(hi)) >> 16
        return torch.stack((a * 65536 + low(lo), b * 65536 + (lo >> 16)), -1).flatten(1)

    def state(self):
        return {k: self.by_row(getattr(self, k)).cpu() for k in PARTS}

    def load_state(self, d):
        self.forget()
        for k in PARTS:
            getattr(self, k).copy_(self.by_place(d[k][:ROWS]))

    # ---- a step
    def _grid(self):
        return (SMS, TILES)

    def sums(self, o, uses, counts, xr):
        self.k_sums(self.hi, o.bg, uses, counts, xr, grid=self._grid(), block=32 * self.sw)

    def add(self, gx, o, uses, counts):
        """The rows below MID, and the lists of uses of the others, whose pairs of place and slot stand in rare (the first many of them) and whose numbers at users, one place on"""
        self.k_add(gx, o.bg, uses, counts, self.far, self.near, grid=self._grid(), block=32 * self.aw)
        torch.cumsum(self.users, 0, dtype=torch.int32, out=self.start)
        self.k_place(self.rare, self.many, self.users, self.start, self.ent, grid=160, block=256)

    def step(self, gx, o, uses, counts, gain, rate, b1, b2, eps, root, seed):
        with self.timer("pairs add"):
            self.add(gx, o, uses, counts)
        with self.timer("pairs step"):
            self.k_step(self.hi, self.lo, self.mo, self.ve, self.mx, self.far, self.near, self.start, self.ent, gx, gain, float(rate), float(b1), float(b2), float(eps), float(root), (int(seed) * 40503 * 65537 + 12345) % (1 << 30),
                        grid=640, block=256)
