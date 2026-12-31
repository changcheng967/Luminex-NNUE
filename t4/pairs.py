"""The relation table on the card in the order of use: pairs.h's kernels, the arrays they work on, and the way between that order and the rows' own numbers.

    p = Pairs(slots, rows=ROWS)           slots: the board's number of places for views, rows: the table's rows, ROWS unless the vocabularies say otherwise
    p.load(w)                             weights int32 [ROWS, 256] in 1 / 2^27 by row, moments at zero
    p.arrange(many)                       a new order by how often each row was used, int [ROWS]. Any order gives the same results, only the time depends on it
    p.place                               int32 [ROWS]: a row's place, 1 for the most used one. What lists the views' rows needs it
    p.sums(o, uses, counts, xr)           the views' sums of their rows, for the forward pass: of the weights as the engine has them, in steps of 1/128, and cut off where it does
    p.step(gx, o, uses, counts, gain, rate, b1, b2, eps, root, seed)      one step from the views' gradients in words
    p.weights(), p.state(), p.load_state(d)                               by row again
    Pairs(slots, kin=rows.kin(...))       an attack's row learns with parts that it shares with others, see KIN in pairs.h. p.kin has them and their moments, weights() leaves them out and folded() adds them"""
import ctypes
import os

import torch

from cuda import Module, Timer
from parts import Parts

HERE = os.path.dirname(os.path.abspath(__file__))
ROWS, TILES, HOT, MID, USES, SMS = 121724, 8, 1016, 32768, 96, 40   # ROWS as V8 has them, a larger vocabulary has more
RARE = 1 << 21   # places for the uses of rows from MID on, four times what a batch of 131,072 has
PARTS = ("hi", "lo", "mo", "ve", "mx")


class Pairs:
    def __init__(self, slots, timer=None, dev="cuda", sw=32, aw=32, mid=MID, bytes=0, rows=ROWS, kin=None):
        self.slots, self.dev, self.sw, self.aw, self.mid, self.bytes, self.rows = slots, dev, sw, aw, mid, bytes, rows
        if timer is None:
            timer = Timer()
            timer.on = False
        self.timer = timer
        self.mod = Module(open(os.path.join(HERE, "pairs.h"), encoding="utf-8").read(), dict(SLOTS=slots, NREL=self.rows, HOT=HOT, MID=mid, SMS=SMS, SW=sw, AW=aw, BYTES=int(bytes), KIN=len(kin[0]) if kin else 0), "pairs.h")
        self.k_sums, self.k_add, self.k_step = self.mod.kernel("sums", HOT * 32, "cache"), self.mod.kernel("add_uses", HOT * 64, "shared"), self.mod.kernel("step_rows", carveout="cache")
        self.k_rare = self.mod.kernel("rare_uses", carveout="cache")
        zero = lambda *s: torch.zeros(s, dtype=torch.int32, device=dev)   # noqa: E731
        self.hi, self.lo, self.mo, self.ve, self.mx = (zero(TILES, self.rows + 1, 16) for _ in range(5))
        self.eight = zero(TILES, self.rows + 1, 8)
        self.far = zero(TILES, mid, 16)
        self.users, self.start, self.ent = zero(self.rows + 2 - mid), zero(self.rows + 2 - mid), zero(RARE)
        self.near = zero(TILES, HOT, 32)
        self.place = torch.arange(1, self.rows + 1, dtype=torch.int32, device=dev)
        self.parts = kin[0].to(dev) if kin else None
        self.kin = {k: torch.zeros((kin[1], 256), device=dev) for k in ("w", "m", "v", "x")} if kin else {}   # the shared parts, their two moments and the second one's largest value
        self.k_whole, self.dkin = (self.mod.kernel("whole_rows", carveout="cache"), torch.zeros((kin[1], 256), device=dev)) if kin else (None, None)
        self.k_parts = Parts() if kin else None
        self.find_parts()

    # ---- the order
    def arrange(self, many):
        rank = torch.argsort(many[:self.rows], descending=True, stable=True)
        old = torch.cat((rank.new_zeros(1), self.place[rank].long()))   # where the row of each new place lies now
        for k in (*PARTS, "eight"):
            getattr(self, k).copy_(getattr(self, k)[:, old])
        self.place = torch.empty_like(self.place)
        self.place[rank] = torch.arange(1, self.rows + 1, dtype=torch.int32, device=self.dev)
        self.find_parts()

    def find_parts(self):
        """The shared parts of the row at each place"""
        if self.kin:
            self.at = torch.full((self.rows + 1, len(self.parts)), -1, dtype=torch.int32, device=self.dev)
            self.at[self.place.long()] = self.parts.T

    def by_row(self, part):
        """A part of the table by the rows' own numbers, words [rows, 128]"""
        return part[:, self.place.long()].transpose(0, 1).reshape(self.rows, 128)

    def by_place(self, words):
        out = torch.zeros((TILES, self.rows + 1, words.shape[1] // TILES), dtype=torch.int32, device=self.dev)
        out[:, self.place.long()] = words.to(self.dev).view(self.rows, TILES, -1).transpose(0, 1)
        return out

    def round(self):
        """What the forward pass reads, made from the weights"""
        w = self.folded(self.weights(), self.kin["w"], self.parts) if self.kin else self.weights()
        b = ((w.long() * self.bytes + (1 << 26) >> 27 if self.bytes else (w + (1 << 19)) >> 20).clamp(-127, 127) + 128).to(torch.uint8).view(self.rows, 64, 4)[:, :, [0, 2, 1, 3]]
        self.eight.copy_(self.by_place(b.contiguous().view(torch.int32).view(self.rows, 64)))
        self.eight[:, 0] = -0x7F7F7F80   # a row of zeros is a row of bytes 128

    # ---- weights
    def load(self, w32):
        w = w32.to(self.dev)
        hi = (w + 32768) >> 16
        lo = w - (hi << 16)
        self.hi.copy_(self.by_place(((hi[:, 1::2] << 16) + hi[:, 0::2]).int()))
        self.lo.copy_(self.by_place((lo[:, 0::2] & 0xFFFF | lo[:, 1::2] << 16).int()))
        for x in self.kin.values():
            x.zero_()
        self.round()
        self.forget()

    def forget(self):
        for t in (self.mo, self.ve, self.mx, self.far, self.near):
            t.zero_()

    def weights(self):
        """int32 [rows, 256] in 1 / 2^27 by row"""
        hi, lo = self.halves()
        low = lambda x: x << 16 >> 16   # noqa: E731
        a, b = low(hi), (hi - low(hi)) >> 16
        return torch.stack((a * 65536 + low(lo), b * 65536 + (lo >> 16)), -1).flatten(1)

    def halves(self):
        """The words of the weights' upper and lower halves by row, see weights()"""
        return self.by_row(self.hi), self.by_row(self.lo)

    @staticmethod
    def folded(w, common, parts):
        """weights() with the shared parts [., 256] added as the kernels add them. parts: which ones a row has"""
        w = w.clone()
        for of in parts.to(w.device):
            some = torch.nonzero(of >= 0).view(-1)
            w[some] += (common.to(w.device)[of[some].long()] * 2.0 ** 27).round().int()
        return w

    def state(self):
        return {k: self.by_row(getattr(self, k)).cpu() for k in PARTS}

    def load_state(self, d):
        self.forget()
        for k in PARTS:
            getattr(self, k).copy_(self.by_place(d[k][:self.rows]))
        self.round()

    # ---- a step
    def _grid(self):
        return (SMS, TILES)

    def sums(self, o, uses, counts, xr):
        self.k_sums(self.eight, o.bg, uses, counts, xr, grid=self._grid(), block=32 * self.sw)

    def add(self, gx, o, uses, counts):
        """The gradients of the rows below place mid, and the uses of the others by row"""
        self.k_add(gx, o.bg, uses, counts, self.far, self.near, grid=self._grid(), block=32 * self.aw)
        self.k_rare(o.bg, uses, counts, self.users, self.start, ctypes.c_void_p(0), grid=160, block=256)
        torch.cumsum(self.users, 0, dtype=torch.int32, out=self.start)
        self.k_rare(o.bg, uses, counts, self.users, self.start, self.ent, grid=160, block=256)

    def move(self, gx, gain, rate, b1, b2, eps, root, seed):
        """The optimizer's step after add()"""
        self.k_step(self.hi, self.lo, self.mo, self.ve, self.mx, self.eight, self.far, self.near, self.start, self.ent, gx, gain, float(rate), float(b1), float(b2), float(eps), float(root),
                    (int(seed) * 40503 * 65537 + 12345) % (1 << 30), *((self.at, self.dkin) if self.kin else ()), grid=640, block=256)

    def move_kin(self, rate, b1, b2, eps, root):
        """The shared parts' own step after move(), by the same rule, and what the forward pass reads of their rows"""
        self.k_parts.step(self.kin, self.dkin, None, rate, b1, b2, eps, root)
        self.k_whole(self.hi, self.lo, self.eight, self.at, self.kin["w"], grid=640, block=256)

    def step(self, gx, o, uses, counts, gain, *how, parts=1.0):
        """parts: the rate of the shared parts over that of the rows' own"""
        with self.timer("relation rows' gradients"):
            self.add(gx, o, uses, counts)
        with self.timer("relation table's step"):
            self.move(gx, gain, *how)
        if self.kin:
            with self.timer("shared parts of attacks"):
                self.move_kin(how[0] * parts, *how[1:5])


class Wide:
    """Relation rows that reach several times 256 lanes: as many tables of Pairs side by side. Its parts come out with all lanes of a row one after the other. lists: the first table's Lists and those of the
    others, one for each if each hears rows of its own. With a single one all have the same rows in the same order"""
    def __init__(self, tables, lists):
        if any(t.kin for t in tables):
            raise ValueError("shared parts of attacks are made for 256 lanes")
        self.tables, self.lists, self.kin, self.parts = tables, lists if len(lists) > 1 else lists * len(tables), {}, None

    place = property(lambda self: self.tables[0].place)

    def each(self, x, many):
        """The tables, their lists and their share of something that has `many` entries for each of them"""
        return ((t, self.lists[i], x[i * many:(i + 1) * many]) for i, t in enumerate(self.tables))

    def arrange(self, many):   # uses by row, for each table if they hear rows of their own
        for t, m in zip(self.tables, many if isinstance(many, list) else [many] * len(self.tables)):
            t.arrange(m)

    def load(self, w32):
        for t, w in zip(self.tables, w32.split(256, 1)):
            t.load(w)

    def halves(self):
        return tuple(torch.cat(x, 1) for x in zip(*(t.halves() for t in self.tables)))

    def state(self):
        every = [t.state() for t in self.tables]
        return {k: torch.cat([s[k] for s in every], 1) for k in PARTS}

    def load_state(self, d):
        for i, t in enumerate(self.tables):
            t.load_state({k: d[k][:, 128 * i:128 * (i + 1)].contiguous() for k in PARTS})

    def sums(self, o, uses, counts, xr):
        for t, own, x in self.each(xr, TILES):
            t.sums(o, own.uses, own.counts, x)

    def step(self, gx, o, uses, counts, gain, *how, parts=1.0):
        for (t, own, x), (*_, unit) in zip(self.each(gx, TILES), self.each(gain, 256)):
            t.step(x, o, own.uses, own.counts, unit, *how)
