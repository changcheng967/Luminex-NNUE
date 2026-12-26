"""The relation table on the card: 121,724 rows of 256 lanes in 16-bit parts, its gradient from the views' gradients, and its optimizer's step. rel.h has the kernels.

    r = Relation(slots)                         slots: the board's number of places for views
    r.hi [ROWS + 1, 128], r.lo [ROWS, 128]      int32, the weights in 1 / 2^27: summable words of the rounded upper halves, plain pairs of the rest. The last row of hi stays zero
    r.load(lo)                                  the lower halves of new weights, whose upper ones are written into r.hi, and moments at zero
    r.step(gx, rel, cnt, gain, rate, b1, b2, eps, root, seed)
        one step of AdamW with amsgrad. gx int32 [8, slots, 16] plain pairs of whole gradients, rel int32 [slots, 96] and cnt int32 [slots] the slots' rows, gain fp32 [256] what
        one of a lane's steps is worth, rate the learning rate over the first moment's bias correction, root 1 over the square root of the second one's

Which rows are the most used ones is read from the first batch and again every `renew` steps (choose()). In the trainer: Step(net, relation=lambda s: Relation(s.board.slots, timer=s.timer)).

With lazy=True a row that a batch does not use is left alone, and what its momentum would have done is made up for when it is used again. Then the forward pass sees the right
weights only if r.lists(rel, cnt) runs before it, right after the lists are made, and r.settle() has to run before anybody reads the whole table."""
import collections
import ctypes
import os

import numpy as np
import torch

from cuda import Module, Timer

HERE = os.path.dirname(os.path.abspath(__file__))
ROWS, RS, LANES = 121724, 96, 256
LOCAL = 1016                           # rows that a multiprocessor's shared memory holds
NOBODY, EVERYBODY, RARE = 61, 62, 63   # rel.h


def plain(x):
    """Whole numbers int32 [..., 2k] as plain pairs [..., k]"""
    return (x[..., 0::2] & 0xFFFF | x[..., 1::2] << 16).int().contiguous()


def summable(x):
    """Whole numbers int32 [..., 2k] as summable words [..., k]"""
    return ((x[..., 1::2] << 16) + x[..., 0::2]).int().contiguous()


def lanes_of(w, summed=False):
    """Words int32 [..., k] back to signed whole numbers [..., 2k]"""
    a = w << 16 >> 16
    return torch.stack((a, (w - a if summed else w) >> 16), -1).flatten(-2)


def share_out(load, bins):
    """Items on bins, the same number on each, so that the loads come out even: round after round the largest items left go to the bins that have least so far.
    Gives every item's bin and its place there, and the bins' loads."""
    load = np.asarray(load, dtype=np.float64)
    order, total = np.argsort(-load, kind="stable"), np.zeros(bins)
    where, place = np.empty(len(load), np.int64), np.empty(len(load), np.int64)
    for k in range(0, len(load), bins):
        some = order[k:k + bins]
        free = np.argsort(total, kind="stable")[:len(some)]
        where[some], place[some] = free, k // bins
        total[free] += load[some]
    return where, place, total


_modules = {}


def built(**names):
    """rel.h compiled with these names, once"""
    key = tuple(sorted(names.items()))
    if key not in _modules:
        with open(os.path.join(HERE, "rel.h"), encoding="utf-8") as f:
            _modules[key] = Module(f.read(), names, "rel.h")
    return _modules[key]


class Relation:
    def __init__(self, slots, lists=40, common=256, own=None, warps=32, lazy=False, words=False, renew=5000, timer=None, dev="cuda", own_cap=32768, unit_cap=32768, rare_cap=1 << 22, spill_cap=4096,
                 **more):
        own = LOCAL - common if own is None else own
        self.slots, self.n_lists, self.n_common, self.n_own, self.warps, self.lazy, self.renew, self.dev = slots, lists, common, own, warps, lazy, renew, dev
        self.windows, self.parts = (slots + 4095) // 4096, (slots + 255) // 256
        if timer is None:
            timer = Timer()
            timer.on = False
        self.timer = timer
        self.names = dict(SLOTS=slots, NREL=ROWS, RS=RS, LISTS=lists, COMMON=common, OWN=own, AW=warps, GXWORDS=int(words), OWN_CAP=own_cap, UNIT_CAP=unit_cap, RARE_CAP=rare_cap,
                          SPILL_CAP=spill_cap, **more)   # more: other names of rel.h, for trials
        self.mod = built(**self.names)
        self.k_split, self.k_sort, self.k_place = self.mod.kernel("split_uses", carveout="cache"), self.mod.kernel("sort_uses", carveout="shared"), self.mod.kernel("place_uses", carveout="cache")
        self.k_add = self.mod.kernel("add_uses", (common + own) * 64 + 16, "shared")
        self.k_step, self.k_catch = self.mod.kernel("step_rows", carveout="cache"), self.mod.kernel("catch_up", carveout="cache")
        self.kernels = (self.k_split, self.k_sort, self.k_place, self.k_add, self.k_step, self.k_catch)
        new = lambda *s: torch.empty(s, dtype=torch.int32, device=dev)   # noqa: E731
        zero = lambda *s: torch.zeros(s, dtype=torch.int32, device=dev)   # noqa: E731
        self.hi = zero(ROWS + 1, LANES // 2)
        self.lo, self.mo, self.ve, self.mx = (zero(ROWS, LANES // 2) for _ in range(4))
        self.last, self.code = zero(ROWS), None
        self.own_uses, self.common_uses, self.rare_uses = new(self.windows * lists, own_cap), new(self.parts, 256 * RS), new(rare_cap, 2)
        self.users, self.start, self.ent = zero(ROWS + 1), zero(ROWS + 1), new(rare_cap)
        self.count, self.trouble = zero(1 + lists * 8 + self.windows * lists + self.parts), zero(5)
        self.units = new(lists * 8, unit_cap + warps, 2)
        self.sums, self.spill = new(common + lists * own, LANES), new(8 * lists, spill_cap, 4)
        self.forget()

    def forget(self):
        """Moments at zero, as before the first step"""
        for t in (self.mo, self.ve, self.mx, self.last):
            t.zero_()
        self.done, self.ready, self.past, self.betas = 0, False, collections.deque(maxlen=128), (0.9, 0.999)

    def load(self, lo):
        self.lo.copy_(lo)
        self.forget()

    # ---- which rows are where
    def choose(self, rel, cnt):
        """The most used rows of a batch, `common` of them for every set and `own` for each one alone, so that all sets and all eight classes in them have about the same number of
        units to add. Waits for the card. Sums already begun keep the old places, so this comes between two steps."""
        dev, hot = self.dev, self.n_common + self.n_lists * self.n_own
        on = torch.arange(RS, device=dev) < cnt.view(-1, 1)
        row, slot = rel[on].long(), torch.arange(self.slots, device=dev).view(-1, 1).expand(-1, RS)[on]
        rank = torch.argsort(torch.bincount(row, minlength=ROWS + 1)[:ROWS], descending=True, stable=True)[:hot]
        place = torch.full((ROWS + 1,), -1, dtype=torch.int64, device=dev)
        place[rank] = torch.arange(hot, device=dev)
        p = place[row]
        small, large = (p >= 0) & (p < self.n_common), p >= self.n_common

        def units(p, window, rows, windows):
            many = torch.bincount(p * windows + window, minlength=rows * windows).view(rows, windows)
            return ((many + 3) >> 2).sum(1).cpu().numpy()
        cls, at, _ = share_out(units(p[small], slot[small] >> 8, self.n_common, self.parts), 8)
        bin_, far, load = share_out(units(p[large] - self.n_common, slot[large] >> 12, self.n_lists * self.n_own, self.windows), self.n_lists * 8)
        far += self.n_common // 8
        rank = rank.cpu().numpy()
        code, where = np.full(ROWS + 1, RARE << 10, np.int64), np.full(ROWS, -1, np.int64)
        code[ROWS] = NOBODY << 10
        code[rank[:self.n_common]], where[rank[:self.n_common]] = EVERYBODY << 10 | cls << 7 | at, at * 8 + cls
        code[rank[self.n_common:]], where[rank[self.n_common:]] = bin_ >> 3 << 10 | (bin_ & 7) << 7 | far, far * 8 + (bin_ & 7) + (bin_ >> 3) * self.n_own
        self.code = torch.from_numpy(code.astype(np.uint16).view(np.int16).copy()).to(dev)
        self.where = torch.from_numpy(where).to(dev)   # a row's place in sums, -1 for a rare one
        self.even = float(load.max() / max(load.mean(), 1.0))
        self.ready = False

    # ---- a step
    def lists(self, rel, cnt):
        """The batch's uses in the order that the kernels want them. With lazy it also brings the batch's rows up to date for the forward pass."""
        T = self.timer
        if self.code is None or (self.renew and self.done and self.done % self.renew == 0):
            self.choose(rel, cnt)
        with T("rel split"):
            self.count.zero_()
            self.k_split(rel, cnt, self.code, self.own_uses, self.common_uses, self.rare_uses, self.users, self.count, self.trouble, grid=self.parts, block=256)
        with T("rel sort"):
            self.k_sort(self.own_uses, self.common_uses, self.units, self.count, self.trouble, grid=self.windows * (self.n_lists + 16), block=256)
        with T("rel place"):
            torch.cumsum(self.users, 0, dtype=torch.int32, out=self.start)
            self.k_place(self.rare_uses, self.users, self.start, self.ent, self.count, grid=160, block=256)
        if self.lazy:
            with T("rel catch up"):
                self.catch_up(0)
        self.ready = True

    def step(self, gx, rel, cnt, gain, rate, b1, b2, eps, root, seed=0):
        if not self.ready:
            self.lists(rel, cnt)
        self.add(gx)
        self.update(gx, gain, rate, b1, b2, eps, root, seed)
        if self.done in (1, 10, 100) or self.done % 1000 == 0:
            self.check()

    def add(self, gx):
        """The sums of the rows in frequent use"""
        with self.timer("rel add"):
            self.sums[:self.n_common].zero_()
            self.k_add(gx, self.units, self.count, self.sums, self.spill, self.trouble, grid=8 * self.n_lists, block=32 * self.warps)

    def update(self, gx, gain, rate, b1, b2, eps, root, seed):
        """The optimizer on every row, which adds up the rare rows' gradients itself"""
        with self.timer("rel step"):
            self.k_step(self.hi, self.lo, self.mo, self.ve, self.mx, self.last, self.sums, self.code, self.start, self.ent, gx, gain, float(rate), float(b1), float(b2), float(eps), float(root),
                        spread(seed), self.done + 1, int(self.lazy), grid=160, block=256)
        self.done, self.ready = self.done + 1, False
        self.past.append((float(rate) / float(root), float(eps) / float(root)))
        self.betas = (float(b1), float(b2))

    def missed(self):
        """rel.h's struct Missed for the steps done so far: what the last 0 to 128 of them did to a row without a gradient"""
        (b1, b2), way, part, ground, m, v = self.betas, [0.0], 0.0, [0.0], [1.0], [1.0]
        for k in range(1, 129):
            move, floor = self.past[-k] if k <= len(self.past) else (0.0, 0.0)
            way.append(b1 * (way[-1] + move))
            part = b1 * (part + move * floor)
            ground.append(part / way[-1] if way[-1] else 0.0)
            m.append(m[-1] * b1)
            v.append(v[-1] * b2)
        return (ctypes.c_float * 516)(*way, *ground, *m, *v)

    def catch_up(self, everybody):
        if self.done:
            self.k_catch(self.hi, self.lo, self.mo, self.ve, self.mx, self.last, self.code, self.start, self.missed(), spread(self.done) ^ 0x2AAAAAAA, self.done, int(everybody), grid=160, block=256)

    def settle(self):
        """With lazy: every row as if it had been stepped all the time, for a checkpoint or a test of the network"""
        if self.lazy:
            self.catch_up(1)

    # ---- what happened
    def check(self):
        """Raises an error if a list was too short since the last call, for then uses are missing from the sums. Waits for the card."""
        t = self.trouble[:4].tolist()
        if any(t):
            self.trouble.zero_()
            self.users.zero_()
            names = ("a window's uses of one set's own rows (own_cap)", "the uses of rare rows (rare_cap, or choose() has not seen batches like this one)", "a set's units (unit_cap)",
                     "a block's list of spills (spill_cap, or the gradients are far larger than they should be)")
            raise RuntimeError("no room for " + " and for ".join(f"{n}, {k} times" for n, k in zip(names, t) if k))

    def numbers(self):
        """What the last lists held, read from the card"""
        c, a, b = self.count.cpu().numpy(), 1 + self.n_lists * 8, 1 + self.n_lists * 8 + self.windows * self.n_lists
        u = c[1:a]
        return dict(rare=int(c[0]), own=int(c[a:b].sum()), common=int(c[b:].sum()), units=int(u.sum()), longest=int(u.max()), uneven=float(u.max() / max(u.mean(), 1.0)), fullest=int(c[a:b].max()))

    def traffic(self, cnt, users):
        """Megabytes that each kernel moves between the card's memory and the multiprocessors' second level cache for the last lists, by count. cnt: the slots' numbers of rows, users: how many
        rows this batch uses, which is all that a lazy step touches. Bytes that the cache has to fetch twice are not in it."""
        n, sets = self.numbers(), self.n_common + self.n_lists * self.n_own
        rel = float(((cnt.clamp(max=RS) + 7) // 8 * 32).sum())   # a list is read in pieces of 32 bytes
        table = (users if self.lazy else ROWS) * 2.0 * LANES
        b = {"rel split": rel + 4 * self.slots + 4 * (n["own"] + n["common"]) + 8 * n["rare"], "rel sort": 4 * (n["own"] + n["common"]) + 8 * n["units"], "rel place": 12 * n["rare"] + 16 * ROWS,
             "rel add": 2 * LANES * self.slots + 64 * n["units"] + 4 * LANES * sets, "rel step": 9 * table + 4 * LANES * sets + 2 * LANES * n["rare"] + 14 * ROWS}
        return {k: v / 1e6 for k, v in b.items()}

    def state(self):
        """A checkpoint's part, in the processor's memory"""
        self.settle()
        return dict({k: getattr(self, k).cpu() for k in ("hi", "lo", "mo", "ve", "mx")}, done=self.done, past=list(self.past), betas=self.betas)

    def load_state(self, d):
        self.forget()
        for k in ("hi", "lo", "mo", "ve", "mx"):
            getattr(self, k).copy_(d[k])
        self.done, self.betas = d["done"], tuple(d["betas"])
        self.past.extend(d["past"])
        self.last.fill_(self.done)


def spread(seed):
    """A step's number far from its neighbours', as this trainer's older kernels had it"""
    return (int(seed) * 40503 * 65537 + 12345) % (1 << 30)
