"""Positions that nobody played, for tests and timings: men by phase, kings on a few favourite squares, rows with a strong preference for a few of them."""
import torch

from board import Order

RS, NREL = 96, 121724


class Made:
    def __init__(self, n, slots, fw=32, seed=7, dev="cuda"):
        g = torch.Generator(device=dev)
        g.manual_seed(seed)
        rnd = lambda *s: torch.rand(*s, device=dev, generator=g)   # noqa: E731
        R, self.n, self.gen, self.rnd = 2 * n, n, g, rnd
        u = rnd(n)
        self.men = torch.where(u < 0.35, 26 + (rnd(n) * 7).long(), torch.where(u < 0.75, 13 + (rnd(n) * 13).long(), 3 + (rnd(n) * 10).long())).clamp(3, 32)
        kings = (rnd(2, n) ** 3 * 32).long()
        phase = torch.where(self.men >= 26, 0, torch.where(self.men >= 13, 1, 2))
        half = torch.stack(((rnd(n) < 0.5).long(), torch.zeros(n, dtype=torch.int64, device=dev)))
        half[1] = 1 - half[0]
        self.bucket = (self.men - 1) >> 2
        self.block = kings + phase * 32
        self.key = ((self.block * 16 + half * 8 + self.bucket) * 4 + ((self.men - 1) & 3)).view(-1).to(torch.int16)
        self.order = o = Order(self.key, slots, fw)
        at, vm, vb = o.view_slot.long(), self.men.repeat(2), self.block.view(-1)
        kp = 31 - (vb & 31)
        rows = 8 + (rnd(R, 32) ** 2 * 632).long()   # never row 0
        rows[:, 0] = 640 + (kp >> 2) * 8 + 4 + (kp & 3)
        rows = torch.where(torch.arange(32, device=dev) < vm.view(-1, 1), rows, 0)
        self.srows = torch.zeros((slots, 32), dtype=torch.int64, device=dev)   # a slot's rows of its block, 0 after the last man
        self.srows[at] = rows
        off = self.srows * 64
        w = off[:, 0::2] | off[:, 1::2] << 16
        self.lists = torch.where(w > 0x7FFFFFFF, w - 0x100000000, w).int().contiguous()
        cnt = (8 + rnd(R) * 37).long()
        rr = (rnd(R, RS) ** 6 * NREL).long().clamp(max=NREL - 1)
        rr = torch.where(torch.arange(RS, device=dev) < cnt.view(-1, 1), rr, NREL)
        self.rel = torch.full((slots, RS), NREL, dtype=torch.int32, device=dev)
        self.rel[at] = rr.int()
        self.rcnt = torch.zeros(slots, dtype=torch.int32, device=dev)
        self.rcnt[at] = cnt.int()
        self.sblock = torch.zeros(slots, dtype=torch.int64, device=dev)
        self.sblock[at] = vb
