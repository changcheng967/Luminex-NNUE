"""The small layers, the loss and their gradients: tail.h's kernel, and the parameters that PyTorch's own optimizer moves."""
import math
import os

import torch

from cuda import Module

HERE = os.path.dirname(os.path.abspath(__file__))
B, L2, L3 = 8, 8, 32
TAUGHT, FEW = L3 * (L2 + 2), L2 + 3   # tail.h: a bucket's numbers with a gradient, those of the 32 units and the single ones
QUICK = ("b2", "W3", "b3", "Wo", "bo")   # what a quick look has of its own
THREADS, BLOCKS = 512, 80             # a block fills half of a multiprocessor or more, and there are 40 of these


def whole(w):
    """A layer's weights as the engine's file has them, a scale for each row: (whole numbers of int8's range, scales, what one step of a sum of products with activations in 1/127 is
    worth). These are the operations of net.tail8() and of the engine one by one, all in fp32, so the numbers are the same to the last bit"""
    most = w.abs().amax(-1).clamp(min=1e-8)
    s = torch.full_like(most, 127.0) / most   # 127.0 / most would be a product with the reciprocal in PyTorch, which rounds twice
    return torch.round(w * s.unsqueeze(-1)).clamp(-127, 127), s, (s * 127.0).reciprocal()


def times(a, b):
    """The product of two stacks of small matrices without cuBLAS, which wants card memory of its own"""
    return (a.unsqueeze(-1) * b.unsqueeze(-3)).sum(-2)


class Muon(torch.optim.AdamW):
    """AdamW for all but the weights `turned`, stacks of matrices. Those follow their momentum with its singular values made nearly equal, so the small directions of a gradient move them as far as the
    large ones do. Muon (Jordan and others 2024) with the scale of Liu and others 2025, whose five rounds by Newton and Schulz these are"""

    def __init__(self, groups, turned, **how):
        super().__init__(groups, **how)
        self.turned = turned

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group["params"]:
                if not any(p is t for t in self.turned):
                    continue
                m = self.state[p].setdefault("turned", torch.zeros_like(p)).mul_(0.95).add_(p.grad)
                x = 0.95 * m + p.grad   # Nesterov's look ahead
                x = x if x.shape[-2] <= x.shape[-1] else x.mT
                x = x / x.square().sum((-2, -1), keepdim=True).sqrt().clamp(min=1e-30)
                for _ in range(5):
                    s = times(x, x.mT)
                    y = times(s, x)
                    x = 3.4445 * x - 4.7750 * y + 2.0315 * times(s, y)
                x = x if x.shape == p.shape else x.mT
                p.mul_(1.0 - group["lr"] * group["weight_decay"]).sub_(x, alpha=0.2 * max(p.shape[-2:]) ** 0.5 * group["lr"])
                p.grad = None
        super().step()


class Tail:
    """W2 [8, 8, 2048], b2, W3 [8, 32, 8], b3, Wo [8, 32], bo, the draw head (draw [8, 2048], draw_b, draw_p [8]) and the first layer's bias [1024], all fp32.
    engine: the kernel computes with whole() of the weights as the engine does, and then the zs that run() gets must be sums with whole(W2)'s numbers too. The optimizer moves the
    fp32 weights all the same, with the gradient of what the whole numbers stand for. decided: (centipawns, share), see DECIDED in tail.h, and so is level, see LEVEL there. inputs: how many numbers the second layer reads. floor
    and uneven: see FLOOR and UNEVEN there."""

    NAMES = ("W2", "W3", "Wo", "b2", "b3", "bo", "draw", "draw_b", "draw_p", "bias")

    def __init__(self, dev="cuda", steps127=False, engine=False, decided=None, inputs=2048, floor=0, uneven=0, level=None):
        self.dev, self.engine = dev, engine
        defines = dict(STEPS127=int(steps127), ENGINE=int(engine), THREADS=THREADS)
        if decided:
            defines.update(DECIDED=decided[0], LESS=f"{decided[1]}f")
        if level:
            defines.update(LEVEL=f"{float(level[0])}f", EVEN=f"{float(level[1])}f")
        for name, x in (("FLOOR", floor), ("UNEVEN", uneven)):
            if x:
                defines[name] = f"{float(x)}f"
        self.mod = Module(open(os.path.join(HERE, "tail.h")).read(), defines, "tail.h")
        self.k = self.mod.kernel("tail", 4 * B * (2 * TAUGHT + FEW + 32 * FEW + (L3 + L2 + 1 if engine else 0)), "shared")
        self.zeros(inputs)

    def zeros(self, inputs, sides=1, sums=1):   # smalls.py has forms with more of the last two
        z = lambda *s: torch.zeros(s, dtype=torch.float32, device=self.dev)   # noqa: E731
        self.W2, self.b2, self.W3, self.b3, self.Wo, self.bo = z(B, L2, inputs), z(B, L2), z(B, L3 * sums, L2 * sides), z(B, L3 * sums), z(B, L3), z(B)
        self.draw, self.draw_b, self.draw_p, self.bias = z(B, inputs), z(B), z(B), z(1024)

    def pack(self):
        """The kernel's numbers in tail.h's order"""
        W3, Wo, units, single = self.W3, self.Wo, [], []
        if self.engine:
            (_, _, two), (W3, _, three), (Wo, _, last) = whole(self.W2), whole(W3), whole(Wo)
            units, single = [three], [two, last.view(B, 1)]
        units = torch.cat((W3.transpose(1, 2).reshape(B, -1), self.b3, Wo, *units), 1)
        single = torch.cat((self.bo.view(B, 1), self.b2, self.draw_b.view(B, 1), self.draw_p.view(B, 1), *single), 1)
        return torch.cat((units.view(-1), single.t().reshape(-1)))

    def run(self, rec, view_slot, zs, wn, kn, clip=1500.0):
        """rec int64 [n, 4], wn and kn fp32 [n]. Gives dL/dz [n, 9], the values in centipawns, both parts of the loss a position and the gradients by name."""
        n = rec.shape[0]
        gz = torch.empty((n, 9), dtype=torch.float32, device=self.dev)
        value, loss, loss2 = (torch.empty(n, dtype=torch.float32, device=self.dev) for _ in range(3))
        d = torch.zeros(B * (TAUGHT + FEW), dtype=torch.float32, device=self.dev)
        self.k(rec, view_slot, zs, self.pack(), wn, kn, float(clip), gz, value, loss, loss2, d, n, grid=min(BLOCKS, math.ceil(n / THREADS)), block=THREADS)
        units, single = d[:B * TAUGHT].view(B, L2 + 2, L3), d[B * TAUGHT:].view(FEW, B).t()
        g = dict(W3=units[:, :L2].transpose(1, 2), b3=units[:, L2], Wo=units[:, L2 + 1], bo=single[:, 0], b2=single[:, 1:1 + L2], draw_b=single[:, 1 + L2], draw_p=single[:, 2 + L2])
        return gz, value, loss, loss2, {k: v.contiguous() for k, v in g.items()}

    def optimizer(self, lr, tail=1.0, decay=1e-2, betas=(0.9, 0.999), eps=2e-7, muon=False):
        """AdamW with amsgrad in the groups of this trainer's older versions: decay on the small layers' weights alone, the biases at the full rate. muon: W2 and W3 go by Muon"""
        groups = [dict(params=[self.bias], lr=lr, weight_decay=0.0), dict(params=[self.W2, self.W3, self.Wo], lr=lr * tail, weight_decay=decay),
                  dict(params=[self.b2, self.b3, self.bo], lr=lr, weight_decay=0.0), dict(params=[self.draw, self.draw_b, self.draw_p], lr=lr * tail, weight_decay=0.0)]
        how = dict(lr=lr, betas=betas, eps=eps, amsgrad=True, fused=True)
        return Muon(groups, (self.W2, self.W3), **how) if muon else torch.optim.AdamW(groups, **how)

    def from_one(self, k):
        """All readouts begin as this one, so that the same unit stands for the same thing in each, and neighbours stay alike when they learn from positions of each other"""
        for name in self.NAMES[:-1]:
            x = getattr(self, name)
            x.copy_(x[k:k + 1].expand_as(x).clone())

    def begin_as(self, other, rest):
        """The small layers of a quick look, which gets the sums of some lanes alone, begin as the whole network's, with the mean of what is missing in the second layer's bias. rest [8, 8]"""
        for k in QUICK:
            getattr(self, k).copy_(getattr(other, k))
        self.b2 += rest

    def set_grads(self, g, dw2, dbias):
        """g from run(), dw2 [16, 1024, 9] and dbias [1024] from the board's backward pass."""
        for k, v in g.items():
            getattr(self, k).grad = v
        both = torch.cat((dw2[:8], dw2[8:]), 1)   # [8, 2048, 9]
        self.W2.grad = both[:, :, :8].transpose(1, 2).contiguous()
        self.draw.grad = both[:, :, 8].contiguous()
        self.bias.grad = dbias

    def state(self):
        return {k: getattr(self, k) for k in self.NAMES}

    def load(self, d):
        for k in self.NAMES:
            if k in d:
                getattr(self, k).copy_(torch.as_tensor(d[k]).to(self.dev, torch.float32).view_as(getattr(self, k)))
