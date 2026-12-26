"""The small layers, the loss and their gradients: tail.h's kernel, and the parameters that PyTorch's own optimizer moves."""
import math
import os

import torch

from cuda import Module

HERE = os.path.dirname(os.path.abspath(__file__))
B, L2, L3 = 8, 8, 32
P_B3, P_WO, P_BO, P_B2, P_DB, P_DP, P_U2 = 256, 288, 320, 321, 329, 330, 331


def whole(w):
    """A layer's weights as the engine's file has them, a scale for each row: (whole numbers of int8's range, scales, what one step of a sum of products with activations in 1/127 is
    worth). These are the operations of net.tail8() and of the engine one by one, all in fp32, so the numbers are the same to the last bit"""
    most = w.abs().amax(-1).clamp(min=1e-8)
    s = torch.full_like(most, 127.0) / most   # 127.0 / most would be a product with the reciprocal in PyTorch, which rounds twice
    return torch.round(w * s.unsqueeze(-1)).clamp(-127, 127), s, (s * 127.0).reciprocal()


class Tail:
    """W2 [8, 8, 2048], b2, W3 [8, 32, 8], b3, Wo [8, 32], bo, the draw head (draw [8, 2048], draw_b, draw_p [8]) and the first layer's bias [1024], all fp32.
    engine: the kernel computes with whole() of the weights as the engine does, and then the zs that run() gets must be sums with whole(W2)'s numbers too. The optimizer moves the
    fp32 weights all the same, with the gradient of what the whole numbers stand for."""

    NAMES = ("W2", "W3", "Wo", "b2", "b3", "bo", "draw", "draw_b", "draw_p", "bias")

    def __init__(self, dev="cuda", steps127=False, engine=False):
        self.dev, self.engine, self.params = dev, engine, P_U2 + (L2 + L3 + 1 if engine else 0)
        self.mod = Module(open(os.path.join(HERE, "tail.h")).read(), dict(STEPS127=int(steps127), ENGINE=int(engine)), "tail.h")
        self.k = self.mod.kernel("tail", 2 * B * self.params * 4)
        z = lambda *s: torch.zeros(s, dtype=torch.float32, device=dev)   # noqa: E731
        self.W2, self.b2, self.W3, self.b3, self.Wo, self.bo = z(B, L2, 2048), z(B, L2), z(B, L3, L2), z(B, L3), z(B, L3), z(B)
        self.draw, self.draw_b, self.draw_p, self.bias = z(B, 2048), z(B), z(B), z(1024)

    def pack(self):
        """The kernel's numbers, a row for each bucket"""
        W3, Wo, worth = self.W3, self.Wo, []
        if self.engine:
            (W3, _, three), (Wo, _, last) = whole(W3), whole(Wo)
            worth = [whole(self.W2)[2], three, last.view(B, 1)]
        return torch.cat((W3.reshape(B, -1), self.b3, Wo, self.bo.view(B, 1), self.b2, self.draw_b.view(B, 1), self.draw_p.view(B, 1), *worth), 1).contiguous()

    def run(self, rec, view_slot, zs, wn, kn, clip=1500.0):
        """rec int64 [n, 4], wn and kn fp32 [n]. Gives dL/dz [n, 9], the values in centipawns, both parts of the loss a position and the gradients by name."""
        n = rec.shape[0]
        gz = torch.empty((n, 9), dtype=torch.float32, device=self.dev)
        value, loss, loss2 = (torch.empty(n, dtype=torch.float32, device=self.dev) for _ in range(3))
        d = torch.zeros((B, self.params), dtype=torch.float32, device=self.dev)
        T, each = 256, 8
        self.k(rec, view_slot, zs, self.pack(), wn, kn, float(clip), gz, value, loss, loss2, d, n, grid=math.ceil(n / (T * each)), block=T)
        g = dict(W3=d[:, :P_B3].reshape(B, L3, L2), b3=d[:, P_B3:P_WO], Wo=d[:, P_WO:P_BO], bo=d[:, P_BO], b2=d[:, P_B2:P_DB], draw_b=d[:, P_DB], draw_p=d[:, P_DP])
        return gz, value, loss, loss2, {k: v.contiguous() for k, v in g.items()}

    def optimizer(self, lr, tail=1.0, decay=1e-2, betas=(0.9, 0.999), eps=2e-7):
        """AdamW with amsgrad in the groups of this trainer's older versions: decay on the small layers' weights alone, the biases at the full rate."""
        groups = [dict(params=[self.bias], lr=lr, weight_decay=0.0), dict(params=[self.W2, self.W3, self.Wo], lr=lr * tail, weight_decay=decay),
                  dict(params=[self.b2, self.b3, self.bo], lr=lr, weight_decay=0.0), dict(params=[self.draw, self.draw_b, self.draw_p], lr=lr * tail, weight_decay=0.0)]
        return torch.optim.AdamW(groups, lr=lr, betas=betas, eps=eps, amsgrad=True, fused=True)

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
