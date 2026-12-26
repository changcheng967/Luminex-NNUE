"""Forms of the small layers that tail.h does not know, in plain PyTorch, for experiments. A form that wins gets a kernel and a place in the engine's file.

    s = Small("sides", dev)          stands where tail.Tail stands

The second layer gives eight numbers z. Today the third layer reads clamp(z, 0, 1) squared, and the output reads clamp(s, 0, 1) squared of its 32 sums s.
    sides    the third layer also reads clamp(-z, 0, 1) squared, sixteen numbers in all. Known as concatenated ReLU (Shang and others 2016)
    gates    each of the 32 units has two sums v and g and gives clamp(v, -1, 1) * clamp(g, 0, 1), a gated linear unit (Dauphin and others 2016). Today's unit is the one with v = g
    both     the two together
load() turns a network of today's form into one of these that says the same, but for a small difference between v and g without which the two would never part."""
import torch
import torch.nn.functional as F

from tail import L2, L3, B, Tail

FORMS = {"sides": (2, 1), "gates": (1, 2), "both": (2, 2)}   # how many sides of z are read, how many sums a unit has


def unit(x):
    return x.clamp(0, 1).square()


class Small(Tail):
    def __init__(self, form, dev="cuda", inputs=2048):
        self.sides, self.sums = FORMS[form]
        self.dev, self.engine, self.k = dev, False, f"small layers in the form '{form}'"
        self.zeros(inputs, self.sides, self.sums)

    def load(self, d):
        W3, b3 = (torch.as_tensor(d[k]).to(self.dev, torch.float32) for k in ("W3", "b3"))
        if W3.shape != self.W3.shape:
            W3 = torch.cat((W3, torch.zeros_like(W3)), 2)[:, :, :L2 * self.sides]
            if self.sums == 2:
                apart = 0.05 * W3.square().mean((1, 2), keepdim=True).sqrt() * torch.randn(W3.shape, device=self.dev, generator=torch.Generator(self.dev).manual_seed(1))
                W3, b3 = torch.cat((W3 + apart, W3 - apart), 1), torch.cat((b3, b3), 1)
        super().load({**d, "W3": W3, "b3": b3})

    @torch.enable_grad()
    def run(self, rec, view_slot, zs, wn, kn, clip=1500.0):
        n, last = rec.shape[0], rec[:, 3]
        P = {k: getattr(self, k).detach().requires_grad_() for k in ("b2", "W3", "b3", "Wo", "bo", "draw_b", "draw_p")}
        b, t = (last >> 24 & 255) - 1 >> 2, last.to(torch.int16).float().clamp(-clip, clip)
        own = F.one_hot(b, B).float()   # products with it instead of rows picked by b, whose way back PyTorch sorts
        white, black = view_slot.view(2, n).long()
        z = (zs[white] + zs[black])[:, :L2 + 1].contiguous().requires_grad_()
        a = z[:, :L2] + own @ P["b2"]
        a = torch.cat((unit(a), unit(-a)), 1) if self.sides == 2 else unit(a)
        s = (a @ P["W3"].reshape(-1, a.shape[1]).T + P["b3"].view(-1)).view(n, B, -1)   # every bucket's sums, then the position's own
        s = s.gather(1, b.view(n, 1, 1).expand(-1, 1, s.shape[2]))[:, 0]
        o = s[:, :L3].clamp(-1, 1) * s[:, L3:].clamp(0, 1) if self.sums == 2 else unit(s)
        value = 300 * ((o * (own @ P["Wo"])).sum(1) + own @ P["bo"])
        loss = (torch.sigmoid(value / 400) - torch.sigmoid(t / 400)).abs() ** 3 * wn
        logit = z[:, L2] + own @ P["draw_b"] + own @ P["draw_p"] * value.detach().abs() / 400
        loss2 = F.binary_cross_entropy_with_logits(logit, ((last >> 20 & 3) == 1).float(), reduction="none") * kn
        (loss.sum() + loss2.sum()).backward()
        return z.grad, value.detach(), loss.detach(), loss2.detach(), {k: v.grad for k, v in P.items()}
