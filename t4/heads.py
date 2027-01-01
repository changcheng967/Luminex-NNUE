"""Readouts chosen by a slow fact beside the number of men, side by side on a finished network whose tables stand still.

    python t4/heads.py RUN --data FOLDER [--minutes M] [--facts NAME,NAME]        RUN: a finishing run's file. Its start is the network, and its mix is what the forms learn from

Every form begins with the network's own small layers and says what they say. All of them learn from the same batches under the run's loss, so what a form takes off the calm rulers beyond "none"
is what it adds. The lanes come from the trainer's kernels, all behind them is PyTorch. In a whole run the lanes would move toward a form, so this is the least that it is worth.

FORMS: none. sixteen, a second layer of sixteen numbers, a ruler for the bench itself. For each fact, which has four answers, NAME: four copies of all small layers, and NAME-tail: four of the third
layer and the output behind one second layer. The facts stand in facts(), and "queens" is the second ruler, since Stockfish chooses its readouts by them."""
import argparse
import math
import os
import sys
import tempfile
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

FACTS = ("shelters", "locked", "files", "passers", "wings", "queens")
READOUTS, NUMBERS, UNITS, LANES, ANSWERS = 8, 8, 32, 1024, 4
CALM = ("off", "own", "tree")


def unit(x):
    return x.clamp(0, 1).square()


def facts(rec):
    """Four answers to each of six slow questions, by position, 0 to 3. Where both sides have an answer, twice that of the side to move and the other one's.
    shelters: two own pawns and more on the two ranks before the king. locked: pairs of pawns head on, three and more are one. files: those without a pawn by twos, six and more are one.
    passers: a passed pawn on its fifth rank or further. queens: whether there is one. wings: a king on the files d or e, both there, both kings on one wing, or on different ones"""
    n, dev = len(rec), rec.device
    on = (rec[:, :8, None].int() >> torch.arange(8, device=dev) & 1).view(n, 64)
    codes = torch.stack((rec[:, 8:24] & 15, rec[:, 8:24] >> 4), 2).view(n, 32).long()
    code = torch.where(on.bool(), codes.gather(1, (on.cumsum(1) - 1).clamp(min=0)), 15)   # by square
    pawns = [(code == c).view(n, 8, 8) for c in (0, 6)]   # by rank and file, White's and Black's
    row, white = torch.arange(n, device=dev), (rec[:, 26] & 1).bool()
    both = lambda w, b: torch.where(white, 2 * w.long() + b.long(), 2 * b.long() + w.long())   # noqa: E731
    shelter, far, stands = [], [], []
    for side in (0, 1):   # Black's board turned round, so that both sides move up
        own, other = (p.flip(1) if side else p for p in (pawns[side], pawns[1 - side]))
        king = (code == 5 + 6 * side).int().argmax(1)
        rank, file = (7 - king // 8 if side else king // 8), king % 8
        stands.append(torch.where((file == 3) | (file == 4), 0, torch.where(file > 4, 1, 2)))   # in the middle, on the right wing, on the left one
        wide = F.pad(own.int(), (1, 1, 0, 2))
        shelter.append(sum(wide[row, rank + up, file + aside] for up in (1, 2) for aside in (0, 1, 2)) >= 2)
        near = F.pad(other.int(), (1, 1))
        near = near[:, :, :8] + near[:, :, 1:9] + near[:, :, 2:]   # the other side's pawns on a file and its neighbours
        ahead = near.flip(1).cumsum(1).flip(1) - near
        far.append((own & (ahead == 0))[:, 4:].flatten(1).any(1))
    middle = (stands[0] == 0).long() + (stands[1] == 0).long()
    return dict(wings=torch.where(middle > 0, middle - 1, torch.where(stands[0] == stands[1], 2, 3)), shelters=both(*shelter), locked=(pawns[0][:, :7] & pawns[1][:, 1:]).sum((1, 2)).clamp(max=3), files=((~(pawns[0] | pawns[1]).any(1)).sum(1) // 2).clamp(max=3),
                passers=both(*far), queens=both(*((code == c).any(1) for c in (4, 10))))


class Product(torch.autograd.Function):
    """a @ W.T in half precision. On the way back the gradient is brought to a size that half precision holds, and the sum back again"""

    @staticmethod
    def forward(ctx, a, W):
        ctx.save_for_backward(a)
        return (a @ W.to(a.dtype).T).float()

    @staticmethod
    def backward(ctx, g):
        a, = ctx.saved_tensors
        s = 4 / g.abs().max().clamp(min=1e-30)
        return None, ((g * s).to(a.dtype).T @ a).float() / s


class Stack(torch.nn.Module):
    """Forms of one shape at once. whole: each answer has numbers of its own in the second layer, too"""

    def __init__(self, names, facts, whole, more, small, draw):
        super().__init__()
        self.names, self.facts, self.K, self.whole, self.ins = names, facts, ANSWERS if facts else 1, whole and bool(facts), NUMBERS + more
        W2, b2, W3, b3, Wo, bo = (small[k].detach().float() for k in ("W2", "b2", "W3", "b3", "Wo", "bo"))
        many = len(names) * (self.K if self.whole else 1)
        rows = [W2, W2.std() * torch.randn((READOUTS, more, 2 * LANES), device=W2.device, generator=draw)] if more else [W2]
        offs = [b2, torch.full((READOUTS, more), 0.4, device=W2.device)] if more else [b2]
        self.W2, self.b2 = (torch.nn.Parameter(torch.cat(x, 1).repeat(1, many, *[1] * (x[0].dim() - 2))) for x in (rows, offs))   # [8, forms (x answers) x numbers, 2048]
        w3 = torch.zeros(READOUTS, UNITS, self.ins, device=W2.device)   # the numbers beside the network's own are not heard yet
        w3[:, :, :NUMBERS] = W3
        each = lambda x: torch.nn.Parameter(x[:, None, None].repeat(1, len(names), self.K, *[1] * (x.dim() - 1)))   # noqa: E731
        self.W3, self.b3, self.Wo, self.bo = each(w3), each(b3), each(Wo), each(bo)   # [8, forms, answers, ...]

    def forward(self, Z, b, kinds):
        """Z [m, all numbers of this stack] of positions of readout b, kinds their facts. Gives [forms, m] in centipawns"""
        m, n = len(Z), len(self.names)
        z = Z.view(m, n, -1, self.ins).transpose(0, 1)   # [forms, m, answers or 1, numbers]
        if self.K == 1:
            u = (unit(z[:, :, 0]) @ self.W3[b, :, 0].transpose(1, 2)) + self.b3[b, :, 0][:, None]
            return 300 * ((unit(u) * self.Wo[b, :, 0][:, None]).sum(2) + self.bo[b, :, 0][:, None])
        pick = torch.stack([kinds[f] for f in self.facts])   # [forms, m]
        z = z.gather(2, pick[:, :, None, None].expand(n, m, 1, self.ins))[:, :, 0] if self.whole else z[:, :, 0]
        u = (unit(z) @ self.W3[b].flatten(1, 2).transpose(1, 2)).view(n, m, self.K, UNITS).gather(2, pick[:, :, None, None].expand(n, m, 1, UNITS))[:, :, 0]
        at = torch.arange(n, device=Z.device)[:, None]
        return 300 * ((unit(u + self.b3[b][at, pick]) * self.Wo[b][at, pick]).sum(2) + self.bo[b][at, pick])


class Forms(torch.nn.Module):
    """All forms at once. The products of the second layers' weights are one for each readout"""

    def __init__(self, facts, small):
        """small: W2 [8, 8, 2048], b2 [8, 8], W3 [8, 32, 8], b3 [8, 32], Wo [8, 32], bo [8]"""
        super().__init__()
        draw = torch.Generator(small["W2"].device).manual_seed(1)
        self.stacks = torch.nn.ModuleList([Stack(["none"], (), True, 0, small, draw), Stack(["sixteen"], (), True, 8, small, draw),
                                           Stack(list(facts), facts, True, 0, small, draw), Stack([f + "-tail" for f in facts], facts, False, 0, small, draw)])
        self.names = [name for s in self.stacks for name in s.names]

    def forward(self, lanes_of, cuts, kinds, exact=False):
        """lanes_of(s, e): the roots of the 2,048 lanes of these positions as bytes, the positions in the order of their readouts, which begin at cuts. kinds: facts() in that order. Gives
        [forms, positions] in centipawns"""
        out, sizes = [], [s.W2.shape[1] for s in self.stacks]
        for b in range(READOUTS):
            s, e = cuts[b], cuts[b + 1]
            if s == e:
                continue
            a = (lanes_of(s, e).to(torch.float32 if exact else torch.half) * (1 / 255)).square_()   # the trainer's own lanes lie between these steps, so a value moves by some 4 centipawns, for every form alike
            W, off = torch.cat([x.W2[b] for x in self.stacks]), torch.cat([x.b2[b] for x in self.stacks])
            Z = (a @ W.T if exact else Product.apply(a, W)) + off
            mine = {k: v[s:e] for k, v in kinds.items()}
            out.append(torch.cat([x(z, b, mine) for x, z in zip(self.stacks, Z.split(sizes, 1))]))
        return torch.cat(out, 1)


@torch.no_grad()
def lanes(S, rec):
    """What the second layer reads of these positions, in the order of their readouts: a function of two places in that order that gives the roots' bytes, that order, where each readout's positions
    begin, and facts() in that order"""
    n = len(rec)
    slot = S.forward(rec, torch.ones(n, device=rec.device))[1].view_slot.long()
    white, bucket = (rec[:, 26] & 1).bool(), (rec[:, 27].long() - 1) >> 2
    order = torch.argsort(bucket, stable=True)
    us, them = torch.where(white, slot[:n], slot[n:])[order], torch.where(white, slot[n:], slot[:n])[order]
    root = S.board.roots()
    return (lambda s, e: torch.cat((root[us[s:e]], root[them[s:e]]), 1)), order, [0, *torch.bincount(bucket, minlength=READOUTS).cumsum(0).tolist()], {k: v[order] for k, v in facts(rec).items()}


@torch.no_grad()
def values(S, forms, rec):
    """Every form's values [forms, positions] in the records' own order. All rows are added up one by one, as Step.values() has it"""
    b, out = S.board, torch.empty((len(forms.names), len(rec)), device=rec.device)
    kept, b.sets, b.dplace = (b.sets, b.dplace), torch.zeros_like(b.sets), torch.zeros_like(b.dplace)
    for i in range(0, len(rec), S.N):
        of, order, cuts, kinds = lanes(S, rec[i:i + S.N])
        out[:, i + order] = forms(of, cuts, kinds, exact=True)
    b.sets, b.dplace = kept
    return out


def tell(S, forms, ours, step):
    """The calm rulers of every form, in percent over "none" """
    import heldout
    got = {name: ([], []) for name in forms.names}
    for tag in CALM:
        for name, v in zip(forms.names, values(S, forms, ours[tag])):
            each = []
            got[name][0].append(heldout.ruler(ours[tag], v, each))
            got[name][1].append(each)
    base = got[forms.names[0]]
    for name, (kinds, phases) in got.items():
        over = [100 * (x - y) for x, y in zip(kinds, base[0])]
        men = [100 * sum(p[k] - q[k] for p, q in zip(phases, base[1])) / len(CALM) for k in range(3)]
        print(f"[HEADS step {step:,}] {name:13} {sum(kinds) / len(CALM):.4f} | over {forms.names[0]} {sum(over) / len(CALM):+.2f} percent | " + " ".join(f"{tag} {x:+.2f}" for tag, x in zip(CALM, over))
              + " | 26 men and more, 13 to 25, fewer " + " ".join(f"{x:+.2f}" for x in men), flush=True)


def main():
    import train
    a = argparse.ArgumentParser()
    a.add_argument("run")
    a.add_argument("--data", required=True)
    a.add_argument("--minutes", type=float, default=40)
    a.add_argument("--rate", type=float, default=4.4e-4)
    a.add_argument("--facts", default=",".join(FACTS))
    a = a.parse_args()
    run = {**train.read_run(train.file_of(a.run)), "engine": False}   # the sums in fp32, as a run has them that is not a finishing one
    job, other = train.Job(run, a.data, tempfile.mkdtemp(), a.minutes), train.before(run)
    if not other or not other[1]:
        raise SystemExit(f"the network that {a.run} begins with is not there")
    job.start_feeding(0)
    job.begin(0, other)
    S = job.S
    S.at_last, S.board.push, S.board.margin = True, 0.0, -1e9   # the file's windows, and no lane has a mark in the place of its number
    forms, few = Forms(tuple(a.facts.split(",")), S.tail.state()), job.ours["tree"][:S.N]
    off = (values(S, forms, few) - S.values(few)).abs()
    print(f"[HEADS] the distance from the trainer's values at the start: {float(off.mean()):.2f} centipawns in the mean, {float(off.max()):.1f} at most. Two forms are {float((off - off[0]).abs().max()):.3f} apart at most", flush=True)
    if float(off.mean(1).max()) > 8:
        raise SystemExit("HEADS FAIL: a form does not begin as the network")
    job.feeding.join()
    if job.dead:
        raise RuntimeError(f"the feeder does not start: {job.dead}") from job.dead
    job.rings.fill_up(run["fill"], say=train.say)
    each = job.weigh()
    heavy = [k for k, _ in forms.named_parameters() if k.rsplit(".", 1)[-1] in ("W2", "W3", "Wo")]
    opt = torch.optim.AdamW([dict(params=[p for k, p in forms.named_parameters() if k in heavy], weight_decay=run["decay"]), dict(params=[p for k, p in forms.named_parameters() if k not in heavy], weight_decay=0.0)],
                            lr=a.rate, betas=(0.9, 0.999), eps=1e-8, amsgrad=True, fused=True)
    tell(S, forms, job.ours, 0)
    begun, told, step = time.time(), time.time(), 0
    while (part := (time.time() - begun) / (60 * a.minutes)) < 1:
        job.rings.take_in()
        rec = job.rings.batch()
        w = rec[:, 28:32].contiguous().view(torch.float32).view(-1) * each * ((rec[:, 26] & 6) == 0)
        t = rec[:, 24:26].contiguous().view(torch.int16).view(-1).float().clamp(-1500, 1500)
        of, order, cuts, kinds = lanes(S, rec)
        w, want = (w / w.sum())[order], torch.sigmoid(t / 400)[order]
        for g in opt.param_groups:
            g["lr"] = a.rate * 0.5 * (1 + math.cos(math.pi * part)) * min(1.0, (step + 1) / 200)
        opt.zero_grad(set_to_none=True)
        loss = ((torch.sigmoid(forms(of, cuts, kinds) / 400) - want).abs() ** 3 * w).sum(1)
        loss.sum().backward()
        opt.step()
        step += 1
        if step in (20, 100, 1000):
            print(f"[HEADS] {step / (time.time() - begun):.1f} steps a second, {torch.cuda.max_memory_allocated() / 1e9:.1f} GB of the card at most, losses {float(loss.min()):.6f} to {float(loss.max()):.6f}", flush=True)
        if time.time() - told > 60 * a.minutes / 4:
            tell(S, forms, job.ours, step)
            told = time.time()
    tell(S, forms, job.ours, step)
    print(f"[HEADS] OVER after {step:,} steps and {step * S.N / 1e9:.2f} billion positions", flush=True)
    job.close()
    os._exit(0)


if __name__ == "__main__":
    main()
