"""Forms of the small layers side by side, on a finished network whose tables stand still.

    python t4/heads.py RUN --data FOLDER [--minutes M] [--forms NAME,NAME]        RUN: a finishing run's file. Its start is the network, and its mix is what the forms learn from

Every form begins with the network's own small layers and says what they say. All of them learn from the same batches under the run's loss, so what a form takes off the calm rulers beyond "none"
is what it adds. The lanes come from the trainer's kernels, all behind them is plain PyTorch. In a whole run the lanes would move toward a form, so this is the least that it is worth.

FORMS: sides 2, the third layer also reads clamp(-z, 0, 1) squared of the second one's numbers z (Shang and others 2016). units, how many the third layer has. more and lanes, so many further numbers
out of the first lanes of both sides. kind, a slow fact that has four answers and a readout for each of them, see facts(). "sixteen" and "queens" are rulers, the first for the price of a wider
second layer, the second for what Stockfish chooses its readouts by."""
import argparse
import math
import os
import sys
import tempfile
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

FORMS = {"none": {}, "sides": dict(sides=2), "wide": dict(units=64), "near": dict(more=8, lanes=256), "sixteen": dict(more=8, lanes=1024),
         "shelters": dict(kind="shelters"), "locked": dict(kind="locked"), "files": dict(kind="files"), "passers": dict(kind="passers"), "queens": dict(kind="queens")}
READOUTS, NUMBERS, UNITS, LANES = 8, 8, 32, 1024
CALM = ("off", "own", "tree")


def unit(x):
    return x.clamp(0, 1).square()


def facts(rec):
    """Four answers to each of five slow questions, by position, 0 to 3. Where both sides have an answer, twice that of the side to move and the other one's.
    shelters: two own pawns and more on the two ranks before the king. locked: pairs of pawns head on, three and more are one. files: those without a pawn by twos, six and more are one.
    passers: a passed pawn on its fifth rank or further. queens: whether there is one"""
    n, dev = len(rec), rec.device
    on = (rec[:, :8, None].int() >> torch.arange(8, device=dev) & 1).view(n, 64)
    codes = torch.stack((rec[:, 8:24] & 15, rec[:, 8:24] >> 4), 2).view(n, 32).long()
    code = torch.where(on.bool(), codes.gather(1, (on.cumsum(1) - 1).clamp(min=0)), 15)   # by square
    pawns = [(code == c).view(n, 8, 8) for c in (0, 6)]   # by rank and file, White's and Black's
    row, white = torch.arange(n, device=dev), (rec[:, 26] & 1).bool()
    both = lambda w, b: torch.where(white, 2 * w.long() + b.long(), 2 * b.long() + w.long())   # noqa: E731
    shelter, far = [], []
    for side in (0, 1):   # Black's board turned round, so that both sides move up
        own, other = (p.flip(1) if side else p for p in (pawns[side], pawns[1 - side]))
        king = (code == 5 + 6 * side).int().argmax(1)
        rank, file = (7 - king // 8 if side else king // 8), king % 8
        wide = F.pad(own.int(), (1, 1, 0, 2))
        shelter.append(sum(wide[row, rank + up, file + aside] for up in (1, 2) for aside in (0, 1, 2)) >= 2)
        near = F.pad(other.int(), (1, 1))
        near = near[:, :, :8] + near[:, :, 1:9] + near[:, :, 2:]   # the other side's pawns on a file and its neighbours
        ahead = near.flip(1).cumsum(1).flip(1) - near
        far.append((own & (ahead == 0))[:, 4:].flatten(1).any(1))
    return dict(shelters=both(*shelter), locked=(pawns[0][:, :7] & pawns[1][:, 1:]).sum((1, 2)).clamp(max=3), files=((~(pawns[0] | pawns[1]).any(1)).sum(1) // 2).clamp(max=3),
                passers=both(*far), queens=both(*((code == c).any(1) for c in (4, 10))))


class Forms(torch.nn.Module):
    """All forms at once. The products of the second layer's weights are one for each number of men, which is most of the work"""

    def __init__(self, names, small):
        """small: W2 [8, 8, 2048], b2 [8, 8], W3 [8, 32, 8], b3 [8, 32], Wo [8, 32], bo [8]"""
        super().__init__()
        W2, b2, W3, b3, Wo, bo = (small[k].detach().float() for k in ("W2", "b2", "W3", "b3", "Wo", "bo"))
        draw = torch.Generator(W2.device).manual_seed(1)
        like = lambda x, *shape: x.std() * torch.randn(shape, device=W2.device, generator=draw)   # noqa: E731
        self.names, rows, offs, self.at, self.small, mask, at = names, [], [], {}, torch.nn.ModuleDict(), [], 0
        for name in names:
            f = FORMS[name]
            kinds, more, units, sides = 4 if "kind" in f else 1, f.get("more", 0), f.get("units", UNITS), f.get("sides", 1)
            rows += [W2] * kinds
            offs += [b2] * kinds
            mask += [torch.ones(NUMBERS * kinds, 2 * LANES, device=W2.device)]
            if more:
                some = torch.zeros(more, 2, LANES, device=W2.device)
                some[:, :, :f["lanes"]] = 1
                mask += [some.view(more, -1)]
                rows += [like(W2, READOUTS, more, 2 * LANES) * mask[-1]]
                offs += [torch.full((READOUTS, more), 0.4, device=W2.device)]
            self.at[name] = (at, NUMBERS * kinds + more, kinds)
            at += NUMBERS * kinds + more
            w3 = torch.zeros(READOUTS, units, (NUMBERS + more) * sides, device=W2.device)   # what a form has beside the network's own numbers is not heard yet
            w3[:, :UNITS, :NUMBERS] = W3
            if units > UNITS:
                w3[:, UNITS:, :NUMBERS] = like(W3, READOUTS, units - UNITS, NUMBERS)
            wide = lambda x, fill: torch.cat((x, x.new_full((READOUTS, units - UNITS), fill)), 1)   # noqa: E731
            p = dict(W3=w3, b3=wide(b3, 0.3), Wo=wide(Wo, 0.0), bo=bo)
            self.small[name] = torch.nn.ParameterDict({k: torch.nn.Parameter(v.unsqueeze(1).repeat(1, kinds, *[1] * (v.dim() - 1))) for k, v in p.items()})
        self.W2, self.b2, self.mask = torch.nn.Parameter(torch.cat(rows, 1)), torch.nn.Parameter(torch.cat(offs, 1)), torch.cat(mask)

    def forward(self, a, cuts, kinds):
        """a [n, 2048]: the activations of the side to move, then of the other one, the positions in the order of their readouts, which begin at cuts. kinds: facts() in that order. Gives name to
        values in centipawns"""
        out = {name: [] for name in self.names}
        for b in range(READOUTS):
            s, e = cuts[b], cuts[b + 1]
            if s == e:
                continue
            Z = a[s:e] @ self.W2[b].T + self.b2[b]
            for name in self.names:
                f, (at, many, K), P = FORMS[name], self.at[name], self.small[name]
                z, pick = Z[:, at:at + many], 0
                if K > 1:
                    pick = kinds[f["kind"]][s:e]
                    z = z.view(-1, K, NUMBERS).gather(1, pick.view(-1, 1, 1).expand(-1, 1, NUMBERS))[:, 0]
                y = torch.cat((unit(z), unit(-z)), 1) if f.get("sides") == 2 else unit(z)
                if K > 1:
                    u = (y @ P["W3"][b].flatten(0, 1).T).view(len(y), K, -1)
                    u = unit(u.gather(1, pick.view(-1, 1, 1).expand(-1, 1, u.shape[2]))[:, 0] + P["b3"][b][pick])
                    out[name].append((u * P["Wo"][b][pick]).sum(1) + P["bo"][b][pick])
                else:
                    out[name].append(unit(y @ P["W3"][b, 0].T + P["b3"][b, 0]) @ P["Wo"][b, 0] + P["bo"][b, 0])
        return {name: 300 * torch.cat(v) for name, v in out.items()}


@torch.no_grad()
def lanes(S, rec):
    """What the second layer reads of these positions, [n, 2048], in the order of their readouts, that order, where each readout's positions begin, and facts() in that order"""
    n = len(rec)
    slot = S.forward(rec, torch.ones(n, device=rec.device))[1].view_slot.long()
    white, bucket = (rec[:, 26] & 1).bool(), (rec[:, 27].long() - 1) >> 2
    order = torch.argsort(bucket, stable=True)
    us, them = torch.where(white, slot[:n], slot[n:])[order], torch.where(white, slot[n:], slot[:n])[order]
    root = S.board.roots()
    if S.bytes:   # whole steps of the lanes, but that the first one and the last one before the limit have moved aside for the marks: turned() in board.h
        root = root.masked_fill(root == 5, 3).masked_fill_(root == 250, 252)
        a = torch.cat((root[us], root[them]), 1).float().mul_(S.bytes["one"] / 255).round_().div_(S.bytes["one"]).square_()
    else:
        a = torch.cat((root[us], root[them]), 1).float().div_(255).square_()
    return a, order, [0, *torch.bincount(bucket, minlength=READOUTS).cumsum(0).tolist()], {k: v[order] for k, v in facts(rec).items()}


@torch.no_grad()
def values(S, forms, rec):
    """Every form's values, in the records' own order. All rows are added up one by one, as Step.values() has it"""
    b, out = S.board, {name: torch.empty(len(rec), device=rec.device) for name in forms.names}
    kept, b.sets, b.dplace = (b.sets, b.dplace), torch.zeros_like(b.sets), torch.zeros_like(b.dplace)
    for i in range(0, len(rec), S.N):
        a, order, cuts, kinds = lanes(S, rec[i:i + S.N])
        for name, v in forms(a, cuts, kinds).items():
            out[name][i + order] = v
    b.sets, b.dplace = kept
    return out


def tell(S, forms, ours, step):
    """The calm rulers of every form, in percent over "none" """
    import heldout
    got = {name: ([], []) for name in forms.names}
    for tag in CALM:
        for name, v in values(S, forms, ours[tag]).items():
            each = []
            got[name][0].append(heldout.ruler(ours[tag], v, each))
            got[name][1].append(each)
    base = got[forms.names[0]]
    for name, (kinds, phases) in got.items():
        over = [100 * (x - y) for x, y in zip(kinds, base[0])]
        men = [100 * sum(p[k] - q[k] for p, q in zip(phases, base[1])) / len(CALM) for k in range(3)]
        print(f"[HEADS step {step:,}] {name:9} {sum(kinds) / len(CALM):.4f} | over {forms.names[0]} {sum(over) / len(CALM):+.2f} percent | " + " ".join(f"{tag} {x:+.2f}" for tag, x in zip(CALM, over))
              + " | 26 men and more, 13 to 25, fewer " + " ".join(f"{x:+.2f}" for x in men), flush=True)


def main():
    import train
    a = argparse.ArgumentParser()
    a.add_argument("run")
    a.add_argument("--data", required=True)
    a.add_argument("--minutes", type=float, default=40)
    a.add_argument("--rate", type=float, default=4.4e-4)
    a.add_argument("--forms", default=",".join(FORMS))
    a = a.parse_args()
    run = {**train.read_run(train.file_of(a.run)), "engine": False}   # the sums in fp32, as a run has them that is not a finishing one
    job, other = train.Job(run, a.data, tempfile.mkdtemp(), a.minutes), train.before(run)
    if not other or not other[1]:
        raise SystemExit(f"the network that {a.run} begins with is not there")
    job.start_feeding(0)
    job.begin(0, other)
    S = job.S
    S.at_last, S.board.push, S.board.margin = True, 0.0, -1e9   # the file's windows, and no lane has a mark in the place of its number
    forms, few = Forms(a.forms.split(","), S.tail.state()), job.ours["tree"][:S.N]
    mine = S.values(few)
    off = {name: (v - mine).abs() for name, v in values(S, forms, few).items()}
    print("[HEADS] the distance from the trainer's values at the start, in centipawns, the mean and the largest: " + ", ".join(f"{k} {float(x.mean()):.3f} {float(x.max()):.1f}" for k, x in off.items()), flush=True)
    if max(float((x / (1 + mine.abs() / 400)).max()) for x in off.values()) > 2:
        raise SystemExit("HEADS FAIL: a form does not begin as the network")
    job.feeding.join()
    if job.dead:
        raise RuntimeError(f"the feeder does not start: {job.dead}") from job.dead
    job.rings.fill_up(run["fill"], say=train.say)
    each = job.weigh()
    weights = [p for k, p in forms.named_parameters() if k.rsplit(".", 1)[-1] in ("W2", "W3", "Wo")]
    others = [p for k, p in forms.named_parameters() if k.rsplit(".", 1)[-1] not in ("W2", "W3", "Wo")]
    opt = torch.optim.AdamW([dict(params=weights, weight_decay=run["decay"]), dict(params=others, weight_decay=0.0)], lr=a.rate, betas=(0.9, 0.999), eps=1e-8, amsgrad=True, fused=True)
    tell(S, forms, job.ours, 0)
    begun, told, step = time.time(), time.time(), 0
    while (part := (time.time() - begun) / (60 * a.minutes)) < 1:
        job.rings.take_in()
        rec = job.rings.batch()
        w = rec[:, 28:32].contiguous().view(torch.float32).view(-1) * each * ((rec[:, 26] & 6) == 0)
        t = rec[:, 24:26].contiguous().view(torch.int16).view(-1).float().clamp(-1500, 1500)
        x, order, cuts, kinds = lanes(S, rec)
        w, want = (w / w.sum())[order], torch.sigmoid(t / 400)[order]
        for g in opt.param_groups:
            g["lr"] = a.rate * 0.5 * (1 + math.cos(math.pi * part)) * min(1.0, (step + 1) / 200)
        opt.zero_grad(set_to_none=True)
        sum(((torch.sigmoid(v / 400) - want).abs() ** 3 * w).sum() for v in forms(x, cuts, kinds).values()).backward()
        forms.W2.grad.mul_(forms.mask)
        opt.step()
        step += 1
        if step in (100, 1000):
            print(f"[HEADS] {step / (time.time() - begun):.1f} steps a second, {torch.cuda.max_memory_allocated() / 1e9:.1f} GB of the card at most", flush=True)
        if time.time() - told > 60 * a.minutes / 4:
            tell(S, forms, job.ours, step)
            told = time.time()
    tell(S, forms, job.ours, step)
    print(f"[HEADS] OVER after {step:,} steps and {step * S.N / 1e9:.2f} billion positions", flush=True)
    job.close()
    os._exit(0)


if __name__ == "__main__":
    main()
