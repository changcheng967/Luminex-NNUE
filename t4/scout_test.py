"""How well a tiny network that knows the label foretells how hard a position will pull on the big one. If it does, a step can let it sort out which positions deserve a look by the whole network, and pick()
in step.py takes out of those the ones that go back. A small model that learns beside the big one which examples deserve work is known: Katharopoulos and Fleuret 2017, Coleman and others 2020.
    [NET=V75] python t4/scout_test.py FOLDER MINUTES [LANES ...]        the folder with the held-out sets. The big network is the end of the run NET, which stands still
Each scout has 768 inputs for a view, man by square, LANES lanes, 32 numbers and one answer s. A step whose chances go with s has the noise E[g2 / s] E[s], so g2 / s + s is what it learns to make small
(Neyman 1934). At the end each goes into the store as scout-LANES. Every minute, on fresh batches: how s goes with the true pull, and how fast a step would learn that draws c batches for each of the k that the whole network looks at, one of which goes back"""
import math
import os
import sys
import tempfile
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
FULL, BACK, REST, PLAIN = 19.2, 35.4, 7.0, 53.0   # milliseconds for 131,072 positions as the card has them: a look, lists and way back, what every step has beside them, a plain step


def sides(rec):
    """Every position's men by square as the side to move sees them, and as the other one does: two tables [n, 768] of noughts and ones. Then what else a scout is told"""
    n, occ, dev = rec.shape[0], rec[:, :8].contiguous().view(torch.int64), rec.device
    here = (occ >> torch.arange(64, device=dev)) & 1
    j = (here.cumsum(1) - 1).clamp(min=0)
    code = (rec[:, 8:24].gather(1, j >> 1).long() >> (4 * (j & 1))) & 15
    white, square = (rec[:, 26:27] & 1).long(), torch.arange(64, device=dev).expand(n, 64)
    own, square = (code < 6).long() == white, torch.where(white > 0, square, square ^ 56)
    tables = []
    for mine, s in ((own, square), (~own, square ^ 56)):
        x = torch.zeros((n, 769), device=dev)
        x.scatter_(1, torch.where(here > 0, (code % 6 + 6 * (~mine).long()) * 64 + s, 768), 1.0)
        tables.append(x[:, :768])
    label, men = torch.tanh(rec[:, 24:26].contiguous().view(torch.int16).view(-1, 1).float() / 800), rec[:, 27:28].float()
    knots = torch.linspace(0, 1, 9, device=dev)
    flags = (rec[:, 26:27].long() >> torch.arange(1, 4, device=dev)) & 1
    more = torch.cat((label, label.abs(), label ** 2, men / 32, (1 - (label.abs() - knots).abs() * 8).clamp(min=0), flags.float(), (torch.arange(8, device=dev) == (men.long() - 1) >> 2).float()), 1)
    return tables, more


class Scout(torch.nn.Module):
    def __init__(self, lanes, more):
        super().__init__()
        self.rows, self.low = torch.nn.Linear(768, lanes), torch.nn.Linear(2 * lanes + more, 32)
        self.out = torch.nn.Linear(32, 1)
        torch.nn.init.normal_(self.rows.weight, 0, 0.1)
        torch.nn.init.zeros_(self.out.weight)

    def forward(self, tables, more, about):
        x = torch.cat([self.rows(t).clamp(0, 1) for t in tables] + [more], 1)
        return about * self.out(torch.relu(self.low(x)))[:, 0].clamp(-7, 7).exp()


def limit(f, want):
    """The t with f(t) = want, f falling"""
    low, high = -40.0, 40.0
    for _ in range(50):
        mid = (low + high) / 2
        low, high = (mid, high) if float(f(math.exp(mid))) > want else (low, mid)
    return math.exp((low + high) / 2)


def worth(g, q, c, k):
    """Plain batches that one of k looked at is worth, which were drawn out of c times as many by the chances q"""
    first = torch.ones_like(g) if c == 1 else (q / limit(lambda t: (q / t).clamp(max=1).mean(), 1 / c)).clamp(max=1)
    w = g / first
    t = limit(lambda t: (first * (w / t).clamp(max=1)).sum() / first.sum(), 1 / k) if k > 1 else 0.0
    return c * k * float(g.square().mean() / torch.maximum(g.square() / first, t * g).mean())


def main():
    import net as files
    import store
    from train import Job, read_run, say
    work, run, minutes = tempfile.mkdtemp(), read_run("t4/runs/V83.json"), float(sys.argv[2])
    job = Job(run, sys.argv[1], work, None)
    job.start_feeding(0)
    name = os.environ.get("NET", "V75")
    job.net = files.read(store.get(f"{name}-net", store.steps(f"{name}-net")[0][0], f"{name}.nnue", os.path.join(work, f"{name}.nnue")))
    job.feeding.join()
    if job.dead:
        raise job.dead
    job.rings.fill_up(0.25, say=say)
    job.S = S = job.new_step(0)
    each = job.weigh()

    def batch():
        job.rings.take_in()
        rec = job.rings.batch()
        weight = rec[:, 28:32].contiguous().view(torch.float32).view(-1) * each
        g = S.forward(rec, weight)[2][0].norm(dim=1)
        about = weight * ((rec[:, 26] & 6) == 0)
        return rec, g / g.square().mean().sqrt(), about / about.mean() + 0.05

    torch.manual_seed(1)
    scouts = [Scout(int(x), sides(batch()[0])[1].shape[1]).cuda() for x in (sys.argv[3:] or ("64", "128", "256"))]
    opt = torch.optim.Adam([p for s in scouts for p in s.parameters()], 3e-3)
    begun, told, steps = time.time(), 0, 0
    while True:
        gone = (time.time() - begun) / 60
        if gone >= min(told + 1, minutes):
            told += 1
            with torch.no_grad():
                sets = [batch() for _ in range(4)]
                g, full = torch.cat([x[1] for x in sets]), worth(torch.cat([x[1] for x in sets]), None, 1, 4)
                say(f"[SCOUT] after {steps:,} steps: E[g2] / E[g]2 {float(g.square().mean() / g.mean() ** 2):.1f}, four full looks are worth {full:.2f} batches, {full / (4 * FULL + BACK + REST) * PLAIN:.2f} times a plain step's pace")
                for s in scouts:
                    q = torch.cat([s(*sides(rec), about) for rec, _, about in sets])
                    here, text, ways = g > 0, [], {(c, k): worth(g, q, c, k) for c in (2, 3, 4, 6) for k in (1, 2, 3, 4, 5)}
                    for cost in (0.8, 1.2):
                        best = max((x / (cost * c * k + FULL * k + BACK + REST) * PLAIN, c, k) for (c, k), x in ways.items())
                        text.append(f"{best[0]:.2f} at {cost} ms a batch ({best[1]} x {best[2]})")
                    alone = float(g.square().mean() / ((g.square() / q).mean() * q.mean()))
                    say("[SCOUT]   worth of c x k: " + ", ".join(f"{c} x {k} {x:.2f}" for (c, k), x in ways.items() if k > 1))
                    say(f"[SCOUT]   {s.rows.out_features} lanes: goes with the pull {float(torch.corrcoef(torch.stack((q[here].log(), g[here].log())))[0, 1]):.2f}, alone {alone:.2f}, pace " + ", ".join(text))
            if gone >= minutes:
                break
        for group in opt.param_groups:
            group["lr"] = 3e-3 * 0.5 * (1 + math.cos(math.pi * min(1.0, gone / minutes))) + 1e-5
        with torch.no_grad():
            rec, g, about = batch()
            tables, more = sides(rec)
        loss = 0.0
        for s in scouts:
            q = s(tables, more, about)
            loss = loss + (g.square() / q).clamp(max=300).mean() + q.mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        steps += 1
    for s in scouts:
        name, path = f"scout-{s.rows.out_features}", os.path.join(work, "scout.npz")
        np.savez(path, **{k: v.detach().cpu().numpy() for k, v in s.state_dict().items()})
        if store.TOKEN:
            store.put(name, steps, "scout.npz", path)
    say("[SCOUT] OVER")
    job.close()
    sys.stdout.flush()
    os._exit(0)   # threads may still sit in the feeder


if __name__ == "__main__":
    main()
