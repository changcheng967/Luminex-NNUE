"""How much of a network's error could knowledge of slow facts take away? Pawns, kings and the number of men change rarely on the way through a search, so an engine can keep what it knows of them
and use a function of any depth there for next to nothing. This asks for the ceiling before anybody builds it.

    python t4/slow.py RUN --data FOLDER [--minutes M]        a finished run whose file stays as it is. FOLDER holds the two held-out sets

Plain networks of three layers see the slow facts of a position alone, and the value that the finished network gives it, and learn what has to be added to that value. They read the batches that
the run would read, under its loss. Five of them learn side by side: one that sees the value and the number of men alone, which only bends the values, one with the pawns, one with the pawns and the kings, one with
the men of each kind as well. The last one sees every man's square, which is no slow fact but says what such a model finds at all. What each takes off the two held-out losses beyond the
first one is the ceiling for its facts."""
import argparse
import json
import math
import os
import sys
import tempfile
import time

import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import heldout   # noqa: E402
import net as files   # noqa: E402
import store   # noqa: E402

FACTS = ("value and men", "and pawns", "and kings", "and the men of each kind", "and where all stand")
OVER = 0.9685   # the size of a finished file's values over that of the run which made it


def planes(rec):
    """The board of each record as its mover sees it: [n, 64] with 0 for an empty square, 1 to 6 for the mover's P N B R Q K, 7 to 12 for the other side's. The mover's first rank comes first"""
    bits = (rec[:, :8, None] >> torch.arange(8, device=rec.device, dtype=torch.uint8) & 1).view(-1, 64).bool()
    codes = torch.stack((rec[:, 8:24] & 15, rec[:, 8:24] >> 4), 2).view(-1, 32).long()   # a man for each occupied square, in the order of the squares
    man = codes.gather(1, (bits.long().cumsum(1) - 1).clamp(min=0)) + 1
    board = torch.where(bits, man, torch.zeros_like(man))
    black = (rec[:, 26] & 1) == 0
    turned = board.view(-1, 8, 8).flip(1).reshape(-1, 64)
    turned = torch.where(turned > 6, turned - 6, torch.where(turned > 0, turned + 6, turned))
    return torch.where(black[:, None], turned, board)


def facts(rec, value):
    """The numbers that the five models see, [n, 1032]: the value and the men, then the pawns, the kings, the men of each kind, every man's square"""
    b = planes(rec)
    men = rec[:, 27].float()
    first = torch.cat((value[:, None] / 400, torch.tanh(value[:, None] / 400), torch.stack([(men - k).clamp(0, 4) / 4 for k in range(2, 32, 4)], 1)), 1)
    pawns = torch.cat((b[:, 8:56] == 1, b[:, 8:56] == 7), 1).float()
    kings = torch.cat((b == 6, b == 12), 1).float()
    light = (torch.arange(64, device=rec.device) // 8 + torch.arange(64, device=rec.device)) % 2 == 1
    many = [(b == k).sum(1) for k in (2, 4, 5, 8, 10, 11)] + [((b == k) & (light == on)).sum(1) for k in (3, 9) for on in (True, False)]
    kinds = torch.cat([torch.stack([m > j for j in range(3)], 1) for m in many], 1).float()
    every = torch.stack([b == k for k in range(1, 13)], 1).flatten(1).float()
    return torch.cat((first, pawns, kings, kinds, every), 1), (10, 106, 234, 264, 1032)


class Model(nn.Module):
    def __init__(self, inputs, wide=1536):
        super().__init__()
        self.inputs = inputs
        self.net = nn.Sequential(nn.Linear(inputs, wide), nn.ReLU(), nn.Linear(wide, 384), nn.ReLU(), nn.Linear(384, 64), nn.ReLU(), nn.Linear(64, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):   # what is added to the value, in units of 400 centipawns
        return self.net(x[:, :self.inputs])[:, 0]


def cube(value, more, label, weight):
    return ((torch.sigmoid(value / 400 + more) - torch.sigmoid(label / 400)).abs() ** 3 * weight).sum() / weight.sum()


@torch.no_grad()
def tell(models, sets, values, step):
    for tag, rec in sets.items():
        t, kind = heldout.labels(rec)
        q, v = kind == 0, values[tag]
        x = facts(rec, v)[0]
        base = [((torch.sigmoid(v / 400) - torch.sigmoid(t / 400)).abs()[q].double() ** p).mean() for p in (3, 2)]
        out = []
        for name, m in zip(FACTS, models):
            m.eval()
            more = torch.cat([m(a).float() for a in x.split(65536)])
            m.train()
            got = [((torch.sigmoid(v / 400 + more) - torch.sigmoid(t / 400)).abs()[q].double() ** p).mean() for p in (3, 2)]
            out.append(f"{name} {100 * float(got[0] / base[0] - 1):+.2f} and {100 * float(got[1] / base[1] - 1):+.2f}")
        print(f"[slow] {tag} after {step:,} steps, percent of the cubes and of the squares: " + " | ".join(out), flush=True)


def main():
    from feed import Feed
    from rings import Rings
    from step import Step
    a = argparse.ArgumentParser()
    a.add_argument("run")
    a.add_argument("--data", required=True)
    a.add_argument("--minutes", type=float, default=30)
    a = a.parse_args()
    work, n = tempfile.mkdtemp(), 131072
    over = [s for s, _ in store.steps(a.run + "-net")]
    net = files.scale(files.read(store.get(a.run + "-net", over[0], a.run + ".nnue", os.path.join(work, "net"))), 1 / OVER)
    S = Step(net, n)
    sets = heldout.load(a.data)
    values = {tag: S.values(rec).float() for tag, rec in sets.items()}
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", "V2.json"), encoding="utf-8") as f:
        sources = json.load(f)["sources"]
    many = {k: round(s["rows"] * n) for k, s in sources.items() if "rows" in s}
    many = {"games": n - sum(many.values()), **many}
    ring = {k: min(s["ring"], 16_000_000) for k, s in sources.items()}
    feed = Feed(seed=5, folder=work, ring=ring)
    rings = Rings(feed.fill, {k: (many[k], ring[k], 1) for k in many}, 5)
    rings.fill_up(0.25, say=lambda x: print(x, flush=True))
    part = {"games": 1 - sum(s.get("weight", 0) for s in sources.values()), **{k: s["weight"] for k, s in sources.items() if "weight" in s}}
    each = torch.cat([torch.full((many[k],), part[k] * n / many[k] * feed.share(k), device="cuda") for k in many])
    models = [Model(k).cuda() for k in facts(sets["TREE"][:8], values["TREE"][:8])[1]]
    opt, scaler = torch.optim.AdamW([p for m in models for p in m.parameters()], lr=1e-3, weight_decay=1e-3, fused=True), torch.amp.GradScaler()
    begun, step, last = time.time(), 0, 0.0
    S.choose(sets["TREE"][:n])
    print(f"[slow] {a.run}'s file, {sum(p.numel() for m in models for p in m.parameters()) / 1e6:.1f} million weights in five models", flush=True)
    while time.time() - begun < 60 * a.minutes:
        rings.take_in()
        rec = rings.batch()
        weight = rec[:, 28:32].contiguous().view(torch.float32).view(-1) * each * ((rec[:, 26] & 6) == 0)
        with torch.no_grad():
            value = S.forward(rec, weight)[2][1].float()
            x, label = facts(rec, value)[0], heldout.labels(rec)[0]
        for g in opt.param_groups:
            g["lr"] = 1e-3 * 0.5 * (1 + math.cos(math.pi * min(1.0, (time.time() - begun) / (60 * a.minutes)))) * min(1.0, (step + 1) / 200)
        with torch.autocast("cuda", dtype=torch.half):
            more = [m(x) for m in models]
        loss = sum(cube(value, y.float(), label, weight) for y in more)
        opt.zero_grad(set_to_none=True)
        scaler.scale(1e3 * loss).backward()
        scaler.step(opt)
        scaler.update()
        step += 1
        if step == 50:
            print(f"[slow] {50 / (time.time() - begun):.1f} steps a second at first", flush=True)
        if time.time() - last > 240:
            tell(models, sets, values, step)
            last = time.time()
    tell(models, sets, values, step)
    print(f"[slow] OVER: {step:,} steps in {(time.time() - begun) / 60:.0f} minutes", flush=True)
    rings.close()
    feed.close()


if __name__ == "__main__":
    main()
