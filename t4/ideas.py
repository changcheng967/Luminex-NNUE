"""What a new kind of row would add to a finished network, before anybody writes a kernel for it.

    python t4/ideas.py RUN --data FOLDER [--minutes M] [--ideas NAME,NAME]        a finishing run's file. FOLDER holds the two held-out sets

The network's tables stand still. Each idea gets a table of its own that begins at nought and is added to some of the lanes that are there, and a copy of the small layers. All ideas learn side
by side from the same batches, those that a run would read, under its loss. "none" has the small layers alone, so what an idea takes off the held-out losses beyond that one is what its rows know and the
network does not. The rest of the network cannot move toward the new rows here, so a whole run would find more. The arithmetic is plain PyTorch's, six batches of 32,768 a second.

IDEAS: the rows' number, the lanes that they are added to, and where they come from: rows() has the relation table's rows, ideas.h makes the others."""
import argparse
import json
import math
import os
import re
import sys
import tempfile
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import heldout   # noqa: E402
import net as files   # noqa: E402
import store   # noqa: E402
from cuda import Module   # noqa: E402
from ref import READOUTS, Reference, bag   # noqa: E402
from rows import ATTACKS, SOURCE, attacked_from   # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
NREL, CAP, N = 121724, 96, 32768
IDEAS = {"none": (0, (0, 256), None), "attacks again": (ATTACKS, (256, 512), "attacks"), "all relations again": (NREL, (256, 512), "all"),
         "cover": (2 * 5 * 64 * 5 * 3, (0, 256), 1), "ring": (2 * 4 * 225 * 3, (0, 256), 2)}
LAYERS = tuple(k for k in READOUTS if k not in ("Wd", "bd", "pd"))
COUNTS = (0.232, 0.539, 0.229)   # what 26 men and more, 13 to 25 and 12 and fewer count in games: how often searches ask about them times the price of an error there


def plain(record, idea):
    """The rows of cover (1) and ring (2) by their definitions, two sorted lists"""
    occ = int.from_bytes(bytes(record[:8]), "little")
    squares = [q for q in range(64) if occ >> q & 1]
    men = {q: int(record[8 + i // 2]) >> 4 * (i % 2) & 15 for i, q in enumerate(squares)}
    king = [next(q for q, c in men.items() if c == 5 + 6 * s) for s in (0, 1)]
    reach = {q: attacked_from(q, c % 6, c // 6, men) for q, c in men.items()}
    out = []
    for view in (0, 1):
        turn, rows = 56 * view ^ (7 if king[view] % 8 < 4 else 0), []
        for q, c in men.items():
            side, kind = divmod(c, 6)
            if idea == 1 and kind < 5:
                near = [[men[a] % 6 for a in men if men[a] // 6 == s and q in reach[a]] for s in (side, 1 - side)]
                if near[1]:
                    cheapest = min((0, 1, 1, 2, 3, 4)[k] for k in near[1])
                    rows.append(((((side ^ view) * 5 + kind) * 64 + (q ^ turn)) * 5 + cheapest) * 3 + (2 if 0 in near[0] else 1 if near[0] else 0))
            if idea == 2 and 0 < kind < 5:
                k = king[1 - side]
                many = sum(max(abs(v % 8 - k % 8), abs(v // 8 - k // 8)) == 1 for v in reach[q])
                if many:
                    at, k = q ^ turn, k ^ turn
                    rows.append((((side == view) * 4 + kind - 1) * 225 + (at // 8 - k // 8 + 7) * 15 + at % 8 - k % 8 + 7) * 3 + min(many, 3) - 1)
        out.append(sorted(rows))
    return out


class Bench:
    def __init__(self, ref):
        self.ref, self.module = ref, Module(SOURCE + open(os.path.join(HERE, "ideas.h"), encoding="utf-8").read(), defines=ref.rows.defines, name="ideas.h")
        self.kernel = self.module.kernel("idea_rows")

    def made(self, rec, idea):   # rows [2n, 96] and their numbers [2n] of an idea in ideas.h
        n = len(rec)
        rows, cnt = torch.empty((2 * n, CAP), dtype=torch.int32, device="cuda"), torch.empty(2 * n, dtype=torch.int32, device="cuda")
        self.kernel(rec, rows, cnt, idea, n, CAP, grid=(n + 127) // 128, block=128)
        return rows, cnt

    @torch.no_grad()
    def given(self, rec, wanted):
        """What the ideas have in common for a batch: the lanes [2n, 1024], each idea's rows, the records by their readouts and the view of the side to move"""
        r, n = self.ref, len(rec)
        board, rel, cnt, _ = r.rows(rec)
        x = bag(r.board, board, rec[:, 27].repeat(2)) + r.bias
        x[:, r.shared] += bag(r.rel, rel, cnt).clamp(-511 / 128, 511 / 128)
        rows, column = {}, torch.arange(CAP, device="cuda")
        for name in wanted:   # an idea's rows one view after the other, and where each view begins
            kind = IDEAS[name][2]
            if kind:
                of, many = (rel, cnt) if isinstance(kind, str) else self.made(rec, kind)
                there = column < many[:, None]
                if kind == "attacks":
                    there &= of < ATTACKS
                many = there.sum(1)
                rows[name] = of[there].long(), many.cumsum(0) - many
        place = torch.arange(n, device="cuda")
        white, bucket = (rec[:, 26] & 1).bool(), (rec[:, 27].long() - 1) >> 2
        us, them = torch.where(white, place, n + place), torch.where(white, n + place, place)
        return x, rows, [(m, us[m], them[m]) for m in ((bucket == b).nonzero().view(-1) for b in range(8))]


class Arm(torch.nn.Module):
    def __init__(self, name, ref):
        super().__init__()
        many, self.lanes, _ = IDEAS[name]
        self.name = name
        self.table = torch.nn.Parameter(torch.zeros(many, self.lanes[1] - self.lanes[0], device="cuda")) if many else None
        self.small = torch.nn.ParameterDict({k: ref.P[k].clone() for k in LAYERS})

    def forward(self, x, h, rows, groups):
        P, (a, b) = self.small, self.lanes
        more = None
        if self.table is not None:
            more = (x[:, a:b] + F.embedding_bag(rows[self.name][0], self.table, rows[self.name][1], mode="sum")).clamp(0, 1) ** 2 - h[:, a:b]
        out = x.new_empty(sum(len(m) for m, _, _ in groups))
        for k, (m, us, them) in enumerate(groups):
            if not len(m):
                continue
            z = h[us] @ P["W2"][k, :, :1024].T + h[them] @ P["W2"][k, :, 1024:].T + P["b2"][k]
            if more is not None:
                z = z + more[us] @ P["W2"][k, :, a:b].T + more[them] @ P["W2"][k, :, 1024 + a:1024 + b].T
            y = z.clamp(0, 1) ** 2
            y = (y @ P["W3"][k].T + P["b3"][k]).clamp(0, 1) ** 2
            out = out.index_put((m,), y @ P["Wo"][k] + P["bo"][k])
        return out * (300 / heldout.SCALE)


def cubes(p, rec):
    t, kind = heldout.labels(rec)
    return (torch.sigmoid(p) - torch.sigmoid(t.float() / heldout.SCALE)).abs() ** 3, kind == 0


@torch.no_grad()
def tell(bench, arms, sets, first, step):
    for tag, rec in sets.items():
        total, many = torch.zeros(len(arms), 3, dtype=torch.float64, device="cuda"), torch.zeros(3, dtype=torch.float64, device="cuda")
        for r in rec.split(N):
            x, rows, groups = bench.given(r, [a.name for a in arms])
            h, phase = x.clamp(0, 1) ** 2, (r[:, 27] < 26).long() + (r[:, 27] < 13).long()
            for i, a in enumerate(arms):
                c, quiet = cubes(a(x, h, rows, groups), r)
                total[i].index_add_(0, phase[quiet], c[quiet].double())
            many.index_add_(0, phase[quiet], torch.ones(int(quiet.sum()), dtype=torch.float64, device="cuda"))
        now = torch.cat((total.sum(1, keepdim=True) / many.sum(), total / many), 1).cpu()
        if tag not in first:
            first[tag] = now[0]
            print(f"[ideas] {tag} as the network stands: {float(now[0, 0]):.9f}, with 26 men and more {float(now[0, 1]):.6f}, 13 to 25 {float(now[0, 2]):.6f}, 12 and fewer {float(now[0, 3]):.6f}", flush=True)
            continue
        for a, n in zip(arms, now):
            d = 100 * torch.log(n / first[tag])
            print(f"[ideas] {tag} step {step:,} {a.name}: {float(d[0]):+.2f} percent, by men {float(d[1]):+.2f} {float(d[2]):+.2f} {float(d[3]):+.2f}, as games weigh them {sum(w * float(v) for w, v in zip(COUNTS, d[1:])):+.2f}", flush=True)


def main():
    from feed import Feed, files as listed
    from rings import Rings
    a = argparse.ArgumentParser()
    a.add_argument("run")
    a.add_argument("--data", required=True)
    a.add_argument("--minutes", type=float, default=25)
    a.add_argument("--ideas", default="none,attacks again,all relations again,cover,ring")
    a.add_argument("--rate", type=float, default=1e-3)
    a = a.parse_args()
    work, names = tempfile.mkdtemp(), a.ideas.split(",")
    step = store.steps(a.run + "-net")[0][0]
    with open(store.get(a.run + "-net", step, "heldout.txt", os.path.join(work, "heldout.txt")), encoding="utf-8") as f:
        over = float(re.search(r"its values times ([\d.]+) have the shipped network's size", f.read())[1])
    ref = Reference(files.scale(files.read(store.get(a.run + "-net", step, a.run + ".nnue", os.path.join(work, "net"))), 1 / over))
    sets, bench = heldout.load(a.data), Bench(ref)
    some = sets["TREE"][:300]
    for idea in (1, 2):   # the kernel's rows against their definitions
        rows, cnt = (t.cpu().numpy() for t in bench.made(some, idea))
        for i, record in enumerate(some.cpu().numpy()):
            for v, want in enumerate(plain(record, idea)):
                if sorted(rows[v * len(some) + i, :cnt[v * len(some) + i]].tolist()) != want:
                    raise SystemExit(f"IDEAS FAIL: idea {idea}, record {i}, view {v}: {rows[v * len(some) + i, :cnt[v * len(some) + i]].tolist()} and not {want}")
    print(f"[ideas] {a.run}'s network. The rows of 300 positions are those that their definitions give, {cnt.mean():.1f} a view for ring", flush=True)
    with open(os.path.join(HERE, "runs", "V5.json"), encoding="utf-8") as f:
        sources = json.load(f)["sources"]
    many = {k: round(s["rows"] * N) for k, s in sources.items() if "rows" in s}
    many = {"games": N - sum(many.values()), **many}
    ring = {k: min(s["ring"], 12_000_000) for k, s in sources.items()}
    feed = Feed(seed=int(time.time()), folder=work, ring=ring, listed=listed())
    rings = Rings(feed.fill, {k: (many[k], ring[k], sources[k]["draws"]) for k in many}, 5)
    rings.fill_up(0.25, say=lambda x: print(x, flush=True))
    part = {"games": 1 - sum(s.get("weight", 0) for s in sources.values()), **{k: s["weight"] for k, s in sources.items() if "weight" in s}}
    each = torch.cat([torch.full((many[k],), part[k] * N / many[k] * feed.share(k), device="cuda") for k in many])
    arms, first = [Arm(k, ref) for k in names], {}
    opt = torch.optim.AdamW([dict(params=[x.table for x in arms if x.table is not None], rate=a.rate, weight_decay=0.0), dict(params=[p for x in arms for p in x.small.values()], rate=a.rate / 5, weight_decay=0.0)],
                            lr=a.rate, eps=1e-8, fused=True)
    tell(bench, arms[:1], sets, first, 0)
    begun, last, step = time.time(), time.time(), 0
    while time.time() - begun < 60 * a.minutes:
        rings.take_in()
        rec = rings.batch()
        weight = rec[:, 28:32].contiguous().view(torch.float32).view(-1) * each
        x, rows, groups = bench.given(rec, names)
        h = x.clamp(0, 1) ** 2
        for g in opt.param_groups:
            g["lr"] = g["rate"] * 0.5 * (1 + math.cos(math.pi * min(1.0, (time.time() - begun) / (60 * a.minutes)))) * min(1.0, (step + 1) / 200)
        opt.zero_grad(set_to_none=True)
        for arm in arms:
            c, quiet = cubes(arm(x, h, rows, groups), rec)
            w = weight * quiet
            (1e3 * (c * w).sum() / w.sum()).backward()
        opt.step()
        step += 1
        if step in (100, 1000):
            print(f"[ideas] {step / (time.time() - begun):.1f} steps a second, {torch.cuda.max_memory_allocated() / 1e9:.1f} GB of the card", flush=True)
        if time.time() - last > 60 * a.minutes / 4:
            tell(bench, arms, sets, first, step)
            last = time.time()
    tell(bench, arms, sets, first, step)
    print(f"[ideas] OVER: {step:,} steps, {step * N / 1e6:.0f} million positions in {(time.time() - begun) / 60:.0f} minutes", flush=True)
    rings.close()
    feed.close()
    os._exit(0)


if __name__ == "__main__":
    main()
