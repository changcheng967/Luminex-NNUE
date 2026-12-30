"""What other kinds of rows bring back on a network at rest without rows for attacks, beside those rows themselves, all from nought.

    python t4/bench_reach.py RUN --data FOLDER [--minutes M]        a finished run without attack rows whose file the store has (X15)

Every arm has a table of its own that begins at nought, a small one by man and square for the same lanes, through which the board's rows can follow it, and its own copy of the small layers. All else
stands still. They learn side by side from the same batches, those that a run would read, under its loss. In the end each arm's part of what the attack rows win over nothing."""
import argparse
import json
import math
import os
import random
import re
import sys
import tempfile
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_tuples as T   # noqa: E402
import heldout   # noqa: E402
import net as files   # noqa: E402
import reach   # noqa: E402
import store   # noqa: E402
import tuples   # noqa: E402
from cuda import Module   # noqa: E402
from feed import Feed, files as listed   # noqa: E402
from ref import Reference, bag   # noqa: E402
from rings import Rings   # noqa: E402
from rows import ATTACKS, SOURCE, attacked_from   # noqa: E402

N, begins = T.N, T.begins
NEAR = {"knights, four squares each": 24000, "the same in two parts": 16000, "a pawn's two squares": 8000}   # contents of squares close to a man, whose vocabularies leave out next to nothing


def moves(rec, many=4000):
    """Positions out of rec before and after a move by chance out of all that the side to move can do, without its king's way over the middle and without promotions"""
    random.seed(3)
    raw = rec[torch.randperm(len(rec), device="cuda", generator=torch.Generator("cuda").manual_seed(2))[:many]].cpu().numpy()
    pairs = []
    for r in raw:
        occ = int.from_bytes(bytes(r[:8]), "little")
        squares = [q for q in range(64) if occ >> q & 1]
        men = {q: int(r[8 + i // 2]) >> 4 * (i % 2) & 15 for i, q in enumerate(squares)}
        side, can = 0 if r[26] & 1 else 1, []
        for q, c in men.items():
            if c // 6 != side:
                continue
            kind, up = c % 6, 8 - 16 * side
            to = [t for t in attacked_from(q, kind, side, men) if (t in men and men[t] // 6 != side and men[t] % 6 != 5) or (t not in men and kind)]
            if kind == 0:
                to = [t for t in to + ([q + up] if q + up not in men else []) if 8 <= t < 56]
            can += [(q, t) for t in to if kind != 5 or (q % 8 < 4) == (t % 8 < 4)]
        if can:
            q, t = random.choice(can)
            after = {k: v for k, v in men.items() if k not in (q, t)}
            after[t] = men[q]
            new = r.copy()
            new[:24] = 0
            new[:8] = np.frombuffer(sum(1 << k for k in after).to_bytes(8, "little"), np.uint8)
            for i, k in enumerate(sorted(after)):
                new[8 + i // 2] |= after[k] << 4 * (i % 2)
            new[27] = len(after)
            pairs.append((r, new))
    return [torch.from_numpy(np.stack(x)).cuda() for x in zip(*pairs)]


class Bench(T.Bench):
    def __init__(self, ref, work):
        super().__init__(ref, work, forms={}, near=NEAR)
        first, many = reach.firsts()
        self.first = torch.from_numpy(first).cuda()
        lines, by_line = reach.by_lines(first)
        self.lines = torch.from_numpy(lines).cuda()
        self.sets = Module(SOURCE + reach.CODE, defines=ref.rows.defines, name="reach.h").kernel("reach_rows")
        self.words, at = {}, many
        for part, keys in self.best.items():
            self.words[part] = T.Words(keys, at)
            at += len(keys)
        self.size = {"nothing": 0, "attacks": ATTACKS, "reach": many, "reach by lines": by_line, "reach and contents": at}

    def where(self, rec):   # [2n, 20]: the rows for where sliding men can go, -1 for none
        n = len(rec)
        out = torch.empty((2 * n, 20), dtype=torch.int32, device="cuda")
        self.sets(rec.contiguous(), self.first, out, n, grid=(n + 127) // 128, block=128)
        return out.long()

    def told(self, rec, rel, cnt):
        """The rows of every arm, one row a view with -1 where there is none"""
        there, k, r = torch.arange(rel.shape[1], device="cuda") < cnt[:, None], self.keys(rec), self.where(rec)
        return {"attacks": torch.where(there & (rel < ATTACKS), rel, -1).long(), "reach": r,
                "reach by lines": torch.where(r[:, :, None] >= 0, self.lines[r.clamp(min=0)], -1).flatten(1), "reach and contents": torch.cat([r] + [w(k[:, slice(*tuples.PARTS[part])]) for part, w in self.words.items()], 1)}

    @torch.no_grad()
    def given(self, rec):
        r, n = self.ref, len(rec)
        board, rel, cnt, _ = r.rows(rec)
        x = bag(r.board, board, rec[:, 27].repeat(2)) + r.bias
        stay, man = (torch.arange(rel.shape[1], device="cuda") < cnt[:, None]) & (rel >= ATTACKS), board >= 0
        rest = F.embedding_bag(rel[stay].long(), r.rel, begins(stay), mode="sum")
        rows = {name: (of[of >= 0], begins(of >= 0)) for name, of in self.told(rec, rel, cnt).items()}
        rows["men"] = (board[man] % 768).long(), begins(man)
        place = torch.arange(n, device="cuda")
        white, bucket = (rec[:, 26] & 1).bool(), (rec[:, 27].long() - 1) >> 2
        us, them = torch.where(white, place, n + place), torch.where(white, n + place, place)
        return x, rest, rows, [(m, us[m], them[m]) for m in ((bucket == b).nonzero().view(-1) for b in range(8))]


class Arm(T.Arm):
    def __init__(self, name, ref, many):
        super().__init__(name, ref, torch.zeros(many, 256, device="cuda") if many else None)
        self.men = torch.nn.Parameter(torch.zeros(768, 256, device="cuda"))

    def forward(self, x, rest, rows, groups):
        return super().forward(x, rest + F.embedding_bag(rows["men"][0], self.men, rows["men"][1], mode="sum"), rows, groups)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("run")
    a.add_argument("--data", required=True)
    a.add_argument("--minutes", type=float, default=25)
    a = a.parse_args()
    work = tempfile.mkdtemp()
    step = store.steps(a.run + "-net")[0][0]
    with open(store.get(a.run + "-net", step, "heldout.txt", os.path.join(work, "heldout.txt")), encoding="utf-8") as f:
        over = float(re.search(r"its values times ([\d.]+) have the shipped network's size", f.read())[1])
    ref = Reference(files.scale(files.read(store.get(a.run + "-net", step, a.run + ".nnue", os.path.join(work, "net"))), 1 / over))
    if bool(ref.rel[:ATTACKS].any()):
        raise SystemExit(f"{a.run} has rows for attacks")
    sets = {**heldout.load(a.data), **{k: v for k, v in heldout.ours(work).items() if k in ("off", "own", "tree")}}
    bench, some = Bench(ref, work), sets["TREE"][:300]
    keys, where = bench.keys(some).cpu().numpy(), bench.where(some).cpu().numpy()
    for i, record in enumerate(some.cpu().numpy()):   # the kernels against the definitions
        occ = int.from_bytes(bytes(record[:8]), "little")
        men = {q: int(record[8 + j // 2]) >> 4 * (j % 2) & 15 for j, q in enumerate(q for q in range(64) if occ >> q & 1)}
        for v in (0, 1):
            k, w = keys[v * len(some) + i], where[v * len(some) + i]
            if sorted(k[k != 0].tolist()) != sorted(tuples.plain_keys(men, v)) or sorted(w[w >= 0].tolist()) != sorted(reach.plain_rows(men, v, bench.first.cpu().numpy())):
                raise SystemExit(f"REACH FAILS: record {i}, view {v}")
    before, after = ([bench.told(r, *ref.rows(r)[1:3]) for r in moves(sets["tree"])])
    change = lambda x, y: sum(int(((p >= 0) & ~(p[:, :, None] == q[:, None, :]).any(2)).sum()) for p, q in ((x, y), (y, x))) / len(x)   # noqa: E731
    print(f"[reach] {a.run}'s network, the rows of 300 positions are those that their definitions give. Rows, rows a view, rows that a move changes in a view: "
          + ", ".join(f"{name} {bench.size[name]:,} {float((before[name] >= 0).float().sum(1).mean()):.1f} {change(before[name], after[name]):.2f}" for name in before), flush=True)
    with open(os.path.join(T.HERE, "runs", "V5.json"), encoding="utf-8") as f:
        sources = json.load(f)["sources"]
    many = {k: round(s["rows"] * N) for k, s in sources.items() if "rows" in s}
    many = {"games": N - sum(many.values()), **many}
    ring = {k: min(s["ring"], 12_000_000) for k, s in sources.items()}
    feed = Feed(seed=int(time.time()), folder=work, ring=ring, listed=listed())
    rings = Rings(feed.fill, {k: (many[k], ring[k], sources[k]["draws"]) for k in many}, 5)
    rings.fill_up(0.25, say=lambda x: print(x, flush=True))
    part = {"games": 1 - sum(s.get("weight", 0) for s in sources.values()), **{k: s["weight"] for k, s in sources.items() if "weight" in s}}
    each = torch.cat([torch.full((many[k],), part[k] * N / many[k] * feed.share(k), device="cuda") for k in many])
    arms, first = [Arm(name, ref, n) for name, n in bench.size.items()], {}
    T.tell(bench, arms[:1], sets, first, 0)
    opt = torch.optim.AdamW([dict(params=[x.table for x in arms if x.table is not None], rate=1e-3), dict(params=[x.men for x in arms], rate=3e-4), dict(params=[p for x in arms for p in x.small.values()], rate=2e-4)],
                            lr=1e-3, eps=1e-8, weight_decay=0.0, fused=True)
    begun, last, step = time.time(), time.time(), 0
    while time.time() - begun < 60 * a.minutes:
        rings.take_in()
        rec = rings.batch()
        weight, given = rec[:, 28:32].contiguous().view(torch.float32).view(-1) * each, bench.given(rec)
        for g in opt.param_groups:
            g["lr"] = g["rate"] * 0.5 * (1 + math.cos(math.pi * min(1.0, (time.time() - begun) / (60 * a.minutes)))) * min(1.0, (step + 1) / 200)
        opt.zero_grad(set_to_none=True)
        for arm in arms:
            c, quiet = T.cubes(arm(*given), rec)
            w = weight * quiet
            (1e3 * (c * w).sum() / w.sum()).backward()
        opt.step()
        step += 1
        if step in (100, 1000):
            print(f"[reach] {step / (time.time() - begun):.1f} steps a second, {torch.cuda.max_memory_allocated() / 1e9:.1f} GB of the card", flush=True)
        if time.time() - last > 60 * a.minutes / 3:
            T.tell(bench, arms, sets, first, step)
            last = time.time()
    end = T.tell(bench, arms, sets, first, step)
    print(f"[reach] OVER: {step:,} steps, {step * N / 1e6:.0f} million positions. Of what the attack rows win over nothing: "
          + ", ".join(f"{tag} " + " ".join(f"{x.name} {(d[0] - d[i]) / (d[0] - d[1]):.0%}" for i, x in enumerate(arms) if i > 1) for tag, d in end.items()), flush=True)
    rings.close()
    feed.close()
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
