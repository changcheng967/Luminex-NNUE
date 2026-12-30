"""What a trained network loses when exact contents of small sets of squares (tuples.py) take the place of its rows for attacks, and what a few minutes of learning give back.

    python t4/bench_tuples.py RUN --data FOLDER [--minutes M] [--pairs]        a finished run whose file the store has

The new rows begin as the sums of the attacks in them, so what the network loses at the start is what the vocabularies leave out. Then all arms learn side by side from the same batches, those that a
run would read, under its loss: the attack rows as they are, the new ones, and nothing in their place. Each arm has its own copy of the small layers, all other tables stand still.

--pairs asks for a ceiling: a row for every pair of men wherever they stand, blind to what stands between them (the shogi program Bonanza adds up a king with such pairs, Buro's GLEM grew its patterns
out of them). Pairs with the view's own king and of two pawns are left out, the board and the pawns' rows know them. They begin as the best fit to the attacks' own sums. What all of them together
cannot say, no choice among them can."""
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
import sample   # noqa: E402
import store   # noqa: E402
import tuples   # noqa: E402
from cuda import Module   # noqa: E402
from feed import Feed, files as listed   # noqa: E402
from ref import READOUTS, Reference, bag   # noqa: E402
from rings import Rings   # noqa: E402
from rows import ATTACKS, SOURCE   # noqa: E402

HERE, N, TOP = os.path.dirname(os.path.abspath(__file__)), 32768, 511 / 128
LAYERS = tuple(k for k in READOUTS if k not in ("Wd", "bd", "pd"))
REST = {"knights, four squares each": 24000, "the same in two parts": 16000, "a pawn's two squares": 16000}   # rows for the other men, the same in all forms
ALL = "pairs of men"
FORMS = {"lines 32,000 and halves 48,000": (32000, 48000), "lines 64,000 and halves 64,000": (64000, 64000), "halves 64,000": (0, 64000)}


class Words:
    """A vocabulary: the most frequent keys of one kind and the row of each, from a number on"""

    def __init__(self, keys, first):
        self.keys, order = torch.sort(keys)
        self.row = order + first

    def __call__(self, k):   # each key's row, -1 where it has none
        at = torch.searchsorted(self.keys, k).clamp(max=len(self.keys) - 1)
        return torch.where((k != 0) & (self.keys[at] == k), self.row[at], -1)


def begins(there):   # where each view's rows begin in the list of all rows that are there
    many = there.sum(1)
    return many.cumsum(0) - many


class Bench:
    def __init__(self, ref, work, pairs=False, forms=FORMS, near=REST):
        self.ref = ref
        self.kernel = Module(SOURCE + tuples.CODE, defines=ref.rows.defines, name="tuples.h").kernel("tuple_keys")
        self.forms, self.start = {}, {"attacks": ref.rel[:ATTACKS].clone()}
        if pairs:
            self.two = torch.triu_indices(32, 32, 1, device="cuda")
            self.start.update({ALL: torch.zeros(768 * 768, 256, device="cuda"), "nothing": None})
            return
        seen, best = sample.batch(4 << 20, folder=work), {}
        for name in (*(["lines", "halves of lines"] if forms else []), *near):
            a, z = tuples.PARTS[name]
            u = c = None
            for part in seen.split(1 << 20):
                k = torch.cat([x[x != 0] for x in (self.keys(r)[:, a:z] for r in part.split(1 << 18))])
                v, w = torch.unique(k, return_counts=True)
                if u is not None:
                    v, back = torch.unique(torch.cat((u, v)), return_inverse=True)
                    w = torch.zeros(len(v), dtype=torch.int64, device="cuda").index_add_(0, back, torch.cat((c, w)))
                u, c = v, w
            best[name] = u[c.argsort(descending=True)[:near.get(name, 100000)]]
        self.best = best
        pairs, told = tuples.table_of_pairs(ref.rows.attack_table), {}
        for name, (lines, halves) in forms.items():
            size, words, first = {"lines": lines, "halves of lines": halves, **near}, {}, 0
            for part, many in size.items():
                if many:
                    words[part] = Words(best[part][:many], first)
                    first += len(words[part].keys)
            table = torch.zeros(first, 256, device="cuda")
            for w in words.values():
                to, of = [], []
                for key, row in zip(w.keys.tolist(), w.row.tolist()):
                    if key not in told:
                        told[key] = tuples.tells(key, pairs, ATTACKS)
                    to += [row] * len(told[key])
                    of += told[key]
                table.index_add_(0, torch.tensor(to, device="cuda"), ref.rel[torch.tensor(of, device="cuda")])
            self.forms[name], self.start[name] = words, table
            print(f"[tuples] {name}: {first:,} rows, " + ", ".join(f"{part} {len(w.keys):,}" for part, w in words.items()) + f", the largest weight at the start {float(table.abs().max()):.2f}", flush=True)
        self.start["nothing"] = None

    def keys(self, rec):
        n = len(rec)
        out = torch.empty((2 * n, tuples.MANY), dtype=torch.int64, device="cuda")
        self.kernel(rec.contiguous(), out, n, grid=(n + 127) // 128, block=128)
        return out

    def rows(self, k, words):
        """The rows [2n, .] of a form for the keys of a batch's views, -1 where there is none. A line without a row has those of its halves"""
        a, z = tuples.PARTS["halves of lines"]
        halves, out = k[:, a:z], []
        if "lines" in words:
            out.append(words["lines"](k[:, slice(*tuples.PARTS["lines"])]))
            halves = torch.where((out[0] >= 0).gather(1, halves >> 32 & 63), 0, halves)
        out.append(words["halves of lines"](halves))
        return torch.cat(out + [words[name](k[:, slice(*tuples.PARTS[name])]) for name in REST], 1)

    @torch.no_grad()
    def given(self, rec):
        """What the arms have in common for a batch: the lanes without the relation rows, the sums of those that stay, each arm's rows, and the records by their readouts and the view of the side to move"""
        r, n = self.ref, len(rec)
        board, rel, cnt, _ = r.rows(rec)
        x = bag(r.board, board, rec[:, 27].repeat(2)) + r.bias
        there = torch.arange(rel.shape[1], device="cuda") < cnt[:, None]
        stay, go = there & (rel >= ATTACKS), there & (rel < ATTACKS)
        rest = F.embedding_bag(rel[stay].long(), r.rel, begins(stay), mode="sum")
        rows, k = {"attacks": (rel[go].long(), begins(go))}, self.keys(rec) if self.forms else None
        if ALL in self.start:
            a, b = board[:, self.two[0]], board[:, self.two[1]]
            c, d = a % 768, b % 768
            there = (a >= 0) & (b >= 0) & (c >> 6 != 10) & (d >> 6 != 10) & ((c >= 128) | (d >= 128))   # by type, side and square: 10 is the own king, 0 and 1 are pawns
            rows[ALL] = (torch.minimum(c, d) * 768 + torch.maximum(c, d))[there].long(), begins(there)
        for name, words in self.forms.items():
            of = self.rows(k, words)
            rows[name] = of[of >= 0], begins(of >= 0)
        place = torch.arange(n, device="cuda")
        white, bucket = (rec[:, 26] & 1).bool(), (rec[:, 27].long() - 1) >> 2
        us, them = torch.where(white, place, n + place), torch.where(white, n + place, place)
        return x, rest, rows, [(m, us[m], them[m]) for m in ((bucket == b).nonzero().view(-1) for b in range(8))]


class Arm(torch.nn.Module):
    def __init__(self, name, ref, start):
        super().__init__()
        self.name, self.shared = name, ref.shared
        self.table = torch.nn.Parameter(start.clone()) if start is not None else None
        self.small = torch.nn.ParameterDict({k: ref.P[k].clone() for k in LAYERS})

    def forward(self, x, rest, rows, groups):
        P = self.small
        if self.table is not None:
            rest = rest + F.embedding_bag(rows[self.name][0], self.table, rows[self.name][1], mode="sum")
        h = x.index_copy(1, self.shared, x[:, self.shared] + rest.clamp(-TOP, TOP)).clamp(0, 1) ** 2
        out = x.new_empty(sum(len(m) for m, _, _ in groups))
        for b, (m, us, them) in enumerate(groups):
            if len(m):
                y = (h[us] @ P["W2"][b, :, :1024].T + h[them] @ P["W2"][b, :, 1024:].T + P["b2"][b]).clamp(0, 1) ** 2
                y = (y @ P["W3"][b].T + P["b3"][b]).clamp(0, 1) ** 2
                out = out.index_put((m,), y @ P["Wo"][b] + P["bo"][b])
        return out * (300 / heldout.SCALE)


def cubes(p, rec):
    t, kind = heldout.labels(rec)
    return (torch.sigmoid(p) - torch.sigmoid(t / heldout.SCALE)).abs() ** 3, kind == 0


@torch.no_grad()
def tell(bench, arms, sets, first, step):
    """Each arm's losses, and by set how many percent they stand over the network as it stands"""
    out = {}
    for tag, rec in sets.items():
        total, many = torch.zeros(len(arms), 3, dtype=torch.float64, device="cuda"), torch.zeros(3, dtype=torch.float64, device="cuda")
        for r in rec.split(N):
            given, phase = bench.given(r), (r[:, 27] < 26).long() + (r[:, 27] < 13).long()
            for i, a in enumerate(arms):
                c, quiet = cubes(a(*given), r)
                total[i].index_add_(0, phase[quiet], c[quiet].double())
            many.index_add_(0, phase[quiet], torch.ones(int(quiet.sum()), dtype=torch.float64, device="cuda"))
        now = torch.cat((total.sum(1, keepdim=True) / many.sum(), total / many), 1).cpu()
        first.setdefault(tag, now[0])   # the network as it stands
        out[tag] = [100 * math.log(float(n[0] / first[tag][0])) for n in now]
        for a, n in zip(arms, now):
            d = 100 * torch.log(n / first[tag])
            print(f"[tuples] step {step:,} {tag:8} {a.name}: {float(d[0]):+.2f} percent over the network as it stands ({float(n[0]):.9f}), by men {float(d[1]):+.2f} {float(d[2]):+.2f} {float(d[3]):+.2f}", flush=True)
    return out


def fit(bench, rings, minutes):
    """Pairs of men after the attacks' own sums, by least squares. How much of these sums' spread they say"""
    table = bench.start[ALL].requires_grad_()
    opt, begun, step, said = torch.optim.Adam([table], lr=1e-3, eps=1e-8, fused=True), time.time(), 0, []
    while time.time() - begun < 60 * minutes:
        rings.take_in()
        _, _, rows, _ = bench.given(rings.batch())
        with torch.no_grad():
            want = F.embedding_bag(rows["attacks"][0], bench.start["attacks"], rows["attacks"][1], mode="sum")
        for g in opt.param_groups:
            g["lr"] = 1e-3 * 0.5 * (1 + math.cos(math.pi * min(1.0, (time.time() - begun) / (60 * minutes))))
        got = F.embedding_bag(rows[ALL][0], table, rows[ALL][1], mode="sum")
        far = ((got - want) ** 2).mean(0)
        opt.zero_grad(set_to_none=True)
        far.sum().backward()
        opt.step()
        step += 1
        said.append(float(far.detach().sum() / want.var(0).sum()))
        if step in (1, 10, 100) or step % 500 == 0:
            print(f"[tuples] fit, step {step:,}: {1 - sum(said[-50:]) / len(said[-50:]):.1%} of the spread of the attacks' sums, {len(rows[ALL][0]) / len(rows[ALL][1]):.0f} pairs a view, {step / (time.time() - begun):.1f} steps a second", flush=True)
    print(f"[tuples] fit, {step:,} steps: {1 - sum(said[-200:]) / len(said[-200:]):.1%} of the spread of the attacks' sums", flush=True)
    bench.start[ALL] = table.detach()


def main():
    a = argparse.ArgumentParser()
    a.add_argument("run")
    a.add_argument("--data", required=True)
    a.add_argument("--minutes", type=float, default=20)
    a.add_argument("--rate", type=float, default=3e-4)
    a.add_argument("--pairs", action="store_true")
    a = a.parse_args()
    work = tempfile.mkdtemp()
    step = store.steps(a.run + "-net")[0][0]
    with open(store.get(a.run + "-net", step, "heldout.txt", os.path.join(work, "heldout.txt")), encoding="utf-8") as f:
        over = float(re.search(r"its values times ([\d.]+) have the shipped network's size", f.read())[1])
    ref = Reference(files.scale(files.read(store.get(a.run + "-net", step, a.run + ".nnue", os.path.join(work, "net"))), 1 / over))
    sets = {**heldout.load(a.data), **{k: v for k, v in heldout.ours(work).items() if k in ("off", "own", "tree")}}
    bench = Bench(ref, work, a.pairs)
    some = sets["TREE"][:0 if a.pairs else 300]
    made = bench.keys(some).cpu().numpy() if len(some) else None
    for i, record in enumerate(some.cpu().numpy()):   # the kernel's keys against their definitions
        occ = int.from_bytes(bytes(record[:8]), "little")
        men = {q: int(record[8 + j // 2]) >> 4 * (j % 2) & 15 for j, q in enumerate(q for q in range(64) if occ >> q & 1)}
        for v in (0, 1):
            has = made[v * len(some) + i]
            if sorted(has[has != 0].tolist()) != sorted(tuples.plain_keys(men, v)):
                raise SystemExit(f"TUPLES FAIL: record {i}, view {v}")
    print(f"[tuples] {a.run}'s network. The keys of {len(some)} positions are those that their definitions give", flush=True)
    with open(os.path.join(HERE, "runs", "V5.json"), encoding="utf-8") as f:
        sources = json.load(f)["sources"]
    many = {k: round(s["rows"] * N) for k, s in sources.items() if "rows" in s}
    many = {"games": N - sum(many.values()), **many}
    ring = {k: min(s["ring"], 12_000_000) for k, s in sources.items()}
    feed = Feed(seed=int(time.time()), folder=work, ring=ring, listed=listed())
    rings = Rings(feed.fill, {k: (many[k], ring[k], sources[k]["draws"]) for k in many}, 5)
    rings.fill_up(0.25, say=lambda x: print(x, flush=True))
    if a.pairs:
        fit(bench, rings, a.minutes / 2)
    arms, first = [Arm(k, ref, t) for k, t in bench.start.items()], {}
    tell(bench, arms, sets, first, 0)
    part = {"games": 1 - sum(s.get("weight", 0) for s in sources.values()), **{k: s["weight"] for k, s in sources.items() if "weight" in s}}
    each = torch.cat([torch.full((many[k],), part[k] * N / many[k] * feed.share(k), device="cuda") for k in many])
    opt = torch.optim.AdamW([dict(params=[x.table for x in arms if x.table is not None], rate=a.rate), dict(params=[p for x in arms for p in x.small.values()], rate=a.rate / 2)], lr=a.rate, eps=1e-8,
                            weight_decay=0.0, fused=True)
    begun, last, step = time.time(), time.time(), 0
    while time.time() - begun < 60 * a.minutes:
        rings.take_in()
        rec = rings.batch()
        weight, given = rec[:, 28:32].contiguous().view(torch.float32).view(-1) * each, bench.given(rec)
        for g in opt.param_groups:
            g["lr"] = g["rate"] * 0.5 * (1 + math.cos(math.pi * min(1.0, (time.time() - begun) / (60 * a.minutes)))) * min(1.0, (step + 1) / 200)
        opt.zero_grad(set_to_none=True)
        for arm in arms:
            c, quiet = cubes(arm(*given), rec)
            w = weight * quiet
            (1e3 * (c * w).sum() / w.sum()).backward()
        opt.step()
        step += 1
        if step in (100, 1000):
            print(f"[tuples] {step / (time.time() - begun):.1f} steps a second, {torch.cuda.max_memory_allocated() / 1e9:.1f} GB of the card", flush=True)
        if time.time() - last > 60 * a.minutes / 3:
            tell(bench, arms, sets, first, step)
            last = time.time()
    tell(bench, arms, sets, first, step)
    print(f"[tuples] OVER: {step:,} steps, {step * N / 1e6:.0f} million positions in {(time.time() - begun) / 60:.0f} minutes", flush=True)
    rings.close()
    feed.close()
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
