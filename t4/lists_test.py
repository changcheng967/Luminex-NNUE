"""lists.h against rows.h, which was compared with plain Python before, on all positions of the two held-out sets and on made up boards. Then its time, stage by stage.
    python t4/lists_test.py FOLDER [two | counts | touch | stage | king | rooks | passed | knights]        the folder with the two held-out sets. two: the vocabulary has shapes of pawns on two files as well. counts: the board's lists have rows for the
                                                         men that are gone. touch: rows for two by two squares in which pawns touch stand in the place of the pairs of pawns. Those rows are held against plain Python first
                                                         stage, king: touch, and some attacks have another row for one of the answers to CELLS 1 and 2 in rows.h
                                                         rooks, passed, knights: touch, and these men have other rows by how they stand to the pawns, TOLD 1 to 3 in rows.h"""
import collections
import os
import subprocess
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import heldout   # noqa: E402
import net as files   # noqa: E402
import sample   # noqa: E402
from board import Order, slots_for   # noqa: E402
from cuda import Module, Timer   # noqa: E402
from lists import HERE, Lists, vocabulary   # noqa: E402
from pairs import HOT, MID, USES   # noqa: E402
from rows import ATTACKS, COARSE_ON_TWO, COARSE_SHAPES, FIRST_SHAPE, KING, KNIGHT, PASSED_ONE_SIDE, PAWN, TWO_FILES, Rows, attack_table, plain_relations, plain_told   # noqa: E402

N, dev, bad = 131072, "cuda", []


def check(name, ok, text=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {text}", flush=True)
    if not ok:
        bad.append(name)


def by_use(many):
    place = torch.empty(NREL, dtype=torch.int32, device=dev)
    place[torch.argsort(many[:NREL], descending=True, stable=True)] = torch.arange(1, NREL + 1, dtype=torch.int32, device=dev)
    return place


def made_up(n):
    """Boards that no game reaches: the kings and up to 18 other men anywhere, half of them of one kind, so that five knights, crowds of queens and many passed pawns come up"""
    g = torch.Generator(dev).manual_seed(5)
    rnd = lambda *s: torch.rand(*s, device=dev, generator=g)   # noqa: E731
    squares, men = rnd(n, 64).argsort(1), 2 + (rnd(n) * 19).long()
    kind = torch.where(rnd(n, 64) < 0.5, (rnd(n, 1) * 5).long(), (rnd(n, 64) * 5).long())
    side = (rnd(n, 64) < 0.5).long()
    kind[:, :2] = KING
    side[:, 0], side[:, 1] = 0, 1
    kind = torch.where((kind == PAWN) & ((squares < 8) | (squares >= 56)), KNIGHT, kind)
    code = torch.where(torch.arange(64, device=dev) < men.view(-1, 1), kind + 6 * side, -1)
    code = torch.empty_like(code).scatter_(1, squares, code)   # by square
    on = code >= 0
    nibble = torch.zeros((n, 33), dtype=torch.int64, device=dev).scatter_(1, torch.where(on, on.cumsum(1) - 1, 32), code.clamp(min=0))
    rec = torch.zeros((n, 32), dtype=torch.uint8, device=dev)
    rec[:, :8] = (on.view(n, 8, 8).long() << torch.arange(8, device=dev)).sum(2).to(torch.uint8)
    rec[:, 8:24] = (nibble[:, 0:32:2] | nibble[:, 1:32:2] << 4).to(torch.uint8)
    rec[:, 26], rec[:, 27] = (rnd(n) < 0.5).to(torch.uint8), men.to(torch.uint8)
    return rec


def order(rec, key):
    return Order((key * 4 + ((rec[:, 27].int() - 1) & 3).repeat(2)).to(torch.int16), S)


net, sets, two, counts, touch = files.read(files.fetch("/tmp/net")), heldout.load(sys.argv[1]), *(sys.argv[2:] == [x] for x in ("two", "counts", "touch"))
question = {"stage": 1, "king": 2}.get(" ".join(sys.argv[2:]), 0)
told = {"rooks": 1, "passed": 2, "knights": 3}.get(" ".join(sys.argv[2:]), 0)
touch = touch or bool(told)
cells = (question, torch.randperm(3 * ATTACKS, generator=torch.Generator().manual_seed(8))[:7000].sort()[0]) if question else None
if cells:
    touch, cells = True, (question, torch.unique(cells[1] // 3 * 4 + cells[1] % 3))
if two:
    from shapes import MANY, Shapes, keys
    shapes = Shapes()
    everything = torch.cat((sets["TREE"], sets["DISJOINT"]))   # the shapes without a row are the rare ones of the positions that are read below
    shapes.add(everything)
    old, best = net, shapes.best(MANY)
    net = files.with_shapes(net, keys(best).cpu())
rows = Rows(net.pawn, net.baln, counts=counts, touch=touch, cells=cells, told=told)
NREL = rows.many
S = slots_for(N)
L = Lists(rows, S)
print(L.k, f"| compiled in {L.mod.seconds:.1f} s", flush=True)
exact = int((vocabulary(rows.balances)[0] < 1 << 40).sum())
threes = int((net.pawn < TWO_FILES).sum())
first = [0, ATTACKS, FIRST_SHAPE, *([FIRST_SHAPE + threes] if two else []), FIRST_SHAPE + len(net.pawn), FIRST_SHAPE + len(net.pawn) + COARSE_SHAPES, *([FIRST_SHAPE + len(net.pawn) + COARSE_SHAPES + COARSE_ON_TWO] if two else [])]
coarse = first.index(FIRST_SHAPE + len(net.pawn))
first += [first[-1] + exact, first[-1] + len(net.baln), first[-1] + len(net.baln) + 1]
FAMILIES = ("attacks", "pairs of pawns", "shapes", *(["shapes on two files"] if two else []), "coarse shapes", *(["coarse shapes on two files"] if two else []), "balances", "coarse balances", "the last balance", "passed pawns", *(["touching pawns"] if touch else []), *(["cells"] if cells else []))
passers = len(first) - 1   # where the passed pawns' rows begin
first += [first[-1] + 2 * PASSED_ONE_SIDE] if touch else []
last = len(first)   # of the families without cells
first += [NREL - len(cells[1])] if cells else []
first_t, seen = torch.tensor(first, device=dev), torch.zeros(len(FAMILIES), dtype=torch.int64, device=dev)


def compare(rec, place):
    """How many views of these records differ in the board's list and in the relation rows. Prints the first ones and what is wrong by family"""
    n = len(rec)
    board, rel, cnt, key = rows(rec)
    o = order(rec, key)
    L(rec, o.view_slot)
    at = o.view_slot.long()
    rule, j = ((at ^ (at >> 1)) & 1).view(-1, 1), torch.arange(USES, device=dev)

    l = L.lists[at].long() & 0xFFFF
    want = torch.where((board < 0) | (board % 768 >> 6 == 2 * KING), 0, board % 768)   # the view's own king is in no list
    turn = torch.where(l == 0, 3, torch.where(counts & (l < 128 << 6) & (((l >> 6 & 63) < 8) | ((l >> 6 & 63) >= 56)), 2, ((l >> 6) ^ rule) & 1))   # the first parity, the other one, the men that are gone, then zeros
    off_board = (torch.sort(F.pad(l >> 6, (0, want.shape[1] - l.shape[1])), 1).values != torch.sort(want, 1).values).any(1) | ((l & 63) != 0).any(1) | (turn[:, 1:] < turn[:, :-1]).any(1)

    u, ends = L.uses[at].long() & 0xFFFF, torch.stack([L.counts[at].long() >> 8 * k & 255 for k in range(4)], 1)
    part = (j >= ends.unsqueeze(2)).sum(1)   # 0 to 3, and 4 behind the last one
    p = torch.where(part == 0, u >> 6, torch.where(part == 3, u + 65536, torch.where(part == 4, 0, u)))
    low, high = torch.tensor([1, HOT, MID, 65536, 0], device=dev)[part], torch.tensor([HOT, MID, 65536, NREL + 1, 0], device=dev)[part]
    turn = part * 4 + torch.where(p == 0, 2, torch.where(part == 0, (p ^ rule) & 1, 0))
    form = ((p != 0) & ((p < low) | (p >= high))).any(1) | ((part == 0) & ((u & 63) != 0)).any(1) | (turn[:, 1:] < turn[:, :-1]).any(1)
    form |= ((ends[:, :3] & 3) != 0).any(1) | (ends[:, 1:] < ends[:, :-1]).any(1)
    for k in range(3):
        form |= ((part == k) & (p == 0)).sum(1) > 3
    row_at = torch.full((NREL + 1,), -1, dtype=torch.int64, device=dev)
    row_at[place.long()] = torch.arange(NREL, device=dev)
    got = torch.sort(row_at[p.clamp(max=NREL)], 1).values
    real = torch.where(j < cnt.view(-1, 1), rel, -1).long()
    off_rel = (got != torch.sort(real, 1).values).any(1) | form
    seen.index_add_(0, torch.bucketize(real[real >= 0], first_t, right=True) - 1, torch.ones_like(real[real >= 0]))

    if bool((off_board | off_rel).any()):
        names = lambda r: FAMILIES[int((first_t <= r).sum()) - 1]   # noqa: E731
        lost, extra = collections.Counter(), collections.Counter()
        for k, v in enumerate(torch.nonzero(off_board | off_rel).view(-1)[:2000].tolist()):
            a, b = (collections.Counter(x for x in t[v].tolist() if x >= 0) for t in (real, got))
            lost.update(names(r) for r in (a - b).elements())
            extra.update(names(r) for r in (b - a).elements())
            if k < 4:
                print(f"    record {bytes(rec[v % n].tolist()).hex()} {'Black' if v >= n else 'White'}'s view in slot {int(at[v])}: board {'off' if off_board[v] else 'right'}, "
                      f"form {'off' if form[v] else 'right'}, ends {ends[v].tolist()}, missing {sorted((a - b).elements())}, too many {sorted((b - a).elements())}")
                if off_board[v]:
                    print(f"      board has {(l[v] >> 6).tolist()}\n      not       {sorted(x for x in want[v].tolist() if x)}")
                if form[v]:
                    print(f"      uses has {u[v].tolist()}")
        print(f"    of the first 2,000 of them: missing {dict(lost)}, too many {dict(extra)}", flush=True)
    return int(off_board.sum()), int(off_rel.sum())


if two:
    some, wrong = everything[torch.randperm(len(everything), device=dev, generator=torch.Generator(dev).manual_seed(12))[:800]], 0
    _, rel, cnt, _ = (t.cpu().numpy() for t in rows(some))
    words = [{k: i for i, k in enumerate(v.tolist())} for v in (net.pawn, net.baln)]
    from ref import Reference
    known = torch.isin(shapes.windows(some), best).all(1).view(2, -1).all(0)
    a, b, c = (Reference(x).values(some) for x in (old, files.with_shapes(old, net.pawn[threes:], rows.attack_table), files.with_shapes(old, net.pawn[threes:], rows.attack_table, shapes.others(MANY))))
    off, near = (a - b).abs(), (a - c).abs()
    check("the pairs of pawns in the new rows", float((off[known] < 0.01).float().mean()) > 0.97 and float(known.float().mean()) > 0.5 and float(old.rel[ATTACKS:FIRST_SHAPE].abs().sum()) > 0,
          f"{float((off[known] < 0.01).float().mean()):.1%} of the values are the same where all windows have a row, which holds for {float(known.float().mean()):.0%} of the positions, and {float(off[~known].mean()):.1f} centipawns away in the others, {float(near[~known].mean()):.1f} once the coarse rows begin as means")
    check("the coarse rows' first values", float((near - off)[known].abs().max()) < 0.01)   # the means say no more than noughts, on real positions neither (December 30)
    for i, record in enumerate(some.cpu().numpy()):
        wrong += sum(want != sorted(rel[v, :cnt[v]].tolist()) for v, want in zip((i, len(some) + i), plain_relations(record, *words, rows.attack_table)))
    told = ((rel >= first[3]) & (rel < first[4]) | (rel >= first[5]) & (rel < first[6])) & (torch.arange(rel.shape[1]).numpy() < cnt[:, None])
    check("the rows by their definitions", wrong == 0 and told.sum() == 7 * len(rel), f"{wrong} of {len(rel):,} views differ, {told.sum() / len(rel):.2f} rows a view for the seven windows of two files")
if touch:
    from ref import Reference
    everything = torch.cat((sets["TREE"], sets["DISJOINT"]))
    real = everything[torch.randperm(len(everything), device=dev, generator=torch.Generator(dev).manual_seed(12))[:1000]]
    some, wrong = torch.cat((real, made_up(1000))), 0
    _, rel, cnt, _ = (t.cpu().numpy() for t in rows(some))
    words = [{k: i for i, k in enumerate(v.tolist())} for v in (net.pawn, net.baln)]
    for i, record in enumerate(some.cpu().numpy()):
        wrong += sum(want != sorted(rel[v, :cnt[v]].tolist()) for v, want in zip((i, len(some) + i), plain_relations(record, *words, rows.tables if cells else rows.attack_table, True, question)))
    told = (rel >= first[last - 1]) & (rel < (first + [NREL])[last]) & (np.arange(rel.shape[1]) < cnt[:, None])
    check("the rows by their definitions", wrong == 0 and told.sum() > len(rel), f"{wrong} of {len(rel):,} views differ, {told[:1000].sum() / 1000:.2f} rows a view for touching pawns in real positions and {told[1000:2000].sum() / 1000:.2f} on made up boards")
    if cells:
        for k in range(3):   # the answers in numpy, and that each of them has cells and is asked
            kings = np.array([[next(q for q, c in zip((q for q in range(64) if int.from_bytes(bytes(r[:8]), "little") >> q & 1), (int(r[8 + i // 2]) >> 4 * (i % 2) & 15 for i in range(32))) if c == 5 + 6 * v) for r in some.cpu().numpy()] for v in (0, 1)]).reshape(-1)
            men, black = some[:, 27].cpu().numpy().repeat(2).reshape(-1, 2).T.reshape(-1), np.repeat((0, 1), len(some))
            rank, file = np.where(black, 7 - kings // 8, kings // 8), kings % 8
            answer = np.where(men >= 26, 0, np.where(men >= 13, 1, 2)) if question == 1 else np.where(rank > 1, 2, np.where((file < 2) | (file > 5), 0, 1))
            own = rel - first[last]
            mine = (own >= 0) & (np.arange(rel.shape[1]) < cnt[:, None])
            kind = cells[1].numpy()[np.where(mine, own, 0)] % 4
            check(f"the cells of answer {k}", bool((kind[mine & (answer == k)[:, None]] == k).all()) and int((mine & (answer == k)[:, None]).sum()) > 50, f"{int((mine & (answer == k)[:, None]).sum())} of them in {int((answer == k).sum())} views")
        there = files.with_cells(files.with_touch(net, attack_table()), *cells)
        files.write("/tmp/cells.nnue", there)
        again = files.read("/tmp/cells.nnue")
        check("the file with cells", again.cells[0] == question and torch.equal(again.cells[1], cells[1]) and torch.equal(again.rel, there.rel))
        a, b = (Reference(x).values(real) for x in (files.with_touch(net, attack_table()), again))
        check("a network with cells says the same", float((a - b).abs().max()) == 0, f"{float((a - b).abs().max()):.3g} centipawns at most")
    a, b = (Reference(x).values(real) for x in (net, files.with_touch(net, attack_table())))
    check("the pairs of pawns in the new rows", float(((a - b).abs() < 0.01).float().mean()) > 0.97, f"{float(((a - b).abs() < 0.01).float().mean()):.1%} of the values are the same, the largest distance is {float((a - b).abs().max()):.2f} centipawns")
if told:
    some = torch.cat((everything[torch.randperm(len(everything), device=dev, generator=torch.Generator(dev).manual_seed(12))[:1000]], made_up(3000)))
    board, wrong, others = rows(some)[0].cpu().numpy(), 0, [0, 0]
    for v, got in enumerate(board):
        want, many = plain_told(some[v % len(some)].cpu().numpy(), v // len(some), told)
        wrong += sorted((got[got >= 0] % 768).tolist()) != want
        others[v % len(some) >= 1000] += many
    check("the men that tell how they stand to the pawns", wrong == 0 and min(others) > 200, f"{wrong} of {len(board):,} views differ from a plain count, {others[0] / 2000:.2f} men a view have another row in real positions, {others[1] / 6000:.2f} on made up boards")
    there, loud = files.with_told(net, told), files.with_told(net, told)
    files.write("/tmp/told.nnue", there)
    again, new = files.read("/tmp/told.nnue"), [a for a, _ in files.told_places(told)]
    check("the file with them", again.told == told and torch.equal(again.board, there.board))
    loud.board.view(-1, 768, 1024)[:, new] += 200   # so that a value moves wherever such a row is read
    a, b, c = (Reference(x).values(some[:1000]) for x in (net, again, loud))
    moved = torch.tensor([any(plain_told(r, v, told)[1] for v in (0, 1)) for r in some[:1000].cpu().numpy()], device=dev)
    check("a network with them says the same", float((a - b).abs().max()) == 0 and bool(((a - c).abs() > 0)[moved].float().mean() > 0.9) and float((a - c).abs()[~moved].max()) == 0,
          f"{float((a - b).abs().max()):.3g} centipawns at most, and {int(moved.sum())} of 1,000 positions read the other rows")
if counts:
    raw = torch.cat((sets["TREE"][:2000], sets["DISJOINT"][:2000]))
    board, raw, wrong = rows(raw)[0].cpu().numpy(), raw.cpu().numpy(), 0
    codes = np.where(np.arange(32) < raw[:, 27:28], np.stack((raw[:, 8:24] & 15, raw[:, 8:24] >> 4), 2).reshape(-1, 32), 99)
    places = [(1, 2, 3, 4, 5, 6, 7, 56), (57, 58), (59, 60), (61, 62), (63,)]   # of pawns, knights, bishops, rooks and queens by how many are left
    for v, got in enumerate(board):
        view, i = divmod(v, len(raw))
        left = [[int((codes[i] == 6 * side + kind).sum()) for kind in range(5)] for side in (view, 1 - view)]
        want = sorted(64 * s + places[k][n] for s in (0, 1) for k, n in enumerate(left[s]) if n < len(places[k]))
        got = got[got >= 0] % 768
        mine = got[(got < 128) & ((got % 64 < 8) | (got % 64 >= 56))]
        wrong += sorted(mine.tolist()) != want or len(got) != raw[i, 27] + len(want)
    check("the rows for the men that are gone", wrong == 0, f"{wrong} of {len(board):,} views differ from a plain count, {(board >= 0).sum() / len(board) - raw[:, 27].mean():.2f} such rows a view")
_, rel, cnt, _ = rows(sets["DISJOINT"][:N])
on = torch.arange(rel.shape[1], device=dev) < cnt.view(-1, 1)
place = by_use(torch.bincount(rel[on], minlength=NREL))
anyhow = torch.randperm(NREL, device=dev, generator=torch.Generator(dev).manual_seed(9)).int() + 1   # so that all four parts of a list are filled
boards = made_up(4 * N)
knights = ((boards[:, 8:24] & 15) % 6 == KNIGHT).sum(1) + ((boards[:, 8:24] >> 4) % 6 == KNIGHT).sum(1)
print(f"made up boards: {len(boards):,}, {int((knights > 4).sum()):,} of them with five knights and more, {float(boards[:, 27].float().mean()):.1f} men on average")
for tag, rec, p in (("TREE", sets["TREE"], place), ("DISJOINT", sets["DISJOINT"], place), ("DISJOINT in any order of the table", sets["DISJOINT"], anyhow), ("made up boards", boards, anyhow)):
    L.arrange(p)
    before = seen.clone()
    off = [compare(rec[i:i + N].contiguous(), p) for i in range(0, len(rec), N)]
    text = ", ".join(f"{k} {v:,}" for k, v in zip(FAMILIES, (seen - before).tolist()))
    check(tag, not any(map(sum, off)), f"{sum(a for a, _ in off):,} board lists and {sum(b for _, b in off):,} relation lists of {2 * len(rec):,} views differ. "
          f"Rows compared: {text}")
if touch:
    check("no pair of pawns is told any more", int(seen[1]) == 0)
    seen[1] = seen.max()
check("every family of rows came up", int(seen.min()) > 1000 and int((knights > 4).sum()) > 1000, f"the rarest {int(seen.min()):,} times")
del boards

# ---- the time
rec = torch.cat((sets["TREE"], sets["DISJOINT"]))
batches = {"held-out positions": rec[torch.randperm(len(rec), device=dev, generator=torch.Generator(dev).manual_seed(3))[:N]].contiguous()}
del sets, rec
try:
    batches["a training batch"] = sample.batch(N)
except Exception as e:   # needs a compiler for the feeder and the network
    print(f"no training batch: {type(e).__name__}: {e}")
STAGES = (("the men", "the board table's rows"), ("the board's lists", "pairs of men"), ("pairs", "both sides' pawns"), ("pawns and sums", "keys: lanes"), ("keys", "the book"),
          ("the book", "passed pawns"), ("passed pawns", "the relation table's rows"), ("the relation lists", None))
SOURCE = open(os.path.join(HERE, "lists.h"), encoding="utf-8").read()


def variant(stop=None, **defines):
    """The same kernel, which leaves a position where a stage begins, or with other blocks"""
    V = Lists.__new__(Lists)
    V.__dict__.update(L.__dict__)
    V.defines = dict(L.defines, **defines)
    source = SOURCE
    if stop:
        if SOURCE.count("        // ---- " + stop) != 1:
            raise SystemExit(f"FAIL: lists.h has no stage {stop!r}")
        source = SOURCE.replace("        // ---- " + stop, "        if (n > 0) continue;\n        // ---- " + stop)
    V.mod = Module(source, V.defines, "lists.h", ("-w",))
    V.k = V.mod.kernel("make_lists", carveout="shared")
    return V


def milliseconds(V, rec, slot, runs=30):
    T = Timer()
    for i in range(runs + 4):
        T.on = i >= 4
        with T("t"):
            V(rec, slot)
    return T.report()["t"]


stages = [(name, variant(stop) if stop else L) for name, stop in STAGES]
blocks = [(w, s, variant(WARPS=w, SHARE=s)) for w, s in ((8, 128), (16, 128), (16, 512), (32, 256), (32, 512))]
for name, rec in batches.items():
    _, rel, cnt, key = rows(rec)
    on = torch.arange(rel.shape[1], device=dev) < cnt.view(-1, 1)
    place = by_use(torch.bincount(rel[on], minlength=NREL))
    L.arrange(place)
    for _, V in stages + [b[1:] for b in blocks]:
        V.codes, V.book = L.codes, L.book
    slot = order(rec, key).view_slot
    has = lambda a, b: float(((rel >= a) & (rel < b) & on).any(1).view(2, -1).any(0).float().mean())   # noqa: E731, B023   the share of positions with such a row
    print(f"{name}: {float(cnt.float().mean()):.1f} relation rows a view, {float((cnt > 32).float().mean()):.1%} of the views have more than 32. Positions with a coarse shape "
          f"{has(first[coarse], first[coarse + 1]):.1%}" + (f", on two files {has(first[coarse + 1], first[coarse + 2]):.1%}" if two else "") + f", with a coarse balance or the last one {has(first[passers - 2], first[passers]):.1%}, with a passed pawn's row {has(first[passers], first[passers] + 2 * PASSED_ONE_SIDE):.1%}" + (f", with touching pawns {has(first[-1], NREL):.1%}" if touch else ""))
    whole = milliseconds(L, rec, slot, 200)
    card = subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm,power.draw,clocks_throttle_reasons.active", "--format=csv,noheader,nounits"], capture_output=True, text=True)
    print(f"TIME {name}, all of it: {whole:.3f} ms | clock, watts, limits: {card.stdout.strip()}", flush=True)
    before, text = 0.0, []
    for stage, V in stages:
        t = milliseconds(V, rec, slot)
        text.append(f"{stage} {t - before:.3f}")
        before = t
    print(f"TIME {name}, by stages: " + ", ".join(text), flush=True)
    print(f"TIME {name}, other blocks: " + ", ".join(f"{w} warps with {s} positions {milliseconds(V, rec, slot):.3f}" for w, s, V in blocks), flush=True)
print("ALL CHECKS PASS" if not bad else "FAILED: " + ", ".join(bad), flush=True)
sys.stdout.flush()
os._exit(bool(bad))
