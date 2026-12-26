"""rel.h and rel.py against plain PyTorch, on made up lists whose rows are used as unevenly as the real ones and made up gradients: the lists, the sums, the optimizer's step, several whole
steps, sums that run over, and lazy steps. Then the time of every kernel over 30 steps at full size, for several shapes.
    python t4/rel_test.py [--lists FILE] [--positions 131072]        FILE: real lists, written by t4/rel_stats.py --save"""
import argparse
import os
import subprocess
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from board import slots_for   # noqa: E402
from cuda import Module, Timer   # noqa: E402
from rel import LANES, LOCAL, ROWS, RS, Relation, lanes_of, plain, spread, summable   # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--lists")
ap.add_argument("--positions", type=int, default=131072)
args = ap.parse_args()
dev, SLOTS, LIMIT, UNIT = "cuda", slots_for(args.positions), 127 << 20, 2.0 ** 27
B1, B2, EPS = 0.9, 0.999, 2e-7
gen = torch.Generator(device=dev)
gen.manual_seed(20261225)
rand = lambda *s, dtype=torch.float32: torch.rand(s, device=dev, generator=gen, dtype=dtype)   # noqa: E731
randn = lambda *s: torch.randn(s, device=dev, generator=gen)   # noqa: E731
failed = []


def check(name, ok, text=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {text}", flush=True)
    if not ok:
        failed.append(name)


# ---- made up batches
rank_row = torch.randperm(ROWS, device=dev, generator=gen)   # the rows from the most to the least used one
_k = torch.arange(1, ROWS + 1, device=dev, dtype=torch.float64)
_p = (_k + 33) ** -1.2 * torch.exp(-_k / 30000)              # the first row in a fifth of the views, the first 256 with somewhat over 40 percent of the uses, a long tail
edges = torch.cumsum(_p, 0) / _p.sum()


def made_lists():
    """rel [SLOTS, RS] and cnt [SLOTS]: 26 or 27 rows a slot, 3 percent of the slots empty, a few full, and some rows that only a stretch of slots uses. After a list's end stands anything"""
    cnt = (randn(SLOTS) * 9 + 27.2).round().clamp(7, RS)
    cnt = torch.where(rand(SLOTS) < 0.032, 0, cnt).int()
    cnt[1:4] = RS
    rank = torch.searchsorted(edges, rand(SLOTS, RS, dtype=torch.float64)).clamp(max=ROWS - 1)
    window = torch.arange(SLOTS, device=dev).view(-1, 1) >> 12
    near = (window * 7919 % 20000 + (randn(SLOTS, RS).abs() * 30).long()).clamp(max=ROWS - 1)
    return rank_row[torch.where(rand(SLOTS, RS) < 0.08, near, rank)].int().contiguous(), cnt.contiguous()


def made_gradients(tilted):
    """gx [8, SLOTS, 16] plain pairs: zeros in four of ten places, else of a typical size of 6 with a heavy tail. tilted: a few lanes with a mean far from zero, whose sums leave 16 bits"""
    out = torch.empty((8, SLOTS, 16), dtype=torch.int32, device=dev)
    for t in range(8):
        x = torch.where(rand(SLOTS, 32) < 0.4, 0.0, randn(SLOTS, 32) * 6 * torch.exp(randn(SLOTS, 32) * 0.6))
        for lane, mean in ((37, 40.0), (100, -30.0), (201, 25.0)) if tilted else ():
            if lane // 32 == t:
                x[:, lane % 32] += mean
        if tilted and t == 0:
            x[SLOTS // 3:SLOTS // 3 + 300, 5:8] = 2047.0
        out[t] = plain(x.round().clamp(-2047, 2047).int())
    return out


def flat(rel, cnt):
    """Slot and row of every use"""
    on = torch.arange(RS, device=dev) < cnt.view(-1, 1)
    return torch.arange(len(cnt), device=dev).view(-1, 1).expand(-1, RS)[on], rel[on].long()


# ---- the truth
def true_sums(slot, row, gx):
    """Every row's gradient in whole numbers, added up in fp64"""
    out = torch.empty((ROWS, LANES), dtype=torch.float64, device=dev)
    for t in range(8):
        g, some = lanes_of(gx[t]).double(), torch.zeros((ROWS, 32), dtype=torch.float64, device=dev)
        for a in range(0, len(row), 1 << 21):
            some.index_add_(0, row[a:a + (1 << 21)], g[slot[a:a + (1 << 21)]])
        out[:, 32 * t:32 * t + 32] = some
    return out


def wide(c):
    return torch.where(c == 0, 0, (c + 65536) << 13).int().view(torch.float32)


def fma(a, b, c):   # one rounding to fp32
    return (a.double() * b.double() + c.double()).float()


def true_step(s, sums, gain, rate, root, seed):
    """AdamW with amsgrad in fp32 on the state s (w in 1 / 2^27, the codes m, v and x), its moments rounded at random by the same hash as the kernel's"""
    f = lambda x: torch.tensor(x, dtype=torch.float32, device=dev)   # noqa: E731
    b1, b2, new = f(B1), f(B2), {k: torch.empty_like(x) for k, x in s.items()}
    for a in range(0, ROWS, 1 << 14):
        z = slice(a, min(a + (1 << 14), ROWS))
        g = sums[z].float() * gain
        gg = g * g
        m = fma(b1, (s["m"][z] << 16).view(torch.float32), fma(-b1, g, g))
        v = fma(b2, wide(s["v"][z]), fma(-b2, gg, gg))
        h = (torch.arange(z.start * LANES, z.stop * LANES, device=dev).view(-1, LANES) + spread(seed)) * 0x1E3779B1 & 0xFFFFFFFF
        h = (h ^ h >> 15) * 0x05EBCA77 & 0xFFFFFFFF
        new["v"][z] = (((v.view(torch.int32) + (h >> 3 & 0x1FFF)) >> 13) - 65536).clamp(0, 65535).int()
        new["x"][z] = torch.maximum(s["x"][z], new["v"][z])
        new["m"][z] = ((m.view(torch.int32).long() & 0xFFFFFFFF) + (h >> 14 & 0xFFFF) >> 16).int()
        d = m * f(rate) / (wide(new["x"][z]).sqrt() * f(root) + f(EPS))
        new["w"][z] = (s["w"][z] - torch.round(d.double() * UNIT).clamp(-2.6e8, 2.6e8).int()).clamp(-LIMIT, LIMIT)
    return new


def read(r):
    """A Relation's table as whole numbers [ROWS, 256]"""
    return dict(w=lanes_of(r.hi[:ROWS], True) * 65536 + lanes_of(r.lo), m=lanes_of(r.mo) & 0xFFFF, v=lanes_of(r.ve) & 0xFFFF, x=lanes_of(r.mx) & 0xFFFF)


def write(r, s):
    a = (s["w"] + 32768) >> 16
    r.hi[:ROWS] = summable(a)
    r.lo.copy_(plain(s["w"] - (a << 16)))
    for t, k in ((r.mo, "m"), (r.ve, "v"), (r.mx, "x")):
        t.copy_(plain(s[k]))


def made_state():
    """Weights with some at their limits, moments of a size that suits the gradients, and every fiftieth row as it is before its first use"""
    w = (randn(ROWS, LANES) * 0.1 * UNIT).int().clamp(-LIMIT, LIMIT)
    w[::997, ::3], w[1::991, 1::3] = LIMIT, -LIMIT
    m = (randn(ROWS, LANES) * 1e-7).view(torch.int32) >> 16 & 0xFFFF
    v = (((rand(ROWS, LANES) * 1e-13).view(torch.int32) >> 13) - 65536).clamp(0, 65535)
    x = (v + (rand(ROWS, LANES) * 300).int()).clamp(max=65535)
    m[5::50], v[5::50], x[5::50] = 0, 0, 0
    return dict(w=w, m=m, v=v, x=x)


def signed(m):   # bf16 codes in the order of their values
    return torch.where(m > 32767, 32768 - m, m)


def compare(name, r, old, want, sums):
    have = read(r)
    one = {k: (f(have[k]) - f(want[k])).abs() for k, f in (("m", signed), ("v", lambda c: c), ("x", lambda c: c))}
    same = (one["m"] == 0) & (one["v"] == 0) & (one["x"] == 0)
    way, off = (want["w"] - old["w"]).abs().double(), (have["w"] - want["w"]).abs().double()
    wrong = int((off > torch.where(same, 2 + 4e-6 * way, 2 + 0.02 * way)).sum())
    far, few = sum(int((t > 1).sum()) for t in one.values()), float((~same).float().mean())
    busy, moved = float((sums != 0).float().mean()), float((have["w"] != old["w"]).float().mean())
    check(name, wrong == 0 and far == 0 and few < 1e-3 and busy > 0.3 and moved > 0.8 and int(r.hi[ROWS].abs().max()) == 0,
          f"{wrong} weights off, {far} moments more than one step of their code away and {few:.1e} of them one step, largest difference of a weight {float(off.max()):.0f} / 2^27 of moves up to "
          f"{float(way.max()):.0f}, {busy:.0%} of the weights had a gradient, {moved:.0%} moved, {float((have['w'].abs() == LIMIT).float().mean()):.2%} at their limits")


def same_uses(name, r, slot, row):
    """The units and the rare rows' lists have to hold every use once"""
    count, have = r.count[1:1 + r.n_lists * 8].long(), []
    back = torch.full((r.n_common + r.n_lists * r.n_own,), ROWS, dtype=torch.int64, device=dev)
    back[r.where[r.where >= 0]] = torch.nonzero(r.where >= 0).view(-1)
    stream = torch.repeat_interleave(torch.arange(len(count), device=dev), count)
    u = r.units[stream, torch.arange(len(stream), device=dev) - (torch.cumsum(count, 0) - count)[stream]].long() & 0xFFFFFFFF
    x, y = u[:, 0], u[:, 1]
    more, place = (x >> 31) + 2 * (y >> 31), (x >> 24 & 127) * 8 + (stream & 7)
    r_ = back[torch.where(place < r.n_common, place, place + (stream >> 3) * r.n_own)]
    for k, at in enumerate((x & 4095, x >> 12 & 4095, y & 4095, y >> 12 & 4095)):
        m = more >= k
        have.append((((y >> 24 & 127) * 4096 + at) * (ROWS + 1) + r_)[m])
    many = r.start[1:] - r.start[:-1]
    rare = int(many.sum())
    have.append(r.ent[:rare].long() * (ROWS + 1) + torch.repeat_interleave(torch.arange(ROWS, device=dev), many.long()))
    have, want = torch.sort(torch.cat(have)).values, torch.sort(slot * (ROWS + 1) + row).values
    n, spare = r.numbers(), int(r.users.abs().sum())
    check(name, torch.equal(have, want) and len(want) > 10 * SLOTS and rare > 1000 and spare == 0 and n["rare"] == rare and n["own"] + n["common"] + rare == len(want),
          f"{len(want):,} uses, {n['common'] / len(want):.1%} of common rows, {n['own'] / len(want):.1%} of own ones and {rare / len(want):.1%} of rare ones, {n['units']:,} units with "
          f"{(n['own'] + n['common']) / n['units']:.2f} uses each, longest list {n['uneven']:.3f} times the mean, fullest window of a set {n['fullest']} of {r.own_uses.shape[1]}")


def same_sums(name, r, sums, spills=None):
    hot = r.where >= 0
    have, want = r.sums[r.where[hot]].double(), sums[hot]
    n = int(r.trouble[4])
    check(name, torch.equal(have, want) and float((want != 0).float().mean()) > 0.5 and (spills is None or (n > 0) == spills),
          f"{int((have != want).sum())} of {want.numel():,} sums off, the largest {float(want.abs().max()):,.0f}, {float((want.abs() > 32767).float().mean()):.2%} beyond 16 bits, {n} spills")


print(torch.cuda.get_device_name(0), "| torch", torch.__version__, "|", SLOTS, "slots", flush=True)
batches = [made_lists() for _ in range(3)]
uses = [flat(*b) for b in batches]
many = torch.sort(torch.bincount(uses[0][1], minlength=ROWS), descending=True).values.double()
print("made up lists: " + ", ".join(f"{k} rows {float(many[:k].sum() / many.sum()):.1%}" for k in (1, 256, 760, 1520, 3800, 7600, 15200, 30400)) + f" of the uses, {float(many.sum()) / SLOTS:.1f} a slot, "
      f"{int((many == 0).sum()):,} rows without a user", flush=True)
check("the lists are uneven", 0.3 < float(many[:256].sum() / many.sum()) < 0.6 and int((many == 0).sum()) > 1000, "as they should be")
gain = (rand(LANES) + 0.5) * 1e-9
steep = made_gradients(True)
rate_of = lambda t: 4.4e-4 / (1 - B1 ** t)   # noqa: E731
root_of = lambda t: (1 - B2 ** t) ** -0.5   # noqa: E731

# ---- each kernel by itself
r = Relation(SLOTS)
print(f"compiled in {r.mod.seconds:.1f} s", flush=True)
for k in r.kernels:
    print("   ", k, flush=True)
r.choose(*batches[0])
print(f"    the fullest of the {r.n_lists * 8} lists has {r.even:.4f} times the mean's units in the batch that chose", flush=True)
r.lists(*batches[1])
same_uses("the lists", r, *uses[1])
truth = true_sums(*uses[1], steep)
r.add(steep)
same_sums("the sums", r, truth, True)
short = r.trouble[:4].tolist()
check("room in every list", not any(short), str(short))
s0 = made_state()
write(r, s0)
back = read(r)
check("weights and moments packed", all(torch.equal(back[k], s0[k]) for k in s0) and float((s0["w"].abs() == LIMIT).float().mean()) > 1e-4, "read back as they were written")
r.update(steep, gain, rate_of(50), B1, B2, EPS, root_of(50), 50)
compare("the optimizer's step", r, s0, true_step(s0, truth, gain, rate_of(50), root_of(50), 50), truth)

# ---- whole steps, each one from the state that the step before left
for i in range(3):
    old, truth, t = read(r), true_sums(*uses[i], steep), 51 + i
    r.step(steep, *batches[i], gain, rate_of(t), B1, B2, EPS, root_of(t), t)
    compare(f"whole step {i + 1}", r, old, true_step(old, truth, gain, rate_of(t), root_of(t), t), truth)
del old

# ---- far too large gradients have to be noticed
wild = steep.clone()
wild[:] = plain(torch.full((1, 32), 2047, dtype=torch.int32, device=dev))
r.lists(*batches[0])
r.add(wild)
try:
    r.check()
    check("a list of spills that is too short", False, "nobody noticed")
except RuntimeError as e:
    check("a list of spills that is too short", "spill" in str(e), str(e))
del wild, r, s0, back, truth
torch.cuda.empty_cache()

# ---- gradients that come as summable words
r = Relation(SLOTS, words=True)
r.choose(*batches[0])
as_words = torch.stack([summable(lanes_of(steep[t])) for t in range(8)])
truth, old = true_sums(*uses[1], steep), made_state()
write(r, old)
r.lists(*batches[1])
r.add(as_words)
same_sums("the sums from summable words", r, truth, True)
r.update(as_words, gain, rate_of(9), B1, B2, EPS, root_of(9), 9)
compare("the optimizer's step from summable words", r, old, true_step(old, truth, gain, rate_of(9), root_of(9), 9), truth)
del r, as_words, old, truth, steep
torch.cuda.empty_cache()

# ---- lazy steps: first the formula against one step after the other in fp64
r = Relation(SLOTS, lazy=True)
r.choose(*batches[0])
s0, now = made_state(), 1200
write(r, s0)
r.done = now
r.past.extend((rate_of(t) * (1.3 - t / 2000) / root_of(t), EPS / root_of(t)) for t in range(now - 127, now + 1))
r.last.copy_((now - (rand(ROWS) * 129).long()).int())
last = r.last.long()
r.catch_up(1)
have, some = read(r), slice(0, 6000)
w, m = s0["w"][some].double(), (s0["m"][some] << 16).view(torch.float32).double()
top = wide(s0["x"][some]).double().sqrt()
for t in range(now - 127, now + 1):
    on = (last[some] < t).view(-1, 1)
    m = torch.where(on, m * B1, m)
    w = torch.where(on, (w - m * rate_of(t) * (1.3 - t / 2000) / (top * root_of(t) + EPS) * UNIT).clamp(-LIMIT, LIMIT), w)
way, off = (w - s0["w"][some]).abs(), (have["w"][some] - w).abs()
bent = float((off / (way + 1000)).max())
left = (now - last[some]).view(-1, 1).double()
mm, vv = (have["m"][some] << 16).view(torch.float32).double(), wide(have["v"][some]).double() / (wide(s0["v"][some]).double() * B2 ** left).clamp(min=1e-30)
seen = wide(s0["v"][some]) > 1e-17   # smaller ones fall out of the code's range
check("missed steps at once", bent < 3e-3 and float((way > 1000).float().mean()) > 0.5 and int((r.last != now).sum()) == 0 and float(((mm - m).abs() / m.abs().clamp(min=1e-20))[m.abs() > 1e-20].max()) < 0.0081
      and float((vv[seen] - 1).abs().max()) < 0.0011 and torch.equal(have["x"], s0["x"]),
      f"largest difference {float(off.max()):.1f} / 2^27, {bent:.1e} of the way at most, ways up to {float(way.max()):,.0f}, rows up to {int((now - last).max())} steps behind")
del r, have, w, m, top, way, off, s0, mm, vv
torch.cuda.empty_cache()

# then a lazy table beside one that steps every row every time, both from zero moments
calm = made_gradients(False)
a, b = Relation(SLOTS), Relation(SLOTS, lazy=True)
start = made_state()
for k in "mvx":
    start[k].zero_()
for x in (a, b):
    write(x, start)
    x.choose(*batches[0])
worst, behind = 0.0, 0
LATE = 1000   # the step's number for the bias corrections, which change fast only in the beginning
for t in range(1, 13):
    rel, cnt = batches[t % 3]
    used = torch.bincount(uses[t % 3][1], minlength=ROWS) > 0
    behind += int(((b.last < b.done) & used).sum())
    b.lists(rel, cnt)
    if t > 1:   # what the forward pass would see
        d, way = (read(a)["w"] - read(b)["w"])[used].abs().double(), (read(a)["w"] - start["w"])[used].abs().double()
        worst = max(worst, float(d.mean() / way.mean()))
    for x in (a, b):
        x.step(calm, rel, cnt, gain, rate_of(LATE + t), B1, B2, EPS, root_of(LATE + t), t)
skipped = int((b.last < 12).sum())
b.settle()
A, C = read(a), read(b)
d, way = (A["w"] - C["w"]).abs().double(), (A["w"] - start["w"]).abs().double()
check("lazy steps", worst < 0.01 and float(d.mean() / way.mean()) < 0.01 and float((d > 0.05 * way + 4000).float().mean()) < 1e-4 and skipped > 5000 and behind > 5000,
      f"before a forward pass the rows in use are {worst:.1e} of their way off at most, in the end all rows {float(d.mean() / way.mean()):.1e}, largest {float(d.max()):,.0f} / 2^27 of ways up to {float(way.max()):,.0f}, "
      f"{skipped:,} rows were behind after the last step, {behind:,} were brought up to date before a forward pass")
del a, b, x, start, A, C, d, way
torch.cuda.empty_cache()


# ---- times
def real_lists(path):
    d = torch.load(path, map_location="cpu", weights_only=True)
    out = []
    for cnt, rows in d["batches"]:
        cnt, rel = cnt.int().to(dev), torch.full((d["slots"], RS), ROWS, dtype=torch.int32, device=dev)
        rel[torch.arange(RS, device=dev) < cnt.view(-1, 1)] = rows.int().to(dev)
        out.append((rel, cnt.contiguous()))
    return out


def busy_card(r, rel, cnt):
    """The card's clock and watts in the middle of a second or two of steps"""
    for i in range(300):
        r.lists(rel, cnt)
        r.add(calm)
        r.update(calm, gain, rate_of(LATE), B1, B2, EPS, root_of(LATE), i)
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm,clocks.mem,power.draw,temperature.gpu", "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def timed(what, data, steps=30, watch=False, **shape):
    try:
        r = Relation(SLOTS, **shape)
        r.choose(*data[0])
        r.lists(*data[1 % len(data)])
        r.add(calm)
        truth = true_sums(*flat(*data[1 % len(data)]), calm)
        same_sums(f"{what}, the sums", r, truth)
        write(r, made_state())
        del truth
        T = r.timer = Timer()
        for i in range(steps + 4):
            T.on = i >= 4
            rel, cnt = data[i % len(data)]
            with T("all of it"):
                r.lists(rel, cnt)
                r.add(calm)
                r.update(calm, gain, rate_of(LATE + i), B1, B2, EPS, root_of(LATE + i), i)
        ms, n = T.report(), r.numbers()
        users = int((torch.bincount(flat(rel, cnt)[1], minlength=ROWS) > 0).sum())
        mb = r.traffic(cnt, users)
        parts = ", ".join(f"{k[4:]} {v:.2f} ms" + (f" ({mb[k]:.0f} MB, {mb[k] / v:.0f} GB/s)" if k in mb else "") for k, v in ms.items() if k != "all of it")
        print(f"TIME {what}: {ms['all of it']:.2f} ms | {parts} | uses {n['common'] / 1e6:.2f} M common, {n['own'] / 1e6:.2f} M own, {n['rare'] / 1e6:.2f} M rare, {n['units'] / 1e6:.2f} M units, "
              f"longest list {n['uneven']:.2f} of the mean, fullest window {n['fullest']}, {users:,} rows in use | add_uses {r.k_add.attribute(4)} registers, step_rows {r.k_step.attribute(4)}", flush=True)
        r.check()
        if watch:
            print("     clock, memory clock, watts, degrees under this load:", busy_card(r, rel, cnt), flush=True)
        del r
    except (RuntimeError, SystemExit) as e:   # one shape that does not fit does not end the others
        print(f"TIME {what}: {type(e).__name__} {str(e)[:300]}", flush=True)
        failed.append(what)
    torch.cuda.empty_cache()


# the two long kernels again with a part of their work taken out: what is left, and pieces of rel.h with what stands in their place
FEWER = (("(int)(e.x | e.y)), c = piece(", "0), c = piece("), ("(int)e.y),", "0),"), ("(int)(e.x & e.y));", "0);"))
LOOK = ("if ((f0 | f1 | f2 | f3) & far) {", "if (0) {")
PARTS = (("add_uses", "all of it", ()),
         ("add_uses", "without a look at the old sums", (LOOK,)),
         ("add_uses", "without the adds into shared memory", (LOOK, ("const u32 o0 = atomicAdd(&room[q + w0], v0), o1 = atomicAdd(&room[q + w1], v1), o2 = atomicAdd(&room[q + w2], v2), o3 = atomicAdd(&room[q + w3], v3);",
                                                                     "const u32 o0 = 0u, o1 = 0u, o2 = 0u, o3 = 0u; if ((v0 ^ v1 ^ v2 ^ v3 ^ (u32)q) == 0x12345678u) room[tid] = v0;"))),
         ("add_uses", "with all views from the first window, which the second level cache holds", (("const u32 w = (e.y >> 10) & (127u << 14);", "const u32 w = 0u;"),)),
         ("add_uses", "with one view a unit", FEWER),
         ("add_uses", "without views", (*FEWER, ("g[w | (e.x << 2 & 0x3FFCu)], b", "make_uint4(e.x & 0x00070007u, e.y & 0x00070007u, e.x >> 3 & 0x00070007u, e.y >> 3 & 0x00070007u), b"))),
         ("add_uses", "without units, its start and end alone", (("for (int i = warp; i < n; i += AW) {", "for (int i = n; i < n; i += AW) {"),)),
         ("step_rows", "all of it", ()),
         ("step_rows", "without the views of rare rows", (("to = start[row + 1];", "to = from;"),)),
         ("step_rows", "without writing", (("if (other) hi[at]", "if (other == 0x12345678u) hi[at]"), ("        lo[at] = ", "        if (l[0] == 0x12345678u) lo[at] = "),
                                           ("        mo[at] = ", "        if (m[0] == 0x12345678u) mo[at] = "), ("        ve[at] = ", "        if (v[0] == 0x12345678u) ve[at] = "),
                                           ("if (grown) mx[at]", "if (grown == 0x12345678u) mx[at]"))))


def cut(text, cuts):
    for old, new in cuts:
        if old not in text:
            raise RuntimeError(f"rel.h has no {old[:90]!r}")
        text = text.replace(old, new)
    return text


def parted(data):
    """Where the time of the two long kernels goes"""
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "rel.h"), encoding="utf-8") as f:
        text = f.read()
    r = Relation(SLOTS)
    r.choose(*data[0])
    write(r, made_state())
    r.lists(*data[1 % len(data)])
    for name, what, cuts in PARTS:
        k, T = Module(cut(text, cuts), r.names, "rel.h", options=("-w",)), Timer()
        if name == "add_uses":
            r.k_add = k = k.kernel(name, LOCAL * 64 + 16, "shared")
        else:
            r.k_step = k = k.kernel(name, carveout="cache")
        for i in range(24):
            T.on = i >= 4
            with T(name):
                if name == "add_uses":
                    r.add(calm)
                else:
                    r.update(calm, gain, rate_of(LATE + i), B1, B2, EPS, root_of(LATE + i), i)
        print(f"PART {name} {what}: {T.report()[name]:.2f} ms, {k.attribute(4)} registers", flush=True)


SHAPES = (("40 sets, 256 common rows", {}), ("the same, lazy", dict(lazy=True)), ("masked loads", dict(MASKED=1)), ("16 warps", dict(warps=16)), ("24 warps", dict(warps=24)), ("128 common rows", dict(common=128)),
          ("512 common rows", dict(common=512)), ("20 sets", dict(lists=20)), ("60 sets", dict(lists=60)))
kinds = [("made up", batches)]
if args.lists and os.path.exists(args.lists):
    kinds.append(("real", real_lists(args.lists)))
elif args.lists:
    check("real lists", False, f"there is no {args.lists}")
for name, data in kinds:
    if data[0][0].shape[0] != SLOTS:
        check(f"{name} lists", False, f"{data[0][0].shape[0]} slots, not {SLOTS}")
        continue
    for what, shape in SHAPES[:2] if len(kinds) == 2 and data is batches else SHAPES:
        timed(f"{name} lists, {what}", data, watch=not shape, **shape)
try:
    parted(kinds[-1][1])
except (RuntimeError, SystemExit) as e:   # tells something about the time and nothing about the results
    print(f"PART {type(e).__name__} {str(e)[:500]}", flush=True)
print("memory at most", torch.cuda.max_memory_allocated() // 2 ** 20, "MiB")
print("ALL CHECKS PASS" if not failed else "FAILED: " + ", ".join(failed), flush=True)
sys.exit(bool(failed))
