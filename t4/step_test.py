"""One whole step on real positions against the plain reference pass, then the time of a step.
    python t4/step_test.py FOLDER [bytes | counts | shelter | sides | says | common]
                                                          the folder with the two held-out sets. Needs g++ and libcurl's headers for a batch from the feeder. bytes: lanes in bytes alone. counts:
                                                          rows for the men that are gone, and one block for all numbers of men, alone. says: what else a lane in a byte can say, alone. common: rows
                                                          that all blocks of the board table share, alone"""
import json
import math
import os
import sys
import tempfile
import types

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import heldout   # noqa: E402
import net as files   # noqa: E402
import sample   # noqa: E402
from board import BLOCKS, LANES, ROWS, Board, shut   # noqa: E402
from ref import Reference   # noqa: E402
from rows import FAMILIES, Rows   # noqa: E402
from smalls import FORMS   # noqa: E402
from step import BETAS, EPS, Step   # noqa: E402
from tail import QUICK   # noqa: E402

bad = []


def check(name, ok, text=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name} {text}", flush=True)
    if not ok:
        bad.append(name)


def near(a, b):   # the distance of two gradients over the size of the second
    a, b = a.double().flatten(), b.double().flatten()
    return float((a - b).norm() / b.norm().clamp(min=1e-300)) if float(b.norm()) > 0 else 9.0


net = files.scale(files.read(files.fetch("/tmp/net")), 1 / 0.9685)   # the shipped file's values are smaller than the run's that made it
sets = heldout.load(sys.argv[1])
N = 131072
S = Step(net, N)
print(" | ".join(str(k) for k in (S.lists.k, S.board.k_sort, S.board.k_catch, S.relation.k_sums, S.board.kf, S.tail.k, S.board.kb, S.relation.k_add, S.relation.k_step)), flush=True)
rec = torch.cat((sets["TREE"], sets["DISJOINT"]))
rec = rec[torch.randperm(len(rec), device="cuda", generator=torch.Generator("cuda").manual_seed(3))[:N]]
many = S.choose(rec)
top = torch.sort(many, descending=True).values.double()
share = lambda k: float(top[:k].sum() / top.sum())   # noqa: E731
print("share of the uses by the most used relation rows: " + ", ".join(f"{k} {share(k):.1%}" for k in (256, 1015, 32767, 65535)) + f" | {float(top.sum() / 2 / N):.1f} a view, {int((top == 0).sum())} rows without any. "
      f"Over the tensor cores go {float(S.board.sets.float().mean() * 8):.0f} rows of a block on average")

few = rec[:20000]
w = torch.rand(len(few), device="cuda", generator=torch.Generator("cuda").manual_seed(5)) + 0.5   # the size of the noise below hangs on the draw: 0.05 to 0.07 in eight runs, 0.10 in one


def compare(S, net, least=50, tag="", none=None, room=1):
    """The values of a few positions and one step's gradients against the reference. least: how far the values are from nought in the mean, so that a dead network does not pass. none: weights of
    a block that must not move. room: how many times the usual error the small layers' gradients may have, for networks that nobody has trained as they are"""
    says = S.bytes and S.bytes.get("says")
    R, n, read = Reference(net, bytes=(S.bytes["one"], *S.windows()) if S.bytes else None, says=says), len(few), len(S.board.read)
    v, want = S.values(few), R.values(few)
    off = (v - want).abs()
    size = float(want.abs().mean())
    check(tag + "values", float(off.max()) < 3 and size > least, f"largest difference {float(off.max()):.3f} centipawns, mean {float(off.mean()):.4f}, their own size {size:.0f}")
    S.schedule(lr=4.4e-4, steps=1000)
    loss, g = R.grads(few, w, nest=(*S.nest[:3], (*S.nest, 0)[3], {k: getattr(S.quick, k) for k in QUICK}) if S.quick else None)
    r, o, (gz, value, l1, l2, small) = S.forward(few, w)
    first = gz + S.first[0] if S.quick else None
    if S.quick:
        off, gap = (S.first[1] - g["first"]).abs(), float((g["first"] - want).abs().mean())
        check(tag + "its values", float(off.max()) < 3 and gap > 10, f"largest difference {float(off.max()):.3f} centipawns, mean {float(off.mean()):.4f}, {gap:.0f} from the whole network's")
        for k in QUICK:
            check(f"{tag}gradient of its {k}", near(S.first[4][k], g["quick." + k]) < 3e-3, f"{near(S.first[4][k], g['quick.' + k]):.1e}")
    check(tag + "loss", abs(float(l1.sum() + l2.sum()) / loss - 1) < 1e-4, f"{float(l1.sum() + l2.sum()):.9f} and {loss:.9f}")
    best = (gz - g["z"]).norm(dim=1).argsort()[:-5]   # a unit that crosses its limit by a rounding changes a position's whole gradient
    check(tag + "dL/dz", near(gz, g["z"]) < 1e-2 * room and near(gz[best], g["z"][best]) < 5e-3, f"{near(gz, g['z']):.1e}, without the five worst positions {near(gz[best], g['z'][best]):.1e}")
    for k, k2 in dict(b2="b2", W3="W3", b3="b3", Wo="Wo", bo="bo", draw_b="bd", draw_p="pd").items():
        check(f"{tag}gradient of {k}", near(small[k], g[k2]) < 3e-3 * room, f"{near(small[k], g[k2]):.1e}")
    def own():   # the board table without the rows that all blocks share, whose sums tables() rounds
        kept, S.board.common = S.board.common, None
        w = S.tables()[0]
        S.board.common = kept
        return w
    w0 = own()
    S.board.scales(gz, (few[:, 27].long() - 1) >> 2, first)
    of_rel = g["x"]   # what the relation rows learn from
    if S.bytes and says != "turn":   # a sum beyond the edge is pushed back, and the lane's rows hear nothing else
        R.lanes(few)
        def out(windows, margin):   # which sum of a lane lies farther out, whether it lies out at all, and on which side
            (x1, x0), (y1, y0) = ((y - top, top - wide - y) for y, (top, wide) in zip(R.straight, windows))
            other = torch.maximum(y1, y0) > torch.maximum(x1, x0)
            above, below = torch.where(other, y1, x1), torch.where(other, y0, x0)
            return other, torch.maximum(above, below) > -margin, torch.where(above > below, 1.0, -1.0)
        other, far, way = out(S.windows(), S.board.margin)
        push = torch.where(far, way * S.board.push * S.board.gain, 0)
        g["x"], of_rel = (torch.where(far, push * mine, g["x"]) for mine in (~other, other))
        got, (other, far, _) = S.beyond(few), out(S.windows(last=True), 0.0)
        want = [float((far & m).float().sum() / (2 * n)) for m in (~other, other)]
        check(tag + "lanes beyond", all(abs(a / b - 1) < 1e-3 and b > 0.01 for a, b in zip(got, want)), f"{got[0]:.2f} and {got[1]:.2f} of a view, {want[0]:.2f} and {want[1]:.2f} by hand")
        S.forward(few, w)
    rate, root = 4.4e-4 / (1 - BETAS[0]), (1 - BETAS[1]) ** -0.5
    dw2, dbias = S.board.backward(o, S.lists.lists, gz, o.view_slot.view(2, n), rate, *BETAS, EPS, root, 99, first=first)
    W2 = torch.cat((dw2[:8], dw2[8:]), 1)
    check(tag + "gradient of W2", W2.shape == (8, 2 * read, 9) and near(W2[:, :, :8].transpose(1, 2), g["W2"]) < 1e-2 * room, f"{near(W2[:, :, :8].transpose(1, 2), g['W2']):.1e}")
    check(tag + "gradient of the draw head", near(W2[:, :, 8], g["Wd"]) < 1e-2 * room, f"{near(W2[:, :, 8], g['Wd']):.1e}")
    check(tag + "gradient of the bias", near(dbias, g["x"].sum(0)) < 3e-2, f"{near(dbias, g['x'].sum(0)):.1e}")
    low = lambda p: ((p & 0xFFFF) ^ 0x8000) - 0x8000   # noqa: E731
    gx = torch.stack((low(S.board.gx), (S.board.gx - low(S.board.gx)) >> 16), -1).flatten(2)[:, o.view_slot.long()].transpose(0, 1).reshape(2 * n, 256).float() * S.board.gain[S.board.shared]
    check(tag + "the relation table's lanes", near(gx, of_rel[:, S.board.shared]) < 0.12, f"{near(gx, of_rel[:, S.board.shared]):.1e}, the rounding's own noise")
    rows = R.rows(few)[0]
    G = torch.zeros((BLOCKS * ROWS + 1, LANES), device="cuda")
    for j in range(rows.shape[1]):
        G.index_add_(0, torch.where(rows[:, j] < 0, BLOCKS * ROWS, rows[:, j]).long(), g["x"])
    G = G[:-1]
    if none is not None:
        G = G.masked_fill(none.repeat(BLOCKS, 1), 0)
    if S.board.common:
        got = S.board.dcommon.transpose(1, 2).reshape(-1, LANES)
        want = torch.zeros_like(got)
        for part in Board.shared_rows(len(S.board.dcommon), "cuda"):
            want.index_add_(0, part.view(-1), G)
        check(tag + "the shared parts' gradient", near(got, want) < 0.08 and float((got != 0).float().mean()) > (0.4 if len(S.board.dcommon) < 32 else 0.2), f"{near(got, want):.1e}, the rounding's own noise. {float((got != 0).float().mean()):.0%} of them have one")
        S.board.dcommon.zero_()
    w1 = own()
    moved = (w0 - w1).float() / 2 ** 27
    m, v2 = (1 - BETAS[0]) * G, (1 - BETAS[1]) * G * G
    step = m * rate / (v2.sqrt() * root + EPS)
    mo = S.board.mo.view(BLOCKS, 32, ROWS, 16).transpose(1, 2).reshape(BLOCKS * ROWS, 512)
    mo = (torch.stack((mo & 0xFFFF, (mo >> 16) & 0xFFFF), -1).flatten(1) << 16).view(torch.float32)
    used = float((G != 0).float().mean())
    check(tag + "the table's gradient", near(mo, m) < 0.08 and used > (0.1 if none is not None or getattr(net, "regions", None) else 0.2), f"{near(mo, m):.1e}, the rounding's own noise. {used:.0%} of the weights have one")
    big = torch.topk(G.abs().view(-1), 250000).indices
    moved, step = moved.view(-1)[big], step.view(-1)[big]
    check(tag + "the table's step", near(moved, step) < (0.06 if tag else 0.03), f"{near(moved, step):.1e} for the {len(big)} largest gradients")
    if none is not None:
        check(tag + "weights that stay nought", not bool(w1[none.repeat(BLOCKS, 1)].any()) and float((w1 != 0).float().mean()) > 0.2, f"{float(none.float().mean()):.0%} of the table")


for tag, part in sets.items():
    r = heldout.measure(part, S.values(part))
    print(heldout.text(tag, r), flush=True)


def timed(S, batch, name):
    one = torch.ones(N, device="cuda")
    S.choose(batch)
    S.schedule(lr=1e-5, steps=100000)
    for i in range(264):   # from step 200 on the rows that a batch does not use wait
        S.timer.on = i >= 224
        with S.timer("a step"):
            l = S.train(batch, one)
        if i in (0, 30, 263):
            print(f"step {i}: loss {float(l):.6f}")
    t = S.timer.report()
    print(f"milliseconds on a training batch{name}: " + ", ".join(f"{k} {v:.2f}" for k, v in t.items()) + f" | {1000 / t['a step']:.1f} steps a second", flush=True)


def in_bytes(net, one, tops, says=None, common=None):   # windows half as wide again as the engine's, so that some sums come round and most do not
    T = Step(net, N, bytes=dict(one=one, tops=tops, margin=0.25, push=4, over=1000, says=says), common=common)
    T.windows = lambda last=False: tuple(((round(top * one) if last else top * one * 3 // 2) / one - 0.5 / one, 256 / one * (1 if last else 1.5)) for top in tops)
    T.choose(rec)
    return T


if sys.argv[2:] == ["counts"]:
    table, batch, usual = [0, [b for _ in range(3) for b in range(32)]], sample.batch(N), (90, (1.3, 125 / 90))
    del S
    T = in_bytes(net, *usual)
    compare(T, net, 20, tag="bytes, ", room=3)   # a lane near its window's edge has a mark in the place of its number
    timed(T, batch, ", lanes in bytes")
    for tag, start in (("men that are gone, ", files.with_counts(net)), ("one table, ", files.joined(net, table, rec)), ("one table and men that are gone, ", files.with_counts(files.joined(net, table, rec)))):
        if getattr(start, "counts", False):   # so that these rows say something
            some = start.board.view(-1, 768, LANES)[:, [64 * s + q for s in (0, 1) for q in (*range(1, 8), *range(56, 64))]]
            draw = torch.randn(some.shape, generator=torch.Generator().manual_seed(8)) * 0.05 * (2048 if some.dtype == torch.int16 else 2 ** 27)
            start.board.view(-1, 768, LANES)[:, [64 * s + q for s in (0, 1) for q in (*range(1, 8), *range(56, 64))]] = draw.to(some.dtype)
        T = Step(start, N)
        T.choose(rec)
        compare(T, start, tag=tag, room=2)
        T = in_bytes(start, *usual)
        compare(T, start, 20, tag=tag + "bytes, ", room=3)
        T = in_bytes(start, *usual)
        T.board.push, T.board.margin = 0.0, -1e9
        compare(T, start, 20, tag=tag + "bytes without marks, ")
        del T.windows
        timed(T, batch, f", lanes in bytes, {tag[:-2]}")
    raise SystemExit(f"{len(bad)} checks fail: {', '.join(bad)}" if bad else 0)
if sys.argv[2:] == ["shelter"]:   # one table with rows for the men that are gone, once with two sets of rows by the own king's shelter, then with his row telling it or both kings', and three tables with such a row
    one, two, batch, usual = [0, [b for _ in range(3) for b in range(32)]], [9, [32 * c + b for _ in range(3) for c in range(2) for b in range(32)]], sample.batch(N), (90, (1.3, 125 / 90))
    del S
    single = files.with_counts(files.joined(net, one, rec))
    double, told, both, three = files.joined(single, two, rec), files.with_shelter(single, 4), files.with_shelter(single, 2), files.with_shelter(files.joined(net, [0, [*range(96)]], rec), 3)
    raw = rec[:4000]
    for kind in (1, 2, 3, 4):
        board, plain, wrong, kinds = Rows(net.pawn, net.baln, "cuda", one, True, True, kind)(raw)[0].cpu().numpy(), raw.cpu().numpy(), 0, set()
        for v, got in enumerate(board):   # by its definition
            view, i = divmod(v, len(plain))
            occ = int.from_bytes(bytes(plain[i, :8]), "little")
            men = {q: int(plain[i, 8 + k // 2] >> 4 * (k % 2)) & 15 for k, q in enumerate(q for q in range(64) if occ >> q & 1)}
            king, other = (next(q for q, c in men.items() if c == 5 + 6 * s) for s in (view, 1 - view))
            turn = (56 if view else 0) ^ (7 if king % 8 < 4 else 0)
            own, its = ({q ^ turn for q, c in men.items() if c == 6 * s} for s in (view, 1 - view))
            at = lambda q, up, side: 8 * ((q ^ turn) // 8 + up) + (q ^ turn) % 8 + side if 0 <= (q ^ turn) % 8 + side < 8 else -1   # noqa: E731
            mid, on = min((king ^ turn) % 8, 6) - (king ^ turn) % 8, lambda men, side, most: any(at(king, up, side) in men for up in range(1, most + 1))   # noqa: E731
            want = sum(x << k for k, x in enumerate((not any(at(king, up, mid) in own for up in range(-7, 8)), on(own, mid, 2), on(its, mid - 3, 3), on(its, mid - 2, 3), on(its, mid - 1, 4), on(its, mid + 1, 4)))) if kind == 4 else sum(1 << k for k in range(6) if (any(at(king, up, k % 3 - 1) in (its if k > 2 else own) for up in range(1, 5 if k > 2 else 3)) if kind == 3 else
                                                    at(other, -1, k - 4) in its if kind == 2 and k > 2 else at(king, 1 + k // 3, k % 3 - 1) in own))
            mine = [x % 768 - 640 for x in got.tolist() if x >= 0 and 640 <= x % 768 < 704]
            wrong += mine != [want]
            kinds.add(want)
        check(f"the king's row, form {kind}", wrong == 0 and len(kinds) > 30, f"{wrong} of {len(board):,} views differ from a plain count, {len(kinds)} kinds of shelter")
    a, b, c, d = (in_bytes(x, *usual).values(few) for x in (single, double, told, both))
    check("two equal sets of rows say what one said", float((a - b).abs().max()) < 0.01 and float(a.abs().mean()) > 1, f"{float((a - b).abs().max()):.1e} centipawns apart")
    check("equal rows of the king say what his one row said", float((a - c).abs().max()) < 0.01 and float((a - d).abs().max()) < 0.01, f"{float((a - c).abs().max()):.1e} and {float((a - d).abs().max()):.1e} centipawns apart")
    a, b = (in_bytes(x, *usual).values(few) for x in (net, three))
    check("so with three tables", float((a - b).abs().max()) < 0.01, f"{float((a - b).abs().max()):.1e} centipawns apart")
    noise = lambda x: torch.randn(x.shape, generator=torch.Generator().manual_seed(8)) * 0.05 * (2048 if x.dtype == torch.int16 else 2 ** 27)   # noqa: E731
    double.board[32 * 768:64 * 768] += noise(double.board[32 * 768:64 * 768]).to(double.board.dtype)
    for x, many in ((told, 32), (both, 32), (three, 96)):
        x.board.view(-1, 768, LANES)[:many, 640:704] += noise(x.board.view(-1, 768, LANES)[:many, 640:704]).to(x.board.dtype)
    for tag, start in (("the king's row tells of his file and the pawns that come, ", told), ("the king's row tells both shelters, ", both), ("three tables whose king's row tells of both sides' pawns before him, ", three)):
        T = in_bytes(start, *usual)
        compare(T, start, 20, tag=tag, room=3)
        T = in_bytes(start, *usual)
        T.board.push, T.board.margin = 0.0, -1e9
        compare(T, start, 20, tag=tag + "without marks, ", room=2)   # noise stands in rows that training has made, so a few positions carry most of the gradient
        del T.windows
        timed(T, batch, f", {tag[:-2]}")
    raise SystemExit(f"{len(bad)} checks fail: {', '.join(bad)}" if bad else 0)
if sys.argv[2:] == ["sides"]:   # a third layer that also reads the second one's sums below nought
    batch, start, usual = sample.batch(N), files.with_sides(net), (90, (1.3, 125 / 90))
    off = (Step(start, N).values(few) - S.values(few)).abs()
    check("with nought for the new weights the network says what it said", float(off.max()) < 0.01, f"{float(off.max()):.1e} centipawns apart")
    del S
    start.W3[:, :, 8:] = torch.randn(start.W3[:, :, 8:].shape, generator=torch.Generator().manual_seed(8)) * net.W3.std()
    T = Step(start, N)
    T.choose(rec)
    compare(T, start, tag="both sides, ", room=3)
    T = in_bytes(start, *usual)
    compare(T, start, 20, tag="both sides, bytes, ", room=3)
    del T.windows
    timed(T, batch, ", both sides, lanes in bytes")
    raise SystemExit(f"{len(bad)} checks fail: {', '.join(bad)}" if bad else 0)
if sys.argv[2:] == ["common"]:
    batch = sample.batch(N)
    del S
    for how, kind in ((None, "both"), (None, "ways"), ("bytes", "both"), ("bytes", "all"), ("bytes", "men"), ("bytes", "near"), ("bytes", "ways"), ("bytes", "kings"), ("bytes", "tree")):
        tag = f"shared by {kind}, " + ("bytes, " if how else "")
        if how:
            T = in_bytes(net, 90, (1.3, 125 / 90), common=kind)
            T.board.push, T.board.margin = 0.0, -1e9
        else:
            T = Step(net, N, common=kind)
            T.choose(rec)
        T.board.common["w"].copy_(torch.randn(T.board.common["w"].shape, device="cuda", generator=torch.Generator("cuda").manual_seed(6)) * 0.03)
        T.board.renew_common()
        both = types.SimpleNamespace(**vars(net))
        both.board = T.tables()[0].cpu()
        check(tag + "they change the table", float((both.board / 2.0 ** 27 - net.board / 2048.0).abs().mean()) > 0.02)
        compare(T, both, 20, tag=tag, room=2)
        if T.bytes:
            del T.windows
        timed(T, batch, f", {tag[:-2]}")
    raise SystemExit(f"{len(bad)} checks fail: {', '.join(bad)}" if bad else 0)
if sys.argv[2:] == ["says"]:
    batch, start = sample.batch(N), files.drawn(net, seed=1, alike=True)   # what a run from nothing begins with, and relation rows that say something
    start.rel = torch.randn(net.rel.shape, generator=torch.Generator().manual_seed(2)) * 0.1
    del S
    for says, tops in (("turn", (0, 0)), ("signed", (128 / 90, 128 / 90))):
        T = in_bytes(start, 90, tops, says)
        T.board.push, T.board.margin = 0.0, -1e9
        compare(T, start, 1, tag=says + ", ")
        if says == "signed":
            T = in_bytes(start, 90, tops, says)
            compare(T, start, 1, tag="signed with marks, ", room=3)
        del T.windows
        timed(T, batch, f", lanes in bytes, {says}")
        T.bytes["over"] = 1   # the file's windows
        whole = types.SimpleNamespace(**vars(start))
        (whole.board, whole.rel), whole.bytes = T.tables(), T.in_steps()
        for name, to in dict(W2="W2", b2="b2", W3="W3", b3="b3", Wo="Wo", bo="bo", draw="Wd", draw_b="bd", draw_p="pd", bias="bias").items():
            setattr(whole, to, T.tail.state()[name].cpu())
        path = os.path.join(tempfile.mkdtemp(), "says.nnue")
        files.write(path, whole)
        there = Reference(files.read(path))
        off = (T.values(few) - there.values(few, "engine")).abs()
        check(f"{says}, the file", there.says == says and float(off.max()) < 5, f"it says {there.says}, its values lie at most {float(off.max()):.2f} centipawns from the trainer's, {float(off.mean()):.3f} in the mean")
    raise SystemExit(f"{len(bad)} checks fail: {', '.join(bad)}" if bad else 0)
compare(S, net)
for one, tops in ((90, (1.3, 125 / 90)), (63, (95 / 63, 104 / 63)), (40, (1.5, 2.5))):
    T = in_bytes(net, one, tops)
    compare(T, net, 20, f"bytes of {one} steps, ", room=3)
if sys.argv[2:] == ["bytes"]:
    batch = sample.batch(N)
    timed(S, batch, "")
    timed(T, batch, ", lanes in bytes")
    raise SystemExit(f"{len(bad)} checks fail: {', '.join(bad)}" if bad else 0)
some, kept = few[few[:, 27] < 29], {k: v.clone() for k, v in S.tail.state().items()}   # a position that is marked for the readout above reads as in the network whose readouts have moved down by one
marked = some.clone()
marked[:, 26] |= 128
above, own = S.values(marked), S.values(some)
S.tail.load({k: v if k == "bias" else v.roll(-1, 0) for k, v in kept.items()})
S.refresh()
moved = S.values(some)
S.tail.load(kept)
S.refresh()
check("the readout next door", float((above - moved).abs().max()) < 0.1 and float((above - own).abs().mean()) > 1, f"{float((above - moved).abs().max()):.1e} centipawns apart, {float((above - own).abs().mean()):.0f} from its own")
for nest in ((0, 256, 0.3), (256, 512, 0.3), (0, 256, 0.1, 0.05)):   # the lanes of the relation rows, and others, and a floor
    T = Step(net, N, nest=nest)
    T.choose(rec)
    compare(T, net, tag=f"a quick look {nest}, ")
for form in ("pairs", "pawns", "fours"):   # the second layer reads products with gates. Such a run's start, whose small layers are drawn at random
    start = files.gated(net, form)
    T = Step(start, N)
    T.choose(rec)
    compare(T, start, 3, form + ", ", shut("cuda") if form == "pawns" else None)
    if form == "fours":
        print(f"{T.opened(few):.1%} of the gates are open")
tables = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "regions.json"), encoding="utf-8"))
for fact in (0, 1, 3, 4, 5, 6, 7, 9):   # regions of the king's places, alone and with a fact that chooses between two sets of rows
    start = files.joined(net, [fact, tables[str(fact)]], rec)
    T = Step(start, N)
    T.choose(rec)
    far = heldout.measure(sets["DISJOINT"], T.values(sets["DISJOINT"]))["loss"] / heldout.measure(sets["DISJOINT"], S.values(sets["DISJOINT"]))["loss"] - 1
    check(f"regions with the fact {fact} begin near the network", 0 <= far < 0.6, f"{far:+.2%} of its loss on games")   # least squares over whole positions come only 5 to 10 percent nearer than the means
    if not fact:   # before compare(), which takes a step
        off = (Step(files.spread(start), N).values(few) - T.values(few)).abs()
        check("regions in the engine's blocks", float(off.max()) < 1, f"largest difference {float(off.max()):.3f} centipawns")
    compare(T, start, tag=f"regions with the fact {fact}, ")
del T

# the forms of smalls.py begin where the network stands, and what they share with it has the same gradient
wn, kn = S.shares(few, w)
S.load_net(net)
_, o, (gz, value, l1, l2, small) = S.forward(few, w)
for form in FORMS:
    gz2, value2, m1, m2, small2 = Step(net, 1024, small=form).tail.run(few.view(torch.int64), o.view_slot, S.board.zs, wn, kn)
    if small2["b3"].shape[1] == 64:   # what a unit's two sums learn is together what its one sum learns
        small2.update({k: small2[k][:, :32] + small2[k][:, 32:] for k in ("W3", "b3")})
    small2["W3"] = small2["W3"][:, :, :8]
    off, same = float((value2 - value).abs().mean()), max(near(gz2, gz), *(near(small2[k], small[k]) for k in small))
    check(f"small layers, {form}", off < (1e-3 if form == "sides" else 5) and same < (1e-4 if form == "sides" else 0.2) and abs(float(m2.sum() / l2.sum()) - 1) < 1e-5,
          f"values {off:.2e} centipawns from today's form, gradients {same:.1e}")

T = Step(net, 1024, decided=(800, 0.3)).tail   # a loss that cares less for decided positions: the same with their weights cut by hand
label = few[:, 24:26].contiguous().view(torch.int16).view(-1).float().clamp(-1500, 1500)
cut = torch.where((torch.minimum(value.abs(), label.abs()) >= 800) & (value * label > 0), wn * 0.3, wn)
got, by_hand = T.run(few.view(torch.int64), o.view_slot, S.board.zs, wn, kn), S.tail.run(few.view(torch.int64), o.view_slot, S.board.zs, cut, kn)
check("decided positions", near(got[0], by_hand[0]) < 1e-5 and near(got[2], by_hand[2]) < 1e-6 and 0.05 < float((cut != wn).float().mean()) < 0.9, f"{float((cut != wn).float().mean()):.0%} of them weigh less")

T = Step(net, 1024, uneven=2).tail   # a value that is too high weighs three times as much
cut = torch.where(value > label, wn * 3, wn)
got, by_hand = T.run(few.view(torch.int64), o.view_slot, S.board.zs, wn, kn), S.tail.run(few.view(torch.int64), o.view_slot, S.board.zs, cut, kn)
check("an uneven loss", near(got[0], by_hand[0]) < 1e-5 and near(got[2], by_hand[2]) < 1e-6 and 0.2 < float((cut != wn).float().mean()) < 0.8, f"{float((cut != wn).float().mean()):.0%} of the values are too high")

T = Step(net, 1024, level=(200, 0.4)).tail   # an even position weighs two fifths
cut = wn * (0.4 + 0.6 * value.abs() / 200).clamp(max=1)
got, by_hand = T.run(few.view(torch.int64), o.view_slot, S.board.zs, wn, kn), S.tail.run(few.view(torch.int64), o.view_slot, S.board.zs, cut, kn)
check("even positions", near(got[0], by_hand[0]) < 1e-5 and near(got[2], by_hand[2]) < 1e-6 and 0.1 < float((cut != wn).float().mean()) < 0.95, f"{float((cut != wn).float().mean()):.0%} of them weigh less")

T = Step(net, 1024, held=0.1).tail   # an error of a tenth and more pulls as one of a tenth does
far = (torch.sigmoid(value / 400) - torch.sigmoid(label / 400)).abs()
cut = torch.where(far > 0.1, wn * (0.1 / far) ** 2, wn)
got, by_hand = T.run(few.view(torch.int64), o.view_slot, S.board.zs, wn, kn), S.tail.run(few.view(torch.int64), o.view_slot, S.board.zs, cut, kn)
check("a held pull", near(got[0], by_hand[0]) < 1e-5 and near(got[2], torch.where(far > 0.1, wn * 0.01 * (3 * far - 0.2), by_hand[2])) < 1e-5 and 0.02 < float((cut != wn).float().mean()) < 0.9, f"{float((cut != wn).float().mean()):.0%} of the errors are held")

T = Step(net, 1024, power=4).tail   # the fourth power of the error
cut = wn * far * 4 / 3
got, by_hand = T.run(few.view(torch.int64), o.view_slot, S.board.zs, wn, kn), S.tail.run(few.view(torch.int64), o.view_slot, S.board.zs, cut, kn)
check("another power", near(got[0], by_hand[0]) < 1e-5 and near(got[2], by_hand[2] * 0.75) < 1e-5)

for power in (2, 3):   # curves that are the logistic function change nothing, and others give the slope of the loss that they make
    T = Step(net, 1024, power=power).tail
    ask = lambda: T.run(few.view(torch.int64), o.view_slot, S.board.zs, wn, kn)   # noqa: E731
    straight, by_hand = [[(k - 32) * 0.125 for k in range(65)]] * 8, ask()
    T.bend(straight)
    got = ask()
    same = max(near(got[0], by_hand[0]), near(got[2], by_hand[2]))
    T.bend([[x * (0.6 + 0.05 * b + 0.4 * abs(math.tanh(x))) + 0.02 * b for x in row] for b, row in enumerate(straight)])
    got, bo, slope = ask(), T.bo.clone(), 0.0
    for sign in (1, -1):
        T.bo.copy_(bo + sign * 0.004)
        slope = slope + sign * torch.zeros(8, dtype=torch.float64, device="cuda").index_add_(0, (few[:, 27].long() - 1) >> 2, ask()[2].double()) / 0.008
    T.bo.copy_(bo)
    off = near(got[4]["bo"], slope)
    check(f"curves, power {power}", same < 1e-4 and off < 0.02 and near(got[0], by_hand[0]) > 0.02, f"straight ones {same:.1e} from none, bent ones have the slope of their own loss to {off:.1e}")

P = files.read(files.fetch("/tmp/net"))   # a network without a family of rows is the one whose rows are nought
P.rel[slice(*FAMILIES["pairs"])] = 0
P = files.scale(P, 1 / 0.9685)
a, b = Step(net, N, without=["pairs"]).values(few), Step(P, N).values(few)
check("a family left out", float((a - b).abs().max()) < 1e-3 and float((a - S.values(few)).abs().mean()) > 0.5, f"{float((a - b).abs().max()):.1e} centipawns from the network whose rows are nought, "
      f"{float((a - S.values(few)).abs().mean()):.1f} from the whole one")
del P, T, a, b, got, by_hand

batch = sample.batch(N)
one = torch.ones(N, device="cuda")
for form in (None, "a quick look", "pairs", "fours"):
    S = Step(net, N, nest=(0, 256, 0.3) if form else None) if form in (None, "a quick look") else Step(files.gated(net, form), N)
    timed(S, batch, f" with {form}" if form else "")
for form in FORMS:
    S = Step(net, N, small=form)
    S.choose(batch)
    S.schedule(lr=1e-5, steps=100000)
    for i in range(24):
        S.timer.on = i >= 4
        with S.timer("a step"):
            S.train(batch, one)
    t = S.timer.report()
    print(f"with the small layers' form {form}: tail {t['tail']:.2f} ms, {1000 / t['a step']:.1f} steps a second")
print("memory at most", torch.cuda.max_memory_allocated() // 2 ** 20, "MiB")
print("ALL CHECKS PASS" if not bad else "FAILED: " + ", ".join(bad), flush=True)
sys.exit(bool(bad))
