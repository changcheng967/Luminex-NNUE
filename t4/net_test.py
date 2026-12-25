"""Checks net.py, rows.h with rows.py, ref.py and heldout.py on the card:

    python t4/net_test.py FOLDER [--work DIR] [--positions 20000] [--plain 1000]

FOLDER holds the two held-out sets (heldout.load says in which forms). The public network is downloaded into DIR. The first positions of each set go through the plain numpy
and Python rows (all of their board rows, the relation rows of --plain of them) and have losses of their own, then both sets are read whole. Every check prints one line and
the test goes on after a failure. It ends with NET_TEST PASSED, or with what failed and exit code 1."""
import argparse
import copy
import os
import struct
import sys
import tempfile
import time

import numpy as np
import torch

import heldout
import net as N
import rows as R
from ref import READOUTS, Reference

# What the run that made the public file printed at its end (trainer/ in this repository and its successors). Its gates read the readouts before they were rounded to int8, in
# bf16 arithmetic. The file was written after that, with int8 readouts and all values scaled by one factor, which the test finds. (value, label) are means over quiet positions.
LOG = {"DISJOINT": dict(loss=0.000689127, mae=112.5, q=96.1, c=172.5, i=269.6, corr=0.771, piece=(603, 736), rook=(1256, 1420), queen=(1358, 1497)),
       "TREE": dict(loss=0.004140764, mae=282.9, q=282.9, corr=0.777, piece=(886, 1099), rook=(1249, 1406), queen=(1421, 1479))}
LOG_KNOWN = dict(Q=1457, R=1325, Rp=1676, N=1273)
LOG_SIZE = 0.07156                                                      # the mean size of a relation weight

START, BAD = time.time(), []


def say(text):
    print(text, flush=True)


def title(text):
    say(f"\n== {text} ({time.time() - START:.0f} s)")


def check(good, what):
    say(f"{'ok  ' if good else 'FAIL'}  {what}")
    if not good:
        BAD.append(what)


def against(parts, raw):
    """The parts that are not the bytes of raw at their places: [(name, bytes that differ)]"""
    at, off = 0, []
    for name, part in parts:
        mine, theirs = np.frombuffer(part, np.uint8), raw[at:at + len(part)]
        at += len(part)
        bad = len(mine) if len(mine) != len(theirs) else int(np.count_nonzero(mine != theirs))
        if bad:
            off.append((name, bad))
    return off if at == len(raw) else off + [("the length", abs(len(raw) - at))]


def the_file(work):
    title("the file")
    path = N.fetch(work)
    net, raw = N.read(path), np.fromfile(path, np.uint8)
    say(f"{os.path.basename(path)}, {len(raw):,} bytes, sum {N.SHA256}")
    for name in ("board", "bias", "rel", "pawn", "baln") + READOUTS[:6]:
        t = getattr(net, name)
        share = int(torch.count_nonzero(t)) / t.numel()
        say(f"      {name:5} {str(t.dtype)[6:]:8} {str(list(t.shape)):14} from {float(t.min()):.6g} to {float(t.max()):.6g}, {share:.2%} not zero")
        if share < 0.05:
            check(False, f"{name} holds almost nothing")
    size, top, empty = float(net.rel.short().abs().float().mean()) / 128, float((net.rel.short().abs() == 127).float().mean()), float((net.rel == 0).all(1).float().mean())
    check(abs(size / LOG_SIZE - 1) < 0.01, f"a relation weight's mean size is {size:.5f}, the log has {LOG_SIZE}. At the clip {top:.4%} (log 0.0139%), rows of zeros {empty:.1%} (log 3.7%)")

    back = os.path.join(work, "back.nnue")
    clipped = N.write(back, net)
    same = N.digest(back) == N.SHA256
    os.remove(back)
    check(same, "read and written again it has the same bytes" + ("" if same else f", but for {against(N.pieces(net), raw)[:12]}"))
    check(not any(clipped.values()), f"nothing had to be clipped: {clipped}")

    floats = copy.copy(net)
    floats.board, floats.bias, floats.rel = net.board.float() / 2048, net.bias.float() / 2048, net.rel.float() / 128
    off = against(N.pieces(floats), raw)
    check(not off, f"with its tables in fp32 it makes the same bytes{'' if not off else f', but for {off[:12]}'}")
    floats.board, floats.rel = net.board.int() * 65536 + 12345, net.rel.int() * 2 ** 20 - 23456
    off = against(N.pieces(floats), raw)
    check(not off, f"with its tables in the trainer's int32 it makes the same bytes{'' if not off else f', but for {off[:12]}'}")
    floats.rel = net.rel.short() * 16
    rel, cut = N.whole(floats.rel, N.STEPS["rel", torch.int16], 127, torch.int8, True)
    check(torch.equal(rel, net.rel) and not cut, "the relation table as int16 in steps of 1/2048 makes the same rows")
    del floats, rel

    q, cut = N.whole(torch.tensor([20.0, -20.0, 0.5 / 2048, -0.5 / 2048, 1.5 / 2048, 0.49 / 2048]), 2048, 32767, torch.int16, False)
    check(q.tolist() == [32767, -32767, 1, -1, 2, 0] and cut == 2, f"the board's steps: halves go away from zero, 16 and more is clipped: {q.tolist()}, {cut} clipped")
    q, cut = N.whole(torch.tensor([1.0, -1.0, 0.5 / 128, 1.5 / 128, 2.5 / 128, -2.5 / 128]), 128, 127, torch.int8, True)
    check(q.tolist() == [127, -127, 0, 2, 2, -2] and cut == 2, f"the relation table's steps: halves go to the even one, beyond 127 is clipped: {q.tolist()}, {cut} clipped")

    tails = raw[len(raw) - sum(len(p) for _, p in N.readouts(net)):]
    bare = copy.copy(net)
    bare.kept = {}
    off, t8 = against(N.readouts(bare), tails), N.tail8(bare)
    away = {name: (t8[name][1].view(torch.int32) - net.kept[name][1].view(torch.int32)).abs() for name in t8}
    say("      from the fp32 readouts alone these scales come out as a neighbour of the file's: "
        + ", ".join(f"{name} {int((a > 0).sum())} of {a.numel()} by {int(a.max())} in the last place" for name, a in away.items())
        + ". A scale is 127 over the row's largest weight, that weight is 127 over the scale, and both quotients are rounded. write() keeps the file's scale for a row nobody changed")
    check(all("scale" in name for name, _ in off) and max(int(a.max()) for a in away.values()) <= 2, f"nothing else differs without the kept rows ({sum(n for _, n in off)} bytes in {len(off)} parts)")

    k, want = 1.0371, tails.copy()
    for b in range(N.BUCKETS):   # the last eight bytes of a readout are its output's bias and scale
        at = (b + 1) * len(tails) // N.BUCKETS - 8
        bias, s = struct.unpack_from("<2f", want, at)
        struct.pack_into("<2f", want, at, bias * k, s / k)
    off = against(N.readouts(N.scale(net, k)), want)
    check(not off, f"scale() by {k} makes the bytes that the same change of the file makes{'' if not off else f', but for {off}'}")
    return net


def the_rows(rows, net, sets, positions, plain):
    """The kernel's rows against the plain ones. Returns the records that had all of them worked out in plain Python, with their rows."""
    title("the rows")
    say(f"      rows.h compiled in {rows.module.seconds:.1f} s, {rows.kernel}, {len(rows.shapes):,} and {len(rows.balances):,} slots")
    shapes, balances = ({k: i for i, k in enumerate(keys.tolist())} for keys in (net.pawn, net.baln))
    names = ("attacks", "pairs of pawns", "exact shapes", "coarse shapes", "listed balances", "other balances", "own passed pawns", "the other side's")
    edges = np.cumsum([0, R.ATTACKS, R.PAIRS, len(shapes), R.COARSE_SHAPES, len(balances), 1, R.PASSED_ONE_SIDE, R.PASSED_ONE_SIDE])
    uses, picks = np.zeros(len(names), np.int64), []
    for tag, rec in sets.items():
        part = rec[:positions]
        raw, m = part.cpu().numpy(), len(part)
        board, rel, cnt, key = (t.cpu().numpy() for t in rows(part))
        squares, keys = R.plain_board(raw)
        good = (np.sort(board, 1) == np.sort(squares, 1)[:, 32:]).all(1) & (key == keys)
        check(m > 0 and bool(good.all()) and (board >= 0).sum() == 2 * raw[:, 27].astype(np.int64).sum(), f"{tag}: the board rows and keys of {len(good):,} views are numpy's in {int(good.sum()):,}, {(board >= 0).sum() / len(good):.2f} rows a view")
        uses += np.histogram(rel[np.arange(R.CAP) < cnt[:, None]], edges)[0]
        wrong, some = 0, np.unique(np.linspace(0, m - 1, plain).astype(int))
        for i in some:
            two = R.plain_relations(raw[i], shapes, balances, rows.attack_table)
            wrong += sum(want != sorted(rel[v, :cnt[v]].tolist()) for v, want in zip((i, m + i), two))
            picks.append((raw[i], [squares[v][squares[v] >= 0] for v in (i, m + i)], two))
        check(wrong == 0, f"{tag}: the relation rows of {2 * len(some):,} views in plain Python, {wrong} differ. The kernel has {cnt.mean():.2f} a view, at most {cnt.max()}")
    say("      relation rows by family: " + ", ".join(f"{n} {u:,}" for n, u in zip(names, uses)))
    check(all(u > 0 for n, u in zip(names, uses) if n != "other balances"), "every family of rows is in use")
    tree, probes = sets["TREE"], heldout.records([fen for _, fen in heldout.KNOWN])
    for name, rec, mean, most in (("the first 131,072 of TREE", tree[:131072], "19.00", 65), ("the last 61,691 of TREE", tree[524288:], "19.01", 60), ("the four former probes", probes, "16.38", 31)):
        cnt = rows(rec)[2]
        got = f"{int(cnt.sum()) / len(cnt):.2f}", int(cnt.max())
        check(got == (mean, most), f"{name}: {got[0]} relation rows a view, at most {got[1]} (log {mean} and {most})")
    return picks


def plain_value(net, readouts, record, board, rel):
    """The engine's evaluation in numpy's whole numbers, from the file's numbers and one record's rows in both views"""
    lanes, one = [], np.float32
    for view in (0, 1):
        x = net.bias.numpy().astype(np.int64) + net.board.numpy()[board[view]].sum(0, dtype=np.int64)
        x[:N.LANES] += 16 * np.clip(net.rel.numpy()[rel[view]].sum(0, dtype=np.int64), -511, 511)
        c = np.clip(x, 0, 2048)
        lanes.append((c * c * 127 + (1 << 21)) >> 22)
    b = (int(record[27]) - 1) >> 2

    def layer(name, bias, h):
        q, s = (t[b].numpy() for t in readouts[name])
        total = (q.astype(np.int64) @ h).astype(one)                                                    # exact, then turned into fp32
        return (total.astype(np.float64) * (one(1) / (s * one(127))) + getattr(net, bias)[b].numpy()).astype(one)   # rounded once

    def steps(y):
        c = np.clip(y, one(0), one(1))
        return np.rint(c * c * one(127)).astype(np.int64)

    h = np.concatenate(lanes if record[26] & 1 else lanes[::-1])
    return float(one(layer("Wo", "bo", steps(layer("W3", "b3", steps(layer("W2", "b2", h)))))) * one(300))


def the_values(ref, net, sets, picks):
    title("values")
    readouts = N.tail8(net)
    rec = torch.from_numpy(np.stack([r for r, _, _ in picks])).to(ref.board.device)
    want = torch.tensor([plain_value(net, readouts, *p) for p in picks], dtype=torch.float32)
    got = {k: ref.values(rec, k).cpu() for k in ("engine", "float", "bf16")}
    off = (got["engine"] - want).abs()
    check(len(want) > 0 and torch.equal(got["engine"], want), f"the engine's arithmetic: {int((off == 0).sum())} of {len(want)} values are to the last bit those of whole numbers in numpy, the largest difference is {float(off.max()):.3g} centipawns")
    say(f"      from these values the float readouts are {float((got['float'] - want).abs().mean()):.2f} centipawns away on average and {float((got['float'] - want).abs().max()):.1f} at most, the former gates' bf16 {float((got['bf16'] - want).abs().mean()):.2f} and {float((got['bf16'] - want).abs().max()):.1f}")
    for tag, some in sets.items():
        x = ref.lanes(some[:4096])
        inside = float(((x > 0) & (x < 1)).float().mean())
        check(inside > 0.05, f"{tag}: {inside:.1%} of the first layer's sums lie between 0 and 1, {float((x >= 1).float().mean()):.1%} at 1 and above. The largest is {float(x.abs().max()):.2f}, the engine holds up to 16")

    turned = lambda board: "/".join(reversed(board.split("/"))).swapcase()   # noqa: E731   the same position with the colours changed
    start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR"
    boards = [("the start position", start), ("a pawn up (no pawn on f7)", start.replace("pppppppp", "ppppp1pp")), ("a rook up (none on a8)", "1" + start[1:]), ("a queen up (none on d8)", start.replace("rnbqk", "rnb1k"))]
    boards += [(f"former probe {name}", fen.split()[0]) for name, fen in heldout.KNOWN]
    v = {}
    for side, fens in (("White to move", [f"{b} w" for _, b in boards]), ("Black to move", [f"{b} b" for _, b in boards]), ("colours changed", [f"{turned(b)} b" for _, b in boards])):
        rec = heldout.records(fens, ref.board.device)
        v[side] = {k: ref.values(rec, k).tolist() for k in ("float", "engine")}
    for i, (name, board) in enumerate(boards):
        say(f"      {name:28} White to move {v['White to move']['engine'][i]:+8.1f} (float readouts {v['White to move']['float'][i]:+8.1f}), Black to move {v['Black to move']['engine'][i]:+8.1f}   {board}")
    white = v["White to move"]["engine"]
    check(white == v["colours changed"]["engine"], "every one of them has the same value with the colours changed")
    check(abs(white[0]) < 100 and white[0] < white[1] < white[2] < white[3] and white[2] > 200 and white[3] > 400, "start, pawn, rook and queen up come in this order")
    return dict(zip(LOG_KNOWN, white[4:]))


def the_losses(ref, sets, positions, known):
    title("losses")
    p, t0 = {}, time.time()
    for k in ("float", "engine", "bf16"):
        p[k] = {tag: ref.values(rec, k) for tag, rec in sets.items()}
        torch.cuda.synchronize()
    say(f"      every position read three times in {time.time() - t0:.1f} s")
    for tag, rec in sets.items():
        for k in ("float", "engine"):
            r = heldout.loss(rec[:positions], lambda some: ref.values(some, k))
            say(heldout.text(f"{tag} first {positions:,}, {k}", r))
            same = heldout.measure(rec[:positions], p[k][tag][:positions])["loss"]
            check(r["n"] == positions and abs(r["loss"] / same - 1) < 1e-5, f"loss() of those {r['n']:,} positions is what their values say, {same:.9f}")
    for tag, rec in sets.items():
        for k in ("float", "engine"):
            say(heldout.text(f"{tag} the file as it is, {k}", heldout.measure(rec, p[k][tag])))

    ours = {tag: heldout.measure(rec, p["bf16"][tag]) for tag, rec in sets.items()}
    ups = [(tag, name) for tag in LOG for name in ("piece", "rook", "queen")]
    factor = sum(ours[t][n][0] for t, n in ups) / sum(LOG[t][n][0] for t, n in ups)
    say("      the file's values over those of the run that made it: " + ", ".join(f"{t} {n} up {ours[t][n][0] / LOG[t][n][0]:.4f}" for t, n in ups)
        + ", former probes " + ", ".join(f"{n} {known[n] / LOG_KNOWN[n]:.4f}" for n in LOG_KNOWN))
    check(all(abs(ours[t][n][0] / LOG[t][n][0] / factor - 1) < 0.015 for t, n in ups) and all(abs(known[n] / LOG_KNOWN[n] / factor - 1) < 0.05 for n in LOG_KNOWN), f"one factor explains all of them: {factor:.4f}")
    check(all(abs(ours[t][n][1] - LOG[t][n][1]) < 0.51 for t, n in ups), "the labels' means in those positions are the log's: " + ", ".join(f"{ours[t][n][1]:.1f}" for t, n in ups))
    for tag, rec in sets.items():
        for k in ("bf16", "float", "engine"):
            r, log = heldout.measure(rec, p[k][tag] / factor), LOG[tag]
            say(heldout.text(f"{tag} over the factor, {k}", r) + f", {r['loss'] / log['loss'] - 1:+.2%} from the log's {log['loss']:.9f}")
            if k == "bf16":
                near = all(abs(r[n] / log[n] - 1) < 0.02 for n in ("mae", "q", "c", "i") if n in log)
                check(abs(r["loss"] / log["loss"] - 1) < 0.03 and near and abs(r["corr"] - log["corr"]) < 0.006,
                      f"{tag}: loss, errors by kind (log {log['mae']}: " + " ".join(f"{n}={log[n]}" for n in "qci" if n in log) + f") and correlation (log {log['corr']}) are those of the run that made the file")


def the_gradient(ref, sets):
    title("the gradient")
    rec, device = torch.cat([r[:4096] for r in sets.values()]), ref.board.device
    loss, g = ref.grads(rec)
    x = ref.lanes(rec)
    p, draw = ref.tail(ref.shares(x, rec), rec)
    check(abs(loss / float(ref.loss(p, draw, rec)) - 1) < 1e-5, f"the loss of {len(rec):,} records in parts and in one: {loss:.9f}")
    for k, v in g.items():
        say(f"      {k:3} {str(list(v.shape)):14} norm {float(v.norm()):.4g}, largest {float(v.abs().max()):.4g}, {int(torch.count_nonzero(v)) / v.numel():.1%} not zero")
    check(all(bool(torch.isfinite(v).all()) and int(torch.count_nonzero(v)) > 0 for k, v in g.items() if k != "pd"), "every gradient is finite and not zero")
    lane = g["x"].square().mean(0).sqrt()
    say("      a lane's gradient in the root mean square, from the smallest lane to the largest: " + ", ".join(f"{float(q):.3g}" for q in torch.quantile(lane, torch.tensor([0, 0.01, 0.1, 0.5, 0.9, 0.99, 1.0], device=device))))

    # the readouts' gradient against the loss itself in fp64, a small step to either side along a random direction
    torch.manual_seed(1)
    x, P = x.double(), {k: v.double() for k, v in ref.P.items()}
    D = {k: torch.randn_like(v) * float(v.abs().mean().clamp(min=1e-3)) for k, v in P.items()}

    def at(e):
        Q = {k: v + e * D[k] for k, v in P.items()}
        with torch.no_grad():
            return float(ref.loss(*ref.tail(ref.shares(x, rec, P=Q), rec, P=Q), rec))
    slope, want = (at(1e-5) - at(-1e-5)) / 2e-5, sum(float((g[k].double() * D[k]).sum()) for k in P)
    check(abs(slope / want - 1) < 2e-3, f"along a random direction of the readouts the loss changes by {slope:.9g} a step, the gradient says {want:.9g}")


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("folder")
    a.add_argument("--work", default=os.path.join(tempfile.gettempdir(), "t4net"))
    a.add_argument("--positions", type=int, default=20000)
    a.add_argument("--plain", type=int, default=1000)
    a = a.parse_args()
    say(f"{time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())} UTC, {torch.cuda.get_device_name(0)}, PyTorch {torch.__version__}, numpy {np.__version__}, Python {sys.version.split()[0]}")
    net = the_file(a.work)
    title("the held-out sets")
    sets = heldout.load(a.folder)
    say("      " + ", ".join(f"{k} {len(v):,} records" for k, v in sets.items()) + ", their sums are right")
    ref = Reference(net)
    picks = the_rows(ref.rows, net, sets, a.positions, a.plain)
    known = the_values(ref, net, sets, picks)
    the_losses(ref, sets, a.positions, known)
    the_gradient(ref, sets)
    say(f"\n{torch.cuda.max_memory_allocated() / 1e9:.1f} GB of the card at most, {time.time() - START:.0f} s")
    if BAD:
        raise SystemExit("NET_TEST FAILED:\n  " + "\n  ".join(BAD))
    say("NET_TEST PASSED")


if __name__ == "__main__":
    main()
