"""The two held-out sets and the numbers that judge a network on them.

    sets = load(folder)                      {"DISJOINT": records, "TREE": records}, uint8 [n, 32] on the card
    r = loss(sets["DISJOINT"], predict)      a dict of numbers, predict(rec) gives the values [m] in centipawns for the side to move
    print(text("DISJOINT step 0", r))        the same two lines that the former trainer printed, and the loss by the number of men behind the first

DISJOINT holds positions of games that no network has trained on, TREE positions from inside Stockfish's search. No network may ever train on either.

The numbers are those of evaluate_disjoint() in trainer/resident_train.py and its successors, whose [GATE ...] lines all our networks were judged by: the mean cube of
the distance between s(p / 400) and s(t / 400) over the quiet positions, s the logistic function, p the value and t the label cut at 1,500 centipawns either way. How
the values themselves were computed there, see ref.py's rounding "bf16"."""
import glob
import hashlib
import lzma
import math
import os
import pathlib

import numpy as np
import torch

SETS = {"DISJOINT": ("jantail.000.lcr", 336261, "5acfc7d39cbabda89caaaa28da4b89c9d15e9b80143efa1d9251ade191ebf844"),
        "TREE": ("tree.000.lcr", 585979, "ea4d7eee7154399c8c721e377dcc52462cb0ad7c1eb4b7a2422df108882117ba")}
RULER = {"OWN": ("own20k.lcr", 20000, "d9ae321d5151b59318cd862291b8e46b49f295d173ccd606a665855cd5a61fc4")}   # ends of our engine's own searches with Leela's values, for as_large() where ours() are missing
OURS = {"off": ("off-held", 1931957987501, 400000), "own": ("own-held", 1060000, 296005), "tree": ("tree-held", 1060000, 418834),   # packages in the store, their version and rows, see ours()
        "still": ("still-held-luxpack", 1060000, 351608)}
PHASES = (0.23, 0.54, 0.23)   # what a position with 26 men and more, with 13 to 25 and with fewer counts in our games, by how often a search asks for one and what an error costs there
SCALE, CLIP = 400.0, 1500.0
WORTH = (1, 3, 3, 5, 9, 0, -1, -3, -3, -5, -9, 0)   # pawns by a man's code, for White

# Positions with a clear edge for White, who is to move. A network's value for them does not depend on what a set of positions leaves out.
KNOWN = (("Q", "4r1k1/1p3ppp/p7/3Q4/8/1P4P1/P4P1P/3R2K1 w"),                # a queen up
         ("R", "8/8/4k3/8/2R5/8/4K3/8 w"),                                   # a rook against the bare king
         ("Rp", "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w"),                            # a rook up with pawns
         ("N", "2r2rk1/pp3ppp/2n1p3/3pP3/3P4/P1N2N2/1P3PPP/2R2RK1 w"))      # a knight up


def load(folder, device="cuda", sets=SETS):
    """The sets from a folder: the record file itself, or packed as .xz, or that cut into parts (.xz.aa, .xz.ab and so on). The records' number and sum are checked."""
    out = {}
    for tag, (name, many, sha256) in sets.items():
        path = os.path.join(folder, name)
        parts = [p for p in (path, path + ".xz") if os.path.exists(p)][:1] or sorted(glob.glob(glob.escape(path) + ".xz.*"))
        if not parts:
            raise FileNotFoundError(f"no {name}, {name}.xz or {name}.xz.aa in {folder}")
        raw = b"".join(pathlib.Path(p).read_bytes() for p in parts)
        if parts != [path]:
            raw = lzma.decompress(raw)
        got = hashlib.sha256(raw).hexdigest()
        if len(raw) != 32 * many or got != sha256:
            raise ValueError(f"{name}: {len(raw):,} bytes with the sum {got}, not {32 * many:,} with {sha256}")
        out[tag] = torch.from_numpy(np.frombuffer(raw, np.uint8).reshape(-1, 32).copy()).to(device)
    return out


def singles(path):
    """The records of a binpack that holds single positions, all of them marked as quiet"""
    b, rows, at = np.fromfile(path, np.uint8), [], 0
    while at < len(b):
        n = int.from_bytes(b[at + 4:at + 8].tobytes(), "little")
        rows.append(b[at + 8:at + 8 + n].reshape(-1, 34))
        at += 8 + n
    b = np.concatenate(rows)
    out = np.zeros((len(b), 32), np.uint8)
    out[:, :8] = b[:, 7::-1]
    row, square = np.nonzero(np.unpackbits(out[:, :8], axis=1, bitorder="little"))
    men = np.bincount(row, minlength=len(b))
    k = np.arange(len(row)) - (np.cumsum(men) - men)[row]
    c = np.stack((b[:, 8:24] & 15, b[:, 8:24] >> 4), 2).reshape(-1, 32)[row, k].astype(np.int64)
    # twice the kind of man and one more for Black. 12 is a pawn that has just made a double step, 13 and 14 are rooks that may castle, 15 is Black's king when Black is to move
    kind = np.select((c < 12, c == 12, c == 15), (c >> 1, 0, 5), 3)
    black = np.select((c < 12, c == 12, c == 15), (c & 1, square > 31, 1), c == 14)
    code = (kind + 6 * black).astype(np.uint8)
    for half in (0, 1):
        m = k % 2 == half
        out[row[m], 8 + k[m] // 2] |= code[m] << 4 * half
    out[:, 26], out[:, 27] = 1, men
    out[row[c == 15], 26] = 0
    score = b[:, 26].astype(np.int64) << 8 | b[:, 27]
    out[:, 24:26] = np.where(score & 1, -((score + 1) >> 1), score >> 1).astype("<i2").view(np.uint8).reshape(-1, 2)
    return out


def packed(path):
    """The records of a luxpack file, all of its positions in their order"""
    import feed
    b, odds, at, out, counts = np.fromfile(path, np.uint8), feed.table(), 0, [], np.zeros(4, np.int64)
    rec, few, state = np.empty((1 << 17, 32), np.uint8), np.empty((1 << 17, 32), np.uint8), np.zeros(1, np.uint64)
    while at < len(b):
        name, n = b[at:at + 4].tobytes(), int.from_bytes(b[at + 4:at + 8].tobytes(), "little")
        if name == b"LUXB":
            k = feed.library().feed_decode(b[at + 8:].ctypes.data, n, odds, state.ctypes.data, 2, 1000, rec.ctypes.data, few.ctypes.data, len(rec), counts.ctypes.data)
            if k < 0:
                raise ValueError(f"{path}: a broken block at byte {at:,}")
            out.append(rec[:k].copy())
        at += 8 + n
    return np.concatenate(out)


def ours(folder, device="cuda"):
    """Our own held-out positions, each scored by Leela alone: one quiet move by chance off her games, the positions of a test of ours, those that our searches asked for in its games, and the sharp ones among
    them with what they are worth without the capture. No network of ours has trained on them"""
    import store
    out = {}
    for tag, (package, version, many) in OURS.items():
        lux = package.endswith("-luxpack")
        path = store.get(package, version, "rows.luxpack" if lux else "rows.binpack", os.path.join(folder, package))
        rec = (packed if lux else singles)(path)
        os.remove(path)
        if len(rec) != many:
            raise ValueError(f"{package}: {len(rec):,} positions, not {many:,}")
        out[tag] = torch.from_numpy(rec).to(device)
    return out


def labels(rec):
    """The labels in centipawns for the side to move, cut at 1,500, and the best moves' kinds: 0 quiet, 1 a capture, 2 in check"""
    return rec[:, 24:26].contiguous().view(torch.int16).view(-1).float().clamp(-CLIP, CLIP), (rec[:, 26].long() >> 1) & 3


def loud(rec, which=1):
    """Those of the records in which the side to move can win something at once and is not in check, marked as quiet ones, so that measure() counts them all. which 2: where the best move takes nothing"""
    from feed import library
    a = rec.cpu().numpy()
    yes = np.zeros(len(a), np.uint8)
    library().feed_loud(a.ctypes.data, len(a), yes.ctypes.data)
    out = rec[torch.from_numpy(yes).bool().to(rec.device) & (((rec[:, 26] >> 1) & 3) < (2 if which == 1 else 1))].clone()
    out[:, 26] &= 0xF9
    return out


def edge(rec):
    """What the side to move is up in material, in pawns"""
    codes = torch.stack((rec[:, 8:24] & 15, rec[:, 8:24] >> 4), 2).view(-1, 32).long()
    there = torch.arange(32, device=rec.device) < rec[:, 27:28]
    white = (torch.tensor(WORTH, device=rec.device)[codes] * there).sum(1)
    return torch.where((rec[:, 26] & 1) == 1, white, -white)


def knowledge(p, t, men, power=3, part=None):
    """The loss with the best straight line through the values of each of the eight readouts. A few hundred steps on another mix of positions shift every readout's size and offset and with them the
    loss by several percent, although the network knows no more than before. This number leaves both out. From quiet positions alone. power: of the distance, the loss has 3. part [n]: the
    positions over which the mean goes"""
    x, y, g = p / SCALE, torch.sigmoid(t / SCALE), (men.long() - 1) >> 2
    many = torch.bincount(g, minlength=8).clamp(min=1)
    a, b, best = x.new_ones(8), x.new_zeros(8), x.new_full((8,), float("inf"))
    for wide in (0.4, 0.15, 0.05, 0.02):   # a grid around the best line so far, finer every time
        a0, b0 = a.clone(), b.clone()
        for i in range(-4, 5):
            for j in range(-4, 5):
                a1, b1 = a0 + wide * i / 4, b0 + wide * j / 4
                now = torch.zeros(8, device=x.device).index_add_(0, g, (torch.sigmoid(a1[g] * x + b1[g]) - y).abs() ** power) / many
                better = now < best
                a, b, best = torch.where(better, a1, a), torch.where(better, b1, b), torch.where(better, now, best)
    if part is not None:
        return float(((torch.sigmoid(a[g] * x + b[g]) - y).abs() ** power)[part].double().mean())
    return float((best * many).sum() / len(x))


@torch.no_grad()
def measure(rec, p):
    """The numbers of one set from its values p [n]"""
    t, kind = labels(rec)
    quiet, off = kind == 0, (p - t).abs().double()
    if len(p) != len(rec) or not bool(quiet.any()):
        raise ValueError(f"{len(p)} values for {len(rec)} positions, {int(quiet.sum())} of them quiet")
    cubes = (torch.sigmoid(p / SCALE) - torch.sigmoid(t / SCALE)).abs() ** 3
    near = t.abs() < 800
    r = {"loss": float(cubes[quiet].double().mean()), "mae": float(off.mean()), "n": len(p),
         "corr": float(torch.corrcoef(torch.stack((p[near], t[near])).double())[0, 1])}
    phase = (rec[:, 27] < 26).int() + (rec[:, 27] < 13).int()   # the three tables of the first layer
    r["men"] = [float(cubes[quiet & (phase == k)].double().mean()) for k in range(3)]
    r["known"] = knowledge(p[quiet], t[quiet], rec[:, 27][quiet])
    for k, name in enumerate("qci"):
        if bool((kind == k).any()):
            r[name] = float(off[kind == k].mean())
    e = edge(rec)
    for pawns, name in ((3, "piece"), (5, "rook"), (9, "queen")):   # the side that is up: its mean value and its mean label
        m = quiet & (e.abs() == pawns)
        if int(m.sum()) >= 100:
            side = torch.sign(e[m]).double()
            r[name] = float((p[m] * side).mean()), float((t[m] * side).mean())
    return r


@torch.no_grad()
def ruler(rec, p, each=None, fine=False):
    """What games pay for, as the logarithm of a mean square: of the distance in points of expected score where Leela is under 0.9, behind the best slope and offset of each phase, the phases weighed by
    PHASES. On the positions out of our own searches it put all eleven steps between our networks since gen768s in the right order, and in December 2026 0.01 less was worth 6 Elo at 20,000 nodes. It compares
    networks that learned from the same kinds of positions: one that has learned more from the kind that is read looks better than it plays. each: a list that gets the logarithm of each phase, 26 men and more, 13 to 25, fewer.
    fine: the best slope and offset together. The steps of ten centipawns, which look for the slope without the offset, read 0.4 to 0.6 percent more, and that differs by up to 0.15 between two networks"""
    cp = rec[:, 24:26].contiguous().view(torch.int16).view(-1).double()
    low, high = -torch.ones_like(cp), torch.ones_like(cp)
    for _ in range(40):   # q of 660.6 q / (1 - 0.9751875 q^10)
        q = (low + high) / 2
        less = 660.6 * q / (1 - 0.9751875 * q ** 10) < cp
        low, high = torch.where(less, q, low), torch.where(less, high, q)
    phase, out = (rec[:, 27] < 26).int() + (rec[:, 27] < 13).int(), 0.0
    for k, share in enumerate(PHASES):
        m = (q.abs() < 0.9) & (phase == k)
        v, want = p[m].double(), 50 * (1 + q[m])
        apart, spread = lambda s: 100 * torch.sigmoid(v / s) - want, lambda e: float((e - e.mean()).square().mean())
        if fine:
            a, b = 100.0, 900.0
            while b - a > 0.1:
                c, d = (2 * a + b) / 3, (a + 2 * b) / 3
                a, b = (a, d) if spread(apart(c)) < spread(apart(d)) else (c, b)
            off = apart((a + b) / 2)
        else:
            off = min((apart(s) for s in range(100, 900, 10)), key=lambda e: float(e.square().mean()))
        one = math.log(spread(off))
        out += share * one
        if each is not None:
            each.append(one)
    return out


def finer(ours, values):
    """ruler() with `fine` on our calm sets and their mean. Between two finished networks it is sure to 0.07 percent. values(rec): what a network says"""
    r = {tag: ruler(ours[tag], values(ours[tag]), fine=True) for tag in ("off", "own", "tree") if tag in ours}
    return f"mean {sum(r.values()) / len(r):.4f} (" + " ".join(f"{tag} {x:.4f}" for tag, x in r.items()) + ")" if r else "not read"


def size(rec, p):
    """How large a network's values are: centipawns for a point of Leela's expected score from -1 to 1, by the straight line through the quiet positions that Leela has below 0.6. A search's
    margins are made for values of one size, so a new network is brought to that of the one before it"""
    cp, kind = labels(rec)
    q = cp.double() / 660.6   # the labels' own scale is 660.6 q / (1 - 0.9751875 q^10)
    q = q * (1 - 0.9751875 * q ** 10)
    m = (kind == 0) & (q.abs() < 0.6)
    q, v = q[m] - q[m].mean(), p[m].double()
    return float((q * v).sum() / (q * q).sum())


def as_large(sets, new, old):
    """By how much a network's values are to be multiplied to have another one's size, the mean over some sets of positions. new and old give a set's values. A set of 20,000 had called two networks alike
    that lie 1.4 percent apart on each of the three large ones"""
    return math.prod(size(rec, old(rec)) / size(rec, new(rec)) for rec in sets) ** (1 / len(sets))


@torch.no_grad()
def loss(rec, predict, part=8192):
    """measure() of what predict(rec) says, asked for a part of the set at a time"""
    return measure(rec, torch.cat([predict(rec[a:a + part]).float() for a in range(0, len(rec), part)]))


def text(tag, r):
    kinds = " ".join(f"{k}={r[k]:.1f}" for k in "qci" if k in r)
    up = " ".join(f"{k} {r[k][0]:+.0f}/{r[k][1]:+.0f}" for k in ("piece", "rook", "queen") if k in r)
    return (f"[{tag}] loss={r['loss']:.6f} MAE={r['mae']:.1f}cp ({kinds}) corr(|t|<800)={r['corr']:.3f} | quiet material up, pred/label: {up or '-'} | {r['n']:,} positions | "
            f"with 26 men and more {r['men'][0]:.6f}, 13 to 25 {r['men'][1]:.6f}, 12 and fewer {r['men'][2]:.6f} | "
            f"with the best line for each readout {r['known']:.9f}\n"
            f"[GATE {tag}] loss={r['loss']:.9f}")


def record(fen, label=0):
    """The 32 bytes of a position given by the first two fields of its FEN"""
    board, to_move = fen.split()[:2]
    men, rank, file = {}, 7, 0
    for ch in board:
        if ch == "/":
            rank, file = rank - 1, 0
        elif ch.isdigit():
            file += int(ch)
        else:
            men[8 * rank + file] = "PNBRQKpnbrqk".index(ch)
            file += 1
    codes = bytearray(16)
    for k, square in enumerate(sorted(men)):
        codes[k // 2] |= men[square] << 4 * (k % 2)
    return sum(1 << s for s in men).to_bytes(8, "little") + bytes(codes) + int(label).to_bytes(2, "little", signed=True) + bytes([to_move == "w", len(men)]) + bytes(4)


def records(fens, device="cuda"):
    return torch.tensor(list(b"".join(record(f) for f in fens)), dtype=torch.uint8, device=device).view(-1, 32)
