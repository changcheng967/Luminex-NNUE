"""The network's file, read and written, for the trainer of the T4.

    path = fetch(folder)       the network that the engine ships, downloaded and its sum checked
    net = read(path)           the file as a plain object
    write(path, net)           the object as a file that the engine takes
    net = scale(net, k)        a network whose every value is k times the given one's
    net = rounded(net)         the same network with its two tables as write() would write them
    net = with_shapes(net, k)  the same network with more pawn shapes in its vocabulary
    net = with_counts(net)     the same network with rows for the men that are gone
    net = with_touch(net, t)   the same network with rows for the two by two squares in which pawns touch, in the place of its pairs of pawns
    net = with_cells(net, q, c) the same network with more than one row for busy attacks, by the answer to a slow question
    net = with_sides(net)      the same network with a third layer that also reads the second one's sums below nought

What the object holds after read(), all of it in the processor's memory:
    board   int16 [73728, 1024]      the board table by block, man (type, then own or other side) and square, in steps of 1/2048
    bias    int32 [1024]             the first layer's bias in the same steps
    rel     int8 [121724, 256]       the relation table in steps of 1/128
    pawn, baln   int64               the keys of the two vocabularies in ascending order: pawn shapes and balances of material
    W2 [8, 8, 2048], b2 [8, 8]       the eight readouts in fp32: the second layer, the side to move's 1,024 lanes first,
    W3 [8, 32, 8], b3 [8, 32]        the third layer, [8, 32, 16] with both sides of the second one's sums, see SIDES in tail.h
    Wo [8, 32], bo [8]               and the output, to be multiplied by 300 for centipawns
    Wd [8, 2048], bd [8], pd [8]     the draw head: weights, bias and the factor of the value's size. The file has none, so read() begins it at zero and write() leaves it out
    kept                             the readouts as the file had them, see tail8()

write() takes the board and the relation table also in fp32 (1.0 is the top of the activation) and as the trainer has them, int32 in steps of 2 to the minus 27th, the
relation table also as int16 in steps of 1/2048, and the bias in fp32. It rounds and clips them as trainer/quantize_i8.py --rows and the conversion after it did.
The format is LNT8 of layout 2: docs/NNUE.md of https://github.com/changcheng967/Luminex describes the network, load_stream() in its src/nnue.cpp reads the file.

A network whose lanes the engine keeps in bytes has `bytes`: (steps to 1.0, the upper end of the window of the board's sums in such steps, that of the relation table's), see BYTES in board.h. Its file
begins with LNY8. There both tables are int8 and the bias int32 in these steps, and the header names the three numbers in the places of the grids and of the pawn pairs. read() gives its tables and its
bias in fp32."""
import copy
import hashlib
import math
import os
import shutil
import struct
import time
import types
import urllib.request

import numpy as np
import torch

from board import GATES, relation_lanes, shut

# V8's first network, where all runs of V8 began
URL = "https://github.com/changcheng967/Luminex/releases/download/engine-archives/luminex_gen1024w_02q_i8.nnue"
SHA256 = "f1a2ec1d80676988938382e289589e70d247cff8c63b046e90ce33b4b5f73cec"
MAIN = (URL.replace("02q", "05q"), "1f6a05a464265c967d8a522885c7633e4d60310f8077c14f819caca64d7a7e42")   # the one whose size a new file's values get, since the search has been tuned with it

L1, L2, L3, BUCKETS = 1024, 8, 32, 8
LANES = 256                                        # the lanes that the relation table feeds
BOARD_ROWS = 96 * 768
ONE = [0, [*range(32)] * 3]                        # the regions of a network with one board table for all numbers of men, see REGIONS in rows.h. Its file has that table alone
EACH = [0, [*range(96)]]                           # those of a network with a block for each place of the king and number of men. Only SHELTER in rows.h needs them named, and a file does not
ATTACK_ROWS, COARSE_SHAPES, COARSE_ON_TWO, PASSED_ROWS, TOUCH_ROWS = 55960, 1296, 252, 10368, 1575
LAYERS = (("W2", "b2", L2, 2 * L1), ("W3", "b3", L3, L2), ("Wo", "bo", 1, L3))   # weights, bias, outputs, inputs
STEPS = {("rel", torch.int16): 2.0 ** -4, ("board", torch.int32): 2.0 ** -16, ("rel", torch.int32): 2.0 ** -20}   # one step of the trainer's forms of a table in the file's steps
# the file's own form of a table: its kind, how many steps make 1.0, the largest number on either side, and whether halves go to the even neighbour or away from zero
FORMS = {"board": (torch.int16, 2048, 32767, False), "bias": (torch.int32, 2048, 2 ** 31 - 1, False), "rel": (torch.int8, 128, 127, True)}


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while part := f.read(1 << 22):
            h.update(part)
    return h.hexdigest()


def fetch(folder, url=URL, sha256=SHA256, tries=5):
    """The file's path in a folder. It is downloaded unless it lies there whole."""
    path = os.path.join(folder, url.rsplit("/", 1)[1])
    os.makedirs(folder, exist_ok=True)
    for k in range(tries):
        if os.path.exists(path) and digest(path) == sha256:
            return path
        try:
            with urllib.request.urlopen(url, timeout=60) as r, open(path + ".part", "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            os.replace(path + ".part", path)
        except OSError as e:
            print(f"download {k + 1} of {tries}: {e}", flush=True)
            time.sleep(5)
    if os.path.exists(path) and digest(path) == sha256:
        return path
    raise ValueError(f"{url} did not come whole in {tries} tries")


def header(rows, layout=2, bytes=None, board=BOARD_ROWS):   # L1, L2, L3, board rows, buckets, relation lanes and rows, log2 of the board's steps to 1.0 and of its steps in a relation step, pawn pairs in contact alone, layout
    return (b"LNY8" if bytes else b"LNT8", L1, L2, L3, board, BUCKETS, LANES, rows, *(bytes or (11, 4, 0)), layout)


def read(path):
    net = types.SimpleNamespace(kept={})
    with open(path, "rb") as f:
        def numbers(form):
            raw = f.read(struct.calcsize(form))
            if len(raw) != struct.calcsize(form):
                raise ValueError(f"{path} ends too early")
            return struct.unpack(form, raw)

        def block(kind, *shape, counted=True):   # a tensor, after its number of elements where the file gives one
            n = math.prod(shape)
            if counted and numbers("<i") != (n,):
                raise ValueError(f"{path}: a part that should be {shape} has another size")
            a = np.fromfile(f, kind, n)
            if a.size != n:
                raise ValueError(f"{path} ends too early")
            return torch.from_numpy(a.reshape(shape))

        head = numbers("<4s11i")
        board, rows = head[4], head[7]
        net.bytes = head[8:11] if head[0] == b"LNY8" else None
        if board not in (BOARD_ROWS, BOARD_ROWS // 3) or head[:11] != header(rows, 2, net.bytes, board)[:11] or head[11] & 7 not in (2, 3, 4) or head[11] >> 9:
            raise ValueError(f"{path} is no network of this shape: {head}")
        net.told = head[11] >> 7   # 128 to 384 more: some men have another row by how they stand to the pawns
        net.counts, net.shelter, sides = head[11] & 7 == 4, (head[11] >> 3 & 3) + (head[11] >> 4 & 4), 1 + (head[11] >> 5 & 1)   # layout 4 is layout 3 for a network that has rows for the men that are gone, 8 to 24 and 64 more say that the king's row tells his shelter, 32 more that the third layer reads both sides
        if board < BOARD_ROWS:
            net.regions = copy.deepcopy(ONE)
        elif head[11] & 7 > 2:   # layout 3: the fact, its answers and the board table's blocks, a byte each, stand before the board
            fact, classes = numbers("<2i")
            net.regions = [fact, list(numbers(f"<{96 * classes}B"))]
        elif net.shelter:
            net.regions = copy.deepcopy(EACH)
        net.board, net.bias, net.rel = block(np.int8 if net.bytes else np.int16, board, L1), block(np.int32, L1), block(np.int8, rows, LANES)
        net.board = torch.cat((net.board, net.board.new_zeros(BOARD_ROWS - board, L1)))
        if net.bytes:
            net.board, net.bias, net.rel = (t.float() / net.bytes[0] for t in (net.board, net.bias, net.rel))
        many, = numbers("<i")
        if many not in (3, 4, 5):
            raise ValueError(f"{path}: other families of rows than pawn shapes, balance, passed pawns, touching pawns and cells")
        net.touch, keys = many > 3, []
        for tag, rest in ((b"PAWN", (COARSE_SHAPES, COARSE_SHAPES + COARSE_ON_TWO)), (b"BALN", (1,)), (b"PASS", (PASSED_ROWS,)), *([(b"FOUR", (TOUCH_ROWS,))] if net.touch else []), *([(b"CELL", (0,))] if many == 5 else [])):   # a row for each key and so many more
            name, all_of_them, own = numbers("<4s2i")
            if name != tag or all_of_them - own not in rest:
                raise ValueError(f"{path}: the family {name} of {all_of_them} rows and {own} keys stands where {tag} should")
            keys.append(block(np.int64, own, counted=False))
        net.cells = (int(keys[-1][0]) >> 32, keys.pop() & (1 << 32) - 1) if many == 5 else None
        net.pawn, net.baln, *none = keys
        if any(map(len, none)) or rows != table_rows(net):
            raise ValueError(f"{path}: its families do not fill {rows} rows")
        found = {name: ([], [], []) for name, _, _, _ in LAYERS}
        for _ in range(BUCKETS):
            for name, _, outs, ins in LAYERS:
                w, b, s = found[name]
                w.append(block(np.int8, outs, ins * sides if name == "W3" else ins))
                b.append(block(np.float32, outs))
                s.append(block(np.float32, outs, counted=name != "Wo"))   # the output's one scale stands without a count
        if f.read(1):
            raise ValueError(f"{path} goes on after its last readout")
    for name, bias, _, _ in LAYERS:
        q, b, s = (torch.stack(x) for x in found[name])
        if name == "Wo":
            q, b, s = q[:, 0], b[:, 0], s[:, 0]
        setattr(net, name, q / s[..., None])
        setattr(net, bias, b)
        net.kept[name] = q, s
    net.Wd, net.bd, net.pd = torch.zeros(BUCKETS, 2 * L1), torch.zeros(BUCKETS), torch.zeros(BUCKETS)
    return net


def coarse_rows(net):
    """How many rows for coarse shapes of pawns a network has: those on two files come with their keys, see TWO_FILES in rows.py"""
    return COARSE_SHAPES + COARSE_ON_TWO * (int(net.pawn[-1]) >> 36 >= 8)


def table_rows(net):
    return ATTACK_ROWS + len(net.pawn) + coarse_rows(net) + len(net.baln) + 1 + PASSED_ROWS + TOUCH_ROWS * bool(getattr(net, "touch", False)) + (len(net.cells[1]) if getattr(net, "cells", None) else 0)


def coarse_on_two(keys):
    """The coarse row of each shape on two files, from 0 to 251: its window and what the pawns do on either file, see file_kind() in rows.h"""
    def kind(f):
        own, other = keys >> 18 & 0x555 << f, keys & 0x555 << f
        met = torch.where((own << 2 & other) != 0, 3, torch.where(other > (own & -own), 4, 5))
        return torch.where(own == 0, 2 * (other != 0), torch.where(other == 0, 1, met))
    return ((keys >> 36) - 8) * 36 + kind(0) * 6 + kind(1)


def with_shapes(net, keys, table=None, others=None):
    """The network with more keys behind those of its pawn shapes, see two_files() in rows.h, and coarse rows for all other shapes on two files. The new rows are nought, so it says what it said before.
    table: rows.attack_table(), with which they take over what the rows for pairs of pawns in contact say. Each pair lies in one window of two files, so the network says the same without the pairs, but
    where a shape has a coarse row. That begins as the mean over the shapes it stands for. others: int64 [2, .], the keys of these and how often they came"""
    if not int(keys[0]) > int(net.pawn[-1]) or not bool((keys[1:] > keys[:-1]).all()):
        raise ValueError("new shapes have to stand behind the old ones, in ascending order")
    new, at, nought = copy.copy(net), ATTACK_ROWS + len(net.pawn), lambda n: net.rel.new_zeros(n, LANES)
    new.pawn = torch.cat((net.pawn, keys))
    new.rel = torch.cat((net.rel[:at], nought(len(keys)), net.rel[at:at + COARSE_SHAPES], nought(COARSE_ON_TWO), net.rel[at + COARSE_SHAPES:]))
    if table is None:
        return new
    rel, table = net.rel.double(), torch.from_numpy(table).long()

    def pairs_in(keys):   # the sum of the rows for the pairs that lie in each shape
        w, own, other, total = (keys >> 36) - 8, keys >> 18 & 4095, keys & 4095, torch.zeros((len(keys), LANES), dtype=torch.float64)
        for rank in range(5):
            for f in (0, 1):   # the lower pawn's file, the other one stands on the next rank and the other file
                for low, high, a, b in ((own, own, 0, 0), (other, other, 1, 1), (own, other, 0, 1)):
                    there = (low >> 2 * rank + f & 1) & (high >> 2 * rank + 3 - f & 1)
                    total += there[:, None] * rel[table[a, 0, 8 * rank + 8 + w + f, b, 0, 8 * rank + 17 + w - f]]
        return total

    def put(first, total):
        most = {torch.int8: 127, torch.int32: 127 << 20}.get(net.rel.dtype, 127 / 128)
        print(f"{float((total.abs() > most).double().mean()):.2e} of the new shapes' weights are cut off", flush=True)
        new.rel[first:first + len(total)] = total.clamp(-most, most).to(net.rel.dtype)
    put(at, pairs_in(keys))
    if others is not None:
        kind, many = coarse_on_two(others[0]), others[1].double()
        uses = torch.zeros(COARSE_ON_TWO, dtype=torch.float64).index_add_(0, kind, many)
        put(at + len(keys) + COARSE_SHAPES, torch.zeros((COARSE_ON_TWO, LANES), dtype=torch.float64).index_add_(0, kind, pairs_in(others[0]) * many[:, None]) / uses.clamp(min=1)[:, None])
    new.rel[ATTACK_ROWS - 1488:ATTACK_ROWS] = 0
    return new


def take_phase(net, other, phase):
    """The network with the board rows and the readouts that one of the three numbers of men has (0: 26 and more, 1: 13 to 25, 2: fewer) out of another one, whose relation rows and bias are the same.
    So runs that learned one of them each, see `school` in train.py, become one network. The readout of 25 to 28 men serves two of them, so no school moves it"""
    if not (torch.equal(net.rel, other.rel) and torch.equal(net.bias, other.bias)):
        raise ValueError("these networks do not have the same relation rows and bias")
    out, rows, readouts = copy.copy(net), slice(phase * 32 * 768, (phase + 1) * 32 * 768), ([7], [3, 4, 5], [0, 1, 2])[phase]
    out.board = net.board.clone()
    out.board[rows] = other.board[rows]
    for name in ("W2", "b2", "W3", "b3", "Wo", "bo", "Wd", "bd", "pd"):
        x = getattr(net, name).clone()
        x[readouts] = getattr(other, name)[readouts]
        setattr(out, name, x)
    return out


def limit_at(net, k):
    """For lanes in bytes, the network with its activation's limit at another step. Every weight of the first layer is as many steps as before, which are k times as much of the new 1.0, and the second
    layer reads k * k times the number for the same sum. A lane beyond the new limit says less than it did, and all others stand on k * k times as many levels, see LEVELS in board.h"""
    out = copy.copy(net)
    out.board, out.rel = ((t.double() * k).round().int() for t in (net.board, net.rel))
    out.bias, out.W2, out.Wd, out.kept = net.bias * k, net.W2 / (k * k), net.Wd / (k * k), {}
    return out


def with_touch(net, table, one=128):
    """The network with a row for the exact pawns on each two by two squares in which pawns touch, see TOUCH in rows.h, in the place of its rows for pairs of pawns. Each pair lies in one tile, so a tile's
    row begins as the sum of its pairs', and the network says the same. table: rows.attack_table(), one: steps to 1.0 in the file, which holds up to 127 of them"""
    from rows import touching
    new, rel, table, total = copy.copy(net), net.rel.double(), torch.from_numpy(table).long(), torch.zeros((35, 45, LANES), dtype=torch.float64)
    for k, c in enumerate(touching()):
        ll, lr, ul, ur = c % 3, c // 3 % 3, c // 9 % 3, c // 27
        for low, high, at, step in ((ll, ur, 0, 9), (lr, ul, 1, 7)):
            if low and high and not (low == 2 and high == 1):
                square = torch.tensor([8 * (t // 7 + 1) + t % 7 + at for t in range(35)])
                total[:, k] += rel[table[low - 1, 0, square, high - 1, 0, square + step]]
    most = {torch.int8: 127, torch.int32: (127 << 27) // one}.get(net.rel.dtype, 127 / one)
    print(f"{float((total.abs() > most).double().mean()):.2e} of the weights of rows for touching pawns are cut off", flush=True)
    new.touch, new.rel = True, torch.cat((net.rel, total.view(-1, LANES).clamp(-most, most).to(net.rel.dtype)))
    new.rel[ATTACK_ROWS - 1488:ATTACK_ROWS] = 0
    return new


def with_cells(net, question, cells):
    """The network whose busy attacks have a row of their own for some of the answers to a slow question, see CELLS in rows.h. cells: int64, ascending, 4 * the attack's row + the answer. Each new row begins
    as the old one, which stays for the other answers, so the network says what it said before"""
    new = copy.copy(net)
    new.cells, new.rel = (int(question), cells), torch.cat((net.rel, net.rel[(cells >> 2).to(net.rel.device)]))
    return new


def with_counts(net):
    """The network with rows for the men that are gone, see COUNTS in rows.h. They are nought, so it says what it said before"""
    new = copy.copy(net)
    new.counts, new.board = True, net.board.clone()
    new.board.view(-1, 768, L1)[:, [64 * side + q for side in (0, 1) for q in (*range(1, 8), *range(56, 64))]] = 0
    return new


def with_shelter(net, kind=1):
    """The network whose own king's row tells which pawns stand before him, or before both kings, see the kinds of SHELTER in rows.h. All 64 rows say what his one row said, so it says what it said before"""
    new = copy.copy(net)
    new.shelter, new.board = int(kind), net.board.clone()
    for block in range(96):
        places = {at % 32 for at, b in enumerate(net.regions[1]) if b == block}
        if len(places) > 1:
            raise ValueError("a block that serves several places of the king needs his row for them")
        for place in places:
            k = 31 - place
            new.board[768 * block + 640:768 * block + 704] = net.board[768 * block + 640 + 8 * (k // 4) + 4 + k % 4]
    return new


def told_places(kind):
    """The rows of a block in which a man stands once more for another answer, see TOLD in rows.h: (that row, his usual one)"""
    if kind == 1:   # rooks: seen as one's own on the first rank and as the other side's on the last one, first the row for files with the other side's pawns alone, then for open ones
        pairs = [(side * 64 + last * 56 + f, (6 + side) * 64 + 56 * side + f) for side in (0, 1) for last in (0, 1) for f in range(8)]
    else:           # the fourth rank, then the fifth, each as its owner counts
        pairs = [(side * 64 + fifth * 56 + f, (2 * (kind - 2) + side) * 64 + 8 * (4 - fifth if side else 3 + fifth) + f) for side in (0, 1) for fifth in (0, 1) for f in range(8)]
    return [pair for pair in pairs if pair[0]]


def with_told(net, kind):
    """The network in which some men have another row by how they stand to the pawns, see TOLD in rows.h. It begins as the man's usual one, so the network says what it said before"""
    new, (there, usual) = copy.copy(net), zip(*told_places(kind))
    new.told, new.board = int(kind), net.board.clone()
    new.board.view(-1, 768, L1)[:, list(there)] = net.board.view(-1, 768, L1)[:, list(usual)]
    return new


def with_sides(net):
    """The network whose third layer also reads the second one's sums below nought, see SIDES in tail.h. Their weights are nought, so it says what it said before"""
    new = copy.copy(net)
    new.W3, new.kept = torch.cat((net.W3, torch.zeros_like(net.W3)), 2), {k: v for k, v in net.kept.items() if k != "W3"}
    return new


def tail8(net):
    """The readouts as the file has them: name to (int8 weights, fp32 scale of each row), a weight being its whole number over its row's scale.

    The scale is 127 over the row's largest weight and every step is in fp32, as quantize_i8.py --rows has it. A row that nobody has changed since read()
    goes back as the file had it. Its scale came from weights that are gone, and 127 / (127 / scale) can be the next fp32 number instead of the scale."""
    out = {}
    for name, _, _, _ in LAYERS:
        w = getattr(net, name).detach().cpu().float()
        a = w.numpy()
        if not np.isfinite(a).all():
            raise ValueError(f"{name} holds a number that is not finite")
        s = np.float32(127) / np.maximum(np.abs(a).max(-1), np.float32(1e-8))
        q = torch.from_numpy(np.clip(np.round(a * s[..., None]), -127, 127).astype(np.int8))
        s = torch.from_numpy(s)
        if name in net.kept:
            q0, s0 = net.kept[name]
            same = (w == q0 / s0[..., None]).all(-1)
            q, s = torch.where(same[..., None], q0, q), torch.where(same, s0, s)
        out[name] = q, s
    return out


def whole(table, times, top, kind, even):
    """(the table's numbers times `times` as whole numbers of a kind, how many were clipped to top on either side). Halves go to the even neighbour or away from zero."""
    out, clipped = torch.empty(table.shape, dtype=kind), 0
    for a in range(0, len(table), 4096):
        x = table[a:a + 4096].detach().cpu().double() * times
        x = x.round() if even else (x.abs() + 0.5).floor() * x.sign()
        most = float(x.abs().max())
        if not most < math.inf:
            raise ValueError("a table holds a number that is not finite")
        if most > top:
            clipped += int((x.abs() > top).sum())
            x = x.clamp(-top, top)
        out[a:a + 4096] = x
    return out, clipped


def in_file(net, name):
    """(one of the tables or the bias as the file holds it, how many of its weights were clipped for that)"""
    t, (kind, per_one, top, even) = getattr(net, name), FORMS[name]
    if getattr(net, "bytes", None):
        one = net.bytes[0]
        if name == "bias":
            return whole(t, one, 2 ** 31 - 1, torch.int32, False)
        if t.dtype == torch.int32:   # the trainer's own weights, as its forward pass reads them, the board's by way of steps of 1/2048
            t = ((t + 32768 >> 16) * one + 1024 >> 11 if name == "board" else t.long() * one + (1 << 26) >> 27).float() / one
        elif not t.is_floating_point():   # out of a file with lanes of 16 bits
            t = t.float() / per_one
        return whole(t, one, 127, torch.int8, False)
    times = per_one if t.is_floating_point() else 1 if t.dtype == kind else STEPS.get((name, t.dtype))
    if times is None:
        raise ValueError(f"{name} is {t.dtype}")
    return whole(t, times, top, kind, even)


def rounded(net):
    """The network with both tables in the file's whole numbers and the rest as it is. A finishing run holds them still and trains what stands behind them"""
    new = copy.copy(net)
    new.board, new.rel = in_file(net, "board")[0], in_file(net, "rel")[0]
    if getattr(net, "bytes", None):
        new.board, new.rel = new.board.float() / net.bytes[0], new.rel.float() / net.bytes[0]
    return new


def fresh(net, inputs, seed):
    """Draws everything behind the first layer anew, for a second layer that reads so many numbers"""
    gen = torch.Generator().manual_seed(seed)
    even = lambda *shape: (torch.rand(shape, generator=gen) * 2 - 1) / math.sqrt(shape[-1])   # noqa: E731
    net.W2, net.b2 = even(BUCKETS, L2, inputs), torch.full((BUCKETS, L2), 0.4)
    net.W3, net.b3 = even(BUCKETS, L3, L2), torch.full((BUCKETS, L3), 0.3)
    net.Wo, net.bo, net.kept = even(BUCKETS, L3), torch.zeros(BUCKETS), {}
    net.Wd, net.bd, net.pd = torch.zeros(BUCKETS, inputs), torch.zeros(BUCKETS), torch.zeros(BUCKETS)
    return net


def gated(net, gates, seed=1):
    """A network whose second layer reads products of values and gates, in one of the forms of board.GATES, for a training run to begin with. The first layer is the given one's, its 256 lanes with
    relation rows at the places of such lanes and the rest in order. No lane of it was made to be multiplied with another, so everything behind it is drawn anew. No file for it yet"""
    new, order = copy.copy(net), torch.full((L1,), -1)
    order[relation_lanes(gates, "cpu")] = torch.arange(LANES)
    order[order < 0] = torch.arange(LANES, L1)
    new.board, new.bias, new.gates = net.board[:, order], net.bias[order], gates
    if gates == "pawns":
        new.board = new.board.masked_fill(shut("cpu").repeat(BOARD_ROWS // 768, 1), 0)
    return fresh(new, L1 if GATES[gates] == 1 else 2 * L1, seed)


def joined(net, regions, rec, device="cuda"):
    """A network whose board table has the blocks that regions = (fact, table) name, see REGIONS in rows.h, for a training run to begin with. A row is the mean of the given network's rows that it
    stands for, by their use in the records rec, and what is left between two places of a region goes into the row of the view's own king. The engine reads its file since layout 3, and spread() makes an ordinary one of a network without a fact"""
    from rows import Rows
    new, own = copy.copy(net), 10 * 64   # the first row of the view's own king
    new.regions = regions
    old, now = (Rows(net.pawn, net.baln, device, r)(rec)[0].long() for r in (getattr(net, "regions", None), regions))
    pair, many = torch.unique((old * BOARD_ROWS + now)[old >= 0], return_counts=True)
    old, now, many = pair // BOARD_ROWS, pair % BOARD_ROWS, many.double()
    W = net.board.to(device)
    W = W.double() / 2.0 ** 27 if W.dtype == torch.int32 else W.double() / (1 if W.is_floating_point() else 2048)
    king = (old % 768 >= own) & (old % 768 < own + 64)   # one of these pairs for each place and block that go together
    part, at = torch.unique((old // 768) * 96 + now // 768, return_inverse=True)   # the places in their new blocks
    views = torch.zeros(len(part), dtype=torch.float64, device=device).index_add_(0, at[king], many[king])
    off, men = torch.zeros((len(part), L1), dtype=torch.float64, device=device), torch.zeros(len(part), dtype=torch.float64, device=device).index_add_(0, at[~king], many[~king])
    o, n, a, m = old[~king], now[~king], at[~king], many[~king]
    uses = torch.zeros(BOARD_ROWS, dtype=torch.float64, device=device).index_add_(0, n, m)
    B = torch.zeros((BOARD_ROWS, L1), dtype=torch.float64, device=device)
    for _ in range(4):   # the rows of a region, then how far each man of a place lies from them in the mean
        B.zero_()
        for i in range(0, len(o), 65536):
            s = slice(i, i + 65536)
            B.index_add_(0, n[s], (W[o[s]] - off[a[s]]) * m[s, None])
        B /= uses.clamp(min=1)[:, None]
        far = torch.zeros_like(off)
        for i in range(0, len(o), 65536):
            s = slice(i, i + 65536)
            far.index_add_(0, a[s], (W[o[s]] - B[n[s]]) * m[s, None])
        off = far / men.clamp(min=1)[:, None]
    places, had = (torch.tensor(x).view(3, -1, 32) for x in (regions[1], (getattr(net, "regions", None) or (0, [*range(96)]))[1]))
    for block in range(96):   # a row that no record uses: the mean of all places of its region, in the blocks where the given network has them
        there = [k for p, _, q in (places == block).nonzero().tolist() for k in had[p, :, q].tolist()]
        none = (uses[768 * block:768 * (block + 1)] == 0).nonzero().view(-1)
        if there and len(none):
            B[768 * block + none] = W.view(96, 768, L1)[torch.tensor(there, device=device)][:, none].mean(0)
    B[now[king]] = W[old[king]] + (far / views.clamp(min=1)[:, None])[at[king]]
    new.board = torch.round(B * 2.0 ** 27).int().cpu()
    return new


def spread(net):
    """The network of a table without a fact in the engine's own blocks, one for each place of the king: every place has its region's rows"""
    fact, table = net.regions
    if fact:
        raise ValueError("an ordinary file has one block for each place, so it cannot hold the rows of both answers")
    new = copy.copy(net)
    new.board, new.regions = net.board.view(96, 768, L1)[torch.tensor(table)].reshape(BOARD_ROWS, L1).clone(), None
    return new


def drawn(net, gates=None, seed=1, alike=False):
    """A network that knows nothing yet: the board table drawn at random, the relation table and the first layer's bias at nought. The given one lends its vocabularies. gates: the form.
    alike: all 96 blocks begin with the same 768 rows, so that a lane, which the second layer reads alike for every block, means the same in each of them from the start"""
    new, blocks = copy.copy(net), BOARD_ROWS // 768
    new.board = (torch.randn(768 if alike else BOARD_ROWS, L1, generator=torch.Generator().manual_seed(seed)) * 0.2).repeat(blocks if alike else 1, 1)
    if gates == "pawns":   # half as many rows for each lane, so each is larger
        new.board = (new.board * 1.4).masked_fill(shut("cpu").repeat(blocks, 1), 0)
    new.bias, new.rel, new.gates = torch.zeros(L1), torch.zeros(net.rel.shape), gates
    return fresh(new, L1 if GATES[gates] == 1 else 2 * L1, seed + 1)


def count(*n):
    return struct.pack(f"<{len(n)}i", *n)


def readouts(net):
    """The file's last part, bucket by bucket, as (name, bytes)"""
    tails = tail8(net)
    for k in range(BUCKETS):
        for name, bias, _, _ in LAYERS:
            q, s = (t[k].contiguous() for t in tails[name])
            b = getattr(net, bias)[k].detach().cpu().float().contiguous()
            yield f"bucket {k} {name}", count(q.numel()) + q.numpy().tobytes()
            yield f"bucket {k} {bias}", count(b.numel()) + b.numpy().tobytes()
            yield f"bucket {k} scale of {name}", (b"" if name == "Wo" else count(s.numel())) + s.numpy().tobytes()


def pieces(net, clipped=None):
    """All of the file's parts in their order as (name, bytes). clipped, a dict, gets the number of clipped weights of each table."""
    clipped, rows = {} if clipped is None else clipped, table_rows(net)
    counts = getattr(net, "counts", False)
    regions = getattr(net, "regions", None) or ([0, list(range(96))] if counts else None)
    board, regions = (BOARD_ROWS // 3, None) if regions == ONE else (BOARD_ROWS, regions if counts or regions != EACH else None)
    yield "header", struct.pack("<4s11i", *header(rows, (4 if counts else 3 if regions else 2) + 8 * (int(getattr(net, "shelter", 0)) & 3) + 64 * (int(getattr(net, "shelter", 0)) >> 2) + 32 * (net.W3.shape[2] // L2 - 1) + 128 * int(getattr(net, "told", 0)), getattr(net, "bytes", None), board)) + (struct.pack("<2i", regions[0], len(regions[1]) // 96) + bytes(regions[1]) if regions else b"")
    for name, shape in (("board", (BOARD_ROWS, L1)), ("bias", (L1,)), ("rel", (rows, LANES))):
        if tuple(getattr(net, name).shape) != shape:
            raise ValueError(f"{name} is {tuple(getattr(net, name).shape)}, not {shape}")
        q, clipped[name] = in_file(net, name)
        q = q[:board] if name == "board" else q
        yield name, count(q.numel()) + q.numpy().tobytes()
    more = [(b"FOUR", net.pawn[:0], TOUCH_ROWS)] if getattr(net, "touch", False) else []
    more += [(b"CELL", net.cells[1].cpu() | net.cells[0] << 32, 0)] if getattr(net, "cells", None) else []   # only behind a network with touching pawns
    yield "families", count(3 + len(more))
    for tag, keys, rest in ((b"PAWN", net.pawn, coarse_rows(net)), (b"BALN", net.baln, 1), (b"PASS", net.pawn[:0], PASSED_ROWS), *more):
        if not bool((keys[1:] > keys[:-1]).all()):
            raise ValueError(f"the keys of {tag} are not in ascending order")
        yield tag.decode(), tag + count(len(keys) + rest, len(keys)) + keys.cpu().numpy().astype(np.int64).tobytes()
    yield from readouts(net)


def write(path, net):
    """The object as a file. Returns how many weights of each table had to be clipped."""
    clipped = {}
    with open(path + ".part", "wb") as f:
        for _, part in pieces(net, clipped):
            f.write(part)
    os.replace(path + ".part", path)
    return clipped


def scale(net, k):
    """The network whose every value is k times the given one's, by its last layer alone: the output's biases times k, its scales over k. The search's margins
    were made for values of a certain size, so a new network is brought to that size before it plays. What write() makes of the result is what the same
    change of the given network's file would be, bit for bit. The given object stays as it is."""
    q, s = tail8(net)["Wo"]
    s = (s.double() / k).float()
    new = copy.copy(net)
    new.Wo, new.bo = (q / s[:, None]).to(net.Wo.device), (net.bo.detach().double() * k).float()
    new.kept = {**net.kept, "Wo": (q, s)}
    return new
