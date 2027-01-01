"""The Python side of rows.h: the tables that its functions look things up in, the kernel that lists the rows of a batch, and the same rows in plain numpy and Python.

    rows = Rows(net.pawn, net.baln)          the vocabularies of a network as net.read() gives them
    board, rel, cnt, key = rows(rec)         rec uint8 [n, 32] on the card. Views stand as White's of all records, then Black's of all records
        board  int32 [2n, 32]                rows of the board table, -1 after a view's last man. With counts [2n, 42], and the rows for the men that are gone stand behind the men's
        rel    int32 [2n, 96]                rows of the relation table, of which the first cnt [2n] count. Two passed pawns of a view may share a row, which then stands twice
        key    int32 [2n]                    block * 16 + (0 for the side to move's view, 8 for the other) + output bucket

A kernel file that uses the functions of rows.h is compiled behind it: Module(rows.SOURCE + source, defines=r.defines), and gets r.shapes, r.balances and
r.attacks as its tables.

plain_board() and plain_relations() work the rows out square by square from what the rows mean. They share nothing with rows.h but attack_table()."""
import os

import numpy as np
import torch

import cuda

SOURCE = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "rows.h"), encoding="utf-8").read()
CAP = 96   # places for a view's relation rows, 67 are the most seen so far
ATTACKS, PAIRS, COARSE_SHAPES, COARSE_ON_TWO, PASSED_ONE_SIDE = 54472, 1488, 1296, 252, 5184
FIRST_SHAPE = ATTACKS + PAIRS
TWO_FILES = 8 << 36   # the vocabulary's keys from here on are windows of two files, see two_files() in rows.h. With them the coarse rows are 252 more
TOUCH_ROWS = 35 * 45   # rows for two by two squares in which pawns touch, behind all others, in the place of the pairs of pawns, see touch_row() in rows.h
FAMILIES = {"attacks": (0, ATTACKS), "pairs": (ATTACKS, FIRST_SHAPE)}   # rows of the relation table by what they tell

PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING = range(6)
DIAGONALS, STRAIGHTS = ((1, 1), (-1, 1), (-1, -1), (1, -1)), ((1, 0), (0, 1), (-1, 0), (0, -1))   # steps in files and ranks
STEPS = {KNIGHT: ((1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)), BISHOP: DIAGONALS, ROOK: STRAIGHTS, QUEEN: DIAGONALS + STRAIGHTS, KING: DIAGONALS + STRAIGHTS}


def seen(square, steps, far, occupied=()):
    """The squares that a man attacks from a square: one step in each direction, or with far on to the board's edge or the first occupied square, which it attacks too"""
    out = []
    for df, dr in steps:
        f, r = square % 8 + df, square // 8 + dr
        while 0 <= f < 8 and 0 <= r < 8:
            out.append(8 * r + f)
            if not far or out[-1] in occupied:
                break
            f, r = f + df, r + dr
    return out


def attacked_from(square, kind, side, occupied=()):   # side 0 pushes its pawns toward rank 8, side 1 toward rank 1
    if kind == PAWN:
        return seen(square, ((-1, 1 - 2 * side), (1, 1 - 2 * side)), False)
    return seen(square, STEPS[kind], kind in (BISHOP, ROOK, QUEEN), occupied)


def attack_table():
    """int32 [2, 6, 64, 2, 6, 64]: the row of an attack by the attacker's side (0 the view's own), type and square and the victim's, -1 where there is none.

    A row exists for every pair of squares that an attack can join on an empty board, but for attacks that other rows always tell: attacks on a king, by the
    view's own king, and between two men that attack each other the second telling. Of two men of one type and side the one on the lower square tells
    it, of two of one type and different sides the own one. A bishop tells it of a queen on its diagonal, a rook of a queen on its line, a pawn of a
    bishop or queen on its capture squares. Rows are numbered in the order of the loops. Pairs of pawns on one file or neighbouring ones follow, one
    row a pair for both tellings (only those that attack each other or defend are ever used)."""
    t, n = np.full((2, 6, 64, 2, 6, 64), -1, np.int32), 0
    for sa in (0, 1):
        for ta in range(6):
            for sv in (0, 1):
                for tv in range(5):
                    if (ta == PAWN and tv == PAWN) or (ta == KING and sa == 0) or (ta == tv and sa == 1 and sv == 0):
                        continue
                    for a in range(64):
                        if ta == PAWN and not 8 <= a < 56:
                            continue
                        if ta == QUEEN and tv in (BISHOP, ROOK):
                            found = seen(a, STRAIGHTS if tv == BISHOP else DIAGONALS, True)
                        else:
                            found = attacked_from(a, ta, sa)
                        if tv == PAWN:
                            found = [v for v in found if 8 <= v < 56 and not (ta in (BISHOP, QUEEN) and a in attacked_from(v, PAWN, sv))]
                        if ta == tv and sa == sv:
                            found = [v for v in found if v > a]
                        for v in sorted(found):
                            t[sa, ta, a, sv, tv, v] = n
                            n += 1
    if n != ATTACKS:
        raise ValueError(f"{n} attacks instead of {ATTACKS}")
    for i in range(96):
        for j in range(i + 1, 96):
            (si, a), (sj, v) = divmod(i, 48), divmod(j, 48)
            if a != v and abs(a % 8 - v % 8) <= 1:
                t[si, PAWN, a + 8, sj, PAWN, v + 8] = t[sj, PAWN, v + 8, si, PAWN, a + 8] = n
                n += 1
    if n != ATTACKS + PAIRS:
        raise ValueError(f"{n - ATTACKS} pairs of pawns instead of {PAIRS}")
    return t


def kin(table, rows, net=None, dev="cpu"):
    """Which parts a row of the relation table shares with others while it learns, int32 [3, rows], -1 where it has none or no more, and how many parts there are. table: attack_table()
    An attack: the kinds of both men and the victim's square, the kinds and the attacker's square, the kinds and the way between them, so many files and ranks. With net, whose vocabularies say what the
    other rows are, those too. A pawn shape: the own pawns in its window, the other side's, all of them whatever the window. The balance: the pieces, the pawns, and the coarser balance that it is a case
    of. A passed pawn: where it stands and what stops it, both kings' ways, what stops it and what the other side has left. A tile: what stands on it anywhere, on its ranks, on its files"""
    t, out = torch.from_numpy(table).long(), torch.full((3, rows), -1, dtype=torch.int64)
    sa, ta, a, sv, tv, v = torch.nonzero((t >= 0) & (t < ATTACKS), as_tuple=True)
    kinds, way = (sa * 6 + ta) * 12 + sv * 6 + tv, (v // 8 - a // 8 + 7) * 15 + v % 8 - a % 8 + 7

    def put(first, tag, *parts):   # the parts of the rows from first on. tag: the number of the first one's sort, no two sorts share a part
        for k, part in enumerate(parts):
            out[k, first:first + len(part)] = torch.where(part < 0, -1, (tag + k) << 56 | part)

    out[:, t[sa, ta, a, sv, tv, v]] = torch.stack((kinds * 64 + v, 1 << 56 | kinds * 64 + a, 2 << 56 | kinds * 225 + way))
    if net is not None:
        pawn, baln = net.pawn.long().cpu(), net.baln.long().cpu()
        two = bool((pawn >= TWO_FILES).any())
        put(FIRST_SHAPE, 3, pawn >> 18, pawn >> 36 << 18 | pawn & (1 << 18) - 1, (pawn >= TWO_FILES).long() << 36 | pawn & (1 << 36) - 1)
        put(FIRST_SHAPE + len(pawn), 6, torch.arange(COARSE_SHAPES) % 216)
        first = FIRST_SHAPE + len(pawn) + COARSE_SHAPES
        if two:
            put(first, 7, torch.arange(COARSE_ON_TWO) % 36)
            first += COARSE_ON_TWO
        whole, half = baln < 1 << 40, [baln >> 4 + 3 * i & 7 for i in range(4)]   # the exact ones, and each side's pawns on either wing in them
        pieces = torch.where(whole, baln >> 16, baln >> 9 & (1 << 31) - 1)
        coarse = pieces << 9 | half[0] + half[1] << 5 | half[2] + half[3] << 1 | ((half[0] + half[2] == 0) | (half[1] + half[3] == 0)).long()
        put(first, 8, pieces, torch.where(whole, coarse, baln & (1 << 40) - 1), torch.where(whole, baln & (1 << 16) - 1, -1))
        first += len(baln) + 1
        i = torch.arange(2 * PASSED_ONE_SIDE)
        side, i = i // PASSED_ONE_SIDE, i % PASSED_ONE_SIDE
        force, own, other, last, state, file, rank = i % 3, i // 3 % 3, i // 9 % 6, i // 54 % 2, i // 108 % 4, i // 432 % 4, i // 1728
        where = side * 3 + rank
        put(first, 11, ((where * 4 + file) * 4 + state) * 2 + last, (where * 6 + other) * 3 + own, (where * 4 + state) * 3 + force)
        first += 2 * PASSED_ONE_SIDE
        if rows > first:
            i = torch.arange(TOUCH_ROWS)
            put(first, 14, i % 45, i // 45 // 7 * 45 + i % 45, i // 45 % 7 * 45 + i % 45)
            first += TOUCH_ROWS
        if first != rows:
            raise ValueError(f"the rows end at {first:,} and not at {rows:,}")
    _, number, uses = torch.unique(out, return_inverse=True, return_counts=True)
    out[uses[number] == 1] = -1   # a part of one row alone says what the row says itself
    out = out.sort(0, descending=True).values
    some = out >= 0
    used, number = torch.unique(out[some], return_inverse=True)
    out[some] = number
    return out.int().to(dev), len(used)


def answer_of(fact, men, king, black):
    """CELLS in rows.h: which of a busy attack's rows a view reads. king: the square of its own king, black: whether it is Black's"""
    rank, file = 7 - king // 8 if black else king // 8, king % 8
    return (0 if men >= 26 else 1 if men >= 13 else 2) if fact == 1 else 2 if rank > 1 else 0 if file in (0, 1, 6, 7) else 1


def cell_tables(table, first, cells):
    """int32 [3, 2, 6, 64, 2, 6, 64]: attack_table() for each answer to the question of CELLS in rows.h. cells: ascending, 4 * an attack's row + the answer for which it has another row, and these stand
    from first on in this order"""
    cells, out = np.asarray(cells), np.repeat(table[None], 3, 0)
    if len(cells) and (cells[0] < 0 or cells[-1] >= 4 * ATTACKS or (cells % 4 == 3).any() or (cells[1:] <= cells[:-1]).any()):
        raise ValueError("the cells have to be attacks with an answer from 0 to 2, in ascending order")
    for k in range(3):
        row = np.arange(ATTACKS + PAIRS + 1, dtype=np.int32)
        row[-1] = -1   # for the place of -1
        row[cells[cells % 4 == k] // 4] = first + np.flatnonzero(cells % 4 == k)
        out[k] = row[out[k]]
    return out


def touching():
    """The contents of two by two squares in which two pawns touch, in ascending order: digits of 3 from the lower left square to the right and then up, 0 nobody, 1 an own pawn, 2 one of the other side"""
    out = []
    for c in range(81):
        ll, lr, ul, ur = c % 3, c // 3 % 3, c // 9 % 3, c // 27
        if any(low and high and not (low == 2 and high == 1) for low, high in ((ll, ur), (lr, ul))):   # an own pawn below one of the other side has met him, the other way round they have passed each other
            out.append(c)
    return out


def hash_table(keys, draws=48):
    """(slots uint64, multiplier, shift) for find() in rows.h, from ascending keys below 2 to the 41st. A slot is key << 22 | the key's place, all ones when empty. A key
    stands in its first slot, (key * multiplier modulo 2 to the 64th) >> shift, or in the next free one. The multiplier is the one of some random draws with the shortest longest walk."""
    k = np.asarray(keys).astype(np.uint64)
    if not len(k) or int(k[-1]) >= 1 << 41 or len(k) >= 1 << 22 or not (k[1:] > k[:-1]).all():
        raise ValueError("the keys have to be ascending and below 2 to the 41st")
    bits, spare = int(np.ceil(np.log2(3 * len(k)))), 64   # spare: slots after the last first slot, so that a walk need not wrap around
    shift, place = 64 - bits, np.arange(len(k))
    random, best = np.random.default_rng(1), None
    for _ in range(draws):
        mul = int(random.integers(1 << 62)) * 4 + 3
        first = ((k * np.uint64(mul)) >> np.uint64(shift)).astype(np.int64)
        order = np.argsort(first, kind="stable")
        slot = np.maximum.accumulate(first[order] - place) + place   # each key in its first slot or right after the key before it
        walk = int((slot - first[order]).max())
        if slot[-1] < (1 << bits) + spare - 1 and (best is None or walk < best[0]):
            best = walk, mul, order, slot
    _, mul, order, slot = best
    slots = np.full((1 << bits) + spare, np.iinfo(np.uint64).max, np.uint64)
    slots[slot] = (k[order] << np.uint64(22)) | order.astype(np.uint64)
    return slots, mul, shift


class Rows:
    def __init__(self, pawn, baln, device="cuda", regions=None, counts=False, touch=False, shelter=False, cells=None, told=0):
        """regions: (fact, table) of a network whose king has regions in place of places, see REGIONS in rows.h, counts, touch, shelter (1 to 4) and told (1 to 3): COUNTS, TOUCH, SHELTER and TOLD there. cells: (fact, cells), see CELLS there and cell_tables()"""
        if counts and told:
            raise ValueError("the rows for the men that are gone and those that tell how a man stands to the pawns have the same places")
        shapes, shape_mul, shape_shift = hash_table(pawn.cpu().numpy())
        balances, balance_mul, balance_shift = hash_table(baln.cpu().numpy())
        self.coarse = COARSE_SHAPES + COARSE_ON_TWO * (int(pawn[-1]) >= TWO_FILES)
        self.many = FIRST_SHAPE + len(pawn) + self.coarse + len(baln) + 1 + 2 * PASSED_ONE_SIDE + TOUCH_ROWS * touch   # rows of the relation table
        self.defines = dict(SHAPE_KEYS=len(pawn), SHAPE_MUL=f"{shape_mul:#x}ull", SHAPE_SHIFT=shape_shift, DOUBLE_FILES=int(int(pawn[-1]) >= TWO_FILES), COUNTS=int(counts), SHELTER=int(shelter), TOLD=int(told),
                            BALANCE_KEYS=len(baln), BALANCE_MUL=f"{balance_mul:#x}ull", BALANCE_SHIFT=balance_shift)
        self.touch, some = touch, sum(1 << c for c in touching())
        if touch:
            self.defines.update(TOUCH=1, TOUCH_LO=f"{some & (1 << 64) - 1:#x}ull", TOUCH_HI=f"{some >> 64:#x}ull")
        if regions:
            fact, table = regions
            self.defines.update(FACT=fact, CLASSES=len(table) // 96, REGIONS="{" + ",".join(map(str, table)) + "}")
        self.shapes, self.balances = (torch.from_numpy(t.view(np.int64)).to(device) for t in (shapes, balances))
        self.attack_table = attack_table()
        if touch:
            self.attack_table[:, PAWN, :, :, PAWN] = -1
        self.tables, self.more = self.attack_table[None], len(cells[1]) if cells else 0   # one for each answer to the question of CELLS, and how many rows stand behind all others for them
        if cells:
            self.defines["CELLS"], self.tables = int(cells[0]), cell_tables(self.attack_table, self.many, cells[1].cpu().numpy())
            self.many += self.more
        self.attacks = torch.from_numpy(self.tables.reshape(-1)).to(device)
        self.module = cuda.Module(SOURCE, defines=self.defines, name="rows.h")
        self.kernel = self.module.kernel("position_rows")

    def __call__(self, rec):
        n, dev = len(rec), rec.device
        board, rel = torch.empty((2 * n, 42 if self.defines["COUNTS"] else 32), dtype=torch.int32, device=dev), torch.empty((2 * n, CAP), dtype=torch.int32, device=dev)
        cnt, key = torch.empty(2 * n, dtype=torch.int32, device=dev), torch.empty(2 * n, dtype=torch.int32, device=dev)
        self.kernel(rec, self.shapes, self.balances, self.attacks, board, rel, cnt, key, n, CAP, grid=(n + 127) // 128, block=128)
        if n and int(cnt.max()) > CAP:
            raise ValueError(f"a view uses {int(cnt.max())} relation rows, there is room for {CAP}")
        return board, rel, cnt, key


# ---- the same rows without rows.h

def plain_board(rec):
    """numpy, from records uint8 [n, 32]: the board rows of the views [2n, 64], a place for each square and -1 where nobody stands, and the views' keys [2n]"""
    n = len(rec)
    on = np.unpackbits(rec[:, :8], axis=1, bitorder="little").astype(bool)
    codes = np.stack((rec[:, 8:24] & 15, rec[:, 8:24] >> 4), 2).reshape(n, 32).astype(np.int64)
    code = np.where(on, np.take_along_axis(codes, np.maximum(np.cumsum(on, 1) - 1, 0), 1), -1)   # [n, 64] by square
    men = on.sum(1)
    phase = np.where(men >= 26, 0, np.where(men >= 13, 1, 2))
    rows, keys = [], []
    for view in (0, 1):   # White's, Black's
        king = (code == KING + 6 * view).argmax(1)
        turn = np.where(king % 8 < 4, 7, 0) ^ (56 * view)
        at = king ^ turn
        block = 32 * phase + 31 - (4 * (at // 8) + at % 8 - 4)
        man = 2 * (code % 6) + (code // 6 != view)
        rows.append(np.where(on, block[:, None] * 768 + man * 64 + (np.arange(64) ^ turn[:, None]), -1))
        waits = (rec[:, 26] & 1) == view   # the flag is 1 when White is to move
        keys.append(block * 16 + waits * 8 + (men - 1) // 4)
    return np.concatenate(rows), np.concatenate(keys)


def plain_told(record, view, kind):
    """One record's rows of the board table as places in their block, sorted, if some men tell how they stand to the pawns (TOLD in rows.h), and how many of them do not stand in their usual row"""
    occ = int.from_bytes(bytes(record[:8]), "little")
    men = {q: (int(record[8 + i // 2]) >> (4 * (i % 2))) & 15 for i, q in enumerate(q for q in range(64) if occ >> q & 1)}
    king = next(q for q, c in men.items() if c == KING + 6 * view)
    turn, out, others = (56 if view else 0) ^ (7 if king % 8 < 4 else 0), [], 0
    for q, c in men.items():
        man, owner = c % 6, c // 6
        row, file, first = 128 * man + 64 * (owner != view) + (q ^ turn), (q ^ turn) % 8, 64 * (owner != view)
        rank = lambda p: p // 8 if owner == 0 else 7 - p // 8   # noqa: B023, E731   as the man's owner counts
        pawns = [[(abs(p % 8 - q % 8), rank(p) - rank(q)) for p, d in men.items() if d == 6 * side] for side in (owner, 1 - owner)]
        new = row
        if kind == 1 and man == ROOK and rank(q) == 0 and not any(aside == 0 for aside, _ in pawns[0]):
            new = first + file + (0 if any(aside == 0 for aside, _ in pawns[1]) else 56) or 56
        if kind > 1 and man == (PAWN if kind == 2 else KNIGHT) and rank(q) in (3, 4) and not any(aside in ((0, 1) if kind == 2 else (1,)) and ahead > 0 for aside, ahead in pawns[1]):
            new = first + file + 56 * (rank(q) == 4) or row
        others += new != row
        out.append(new)
    return sorted(out), others


def plain_relations(record, shapes, balances, attacks, touch=False, cells=0):
    """One record's relation rows by their definitions: two sorted lists, White's view and Black's. shapes and balances are dicts from a key to its place, attacks is attack_table(). touch: TOUCH in rows.h"""
    occ = int.from_bytes(bytes(record[:8]), "little")
    squares = [q for q in range(64) if occ >> q & 1]
    men = {q: (int(record[8 + i // 2]) >> (4 * (i % 2))) & 15 for i, q in enumerate(squares)}
    king = [next(q for q, c in men.items() if c == KING + 6 * s) for s in (0, 1)]
    reach = {q: attacked_from(q, c % 6, c // 6, men) for q, c in men.items()}
    hit = [{y for q, c in men.items() if c // 6 == s for y in reach[q]} for s in (0, 1)]   # what each side attacks
    pairs = [(a, v) for a in men for v in reach[a] if v in men and not (touch and men[a] % 6 == men[v] % 6 == PAWN)]
    far = lambda a, b: max(abs(a % 8 - b % 8), abs(a // 8 - b // 8))   # noqa: E731   king's steps
    two = max(shapes, default=0) >= TWO_FILES
    first_balance = FIRST_SHAPE + len(shapes) + COARSE_SHAPES + COARSE_ON_TWO * two
    first_passed = first_balance + len(balances) + 1
    out = []
    for view in (0, 1):
        turn = (56 * view) ^ (7 if king[view] % 8 < 4 else 0)
        table = attacks[answer_of(cells, len(men), king[view], view)] if cells else attacks   # cells: the question of CELLS in rows.h, then attacks is cell_tables()
        rows = {int(table[men[a] // 6 ^ view, men[a] % 6, a ^ turn, men[v] // 6 ^ view, men[v] % 6, v ^ turn]) for a, v in pairs} - {-1}
        rows = list(rows)
        here = {q ^ turn: (c // 6 ^ view, c % 6) for q, c in men.items()}   # side (0 the view's own) and type by the view's squares
        pawns = [[[r for r in range(1, 7) if here.get(8 * r + f) == (s, PAWN)] for f in range(8)] for s in (0, 1)]   # by side and file: ranks, the lowest is 0
        # the pawn shapes, coarse ones by what the pawns do on each file
        kinds = [0 if not o and not e else 1 if not e else 2 if not o else 3 if any(r + 1 in e for r in o) else 4 if max(e) > min(o) else 5 for o, e in zip(*pawns)]
        for w in range(6):
            own, other = (sum(1 << (3 * (r - 1) + f - w) for f in range(w, w + 3) for r in pawns[s][f]) for s in (0, 1))
            place = shapes.get(w << 36 | own << 18 | other)
            rows.append(FIRST_SHAPE + (len(shapes) + (w * 6 + kinds[w]) * 36 + kinds[w + 1] * 6 + kinds[w + 2] if place is None else place))
        for w in range(7 * two):
            own, other = (sum(1 << (2 * (r - 1) + f - w) for f in (w, w + 1) for r in pawns[s][f]) for s in (0, 1))
            place = shapes.get(TWO_FILES + (w << 36) | own << 18 | other)
            rows.append(FIRST_SHAPE + (len(shapes) + COARSE_SHAPES + (w * 6 + kinds[w]) * 6 + kinds[w + 1] if place is None else place))
        # the balance
        many = lambda s, t, top: min(top, sum(m == (s, t) for m in here.values()))   # noqa: E731
        pieces = sum((many(s, KNIGHT, 2) + 4 * many(s, BISHOP, 2) + 16 * many(s, ROOK, 2) + 64 * many(s, QUEEN, 1)) << (7 * s) for s in (0, 1))
        bishops = [[(q // 8 + q % 8) % 2 for q, m in here.items() if m == (s, BISHOP)] for s in (0, 1)]
        if len(bishops[0]) == 1 and len(bishops[1]) == 1 and bishops[0] != bishops[1]:
            pieces += 1 << 14
        half = [sum(len(pawns[s][f]) for f in files) for s in (0, 1) for files in (range(4), range(4, 8))]
        free = [sum(not any(z > r if s == 0 else z < r for g in range(max(0, f - 1), min(8, f + 2)) for z in pawns[1 - s][g]) for f in range(8) for r in pawns[s][f]) for s in (0, 1)]
        exact = pieces << 16 | sum(min(4, h) << (3 * i) for i, h in enumerate(half)) << 4 | min(2, free[0]) | min(2, free[1]) << 2
        coarse = 1 << 40 | pieces << 9 | (half[0] + half[1]) << 5 | (half[2] + half[3]) << 1 | (half[0] + half[2] == 0 or half[1] + half[3] == 0)
        rows.append(first_balance + balances.get(exact, balances.get(coarse, len(balances))))
        # the passed pawns from their fifth rank on
        for q, c in men.items():
            s = c // 6
            rank = lambda y: y // 8 if s == 0 else 7 - y // 8   # noqa: E731
            if c % 6 != PAWN or rank(q) < 4 or any(m == 6 * (1 - s) and abs(y % 8 - q % 8) <= 1 and rank(y) > rank(q) for y, m in men.items()):
                continue
            step, last = q + (8 if s == 0 else -8), q % 8 + (56 if s == 0 else 0)
            state = (3 if men[step] // 6 != s else 2) if step in men else int(step in hit[1 - s])
            enemy = {m % 6 for m in men.values() if m // 6 != s}
            force = 2 if enemy & {ROOK, QUEEN} else 1 if enemy & {KNIGHT, BISHOP} else 0
            row = (((rank(q) - 4) * 4 + min(q % 8, 7 - q % 8)) * 4 + state) * 2 + (last in hit[1 - s])
            row = ((row * 6 + min(5, max(0, far(king[1 - s], last) - 1))) * 3 + min(2, max(0, far(king[s], step) - 1))) * 3 + force
            rows.append(first_passed + (s ^ view) * PASSED_ONE_SIDE + row)
        for r in range(1, 6 if touch else 1):   # the two by two squares whose lower ones stand on this rank, the lowest rank is 0
            for f in range(7):
                four = [{(0, PAWN): 1, (1, PAWN): 2}.get(here.get(8 * r + f + step), 0) for step in (0, 1, 8, 9)]
                meet = {tuple(sorted((a ^ turn, v ^ turn))) for a, v in ((a, v) for a in men for v in reach[a] if v in men) if men[a] % 6 == men[v] % 6 == PAWN}   # by the view's squares
                if meet & {(8 * r + f, 8 * r + f + 9), (8 * r + f + 1, 8 * r + f + 8)}:
                    rows.append(first_passed + 2 * PASSED_ONE_SIDE + (7 * (r - 1) + f) * 45 + touching().index(sum(d * 3 ** i for i, d in enumerate(four))))
        out.append(sorted(int(r) for r in rows))
    return out
