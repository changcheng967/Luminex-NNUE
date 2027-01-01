"""The lists that the kernels of both tables read, straight from a batch of records: lists.h's kernel and the tables it looks things up in.

    L = Lists(rows, slots)          rows.Rows of the network, the board's number of places for views
    L.arrange(place, mid)           int32 [rows.many] and a number, place and mid of pairs.Pairs: where each relation row lies in the table. Again after every new order
    L.none = rows                   int64: rows that no view has from the next arrange() on
    L(rec, view_slot)               fills L.lists int16 [slots, 32], L.uses int16 [slots, 96] and L.counts int32 [slots], see lists.h. Nothing waits for the card"""
import os

import numpy as np
import torch

from cuda import Module
from pairs import HOT, MID, USES
from rows import BISHOP, COARSE_ON_TWO, COARSE_SHAPES, FIRST_SHAPE, KING, KNIGHT, PASSED_ONE_SIDE, PAWN, QUEEN, ROOK, STEPS, TOUCH_ROWS, seen, touching

HERE = os.path.dirname(os.path.abspath(__file__))
FIRST_PASSED = 768 * 1024
FIRST_COARSE = FIRST_PASSED + 2 * PASSED_ONE_SIDE
LAST_BALANCE = FIRST_COARSE + COARSE_SHAPES
FIRST_ON_TWO = LAST_BALANCE + 1
FIRST_TOUCH = FIRST_ON_TWO + COARSE_ON_TWO   # the 81 contents of each of the 35 places of two by two squares
M32 = np.uint64(0xFFFFFFFF)
WAYS = ((1, 0), (0, 1), (1, 1), (-1, 1), (-1, 0), (0, -1), (-1, -1), (1, -1))   # files and ranks to go. The second four are the first ones backwards


def small_tables():
    """uint32: struct Tables of lists.h, then the squares that a line from each square runs over, by the eight WAYS"""
    kind = np.zeros((16, 4), np.uint32)
    for c in range(12):
        side, t = divmod(c, 6)
        row = 2 * t + side
        line, diagonal = t in (ROOK, QUEEN), t in (BISHOP, QUEEN)
        up, down = (diagonal or t == KING or (t == PAWN and side == s) for s in (0, 1))   # what stands next to it on a diagonal it attacks above, below
        bits = row << 6 | (row ^ 1) << 22 | line << 10 | (line or t == KING) << 11 | diagonal << 12 | (t == KNIGHT) << 14
        kind[c] = (bits | down << 13 | up << 15, bits | up << 13 | down << 15, 1 << (8 + 12 * side + 4 * (t - KNIGHT)) if t in (KNIGHT, BISHOP, ROOK) else 0,
                   1 << 8 * side if t == PAWN else 1 << 20 if t == BISHOP else 0)
    board = lambda squares: [sum(1 << q for q in squares) >> 32 * w & 0xFFFFFFFF for w in (0, 1)]   # noqa: E731
    ray = lambda q, way: board(seen(q, (way,), True))   # noqa: E731
    near = lambda q, v: abs(q % 8 - v % 8) <= 1   # noqa: E731
    below = [[ray(q, way) for q in range(64)] for way in ((0, -1), (1, -1), (-1, -1))]
    ahead = [[board([v for v in range(64) if near(q, v) and (v // 8 > q // 8 if side == 0 else v // 8 < q // 8)]) for q in range(64)] for side in (0, 1)]
    jump = np.array([[(seen(q, (step,), False) or [-1])[0] + 1 for step in STEPS[KNIGHT]] for q in range(64)], np.uint8)
    rays = [[ray(q, way) for q in range(64)] for way in WAYS]
    return np.concatenate([kind.reshape(-1), np.array(below, np.uint32).reshape(-1), np.array(ahead, np.uint32).reshape(-1), jump.reshape(-1).view(np.uint32), np.array(rays, np.uint32).reshape(-1)])


def row_numbers(attacks, shapes, balances, coarse=COARSE_SHAPES, touch=False, more=0):
    """int64: the relation row that each place of codes stands for, the number of all rows for none. attacks: rows.attack_table(), shapes and balances: how many keys the vocabularies have,
    coarse: how many coarse shapes there are, touch: TOUCH in rows.h, more: the rows behind all others, see CELLS there. attacks is the table of one of its answers then"""
    t = attacks.transpose(1, 0, 2, 4, 3, 5).reshape(768, 768)   # by the rows of the board table: type, side, square
    if ((t >= 0) & (t.T >= 0) & (t != t.T)).any():
        raise ValueError("two men have a row for each telling of their attack")
    t = np.where(t >= 0, t, t.T)
    first_balance = FIRST_SHAPE + shapes + coarse
    first_touch = first_balance + balances + 1 + 2 * PASSED_ONE_SIDE
    none = first_touch + TOUCH_ROWS * touch + more
    out = np.full(FIRST_TOUCH + 35 * 81, none, np.int64)
    out[:FIRST_PASSED].reshape(768, 1024)[:, :768] = np.where(t >= 0, t, none)
    out[FIRST_PASSED:FIRST_COARSE] = first_balance + balances + 1 + np.arange(2 * PASSED_ONE_SIDE)
    out[FIRST_COARSE:LAST_BALANCE] = FIRST_SHAPE + shapes + np.arange(COARSE_SHAPES)
    out[LAST_BALANCE] = first_balance + balances
    if coarse > COARSE_SHAPES:
        out[FIRST_ON_TWO:FIRST_TOUCH] = FIRST_SHAPE + shapes + COARSE_SHAPES + np.arange(COARSE_ON_TWO)
    if touch:
        out[FIRST_TOUCH:].reshape(35, 81)[:, touching()] = first_touch + np.arange(TOUCH_ROWS).reshape(35, 45)
    return out


def vocabulary(slots):
    """(keys, places) from a hash table of rows.py"""
    e = slots.cpu().numpy().view(np.uint64)
    e = e[e != np.iinfo(np.uint64).max].astype(np.int64)
    return e >> 22, e & 0x3FFFFF


def balance_words(key):
    """own_rows()'s keys of balances as lists.h puts them: the lower word and the upper eight bits"""
    coarse = key >> 40 == 1
    k = key & (1 << 40) - 1
    pieces = np.where(coarse, k >> 9, k >> 16)
    six = pieces & 63 | (pieces >> 7 & 63) << 6
    rest = pieces >> 6 & 1 | (pieces >> 13 & 1) << 1 | (pieces >> 14 & 1) << 2
    halves = sum((k >> 4 + 3 * i & 7) << 4 * i for i in range(4))
    lo = np.where(coarse, six | (k >> 5 & 15) << 12 | (k >> 1 & 15) << 16 | (k & 1) << 20, six | halves << 12 | (k & 15) << 28)
    return lo, np.where(coarse, 0x70, 0x60) | rest


def book_of(lo, hi):
    """A place for every key (lo, hi) in a table of a power of two of places, found with one look: a product of the key picks one of a few moves, and another product plus this move is its
    place. Gives (lists.h's constants, moves uint16, places int64). The idea is hash, displace and compress by Belazzougui, Botelho and Dietzfelbinger."""
    lo, hi, n = lo.astype(np.uint64), hi.astype(np.uint64), len(lo)
    bits = int(np.ceil(np.log2(n / 0.87)))
    few, mask, random = bits - 3, (1 << bits) - 1, np.random.default_rng(1)
    for _ in range(50):
        a, b, c = (int(x) | 1 for x in random.integers(1 << 32, size=3))
        h = lo * np.uint64(a) + hi * np.uint64(b) & M32
        first, pick = ((h * np.uint64(c) & M32) >> np.uint64(32 - bits)).astype(np.int64), (h >> np.uint64(32 - few)).astype(np.int64)
        if len(np.unique(pick << bits | first)) < n:
            continue
        order, many = np.argsort(pick, kind="stable"), np.bincount(pick, minlength=1 << few)
        begin = np.cumsum(many) - many
        taken, moves, place = np.zeros(1 << bits, bool), np.zeros(1 << few, np.uint16), np.empty(n, np.int64)
        for g in np.argsort(-many, kind="stable"):   # the fullest groups first
            who = order[begin[g]:begin[g] + many[g]]
            for start in range(0, min(1 << bits, 1 << 16), 512):
                at = first[who][:, None] + np.arange(start, start + 512) & mask
                free = ~taken[at].any(0)
                if free.any():
                    move = int(free.argmax())
                    moves[g], place[who] = start + move, at[:, move]
                    taken[at[:, move]] = True
                    break
            else:
                break
        else:
            return dict(BOOK_BITS=bits, MOVE_BITS=few, BOOK_A=f"{a:#x}u", BOOK_B=f"{b:#x}u", BOOK_C=f"{c:#x}u"), moves, place
    raise ValueError(f"no place for {n} keys in {1 << bits}")


class Lists:
    def __init__(self, rows, slots, dev="cuda", joined=False):   # joined: JOINED in lists.h
        shapes, balances = vocabulary(rows.shapes), vocabulary(rows.balances)
        to = lambda x: torch.from_numpy(x).to(dev)   # noqa: E731
        lo, hi = (np.concatenate(x) for x in zip((shapes[0] & 0xFFFFFFFF, shapes[0] >> 32), balance_words(balances[0])))
        row = np.concatenate((FIRST_SHAPE + shapes[1], FIRST_SHAPE + len(shapes[0]) + rows.coarse + balances[1]))
        constants, moves, at = book_of(lo, hi)
        size = 1 << constants["BOOK_BITS"]
        book, self.book_row = np.zeros((size, 2), np.uint32), torch.full((size,), rows.many, dtype=torch.int64, device=dev)
        book[:, 1] = 0xFF   # no key's upper bits
        book[at] = np.stack((lo, hi), 1)
        self.book, self.book_row[to(at)] = to(book.view(np.int32)), to(row)
        self.book_hi = self.book[:, 1].clone()
        self.moves, self.small = to(moves.view(np.int16)), to(small_tables().view(np.int32))
        self.row = to(np.concatenate([row_numbers(t, len(shapes[0]), len(balances[0]), rows.coarse, rows.touch, rows.more) for t in rows.tables]))
        if rows.many > 131071:
            raise ValueError(f"a list can name 131,071 rows, and there are {rows.many:,}")
        self.defines = dict(constants, WARPS=16, SHARE=256, JOINED=int(joined), DOUBLE_FILES=rows.defines["DOUBLE_FILES"], COUNTS=rows.defines["COUNTS"], SHELTER=rows.defines["SHELTER"], TOLD=rows.defines["TOLD"], TOUCH=int(rows.touch), CELLS=rows.defines.get("CELLS", 0))   # warps in a block, positions a block takes
        with open(os.path.join(HERE, "lists.h"), encoding="utf-8") as f:
            self.mod = Module(f.read(), self.defines, "lists.h")
        self.k = self.mod.kernel("make_lists", carveout="shared")
        zero = lambda t, *s: torch.zeros(s, dtype=t, device=dev)   # noqa: E731
        self.lists, self.uses, self.counts = zero(torch.int16, slots, 32), zero(torch.int16, slots, USES), zero(torch.int32, slots)
        self.none = zero(torch.int64, 0)
        self.arrange(torch.arange(1, rows.many + 1, dtype=torch.int32, device=dev))

    def arrange(self, place, mid=MID):
        p = torch.cat((place.int(), place.new_zeros(1).int()))   # the last one for no row
        part = torch.where(p < HOT, p & 1, torch.where(p < mid, 2, 3))
        code = torch.where(p < 65536, torch.where(p < HOT, p << 6, p) | part << 19 | 1 << 22, p - 65536 | 1 << 21).int()
        code[-1] = code[self.none] = 0
        self.codes = code[self.row].contiguous()
        self.book[:, 1] = self.book_hi | code[self.book_row] << 8

    def __call__(self, rec, view_slot):
        n, share = view_slot.numel() // 2, self.defines["SHARE"]
        self.k(rec, view_slot, self.small, self.codes, self.moves, self.book, self.lists, self.uses, self.counts, n, grid=(n + share - 1) // share, block=32 * self.defines["WARPS"])
