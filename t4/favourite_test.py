"""The feeder's second rows, the positions behind the move that Leela likes most, against luxpack's plain reader and python-chess.

    python t4/favourite_test.py        one file of our own searches' rows, a minute, no card. Needs the packages chess and zstandard

Each row of a block is read by both ways, and what the feeder gives behind the favourite moves has to be the plain way's to the last byte, in the same order. Then a whole feeder with this file alone deals
both kinds, and every record has to be one of those."""
import ctypes
import os
import sys
import tempfile
import time

import chess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "luxpack")]
import feed    # noqa: E402
import plain   # noqa: E402
import store   # noqa: E402
from feed_test import seers   # noqa: E402

FILE, ROOM, FAILED = ("tree-luxpack", 1014001), 1 << 20, []
WORTH = (1, 3, 3, 5, 9, 100)


def check(name, good, text):
    print(f"{'ok  ' if good else 'FAIL'} {name}: {text}", flush=True)
    if not good:
        FAILED.append(name)


def quiet(b):
    """No check, nothing to win by one capture, and no pawn that can become a queen, man by man"""
    board, us = {s: (m.piece_type - 1, not m.color) for s, m in b.piece_map().items()}, not b.turn
    if seers(board, b.king(b.turn), not us):
        return False
    for s, (t, black) in board.items():
        if black != us and t != 5:
            mine = seers(board, s, us)
            if mine and (not seers(board, s, not us) or min(WORTH[m] for m in mine) < WORTH[t]):
                return False
        if (t, black) == (0, us) and s // 8 == (1 if us else 6):
            to = s - 8 if us else s + 8
            if to not in board or any(board.get(to + d, (0, us))[1] != us for d in (-1, 1) if 0 <= s % 8 + d < 8):
                return False
    return True


def record(b, a):
    """A position and its value's step as 32 bytes, the value from the side that was to move before"""
    q, men, packed = plain.value(a), sorted(b.piece_map()), bytearray(16)
    score = -int(np.clip(round(660.6 * q / (1 - 0.9751875 * q ** 10)), -30000, 30000))
    for k, s in enumerate(men):
        packed[k // 2] |= (b.piece_at(s).piece_type - 1 + (0 if b.color_at(s) else 6)) << 4 * (k % 2)
    return sum(1 << s for s in men).to_bytes(8, "little") + bytes(packed) + score.to_bytes(2, "little", signed=True) + bytes([b.turn, len(men)]) + np.float32(1).tobytes()


def main():
    lib, t = feed.library(), tempfile.mkdtemp()
    lib.feed_decode.restype = ctypes.c_int64
    lib.feed_decode.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p]
    path = store.get(*FILE, "rows.luxpack", os.path.join(t, "rows.luxpack"))
    data, at, blocks = np.fromfile(path, np.uint8), 0, []
    while at < len(data):
        size = int.from_bytes(data[at + 4:at + 8].tobytes(), "little")
        if data[at:at + 4].tobytes() == b"LUXB":
            blocks.append((at + 8, size))
        at += 8 + size
    all_stay = lib.feed_chances(*[x.ctypes.data for x in (np.zeros(1501, np.uint8), np.zeros(64, np.uint8), np.array([2 ** 32 - 1], np.uint32), np.ones(1, np.float32))], 1)
    out, out2, c = np.empty((ROOM, 32), np.uint8), np.empty((ROOM, 32), np.uint8), np.zeros(4, np.int64)

    def decoded(k, mode):
        state, (a, n) = np.array([7], np.uint64), blocks[k]
        got = lib.feed_decode(data[a:].ctypes.data, n, all_stay, state.ctypes.data, mode, 1000, out.ctypes.data, out2.ctypes.data, ROOM, c.ctypes.data)
        return out[:got].copy(), out2[:c[3]].copy(), int(c[0])
    last = len(blocks) - 1
    (alone, none, n), (first, second, _) = decoded(last, 1), decoded(last, 6)
    check("the rows themselves", np.array_equal(alone, first) and not len(none), f"{len(first):,} of {n:,} stay, as before")
    a, size = blocks[last]
    want, t0 = [], time.time()
    for f in plain.families(data[a + 4:a + size].tobytes()):
        for r in f["rows"]:
            b = r["board"].copy(stack=False)
            b.push(r["best"])
            if quiet(b):
                want.append(record(b, r["a"]))
        if time.time() - t0 > 60:
            break
    want = np.frombuffer(b"".join(want), np.uint8).reshape(-1, 32)
    same = (want == second[:len(want)]).all(1) if len(second) >= len(want) else np.zeros(1, bool)
    check("behind the favourite moves", len(want) > 1000 and same.all(), f"{int(same.sum()):,} of {len(want):,} to the last byte, {len(second) / n:.1%} of the rows have such a second one")
    every = [decoded(k, 6)[:2] for k in range(len(blocks))]
    known = [set(map(bytes, np.concatenate([e[j] for e in every]))) for j in range(2)]
    url = f"{store.API}/projects/{store.PROJECT}/packages/generic/{FILE[0]}/0.0.{FILE[1]}/rows.luxpack"
    g = feed.Feed(seed=5, folder=None, listed=[("extra", "one", url, len(data), len(data), "")], ring={"ex": 1e5, "ea": 1e5}, decoders=2)
    for j, kind in enumerate(("ex", "ea")):
        got = np.empty((1 << 17, 32), np.uint8)
        g.fill(kind, got.ctypes.data, len(got), patience=60.0)
        mine = list(map(bytes, got))
        check(f"a whole feeder's {kind}", all(x in known[j] for x in mine), f"{len(set(mine)):,} different records of {len(known[j]):,}")
    g.close()
    print("SECOND ROWS PASS" if not FAILED else "SECOND ROWS FAIL: " + ", ".join(FAILED), flush=True)
    return bool(FAILED)


if __name__ == "__main__":
    sys.exit(main())
