"""own_changed() in own.cpp against python-chess: whether each row is a legal quiet position, and whether what its ply says has happened to a position of the games.

    python t4/changed_test.py [TEST [ROWS]]     TEST is the number of a test of ours or a PGN file"""
import ctypes
import io
import os
import sys
import tempfile
import time

import chess
import chess.pgn
import numpy as np

import offpath_test
import score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "luxpack"))
import plain   # noqa: E402

GAMES, bad = 150, 0


def check(good, what):
    global bad
    bad += not good
    print(f"  {'ok' if good else 'WRONG'}: {what}", flush=True)


def placed(b):
    return b.occupied_co[True], b.occupied_co[False], b.pawns, b.knights, b.bishops, b.rooks, b.queens, b.kings


def without(p, s):
    return tuple(x & ~(1 << s) for x in p)


def with_man(p, s, kind, white):
    return tuple(x | (1 << s) * (k == (not white) or k == 1 + kind) for k, x in enumerate(p))


test, want = sys.argv[1] if len(sys.argv) > 1 else "944", int(sys.argv[2]) if len(sys.argv) > 2 else 1000
text = open(test, "rb").read(4 << 20) if os.path.exists(test) else next(iter(score.pgns(int(test))))
text = b"\n[Event ".join(text.split(b"\n[Event ")[:GAMES])
there, less, light = {}, set(), set()   # the games' positions with who is to move, then each without one of its men, and those without a white one
f = io.StringIO(text.decode())
while (g := chess.pgn.read_game(f)) is not None:
    b = g.board()
    for m in g.mainline_moves():
        b.push(m)
        p = placed(b)
        there.setdefault(p, set()).add(b.turn)
        for s, man in b.piece_map().items():
            rest = without(p, s)
            less.add((rest, man.piece_type, man.color))
            if man.color and man.piece_type != chess.KING:
                light.add(rest)


def happened(how, b):
    """1 or 2 men gone, or 1 for another change that a position of the games can have had. 0 for none"""
    p, men = placed(b), b.piece_map()
    if how == "gone":
        if any((p, k, c) in less for k in range(1, 6) for c in (True, False)):
            return 1
        return 2 * any(with_man(p, s, k, False) in light for s in range(64) if s not in men for k in range(1, 6))
    if how in ("king", "man"):
        return int(any((without(p, s), m.piece_type, m.color) in less for s, m in men.items() if (m.piece_type == chess.KING) == (how == "king")))
    return int(how == "walk" or (not b.turn) in there.get(p, ()))


lib, about, all_of_them = score.library(), np.zeros(3, np.int64), np.full(6, 2 ** 32 - 1, np.uint32)
room = len(text) // 4
rows, moves, before = np.empty((room, 34), np.uint8), np.empty((room, lib.off_most()), np.int16), np.empty(room, np.int16)
path = os.path.join(tempfile.gettempdir(), "changed_test.luxpack")
for how, name in enumerate(score.CHANGES):
    h, t = lib.own_open(20 + how, all_of_them.ctypes.data, 9), time.time()
    n = lib.own_changed(h, text, len(text), 0, how, rows.ctypes.data, moves.ctypes.data, before.ctypes.data, room, about.ctypes.data)
    t, some, seen = time.time() - t, np.random.default_rng(3).permutation(n)[:want], []
    for i in some:
        b, ply = offpath_test.board(rows[i]), int(rows[i, 28]) << 8 | int(rows[i, 29])
        good = b.is_valid() and not b.is_check() and offpath_test.legal(b) == offpath_test.moves_of(moves[i]) and ply == 8400 + 32 * how + lib.own_kinds(b.fen().encode())
        seen.append(happened(name, b) if good else 0)
        if not seen[-1] and seen.count(0) < 4:
            print("   ", b.fen(), b.status(), ply - 8400, good)
    kinds = (rows[:n, 28].astype(int) << 8 | rows[:n, 29]) - 8400 - 32 * how
    men = np.unpackbits(rows[:n, :8], axis=1).sum(1)
    check(n > 1000 and 0 not in seen, f"{name}: {n:,} rows of {about[2]:,} positions in {t:.2f} s, {seen.count(0)} of {len(some):,} are not what they say" + (f", {seen.count(2)} of them without a man of each side" if how == 0 else "")
          + "; kings on opposite wings {:.0%}, a bare king {:.0%}, a pawn far ahead {:.0%}, 13 men and more {:.0%}".format(*[(kinds & x > 0).mean() for x in (1, 2, 4)], (men > 12).mean()))
    even, best, found, liked = np.zeros(n, np.float32), np.zeros(n, np.int16), np.full(n, -1, np.int16), np.zeros((n, moves.shape[1]), np.uint8)
    liked[:, 0] = 1   # her best move is the first one everywhere
    lib.own_said(h, *(x.ctypes.data for x in (rows, moves)), n, *(x.ctypes.data for x in (even, even, best, liked, found)))
    check(lib.own_write(h, path.encode(), b"{}", 4, 4) == n, f"they go into a luxpack file, {os.path.getsize(path) / n:.1f} bytes each {lib.feed_error().decode()[:100]}")
    lib.own_close(h)
    with open(path, "rb") as f:
        got = [r["board"] for k, body, _ in plain.chunks(f.read()) if k == "LUXB" for fam in plain.families(body) for r in fam["rows"]]
    check(len(got) == n and all(got[i].epd(en_passant="legal") == offpath_test.board(rows[i]).epd(en_passant="legal") for i in some), "and come out of it as they were")
print("CHANGED POSITIONS PASS" if not bad else f"CHANGED POSITIONS FAIL: {bad}")
sys.exit(bool(bad))
