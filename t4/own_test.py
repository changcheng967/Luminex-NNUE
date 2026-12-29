"""own.cpp against python-chess on the games of one test: whether every game is read to its end, and whether the rows are legal, quiet enough and of the kinds that they say. Then the same
positions once more by way of a FEN, as our engine names those that its search meets.

    python t4/own_test.py [TEST [ROWS]]"""
import ctypes
import io
import os
import sys
import tempfile
import time

import chess
import chess.pgn
import numpy as np

import feed
import offpath_test
import score

bad = 0


def check(good, what):
    global bad
    bad += not good
    print(f"  {'ok' if good else 'WRONG'}: {what}", flush=True)


def kinds(b):
    """The same facts as in own.cpp, after the main session's judge2.py"""
    men, k = len(b.piece_map()), 0
    if men < 13:
        return 0
    k |= 16 if men < 24 else 0
    pawns = {c: b.pieces(chess.PAWN, c) for c in (True, False)}
    up = lambda c, s: chess.square_rank(s) if c else 7 - chess.square_rank(s)
    king = {c: b.king(c) for c in (True, False)}
    k |= 8 if sum(s + 8 in pawns[False] for s in pawns[True]) > 2 else 0
    if b.queens:
        k |= 1 if abs(chess.square_file(king[True]) - chess.square_file(king[False])) > 3 else 0
        for c in (True, False):
            near = [s for s in pawns[c] if abs(chess.square_file(s) - chess.square_file(king[c])) < 2 and 0 < up(c, s) - up(c, king[c]) < 3]
            k |= 0 if near else 2
    for c in (True, False):
        for s in pawns[c]:
            if up(c, s) > 4 and not any(abs(chess.square_file(t) - chess.square_file(s)) < 2 and up(c, t) > up(c, s) for t in pawns[not c]):
                k |= 4
    return k


test, want = int(sys.argv[1]) if len(sys.argv) > 1 else 944, int(sys.argv[2]) if len(sys.argv) > 2 else 2000
want_rows = want
texts = list(score.pgns(test))[:1]
text = texts[0][:3 << 18]   # its rows fill one block of a luxpack file
text = text[:text.rindex(b"\n[Event ")]
lib, about, one = score.library(), np.zeros(3, np.int64), np.full(6, 2 ** 32 - 1, np.uint32)
room = len(text) // 4
rows, moves, before = np.empty((room, 34), np.uint8), np.empty((room, lib.off_most()), np.int16), np.empty(room, np.int16)
h = lib.own_open(3, one.ctypes.data, 7)
t = time.time()
n = lib.own_rows(h, text, len(text), 0, rows.ctypes.data, moves.ctypes.data, before.ctypes.data, room, about.ctypes.data)
t = time.time() - t
games, plies, named, f = 0, 0, [], io.StringIO(text.decode())
while (g := chess.pgn.read_game(f)) is not None and games < 150:
    games += 1
    b = g.board()
    for m in g.mainline_moves():
        b.push(m)
        plies += 1
        named.append(b.fen(en_passant="fen"))   # with the square behind every pawn that has made a double step
check(about[1] == 0, f"{about[0]:,} games, {about[1]} broken, {about[2]:,} positions, {n:,} rows in {t:.2f} s")
if games < 150:
    check(games == about[0] and plies == about[2], f"python-chess finds {games} games with {plies:,} plies")
some, wrong, off = np.random.default_rng(2).permutation(n)[:want], 0, 0
seen = set()
for i in some:
    b = offpath_test.board(rows[i])
    ply = int(rows[i, 28]) << 8 | int(rows[i, 29])
    good = b.is_valid() and not b.is_check() and offpath_test.legal(b) == offpath_test.moves_of(moves[i]) and (ply - 8100) & 31 == kinds(b)
    off += (ply - 8100) >> 5
    seen.add(b.epd())
    wrong += not good
    if not good and wrong < 5:
        print("   ", b.fen(), ply - 8100, kinds(b))
check(not wrong, f"{len(some):,} rows are legal and of the kinds that they say, {off} of them a quiet move off")
check(len(seen) == len(some), "none comes twice")
k = (rows[:n, 28].astype(int) << 8 | rows[:n, 29]) - 8100
print("  share of the rows: opposite wings {:.3f}, bare king {:.3f}, far pawn {:.3f}, locked {:.3f}, 13 to 23 men {:.3f}, any rare kind {:.3f}".format(*[(k & x > 0).mean() for x in (1, 2, 4, 8, 16, 15)]))

room = ctypes.create_string_buffer(100 * n)
size, words, wrong = lib.own_lines(rows.ctypes.data, n, room, len(room)), [], 0
lines = room.raw[:size].decode().splitlines()
for i in some:
    b, c = offpath_test.board(rows[i]), chess.Board(lines[i])
    wrong += b.epd(en_passant="fen") != c.epd(en_passant="fen") or b.halfmove_clock != c.halfmove_clock
    words.append(list(b.legal_moves)[int(i) % b.legal_moves.count()])
check(len(lines) == n and not wrong, f"{n:,} rows as lines of FEN are the same positions")
at = score.places(moves[some], [m.uci() for m in words])
codes = moves[some][np.arange(len(some)), at].astype(int)
want = [m.from_square | (m.to_square if not chess.Board(lines[i]).is_castling(m) else m.to_square + 1 if m.to_square > m.from_square else m.to_square - 2) << 6 for i, m in zip(some, words)]
check((at >= 0).all() and (codes & 0xFFF == want).all(), f"an engine's word for a move finds its place among the legal ones, {sum(int(c) >> 12 == 2 for c in codes)} times castling")


def met(h, lines):
    """The rows that own_met() makes of lines of FEN, by the men on the board, each with its moves and its clock"""
    text, room, seen = "".join(x + "\n" for x in lines).encode(), len(lines), np.zeros(3, np.int64)
    r, m, z = np.empty((room, 34), np.uint8), np.empty((room, lib.off_most()), np.int16), np.empty(room, np.int16)
    of = np.empty(room, np.int32)
    k = lib.own_met(h, text, len(text), None, r.ctypes.data, m.ctypes.data, z.ctypes.data, of.ctypes.data, room, seen.ctypes.data)
    check(seen[0] == len(lines) and not seen[1] and ((r[:k, 29].astype(int) + 256 * r[:k, 28].astype(int) - 8100) >> 6 == 1).all(), f"{len(lines):,} lines, {seen[1]} unreadable, give {k:,} rows")
    return {bytes(x[:24]): (bytes(y), bytes(x[30:32])) for x, y in zip(r[:k], m[:k])}


def same(got):
    """Whether these rows are among those of the games. A position that comes twice has the clock of its first time, and that is another one where a quiet move off a game had led there before"""
    return len(got) > 1000 and all(x in walked and walked[x][0] == y[0] for x, y in got.items()) and sum(walked[x][1] == y[1] for x, y in got.items()) > 0.98 * len(got)


walked = {bytes(x[:24]): (bytes(y), bytes(x[30:32])) for x, y in zip(rows[:n], moves[:n])}
other = lib.own_open(4, one.ctypes.data, -1)
got = met(other, named)
check(same(got), f"python-chess's FENs of {games} games give the rows that the games gave")
lib.own_close(other)
other = lib.own_open(6, one.ctypes.data, -1)
lib.own_sharp(other)
loud, every = met(other, named), {b.epd(en_passant="legal") for b in map(chess.Board, named) if not b.is_check() and any(b.legal_moves)}
check(len(loud) > 300 and not set(loud) & set(got) and len(loud) + len(got) == len(every), f"{len(got):,} calm ones and {len(loud):,} sharp ones are the {len(every):,} positions without a check in which somebody can move")
lib.own_close(other)
other, fens = lib.own_open(5, one.ctypes.data, -1), ctypes.create_string_buffer(len(text))
size = lib.own_roots(other, text, len(text), 0, fens, len(text))
got = met(other, fens.raw[:size].decode().splitlines())
check(same(got), "and so do the positions that own_roots() names")
lib.own_close(other)
quarter = np.array([*one[:5], 2 ** 30], np.uint32)
few = lib.own_open(8, quarter.ctypes.data, -1)   # a quarter of those with 12 men and fewer
spare = [np.empty_like(x) for x in (rows, moves, before)]
k = lib.own_rows(few, text, len(text), 0, *[x.ctypes.data for x in spare], len(rows), about.ctypes.data)
ends = [int((np.unpackbits(x[:, :8], axis=1).sum(1) < 13).sum()) for x in (rows[:n], spare[0][:k])]
check(0.2 < ends[1] / ends[0] < 0.3 and abs((k - ends[1]) / (n - ends[0]) - 1) < 0.02, f"a last chance of a quarter leaves {ends[1]:,} of {ends[0]:,} rows with 12 men and fewer, and {k - ends[1]:,} of {n - ends[0]:,} others")
lib.own_close(few)
# the same rows as a luxpack file, with values made by dice, read by the reader that shares no line with the writer
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "luxpack"))
import plain
dice, count = np.random.default_rng(5), (moves[:n] >= 0).sum(1)
q, best = dice.uniform(-1, 1, n).astype(np.float32), (dice.random(n) * count).astype(np.int16)
d, levels = ((1 - np.abs(q)) * dice.random(n)).astype(np.float32), (dice.integers(0, 9, moves[:n].shape) * (moves[:n] >= 0)).astype(np.uint8)
levels[np.arange(n), best] = 12
found = np.where(dice.random(n) < 0.5, -1, np.where(dice.random(n) < 0.5, best, (dice.random(n) * count).astype(np.int16))).astype(np.int16)   # what a search has found, if one has looked
lib.own_said(h, rows.ctypes.data, moves.ctypes.data, n, q.ctypes.data, d.ctypes.data, best.ctypes.data, levels.ctypes.data, found.ctypes.data)
path = os.path.join(tempfile.gettempdir(), "own_test.luxpack")
check(lib.own_write(h, path.encode(), b"{}", 1, 2) == n, f"{n:,} rows go into a luxpack file, {os.path.getsize(path) / n:.2f} bytes each with shares made by dice")
i = wrong = 0
with open(path, "rb") as f:
    for r in (r for name, body, _ in plain.chunks(f.read()) if name == "LUXB" for f in plain.families(body) for r in f["rows"]):
        if i == 5 * want_rows:
            break
        b = offpath_test.board(rows[i])
        ply = (int(rows[i, 28]) << 8 | int(rows[i, 29])) - 8100
        wrong += r["board"].epd(en_passant="legal") != b.epd(en_passant="legal") or min(255, b.halfmove_clock) != r["board"].halfmove_clock or abs(r["value"] - q[i]) > 0.0016 or abs(r["drawn"] - d[i]) > 0.026
        wrong += r["levels"] != list(levels[i, :count[i]]) or r["moves"].index(r["best"]) != best[i] or r["kind"] != (2 if ply >> 5 & 1 else 1)
        wrong += (r["moves"].index(r["found"]) if "found" in r else -1) != found[i]
        i += 1
check(not wrong, f"{i:,} rows of the file are what the scorer meant, {wrong} are not")
# the feeder takes the same records out of a luxpack file as out of a binpack with the same rows, those behind a found move too
said = feed.library()
said.feed_chances.restype = ctypes.c_void_p
table = np.zeros(1501, np.uint8), np.zeros(64, np.uint8), np.full(128, 2 ** 32 - 1, np.uint32), np.ones(128, np.float32)
odds = said.feed_chances(*(x.ctypes.data for x in table), 128)


def records(chunk, mode, lux):
    """What the feeder makes of a chunk without its header, all in the file's order"""
    a, b, state, counts = np.empty((2 * n, 32), np.uint8), np.empty((2 * n, 32), np.uint8), np.array([9], np.uint64), np.zeros(4, np.int64)
    k = said.feed_decode(chunk, len(chunk), odds, state.ctypes.data, mode, 1000 if lux else 0, a.ctypes.data, b.ctypes.data, 2 * n, counts.ctypes.data)
    return a[:max(k, 0)].tobytes(), b[:counts[3]].tobytes()


def plain_or_castling(i, k):
    """The number of a move of row i that takes no man in a way that a binpack's reader does not see, k or one behind it"""
    while moves[i, k] >> 12 not in (0, 2):
        k = (k + 1) % count[i]
    return k


best = np.array([plain_or_castling(i, best[i]) for i in range(n)], np.int16)
for name, found, mode in (("rows alone", np.full(n, -1, np.int16), 1), ("every row", np.full(n, -1, np.int16), 2), ("rows and answers", np.where(found < 0, -1, np.array([plain_or_castling(i, max(0, found[i])) for i in range(n)])).astype(np.int16), 5)):
    again = lib.own_open(3, one.ctypes.data, 7)
    assert lib.own_rows(again, text, len(text), 0, rows.ctypes.data, moves.ctypes.data, before.ctypes.data, len(rows), about.ctypes.data) == n
    levels[:] = 0
    levels[np.arange(n), best] = 12
    lib.own_said(again, rows.ctypes.data, moves.ctypes.data, n, q.ctypes.data, d.ctypes.data, best.ctypes.data, levels.ctypes.data, found.ctypes.data)
    assert lib.own_write(again, path.encode(), b"{}", 1, 2) == n
    lib.own_close(again)
    with open(path, "rb") as f:
        data = f.read()
    at = next(at for name_, body, at in plain.chunks(data) if name_ == "LUXB")
    block = data[at + 8:at + 8 + int.from_bytes(data[at + 4:at + 8], "little")]
    step = np.clip(np.rint(np.arccos(-q.astype(np.float64)) * 1023 / np.pi), 0, 1023)
    v = -np.cos(np.pi * step / 1023)
    cp = np.clip(np.rint(660.6 * v / (1 - 0.9751875 * v ** 10)), -30000, 30000).astype(int)
    m = moves[np.arange(n), np.where(found < 0, best, found)].astype(int)
    same_rows = rows[:n].copy()
    for at, x in ((24, (m >> 12) << 14 | (m & 63) << 8 | (m >> 6 & 63) << 2), (26, np.where(cp < 0, -2 * cp - 1, 2 * cp)), (28, np.where(found < 0, 9998, 9999))):
        same_rows[:, at], same_rows[:, at + 1] = x >> 8 & 255, x & 255
    a, b = records(block, mode, True), records(same_rows.tobytes(), mode, False)
    check(a == b and len(a[0]) > 32 * n // 6 and (mode != 5 or len(a[1]) > 32 * n // 30), f"the feeder reads {name} out of both formats alike: {len(a[0]) // 32:,} records and {len(a[1]) // 32:,} behind an answer, {len(b[0]) // 32:,} and {len(b[1]) // 32:,} from a binpack")
# positions with the way to them, as our engine's searches name them: the first games once more, each a search from its first position that goes on by chance here and there
tree, words = lib.own_open(6, one.ctypes.data, 8), []
f, there, dice = io.StringIO(text.decode()), 0, np.random.default_rng(6)
for g in range(12):
    b = chess.pgn.read_game(f).board()
    words.append("root " + b.fen())
    for _ in range(150):
        c, way = b.copy(stack=False), []
        for _ in range(int(dice.integers(0, 9))):
            legal = list(c.legal_moves)
            if not legal:
                break
            m = chess.Move.null() if dice.random() < 0.1 and not c.is_check() else legal[int(dice.integers(min(3, len(legal))))]   # few moves, so that ways share their beginnings
            way.append(m.uci())
            c.push(m)
        if c.is_valid():
            words.append(f"{c.fen(en_passant='legal')} moves {' '.join(way)}")
            there += 1
if there:
    words.append(words[-1].rsplit(" ", 1)[0] + " a1a2" if " moves " in words[-1] else words[-1])   # and one that leads elsewhere
told_, room, seen = "".join(x + "\n" for x in words).encode(), len(words), np.zeros(3, np.int64)
r, m, z = np.empty((room, 34), np.uint8), np.empty((room, lib.off_most()), np.int16), np.empty(room, np.int16)
of = np.empty(room, np.int32)
k = lib.own_met(tree, told_, len(told_), None, r.ctypes.data, m.ctypes.data, z.ctypes.data, of.ctypes.data, room, seen.ctypes.data)
zero, first = np.zeros(k, np.float32), np.zeros((k, m.shape[1]), np.uint8)
first[:, 0] = 1   # her best move is the first one everywhere
best, found = np.zeros(k, np.int16), np.full(k, -1, np.int16)   # with names, or Python frees them before they are read
lib.own_said(tree, r.ctypes.data, m.ctypes.data, k, zero.ctypes.data, zero.ctypes.data, best.ctypes.data, first.ctypes.data, found.ctypes.data)
path = os.path.join(tempfile.gettempdir(), "own_tree.luxpack")
check(k > 300 and seen[2] <= 1 and lib.own_write(tree, path.encode(), b"{}", 3, 3) == k, f"{seen[0]:,} positions with a way, {seen[2]} of them led elsewhere, give {k:,} rows in {os.path.getsize(path):,} bytes")
with open(path, "rb") as f:
    got = [r_["board"] for name, body, _ in plain.chunks(f.read()) if name == "LUXB" for fam in plain.families(body) for r_ in fam["rows"]]
check(len(got) == k and all(a.epd(en_passant="legal") == offpath_test.board(x).epd(en_passant="legal") for a, x in zip(got, r[:k])), "and the file's trees lead to them")
lib.own_close(tree)
print("OWN GAMES PASS" if not bad else f"OWN GAMES FAIL: {bad}")
sys.exit(bool(bad))
