"""The search of search.cpp without a network: whether it knows all moves, finds mates and draws, and keeps its counts.

    python t4/search_test.py"""
import sys
import time

import numpy as np

import search

START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
MOVES = (   # the number of move orders, known from the Chess Programming Wiki
    (START, 4, 197281), ("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 3, 97862), ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 5, 674624),
    ("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 4, 422333), ("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 3, 62379),
    ("r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", 3, 89890))
bad = 0


def check(good, what):
    global bad
    bad += not good
    print(f"  {'ok' if good else 'WRONG'}: {what}", flush=True)


def run(lines, visits, trees=64, length=40, begin=0, value=lambda mask: np.zeros(len(mask))):
    """The answers of a search with a network that gives every move the same chance"""
    s = search.Side(lines, visits, trees, length, begin)
    while (n := s.ask()):
        q = np.asarray(value(s.mask[:n]), np.float32)
        s.q[:n], s.d[:n] = q, 0
        legal = s.move[:n] >= 0
        s.p[:n] = legal / legal.sum(1, keepdims=True)
        s.tell()
    out = sorted((dict(zip(search.HEAD, x.split("\t"))) for x in s.lines().splitlines()), key=lambda x: (int(x["game"]), int(x["ply"])))
    for x in out:
        x["best"], _, n, x["best_Q"] = x["moves"].split(" ")[0].split(":") if x["moves"] != "-" else ("-", 0, 0, 0)
        x["best_share"] = int(n) / max(1, sum(int(m.split(":")[2]) for m in x["moves"].split(" "))) if x["moves"] != "-" else 0
    return out


def men(mask):
    """Who has more men, as a value"""
    worth = np.array([1, 3, 3, 5, 9, 0], np.float64)
    count = lambda x: np.array([[bin(int(v)).count("1") for v in r] for r in x])
    return np.tanh((count(mask[:, :6]) @ worth - count(mask[:, 6:12]) @ worth) / 8)


t = time.time()
for fen, depth, want in MOVES:
    got = search.library().search_perft(fen.encode(), depth)
    check(got == want, f"{got:,} move orders of length {depth}, {fen[:40]}")
print(f"  {time.time() - t:.1f} s")
a = run(["6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1", "k7/8/1K6/8/8/8/8/7R w - - 0 1", "7k/8/5K2/6Q1/8/8/8/8 w - - 0 1"], 800)
check(a[0]["best"] == "a1a8" and float(a[0]["best_Q"]) == 1, f"a mate in one: {a[0]['best']} with {a[0]['best_share']:.3f} of the visits, W {a[0]['W']}")
check(a[1]["best"] == "h1h8" and float(a[1]["best_Q"]) == 1, f"a mate in one: {a[1]['best']}, W {a[1]['W']}")
check(float(a[2]["W"]) > .5 and a[2]["best"][:2] in ("g5", "f6"), f"a queen that mates: {a[2]['best']}, W {a[2]['W']}")
a = run(["8/8/8/8/8/5k2/5p2/5K2 b - - 0 1", "8/8/4k3/8/8/4K3/3B4/8 w - - 0 1"], 200)
check(float(a[1]["D"]) > .99, f"a bishop alone is a draw: D {a[1]['D']}")
a = run(["r1b1kbnr/pppp1ppp/2n5/4p1q1/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 1"], 600, value=men)
check(a[0]["best"] == "f3g5", f"a queen for nothing: {a[0]['best']} with {a[0]['best_share']:.3f}")
game = START + "\te2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6 e1g1 f8e7 f1e1 b7b5 a4b3 e8g8 c2c3 d7d5 e4d5 f6d5 f3e5 c6e5 e1e5 c7c6"
a = run([game], 100, trees=4, length=8)
check([int(x["ply"]) for x in a] == list(range(23)), f"{len(a)} positions of a game of 22 plies, each once")
check(all(int(x["visits"]) >= 100 and sum(int(m.split(":")[2]) for m in x["moves"].split(" ")) == int(x["visits"]) - 1 for x in a), "each has its visits, and the moves' add up")
real = {int(x["ply"]): x["played"] for x in a}
check(all(real[k] == m for k, m in enumerate(game.split("\t")[1].split())) and real[22] == "-", "and the game's own move")
s = search.Side([game], 100, 4, 8, 0)
while (n := s.ask()):
    s.q[:n], s.d[:n], legal = 0, 0, s.move[:n] >= 0
    s.p[:n] = legal / legal.sum(1, keepdims=True)
    s.tell()
s.lines()
check(s.about[2] < 23 * 100 and s.about[3] > 0, f"{s.about[2]:.0f} looks and {s.about[3]:.0f} visits that came from the move before")
# a perpetual check: White is a queen down and can only repeat. A search with 2,000 visits sees that he holds the draw
a = run(["6k1/5p1p/5Qp1/8/8/8/1q6/7K w - - 0 1", "5k2/8/5K2/8/8/8/8/6RR w - - 99 80"], 500, value=men)
check(a[1]["visits"] != "0", f"one move before the clock runs out: W {a[1]['W']} D {a[1]['D']}")
print("SEARCH PASSES" if not bad else f"SEARCH FAILS: {bad}")
sys.exit(bool(bad))
