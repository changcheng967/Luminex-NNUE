"""The relation table's first two families against numbers that the engine's source used to list: how many attacks and pairs of pawns in contact each view of a position has and what their rows add up
to, and the rows of single ones.

    python t4/conform_test.py        numpy alone, no card"""
import sys

import numpy as np

from rows import ATTACKS, FIRST_SHAPE, KING, attack_table, attacked_from

MEN = "PNBRQK"
WHOLE = (("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR", (33, 923020), (33, 923020)),
         ("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R", (47, 1268017), (47, 1275960)),
         ("2kr3r/ppp2ppp/2n1bn2/2b1p3/4P3/2NP1N2/PPPB1PPP/2KR1B1R", (34, 762273), (35, 866598)),
         ("8/5pk1/6p1/8/3R4/6P1/r4PK1/8", (5, 250781), (5, 229138)))
# side (0 the view's own), man and square of the attacker and of the victim, squares as the view has them, and the row
SINGLE = ((0, "N", "e5", 1, "P", "d7", 2306), (1, "N", "e4", 0, "P", "d2", 27620), (1, "B", "f5", 0, "P", "c2", 30484), (0, "B", "f4", 1, "P", "c7", 6242), (0, "R", "e1", 0, "B", "e2", 10319),
          (0, "R", "a1", 0, "R", "e1", 11155), (1, "R", "a8", 1, "R", "e8", 40871), (0, "P", "e4", 1, "P", "d5", 55049), (0, "P", "d4", 1, "P", "e5", 55024))


def views(board, table):
    """For White's view and Black's: how many of the rows a board has, and their sum"""
    men, q = {}, 56
    for c in board:
        if c == "/":
            q -= 16
        elif c.isdigit():
            q += int(c)
        else:
            men[q] = (c.islower(), MEN.index(c.upper()))
            q += 1
    for view in (0, 1):
        king = next(q for q, m in men.items() if m == (bool(view), KING))
        turn = 56 * view ^ (7 if king % 8 < 4 else 0)
        rows = {int(table[s ^ view, t, a ^ turn, men[v][0] ^ view, men[v][1], v ^ turn]) for a, (s, t) in men.items() for v in attacked_from(a, t, int(s), men) if v in men} - {-1}
        yield len(rows), sum(rows)


if __name__ == "__main__":
    table, bad, square = attack_table(), 0, lambda s: ord(s[0]) - 97 + 8 * int(s[1]) - 8
    for board, *want in WHOLE:
        got = list(views(board, table))
        bad += got != want
        print("ok  " if got == want else "FAIL", board, got)
    for sa, ta, a, sv, tv, v, want in SINGLE:
        got = int(table[sa, MEN.index(ta), square(a), sv, MEN.index(tv), square(v)])
        bad += got != want
        print("ok  " if got == want else "FAIL", ta, a, tv, v, got)
    bad += int(table.max()) != FIRST_SHAPE - 1 or len(np.unique(table[(table >= 0) & (table < ATTACKS)])) != ATTACKS
    print("THE ROWS CONFORM" if not bad else f"{bad} WRONG")
    sys.exit(bool(bad))
