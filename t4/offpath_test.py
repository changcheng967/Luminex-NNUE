"""The rows of offpath.cpp against python-chess: whether each is a legal position one quiet move off a game, with all its legal moves and the right clock.

    python t4/offpath_test.py [ROWS]"""
import sys
import time

import chess
import numpy as np

import feed
import score

PIECES = (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING)


def board(row):
    """A row as python-chess's board"""
    b, castle, step = chess.Board(None), 0, None
    squares = [s for s in range(64) if row[7 - (s >> 3)] >> (s & 7) & 1]
    dark = False
    for k, s in enumerate(squares):
        code = int(row[8 + k // 2]) >> 4 * (k & 1) & 15
        white = code in (13,) or (code < 12 and not code & 1) or (code == 12 and s < 32)
        kind = {12: 0, 13: 3, 14: 3, 15: 5}.get(code, code >> 1)
        b.set_piece_at(s, chess.Piece(PIECES[kind], white))
        if code in (13, 14):
            castle |= chess.BB_SQUARES[s]
        if code == 12:
            step = s - 8 if white else s + 8
        dark |= code == 15
    b.turn, b.castling_rights, b.ep_square, b.halfmove_clock = not dark, castle, step, int(row[30]) << 8 | int(row[31])
    return b


def moves_of(codes):
    return {(int(c) & 63, int(c) >> 6 & 63, int(c) >> 12) for c in codes if c >= 0}


def legal(b):
    out = set()
    for m in b.legal_moves:
        if b.is_castling(m):
            out.add((m.from_square, (0 if m.to_square < m.from_square else 7) + (m.from_square & 56), 2))
        else:
            out.add((m.from_square, m.to_square, 3 if b.is_en_passant(m) else 0))
        assert not m.promotion, b.fen()
    return out


def main():
    want = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
    data = score.pull(next(f for f in feed.files() if f[0] == "games"), 11)
    t = time.time()
    rows, moves, before, _ = score.off(data, 5, 1 / 64)
    t = time.time() - t
    print(f"{len(rows):,} rows from {len(data) / 1e6:.1f} MB in {t:.2f} s")
    bad, some = 0, np.random.default_rng(1).permutation(len(rows))[:want]
    castles = steps = clocks = 0
    for i in some:
        b = board(rows[i])
        good = b.is_valid() and not b.is_check() and legal(b) == moves_of(moves[i])
        castles += bool(b.castling_rights)
        steps += b.ep_square is not None
        clocks += b.halfmove_clock > 0
        if not good:
            bad += 1
            if bad <= 5:
                print("WRONG", b.fen(), b.status(), sorted(legal(b) ^ moves_of(moves[i])))
    print(f"{len(some):,} rows: {castles} with castling rights, {steps} with a pawn that can be taken en passant, {clocks} with moves on the clock, mean of legal moves {(moves[some] >= 0).sum(1).mean():.1f}, "
          f"parent's value for the side to move now: mean {before.mean():+.0f}, middle half {np.percentile(before, 25):+.0f} to {np.percentile(before, 75):+.0f}")
    print("PASSED" if not bad and castles and clocks else f"FAILED: {bad} wrong rows")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
