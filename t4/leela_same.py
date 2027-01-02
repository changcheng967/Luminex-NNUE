"""Whether Leela's network says the same on another machine as on ours: rows of our public dataset are scored again there and compared with all that the files keep of her. leela_test.py looks at
won less lost alone, and a fault in the chance of a draw or in the moves would go unseen there.

    python t4/leela_same.py [ROWS [FILE ...]]        with leela.py, ROWS of each kind, or of these files of the dataset

    import leela_same
    leela_same.main(judge)                with another scorer, called like leela.Judge

On December 31, 2026 the plain scorer in 32 bits on a processor stood 0.02 to 0.04 points of 100 from the files, which come from a card in 16 bits, 0.2 to 0.4 in the chance of a draw, which the format
rounds, and had the same favourite in 99 to 100 of 100."""
import os
import sys
import tempfile
import urllib.request

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "luxpack")]
import leela   # noqa: E402
import plain   # noqa: E402
from leela_test import row   # noqa: E402

SITE = "https://huggingface.co/datasets/changcheng967/luminex-training-data/resolve/main/"
FILES = "own-steps/whole-004.luxpack", "own-searches/whole-001.luxpack"
PART = 6 << 20   # bytes from a file's start, some hundred thousand rows


def code(board, m):
    """A move as own.cpp lists it: castling is the king's way onto the rook"""
    to, kind = m.to_square, m.promotion + 2 if m.promotion else 0
    if board.is_castling(m):
        to, kind = to + (1 if to > m.from_square else -2), 2
    return m.from_square | to << 6 | kind << 12


def said(name, most):
    """The first rows of a file, as the plain reader gives them"""
    q = urllib.request.Request(SITE + name, headers={"User-Agent": "binpack-feed/1", "Range": f"bytes=0-{PART - 1}"})
    with urllib.request.urlopen(q, timeout=300) as r:
        data = r.read(PART)
    out = []
    for kind, body, _ in plain.chunks(data):
        for f in plain.families(body) if kind == "LUXB" else ():
            for r in f["rows"]:
                out.append(r)
                if len(out) == most:
                    return out
    return out


def main(judge=None, most=10_000, names=FILES):
    judge = judge or leela.Judge(leela.fetch(tempfile.gettempdir()))
    bad = 0
    for name in names:
        old = said(name, most)
        n, wide = len(old), max(len(r["moves"]) for r in old)
        rows = np.frombuffer(b"".join(row(r["board"].fen(en_passant="xfen")) for r in old), np.uint8).reshape(n, 34).copy()
        moves, liked = np.full((n, wide), -1, np.int16), np.zeros((n, wide), np.int64)
        for i, r in enumerate(old):
            moves[i, :len(r["moves"])] = [code(r["board"], m) for m in r["moves"]]
            liked[i, :len(r["moves"])] = r["levels"]
        levels = torch.zeros((n, wide), dtype=torch.uint8, device=judge.dev)
        q, d, best = (x.float().cpu().double().numpy() for x in judge(torch.from_numpy(rows).to(judge.dev), torch.from_numpy(moves).to(judge.dev), levels))
        value, draw = 50 * (q - [r["value"] for r in old]), 100 * (d - [r["drawn"] for r in old])   # in points of 100
        same = 100 * np.mean(best == [r["moves"].index(r["best"]) for r in old])
        level = np.abs(levels.cpu().numpy() - liked)[moves >= 0].mean()
        slope = np.polyfit([r["value"] for r in old], q, 1)[0]
        good = np.abs(value).mean() < 0.2 and abs(value.mean()) < 0.05 and abs(slope - 1) < 0.003 and np.abs(draw).mean() < 0.8 and abs(draw.mean()) < 0.2 and same > 96 and level < 0.05
        bad += not good
        print(f"{'ok' if good else 'WRONG'}: {n:,} rows of {name}\n"
              f"  expected score: {np.abs(value).mean():.3f} points of 100 apart in the mean, {np.abs(value).max():.2f} at most, all of them together {value.mean():+.3f}, slope {slope:.4f}\n"
              f"  chance of a draw: {np.abs(draw).mean():.3f} apart in the mean, {np.abs(draw).max():.2f} at most, together {draw.mean():+.3f}\n"
              f"  moves: the same favourite in {same:.1f} of 100, the levels of all moves {level:.3f} of 15 apart in the mean", flush=True)
    print("LEELA IS THE SAME" if not bad else f"LEELA IS NOT THE SAME: {bad}", flush=True)
    return not bad


if __name__ == "__main__":
    sys.exit(not main(None, int(sys.argv[1]) if len(sys.argv) > 1 else 10_000, sys.argv[2:] or FILES))
