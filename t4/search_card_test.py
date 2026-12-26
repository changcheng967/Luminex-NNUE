"""search.cpp together with Leela's network on the card: whether both ways to write a position agree, whether the moves before it are where the network wants them, and how fast it goes.

    python t4/search_card_test.py"""
import sys
import tempfile
import time

import numpy as np
import torch

import feed
import leela
import leela_test
import score
import search

bad = 0


def check(good, what):
    global bad
    bad += not good
    print(f"  {'ok' if good else 'WRONG'}: {what}", flush=True)


def looks(judge, lines):
    """One look at every position of games: {(game, ply): (won less lost, position)}"""
    text = search.search(lines, judge, 1, judge.batch, 10 ** 6, 0, time.time() + 600)
    out = {}
    for x in text.splitlines():
        x = dict(zip(search.HEAD, x.split("\t")))
        out[int(x["game"]), int(x["ply"])] = float(x["look_W"]) - float(x["look_L"]), x["fen"]
    return out


judge = leela.Judge(leela.fetch(tempfile.gettempdir()), batch=256, fuse=False)
fens = [x.split("\t")[0] for x in open(leela_test.HERE + "/leela_ref.tsv")]
side = search.Side([f + "\t" for f in fens], 1, len(fens), 1, 0)
n = side.ask()
rows = torch.from_numpy(np.frombuffer(b"".join(map(leela_test.row, fens)), np.uint8).reshape(-1, 34).copy()).cuda()
same = n == len(fens) and all(torch.equal(leela.unpacked(torch.from_numpy(side.mask[a:a + 256]).cuda(), torch.from_numpy(side.clock[a:a + 256]).cuda(), torch.float16), leela.planes(rows[a:a + 256], torch.float16)[0])
                              for a in range(0, len(fens), 256))
check(same, f"{n:,} positions, written by search.cpp and by leela.py, are the same input")

# Leela's games of February 2026 with a sister network's values, for which the moves before a position were known
f = next(f for f in feed.files() if f[1] == "t91_2026-02")
data = score.pull(f, 21)
lib, buf, games, at = search.library(), np.empty(4 << 20, np.uint8), [], 0
while len(games) < 60 and at < len(data):
    size = int(data[at + 4:at + 8].view("<u4")[0])
    got = lib.search_games(data[at + 8:].ctypes.data, size, buf.ctypes.data, len(buf))
    assert got >= 0
    games += [g for g in (x.split("\t") for x in buf[:got].tobytes().decode().splitlines()) if len(g[1].split()) > 40][:30]
    at += 8 + size
games = games[:60]
with_moves = looks(judge, ["\t".join(g[:2]) for g in games])
keys = [k for k in with_moves if k[1] > 8 and abs(int(games[k[0]][2].split()[k[1] - 1])) < 32000]
alone = looks(judge, [with_moves[k][1] + "\t" for k in keys])
curve = lambda cp: 1 / (1 + np.exp(-np.asarray(cp, float) / 400))
cp = lambda q: leela.centipawns(torch.tensor(q)).numpy()
label = curve([int(games[g][2].split()[k - 1]) for g, k in keys])
one, two = curve(cp([with_moves[k][0] for k in keys])), curve(cp([alone[i, 0][0] for i in range(len(keys))]))
print(f"  {len(keys):,} positions of {len(games)} games. Distance to the sister network's values: with the moves before {np.abs(one - label).mean():.5f}, alone {np.abs(two - label).mean():.5f}, "
      f"agreement {np.corrcoef(one, label)[0, 1]:.5f} and {np.corrcoef(two, label)[0, 1]:.5f}")
check(np.abs(one - label).mean() < .97 * np.abs(two - label).mean(), "the moves before a position bring the values nearer to hers")
# the move that the policy likes most, on rows of xushawn's whose move is the best one of an engine's search. A slip in the turn of the board would show at one side
data, rows = score.pull(next(f for f in feed.files() if f[1] == "random_003"), 7), []
size = int(data[4:8].view("<u4")[0])
for k in range(3000):
    n = lib.search_row(data[8 + 34 * k:].ctypes.data, buf.ctypes.data)
    assert n > 0
    rows.append(buf[:n].tobytes().decode().split("\t"))
best = {}   # with two visits the second one goes to the move that the policy likes most
for x in search.search([r[0] + "\t" for r in rows], judge, 2, 256, 1, 0, time.time() + 300).splitlines():
    x = x.split("\t")
    best[int(x[0])] = x[search.HEAD.index("moves")].split(":")[0]
same = {side: np.mean([best[k] == r[1] for k, r in enumerate(rows) if r[0].split()[1] == side]) for side in "wb"}
check(min(same.values()) > .4, f"her favourite is the engine's best move in {same['w']:.3f} of the rows with White to move and in {same['b']:.3f} of those with Black")
print("THE SEARCH ON THE CARD PASSES" if not bad else f"THE SEARCH ON THE CARD FAILS: {bad}", flush=True)
sys.exit(bool(bad))
