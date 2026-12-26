"""How near Leela's smaller networks come to BT4, whose values are all our labels, and how much faster they are.

    python t4/teachers.py [ROWS]

First on rows that BT4 has scored for us and that no run trains on: off-held (one quiet move off her games), own-held (our own games) and tree-held (met by our searches). Points are of 100 of
expected score. `cube` is our loss with BT4's value as the label, where our own networks stand at 0.0025 on off-held and 0.0040 on tree-held. Then on the 28,932 positions of a match that her
search has looked at 400 times each (ask-answers): how far is one look of each network from that?"""
import gzip
import os
import sys
import tempfile
import time

import numpy as np
import torch

import leela
import store
from leela_test import row

BATCH = {leela.NAME: (256,)}


def rows_of(name):
    """The rows of a package and BT4's scores of them, in centipawns"""
    out = []
    for step, _ in store.steps(name):
        raw, at = np.fromfile(store.get(name, step, "rows.binpack", os.path.join(tempfile.gettempdir(), f"{name}{step}")), np.uint8), 0
        while at < len(raw):
            n = int.from_bytes(raw[at + 4:at + 8].tobytes(), "little")
            out.append(raw[at + 8:at + 8 + n].reshape(-1, 34))
            at += 8 + n
    rows = np.concatenate(out)
    word = rows[:, 26].astype(np.int64) << 8 | rows[:, 27]
    return rows, np.where(word & 1, -((word + 1) // 2), word // 2)


def score(cp):   # as the loss of the training sees a value
    return torch.sigmoid(cp.double().clamp(-1500, 1500) / 400)


def told(tag, off, cube=None):
    a = off.abs()
    print(f"  {tag:42s} {100 * a.mean():5.2f} points off in the mean, root mean square {100 * off.square().mean().sqrt():5.2f}, lean {100 * off.mean():+5.2f}, by 5 and more in {float((a >= 0.05).float().mean()):6.2%}"
          + ("" if cube is None else f", cube {cube:.6f}"), flush=True)


def main():
    many = int(sys.argv[1]) if len(sys.argv) > 1 else 200_000
    sets = {}
    for name in ("off-held", "own-held", "tree-held"):
        rows, cp = rows_of(name)
        some = np.random.default_rng(1).permutation(len(rows))[:many]
        sets[name] = torch.from_numpy(rows[some].copy()).cuda(), torch.from_numpy(cp[some]).cuda()
    step = store.steps("ask-answers")[0][0]
    with gzip.open(store.get("ask-answers", step, "answers.tsv.gz", os.path.join(tempfile.gettempdir(), "answers.tsv.gz")), "rt") as f:
        lines = [x.rstrip("\n").split("\t") for x in f]
    head, lines = lines[0], [x for x in lines[1:] if int(x[3]) >= 100]
    at = {k: i for i, k in enumerate(head)}
    asked = torch.from_numpy(np.frombuffer(b"".join(row(x[at["fen"]]) for x in lines), np.uint8).reshape(-1, 34).copy()).cuda()
    truth = torch.tensor([(float(x[at["W"]]) - float(x[at["L"]])) / 2 for x in lines], dtype=torch.float64).cuda()
    for name in leela.NETS:
        path, best = leela.fetch(tempfile.gettempdir(), name), (0, 0)
        for batch in BATCH.get(name, (256, 512, 1024, 2048)):   # which size of batch is the fastest
            judge = leela.Judge(path, batch=batch)
            judge(asked[:batch])
            torch.cuda.synchronize()
            t = time.time()
            judge(sets["off-held"][0][:batch * max(4, 16384 // batch)])
            torch.cuda.synchronize()
            best = max(best, (batch * max(4, 16384 // batch) / (time.time() - t), batch))
            del judge
        judge = leela.Judge(path, batch=best[1])
        print(f"{name}: {best[0]:,.0f} positions a second in batches of {best[1]}", flush=True)
        for tag, (rows, cp) in sets.items():
            mine = score(leela.centipawns(judge(rows)[0]))
            told(f"{tag}, from BT4's value", mine - score(cp), float((mine - score(cp)).abs().pow(3).mean()))
        q = judge(asked)[0].double() / 2
        told(f"{len(lines):,} searched ones, from her search", q - truth)
        del judge
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
