"""Counts how much each attack weighs in a run's mix with each answer to the slow questions of CELLS in rows.h, and puts the busiest cells into the store, for runs that say "cells": NAME.

    python t4/cells.py t4/runs/V75.json --data FOLDER [--batches 60]        FOLDER holds the held-out sets

A cell is an attack together with an answer. An attack keeps its old row for the answer with which it weighs most, and the heaviest of all other cells get a row of their own, as many as a list can name.
A position counts as often as the run draws it and with its weight in the loss. The packages are cells-stage and cells-king. Each has cells.npy, int64: the number of the question, then 4 * the
attack's row + the answer, in ascending order."""
import argparse
import os
import sys
import tempfile

import numpy as np
import torch

import net as files
import store
from rows import ATTACKS, KING, Rows, attack_table

MOST = 131071   # rows that a list can name
NAMES = {1: "cells-stage", 2: "cells-king"}


def answers(rec, board):
    """What rows.py's answer_of() says of each view, for both questions: int64 [2n]. board: the views' rows of the board table, among them the one of its own king"""
    men = rec[:, 27].repeat(2)
    planes = board % 768
    king = torch.where((board >= 0) & (planes >> 6 == 2 * KING), planes & 63, 0).sum(1)   # as the view sees him, always on the files e to h
    return {1: (men < 26).long() + (men < 13).long(), 2: torch.where(king >= 16, 2, torch.where(king % 8 > 5, 0, 1))}


def heaviest(many, room):
    """The cells that get a row of their own out of many [attacks, 3], in ascending order"""
    rest = many.clone()
    rest[torch.arange(len(rest), device=rest.device), many.argmax(1)] = 0
    best = rest.view(-1).argsort(descending=True, stable=True)[:room]
    best = best[rest.view(-1)[best] > 0]
    return (best // 3 * 4 + best % 3).sort()[0]


def main():
    from train import Job, base, read_run, say
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("run")
    a.add_argument("--data", required=True)
    a.add_argument("--batches", type=int, default=60)
    a = a.parse_args()
    work = tempfile.mkdtemp()
    run = read_run(a.run)
    job, net = Job(run, a.data, work, None), base(run, work)
    if not net.touch or net.cells:
        raise SystemExit("cells are for a network with rows for touching pawns and without cells")
    rows, room = Rows(net.pawn, net.baln, touch=True), MOST - files.table_rows(net)
    job.start_feeding(0)
    job.feeding.join()
    if job.dead:
        raise job.dead
    job.rings.fill_up(0.25, say=say)
    job.S = argparse.Namespace(dev="cuda")   # weigh() asks a step where its numbers go, and no step is needed here
    each, many, views = job.weigh(), {q: torch.zeros(3 * ATTACKS, dtype=torch.float64, device="cuda") for q in NAMES}, {q: torch.zeros(3, device="cuda") for q in NAMES}
    for _ in range(a.batches):
        job.rings.take_in()
        rec = job.rings.batch()
        weight = (rec[:, 28:32].contiguous().view(torch.float32).view(-1) * each * ((rec[:, 26] & 6) == 0)).repeat(2)
        board, rel, cnt, _ = rows(rec)
        there = (torch.arange(rel.shape[1], device="cuda") < cnt[:, None]) & (rel < ATTACKS)
        for q, answer in answers(rec, board).items():
            many[q] += torch.bincount((rel.long() * 3 + answer[:, None])[there], weight[:, None].expand_as(rel)[there].double(), minlength=3 * ATTACKS)
            views[q] += torch.bincount(answer, minlength=3)
    for q, name in NAMES.items():
        m = many[q].view(ATTACKS, 3) / many[q].sum()
        cells = heaviest(m, room)
        kept = m[cells >> 2, cells & 3]
        busy = (m.sum(1) > 0).sum()
        say(f"{name}: {len(cells):,} cells, {int((torch.bincount(cells >> 2, minlength=ATTACKS) > 0).sum()):,} attacks of {int(busy):,} have one or two. They hold {float(kept.sum()):.1%} of what all attacks weigh, "
            f"{float(m.max(1).values.sum()):.1%} stand in the answer that uses them most. By the answers, views and weight and cells: "
            + ", ".join(f"{float(views[q][k] / views[q].sum()):.0%} {float(m[:, k].sum()):.0%} {int((cells % 4 == k).sum()):,}" for k in range(3)) + f". The lightest one weighs {float(kept.min()):.1e}")
        path = os.path.join(work, "cells.npy")
        np.save(path, np.concatenate(([q], cells.cpu().numpy())).astype(np.int64))
        store.put(name, 1, "cells.npy", path)
    job.close()
    sys.stdout.flush()
    os._exit(0)   # threads may still sit in the feeder


if __name__ == "__main__":
    main()
