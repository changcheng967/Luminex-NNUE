"""The parts that rows share while they learn, moved in one pass every so many steps, see fold.h. The tables hold the whole weights at any time.

    f = Fold(step, "tree", kin_rows(...), 8)                      a name in PARTS for the board table's parts or None, what rows.kin() gives for the relation table's or None, and the steps from pass to pass
    f(t, rate, relation_rate, b1, b2, eps, root)                  after step t of both tables, if t is a multiple of f.every. The rates are those of the parts for one step
    f.arrays                                                      what a state keeps of it: the parts' first moments at the last pass, their second ones and the largest of those"""
import os

import torch

from cuda import Module

TILES, ROWS = 32, 768
PARTS = {None: (0, 0, 0), "all": (0, 1, 0), "men": (1, 0, 0), "both": (1, 1, 0), "kings": (0, 0, 1), "tree": (1, 1, 1)}   # a part for each number of men, one for all blocks, one for each place of the king


class Fold:
    def __init__(self, step, common, kin, every, regions=None):
        """regions: the network's, see REGIONS in rows.h. With one table for all numbers of men its 32 blocks may share the part for all of them, and no others"""
        men, whole, kings = PARTS[common]
        if regions and common and (list(regions[1]) != [*range(32)] * 3 or men or kings):
            raise ValueError(f"{common!r} is no way to share these regions")
        self.board, self.pairs, self.every, self.arrays, self.dev = step.board, step.relation, every, {}, step.dev
        phases, many = 1 if regions else 3, men * 3 + whole + kings * 32
        defines = dict(BYTES=int(step.bytes["one"]) if step.bytes else 0)
        if many:
            defines.update(PHASES=phases, MEN=men * phases, ALL=whole, KINGS=kings, COUNTS=int(step.rows.defines["COUNTS"]))
            self.arrays.update({f"board.{k}": torch.zeros((many, TILES, ROWS, 32), device=self.dev) for k in "mvx"})
        self.parts = kin[0].to(self.dev) if kin else None
        if kin:
            defines.update(NREL=self.pairs.rows, KIN=len(self.parts))
            self.arrays.update({f"kin.{k}": torch.zeros((kin[1], 256), device=self.dev) for k in "mvx"})
            self.sum = torch.zeros((kin[1], 256), device=self.dev)
        self.mod = Module(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fold.h"), encoding="utf-8").read(), defines, "fold.h")
        self.k_board = self.mod.kernel("fold_board") if many else None
        self.k_gather, self.k_turn, self.k_rows = [self.mod.kernel(x) for x in ("gather", "turn_parts", "fold_rows")] if kin else [None] * 3

    def forget(self):
        for x in self.arrays.values():
            x.zero_()

    def how(self, rate, b1, b2, eps, root):
        k = self.every
        squares = (1 - b1) ** 2 * (1 - b1 ** (2 * k)) / (1 - b1 * b1)   # of the weights that the last k gradients have in a first moment
        return [float(x) for x in (b1 ** k, b2 ** k, (1 - b2 ** k) / squares, k * rate, root, eps)]

    def __call__(self, t, rate, relation_rate, *how):
        b, p = self.board, self.pairs
        if self.k_board:
            self.k_board(b.hi, b.lo, b.mo, b.last, *(self.arrays[f"board.{k}"] for k in "mvx"), int(t), float(how[0]), *self.how(rate, *how), grid=768, block=128)
        if self.parts is not None:
            at = torch.full((p.rows + 1, len(self.parts)), -1, dtype=torch.int32, device=self.dev)   # the parts of the row at each place
            at[p.place.long()] = self.parts.T
            self.sum.zero_()
            self.k_gather(p.mo, at, self.sum, grid=640, block=256)
            self.k_turn(self.sum, *(self.arrays[f"kin.{k}"] for k in "mvx"), self.sum.numel() // 4, *self.how(relation_rate, *how), grid=640, block=256)
            self.k_rows(p.hi, p.lo, p.eight, at, self.sum, grid=640, block=256)
