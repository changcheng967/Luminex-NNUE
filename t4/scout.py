"""The scout of pick() in step.py: how hard each position of a batch will pull on the big network, guessed by a tiny one out of the men by square and the label. It costs a tenth of a look by the big one.

    scout = Scout("scout.npz")          what scout_test.py has left
    s = scout(rec)                      fp32 [n] for records uint8 [n, 32], in units of a typical pull for a weight of 1

A small model that learns beside the big one which examples deserve work: Katharopoulos and Fleuret 2017"""
import math
import os

import numpy as np
import torch

from cuda import Module

BLOCKS = 1280   # of threads, more than run at once, so that none of the card's processors ends late


class Scout:
    def __init__(self, path, dev="cuda"):
        w = {k: torch.from_numpy(x).to(dev).float() for k, x in np.load(path).items()}
        rows, low = w["rows.weight"].t(), w["low.weight"]   # [768, lanes] and [32, both views' lanes and 24 facts]
        self.dev, self.lanes, self.step = dev, rows.shape[1], float(rows.abs().max() / 127)
        whole = ((rows / self.step).round() + 128).to(torch.uint8).view(12, 64, self.lanes // 64, 64)   # as the side to move sees a man: own ones first, squares from its own side
        turned = whole[torch.arange(12, device=dev).roll(6)][:, torch.arange(64, device=dev) ^ 56]       # the same man as the other one sees him
        self.table = torch.stack((whole, turned), 3).contiguous().view(torch.int32)   # White's view and Black's of each, 16 words by 16
        self.bias, self.low = w["rows.bias"].contiguous(), low[:, :2 * self.lanes].t().half().contiguous()
        self.side = torch.cat((low[:, 2 * self.lanes:], w["low.bias"][:, None]), 1).t().contiguous()
        self.out, self.last = w["out.weight"].view(-1).contiguous(), float(w["out.bias"])
        mod = Module(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "scout.h"), encoding="utf-8").read(), {"LANES": self.lanes}, "scout.h")
        self.sums, self.answer = mod.kernel("men_by_square"), mod.kernel("answer")

    def __call__(self, rec):
        n, r = rec.shape[0], rec.contiguous().view(torch.int32)
        x, s, grid = torch.empty((n, 2 * self.lanes), dtype=torch.float16, device=self.dev), torch.empty(n, dtype=torch.float32, device=self.dev), min(BLOCKS, math.ceil(n / 8))
        self.sums(r, self.table, self.bias, x, self.step, n, grid=grid, block=256)
        self.answer(r, (x @ self.low).contiguous(), self.side, self.out, s, self.last, n, grid=grid, block=256)
        return s
