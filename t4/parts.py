"""The step of the parts that rows share while they learn, one kernel for those of the board table and those of the relation table, see parts.h"""
import ctypes
import os

from cuda import Module


class Parts:
    def __init__(self):
        self.k = Module(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "parts.h"), encoding="utf-8").read(), name="parts.h").kernel("step_parts")

    def step(self, c, g, words, rate, b1, b2, eps, root):
        """c: the parts w, their moments m and v, and x, the largest v so far, g: their gradients, nought afterwards. words: what the board's forward pass reads of the parts, or None"""
        self.k(c["w"], c["m"], c["v"], c["x"], g, ctypes.c_void_p(0) if words is None else words, g.numel() // 4, float(rate), float(b1), 1.0 - b1, float(b2), 1.0 - b2, float(eps), float(root), grid=640, block=256)
