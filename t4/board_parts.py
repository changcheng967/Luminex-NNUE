"""Where the time of board.h's two kernels goes: each is compiled again with a part of its work taken out, and timed on made up positions."""
import os
import subprocess
import sys
import threading
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from board import BLOCKS, OUTS, ROWS, TILES, Board   # noqa: E402
from cuda import Timer   # noqa: E402
from made_up import NREL, Made   # noqa: E402

N, dev = 131072, "cuda"
SRC = open(os.path.join(HERE, "board.h")).read()


def cut(src, *pairs):
    for a, b in pairs:
        if a not in src:
            raise SystemExit(f"FAIL: board.h has no line {a[:90]!r}")
        src = src.replace(a, b)
    return src


REL = ("if (t < RT) {\n                int c0 = rcnt", "if (0) {\n                int c0 = rcnt")
TC = ("mma8(z[k][0], z[k][1], z[k][2], z[k][3], x0, x1, w0[j]);\n                mma8(z[k][4], z[k][5], z[k][6], z[k][7], x0, x1, w1[j]);", "z[k][j] += __uint_as_float(x0 ^ x1 ^ w0[j] ^ w1[j]);")
CC = ("            out[v0 * 4] = make_uint2(c0[0]", "            if (tid < 0) out[v0 * 4] = make_uint2(c0[0]")
CC2 = ("            out[v1 * 4] = make_uint2(c1[0]", "            if (tid < 0) out[v1 * 4] = make_uint2(c1[0]")
SUM = ("for (int j = 0, n = (gmen[g] + 1) >> 1; j < n; j += 4) {\n                uint4 o0 = l0[j >> 2], o1 = l1[j >> 2];\n                add_rows", "for (int j = 0, n = 0; j < n; j += 4) {\n                uint4 o0 = l0[j >> 2], o1 = l1[j >> 2];\n                add_rows")
NONE = ("int g = first + k * FW;\n            if (g >= end) continue;", "int g = first + k * FW;\n            if (g >= 0) continue;")
ADAM = ("for (int i = tid; i < TWORDS / 4; i += BW * 32) {\n        if (i < 4)", "for (int i = tid; i < 0; i += BW * 32) {\n        if (i < 4)")
SCAT = ("for (int j = 0, n = (gmen[g] + 1) >> 1; j < n; j += 4) {\n            uint4 o0 = l0[j >> 2], o1 = l1[j >> 2];\n            u32 u0[4]",
        "if ((p0[0] ^ p0[1] ^ p0[2] ^ p0[3] ^ p1[0] ^ p1[1] ^ p1[2] ^ p1[3]) == 0x12345678u) shared1[tid] = p0[0];\n        for (int j = 0, n = 0; j < n; j += 4) {\n            uint4 o0 = l0[j >> 2], o1 = l1[j >> 2];\n            u32 u0[4]")
W2G = ("for (int v = 0; v < 2; ++v) {   // the second", "for (int v = 0; v < 0; ++v) {   // the second")
TURN = ("turns = (g1 - g0 + BW - 1) / BW", "turns = 0")
FWD = {"all of it": (), "without relation rows": (REL,), "and without tensor cores": (REL, TC), "and without storing activations": (REL, TC, CC, CC2), "and without the board's rows": (REL, TC, CC, CC2, SUM),
       "only the tiles' loads": (NONE,)}
BWD = {"all of it": (), "without the optimizer": (ADAM,), "and without the second layer's gradient": (ADAM, W2G), "and without adding into the rows": (ADAM, W2G, SCAT), "only the optimizer": (TURN,), "nothing but the start": (TURN, ADAM)}

seen = []


def watch(stop):
    while not stop.is_set():
        try:
            seen.append((time.time(), subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm,power.draw,temperature.gpu,clocks_throttle_reasons.active", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout.strip()))
        except Exception:
            pass
        stop.wait(0.1)


B = Board(N)
D = Made(N, B.slots, B.fw)
g = D.gen
for k in ("hi", "lo"):
    getattr(B, k).copy_((torch.randn(B.hi.shape, device=dev, generator=g) * 100).int() * (65536 if k == "hi" else 1))
rhi = torch.zeros((NREL + 1, 128), dtype=torch.int32, device=dev)
B.bias.fill_(800 * 65536 + 800)
W2, draw = torch.randn((8, 8, 2048), device=dev, generator=g) * 0.1, torch.randn((8, 2048), device=dev, generator=g) * 0.05
B.second_layer(W2, draw)
gz = torch.randn((N, OUTS), device=dev, generator=g) * 1e-6
slots_of = D.order.view_slot.view(2, N)
stop = threading.Event()
threading.Thread(target=watch, args=(stop,), daemon=True).start()
for name, table in (("forward", FWD), ("backward", BWD)):
    for what, pairs in table.items():
        P = Board.__new__(Board)
        P.__dict__.update(B.__dict__)
        Q = Board.__new__(Board)
        from cuda import Module   # noqa: E402
        P.mod = Module(cut(SRC, *pairs), dict(SLOTS=B.slots, FW=B.fw, BW=B.bw, WIN=16), "board.h", options=("-w",))
        k = P.mod.kernel(name, 49152 if name == "forward" else 65536, "shared")
        setattr(P, "kf" if name == "forward" else "kb", k)
        T = Timer()
        t0 = time.time()
        for i in range(24):
            T.on = i >= 4
            with T(name):
                if name == "forward":
                    P.forward(D.order, D.lists, rhi, D.rel, D.rcnt)
                else:
                    P.backward(D.order, D.lists, gz, slots_of, D.bucket, 1e-12, 0.9, 0.999, 2e-7, 1.0, i)
        r = T.report()
        s = [x[1] for x in seen if x[0] > t0 + 0.15]
        print(f"{name} {what}: {r[name]:.2f} ms | clock, watts, degrees, limits: {s[len(s) // 2] if s else '-'}", flush=True)
stop.set()
