"""Where the time of board.h's two kernels goes: each is compiled again with a part of its work taken out, and timed on made up positions."""
import os
import subprocess
import sys
import threading
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from board import OUTS, ROWS, Board   # noqa: E402
from cuda import Module, Timer   # noqa: E402
from made_up import NREL, Made   # noqa: E402

N, dev = 131072, "cuda"
SRC = open(os.path.join(HERE, "board.h")).read()


def cut(src, *pairs):
    for a, b in pairs:
        if a not in src:
            raise SystemExit(f"FAIL: board.h has no line {a[:90]!r}")
        src = src.replace(a, b)
    return src


TC = ("mma8(z[k][0], z[k][1], z[k][2], z[k][3], x0, x1, w0[j]);\n                mma8(z[k][4], z[k][5], z[k][6], z[k][7], x0, x1, w1[j]);", "z[k][j] += __uint_as_float(x0 ^ x1 ^ w0[j] ^ w1[j]);")
CC = ("            out[v0 * 4] = make_uint2(c0[0]", "            if (tid < 0) out[v0 * 4] = make_uint2(c0[0]")
CC2 = ("            out[v1 * 4] = make_uint2(c1[0]", "            if (tid < 0) out[v1 * 4] = make_uint2(c1[0]")
SUM = ("for (int j = 0, n = gmen[g] >> 1; j < n; j += 4) {", "for (int j = 0, n = 0; j < n; j += 4) {")
COLD = ("for (int j = 0, m = imax(c0, c1); j < m; j += 4) {", "for (int j = 0, m = 0; j < m; j += 4) {")
HOT = ("for (int j = 0, m = imax(h0, h1); j < m; j += 4) {", "for (int j = 0, m = 0; j < m; j += 4) {")
ADAM = ("for (int i = tid; i < ROWS * 2; i += BW * 32) {", "for (int i = tid; i < 0; i += BW * 32) {")
ROWSUM = ("if (tid < 2 * WORKERS) {", "if (tid < 0) {")
AWAY = ("                        put_sum(sum + row * 2, a, v[j] & 0x8000u);", "                        if (a.x == 0x12345678u) put_sum(sum + row * 2, a, v[j] & 0x8000u);")
W2G = ("for (int v = 0; v < 2; ++v) {   // the second", "for (int v = 0; v < 0; ++v) {   // the second")
VIEWS = ("for (int i = warp; i < n; i += BW) {", "for (int i = warp; i < 0; i += BW) {")
CHUNKS = ("c1 = ustart[b + 1], c0 = c;", "c0 = c, c1 = c;")
PARTS = {"relations": {"all of it": (), "without the others": (COLD,), "without the most used": (HOT,), "without both": (HOT, COLD)},
         "forward": {"all of it": (), "without storing activations": (CC, CC2), "and without the board's rows": (CC, CC2, SUM)},
         "by_row": {"all of it": ()},
         "backward": {"all of it": (), "without the optimizer": (ADAM,), "and without the second layer's gradient": (ADAM, W2G), "and without putting sums away": (ADAM, W2G, AWAY), "and without the rows' sums": (ADAM, W2G, ROWSUM),
                      "only the optimizer": (CHUNKS,), "nothing but the start": (CHUNKS, ADAM)}}

seen = []


def watch(stop):
    while not stop.is_set():
        try:
            seen.append((time.time(), subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm,power.draw,temperature.gpu,clocks_throttle_reasons.active", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout.strip()))
        except Exception:
            pass
        stop.wait(0.1)


B = Board(N)
D = Made(N, B.slots)
g = D.gen
for k in ("hi", "lo"):
    getattr(B, k).copy_((torch.randn(B.hi.shape, device=dev, generator=g) * 100).int() * (65536 if k == "hi" else 1))
rhi = torch.zeros((NREL + 1, 128), dtype=torch.int32, device=dev)
B.bias.fill_(800 * 65536 + 800)
W2, draw = torch.randn((8, 8, 2048), device=dev, generator=g) * 0.1, torch.randn((8, 2048), device=dev, generator=g) * 0.05
B.second_layer(W2, draw)
gz = torch.randn((N, OUTS), device=dev, generator=g) * 1e-6
slots_of, lists2 = D.order.view_slot.view(2, N), D.split(B.most_used(D.many))
B.scales(gz, D.bucket)
B.by_row(D.order, D.lists)
stop = threading.Event()
threading.Thread(target=watch, args=(stop,), daemon=True).start()
ROOM = dict(relations=("kr", 49152), forward=("kf", 49152), by_row=("ks", (3 * ROWS + 1) * 4), backward=("kb", 62016))
RUN = dict(relations=lambda P, i: P.relations(D.order, rhi, *lists2), forward=lambda P, i: P.forward(D.order, D.lists), by_row=lambda P, i: P.by_row(D.order, D.lists),
           backward=lambda P, i: P.backward(D.order, gz, slots_of, 1e-12, 0.9, 0.999, 2e-7, 1.0, i))
for name, table in PARTS.items():
    for what, pairs in table.items():
        P = Board.__new__(Board)
        P.__dict__.update(B.__dict__)
        P.mod = Module(cut(SRC, *pairs), dict(SLOTS=B.slots, BW=B.bw, WIN=4), "board.h", options=("-w",))
        setattr(P, ROOM[name][0], P.mod.kernel(name, ROOM[name][1], "shared"))
        T, t0 = Timer(), time.time()
        for i in range(44):
            T.on = i >= 4
            with T(name):
                RUN[name](P, i)
        r = T.report()
        s = [x[1] for x in seen if x[0] > t0 + 0.15]
        print(f"{name} {what}: {r[name]:.2f} ms | clock, watts, degrees, limits: {s[len(s) // 2] if s else 'too short to see'}", flush=True)
stop.set()
