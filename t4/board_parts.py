"""Where the time of the kernels goes: each is compiled again with a part of its work taken out, and timed on real positions.
    python t4/board_parts.py FOLDER        the folder with the two held-out sets"""
import os
import subprocess
import sys
import threading
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import heldout   # noqa: E402
import net as files   # noqa: E402
from board import OUTS, ROWS, Board, Order   # noqa: E402
from cuda import Module, Timer   # noqa: E402
from step import NREL, RH, RS, SOURCE, Step   # noqa: E402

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


sets = heldout.load(sys.argv[1])
rec = torch.cat((sets["TREE"], sets["DISJOINT"]))
g = torch.Generator(dev).manual_seed(3)
rec = rec[torch.randperm(len(rec), device=dev, generator=g)[:N]]
S = Step(files.read(files.fetch("/tmp/net")), N)
S.choose(rec)
r, o, (gz, *_) = S.forward(rec, torch.ones(N, device=dev))
B = S.board
B.scales(gz, (rec[:, 27].long() - 1) >> 2)
B.by_row(o, S.lists)
slots_of = o.view_slot.view(2, N)
key = torch.empty(2 * N, dtype=torch.int16, device=dev)
T = Timer()
for i in range(24):   # what comes before the kernels
    T.on = i >= 4
    with T("cells"):
        S.k_cells(r, key, N, grid=(N + 127) // 128, block=128)
    with T("order"):
        Order(key, B.slots)
    with T("lists"):
        S.k_lists(r, S.rows.shapes, S.rows.balances, S.rows.attacks, S.place, o.view_slot, S.lists, S.rel, S.cnt, S.hot, S.hcnt, S.cold, S.ccnt, N, grid=(N + 127) // 128, block=128)
    with T("units"):
        B.scales(gz, (rec[:, 27].long() - 1) >> 2)
print("before the kernels: " + ", ".join(f"{k} {v:.2f} ms" for k, v in T.report().items()), "|", S.k_cells, "|", S.k_lists, flush=True)
PREP = open(os.path.join(HERE, "prep.h")).read()
for what, pairs in {"without the attacks": (("    attack_rows(b, attacks, white, black);\n", ""),), "without the other rows": (("    own_rows(b, shapes, balances, white, black);\n", ""),),
                    "without both": (("    attack_rows(b, attacks, white, black);\n", ""), ("    own_rows(b, shapes, balances, white, black);\n", ""))}.items():
    k = Module(SOURCE + cut(PREP, *pairs), dict(S.rows.defines, RS=RS, RH=RH, NREL=NREL), "prep.h", options=("-w",)).kernel("fill_lists")
    T = Timer()
    for i in range(24):
        T.on = i >= 4
        with T("lists"):
            k(r, S.rows.shapes, S.rows.balances, S.rows.attacks, S.place, o.view_slot, S.lists, S.rel, S.cnt, S.hot, S.hcnt, S.cold, S.ccnt, N, grid=(N + 127) // 128, block=128)
    print(f"lists {what}: {T.report()['lists']:.2f} ms", flush=True)
S.lay_out(rec)
stop = threading.Event()
threading.Thread(target=watch, args=(stop,), daemon=True).start()
ROOM = dict(relations=("kr", 49152), forward=("kf", 49152), by_row=("ks", (3 * ROWS + 1) * 4), backward=("kb", 62016))
RUN = dict(relations=lambda P, i: P.relations(o, S.rhi, S.hot, S.hcnt, S.cold, S.ccnt), forward=lambda P, i: P.forward(o, S.lists), by_row=lambda P, i: P.by_row(o, S.lists),
           backward=lambda P, i: P.backward(o, gz, slots_of, 1e-12, 0.9, 0.999, 2e-7, 1.0, i))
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
