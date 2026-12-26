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


CC = ("            cc[(((size_t)t * (SLOTS / 16) + g) * 8 + q) * 4 + s] = c;", "            if (tid < 0 || c.x == 0x12345678u) cc[(((size_t)t * (SLOTS / 16) + g) * 8 + q) * 4 + s] = c;")
SUM = ("for (int j = 0, n = gmen[g] >> 1; j < n; j += 4) {", "for (int j = 0, n = 0; j < n; j += 4) {")
COLD = ("for (int j = 0, m = imax(c0, c1); j < m; j += 4) {", "for (int j = 0, m = 0; j < m; j += 4) {")
HOT = ("for (int j = 0, m = imax(h0, h1); j < m; j += 4) {", "for (int j = 0, m = 0; j < m; j += 4) {")
ADAM = ("for (int i = tid; i < ROWS * 4; i += BW * 32) {   // eight weights", "for (int i = tid; i < 0; i += BW * 32) {   // eight weights")
ROWSUM = ("            for (int j = 0; j < words; j += 4) {\n                const uint4 o[4]", "            if ((first[0] ^ second[0] ^ first[1] ^ second[1] ^ first[2] ^ second[2] ^ first[3] ^ second[3]) == 0x12345678u) room->sum[0] = 1u;\n            for (int j = 0; j < 0; j += 4) {\n                const uint4 o[4]")
W2G = ("    mma8(d[0], d[1], d[2], d[3], h0, h1, t0);\n    mma8(d[4], d[5], d[6], d[7], h0, h1, t1);\n", "")
GX = ("                if (t < GT) {", "                if (tid < 0) {")
VIEWS = ("for (int from = g0; from < g1; from += WIN) {", "for (int from = g0; from < g0; from += WIN) {")
PARTS = {"relations": {"all of it": (), "without the others": (COLD,), "without the most used": (HOT,), "without both": (HOT, COLD)},
         "forward": {"all of it": (), "without storing activations": (CC,), "and without the board's rows": (CC, SUM)},
         "backward": {"all of it": (), "without the optimizer": (ADAM,), "and without the second layer's gradient": (ADAM, W2G), "and without the relation table's lanes": (ADAM, W2G, GX), "and without the rows' sums": (ADAM, W2G, GX, ROWSUM),
                      "only the optimizer": (VIEWS,), "nothing but the start": (VIEWS, ADAM)}}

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
ROOM = dict(relations=("kr", 49152), forward=("kf", 49152), backward=("kb", (ROWS * 16 + 8 * 32 * OUTS) * 4))
RUN = dict(relations=lambda P, i: P.relations(o, S.rhi, S.hot, S.hcnt, S.cold, S.ccnt), forward=lambda P, i: P.forward(o, S.lists),
           backward=lambda P, i: P.backward(o, S.lists, gz, slots_of, 1e-12, 0.9, 0.999, 2e-7, 1.0, i))
for name, table in PARTS.items():
    for what, pairs in table.items():
        P = Board.__new__(Board)
        P.__dict__.update(B.__dict__)
        P.mod = Module(cut(SRC, *pairs), dict(SLOTS=B.slots, BW=B.bw), "board.h", options=("-w",))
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
