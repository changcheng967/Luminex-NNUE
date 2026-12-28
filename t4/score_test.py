"""The scorer's loop without a card: dice say what Leela's network would say, and a small test of ours is cut into units. Every unit has to give both files with the same rows, and a job that has no time for
another unit has to say so. changed: the same with positions changed by chance, a unit for each kind of change.

    python t4/score_test.py [late | changed]"""
import os
import struct
import sys
import time
import types

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "luxpack")]
import plain   # noqa: E402
import store   # noqa: E402

late, changed, kept, empty = "late" in sys.argv[1:], "changed" in sys.argv[1:], {}, torch.empty
torch.Tensor.cuda = torch.Tensor.pin_memory = lambda self, *a, **k: self
torch.empty = lambda *a, device=None, **k: empty(*a, **k)


class Judge:
    def __init__(self, path, batch):
        self.dice = torch.Generator().manual_seed(1)

    def __call__(self, rows, moves, levels):
        there = moves >= 0
        like = (2 * torch.randn(moves.shape, generator=self.dice)).masked_fill(~there, -torch.inf)
        root = like.softmax(1).sqrt()
        levels[:] = ((root - root.masked_fill(~there, 2).amin(1, keepdim=True)) * 15 + 0.5).clamp(0, 15).byte() * there
        q = torch.rand(len(rows), generator=self.dice) * 2 - 1
        return q, (1 - q.abs()) * torch.rand(len(rows), generator=self.dice), like.argmax(1)


sys.modules["leela"] = types.SimpleNamespace(Judge=Judge, fetch=lambda folder: "", centipawns=lambda q: 660.6 * q / (1 - 0.9751875 * q ** 10))


def put(name, step, file, path):
    with open(path, "rb") as f:
        kept[name, step] = f.read()


def leave(code):
    raise SystemExit(code)


store.put, store.steps, os._exit = put, lambda name: [], leave
import score   # noqa: E402



class File(score.File):
    many = 0

    def __init__(self):
        super().__init__()
        File.many += 1


score.File = File
score.Own.__init__.__defaults__ = tuple(1 << 20 if x is score.PART else x for x in score.Own.__init__.__defaults__)   # four units
if late:   # a clock on which each unit takes a hundred minutes
    score.time = types.SimpleNamespace(time=lambda: time.time() + 6000 * max(0, File.many - 1), gmtime=time.gmtime, strftime=time.strftime)
score.UNIT = 1 << 18   # five units of positions changed by chance
sys.argv = ["score.py", "--changed", "--held", "--minutes", "60"] if changed else ["score.py", "test", "--own", "--held", "--minutes", "60"]
try:
    code = score.main()
except SystemExit as e:
    code = e.code
units = sorted((step, name) for name, step in kept if not name.endswith("-luxpack"))
for step, name in units:
    data, at, rows = kept[name, step], 0, 0
    while at < len(data):
        size = struct.unpack_from("<I", data, at + 4)[0]
        rows, at = rows + size // 34, at + 8 + size
    file = kept[f"{name}-luxpack", step]
    lux = sum(plain.columns(body)[0] for k, body, _ in plain.chunks(file) if k == "LUXB")
    print(f"  {'ok' if rows == lux > 0 else 'WRONG'}: unit {step} of {name}, {rows:,} rows as a binpack, {lux:,} in luxpack, {len(file) / max(1, lux):.2f} bytes each")
    assert rows == lux > 0
assert code == (4 if late else 0) and len(units) == (1 if late else 5 if changed else 4), (code, units)
assert not changed or [name for _, name in units] == list(score.CHANGES), units
print(f"SCORER GOOD, {len(units)} units, exit code {code}")
