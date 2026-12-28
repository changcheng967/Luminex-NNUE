"""leela_notebook.py without a card and without the dataset: dice say what Leela's network would say, a folder takes the files. Whether every pass gives other rows, whether the files hold them all, whether
another day finds nothing left, and whether nothing stays behind when the work is stopped by hand.

    python t4/leela_notebook_test.py [built]      built: the helper library is there already"""
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "luxpack")]
import leela_notebook   # noqa: E402
import plain   # noqa: E402

bad, real = 0, subprocess.run
leela_notebook.subprocess = type("Machine", (), {"run": staticmethod(lambda c, **k: type("No", (), {"returncode": 1}) if str(c[1]).endswith("probe.cpp") else real(c, **k))})   # one without zstd's headers


def check(good, what):
    global bad
    bad += not good
    print(f"  {'ok' if good else 'WRONG'}: {what}", flush=True)


class Judge:
    dev, stop, looks = torch.device("cpu"), 10 ** 12, 0

    def __call__(self, rows, moves, levels):
        self.looks += len(rows)
        if self.looks > self.stop:
            raise KeyboardInterrupt
        there = moves >= 0
        like = torch.rand(moves.shape).masked_fill(~there, -1)
        levels[:] = 0
        levels.scatter_(1, like.argmax(1, keepdim=True), 9)
        q = torch.rand(len(rows)) * 2 - 1
        return q, (1 - q.abs()) * torch.rand(len(rows)), like.argmax(1)


class Folder:
    def __init__(self):
        self.at = tempfile.mkdtemp()

    def there(self):
        return set(os.listdir(self.at))

    def add(self, paths):
        for p in paths:
            shutil.copy(p, self.at)
        return True


def files():
    return set(glob.glob(os.path.join(tempfile.gettempdir(), "luminex-*")))


import score   # noqa: E402

score.UNIT = 1 << 19   # three parts
leela_notebook.CHANCES = (0.06, 0.06, 0.06, 1.0, 0.0, 0.35)   # few rows, since the plain reader takes a second for ten thousand
before, threads = files(), threading.active_count()
stopped, judge = Folder(), Judge()
judge.stop = 35_000   # in the second part
if "built" in sys.argv[1:]:
    leela_notebook.build = lambda work: None
leela_notebook.main(0.2, judge, stopped, score.HELD, 3)
leela_notebook.build = lambda work: None   # once is enough
check(files() == before and threading.active_count() == threads and len(stopped.there()) == 3, f"stopped by hand after {judge.looks:,} looks, nothing is left of it, {len(stopped.there())} files had been sent")
whole, judge = Folder(), Judge()
for name in stopped.there():
    shutil.copy(os.path.join(stopped.at, name), whole.at)
n = leela_notebook.main(0.2, judge, whole, score.HELD, 3)
names, rows, total = sorted(whole.there()), {}, 0
for name in names:
    with open(os.path.join(whole.at, name), "rb") as f:
        chunks = list(plain.chunks(f.read()))
    text = json.loads(next(body for k, body, _ in chunks if k == "LUXP"))
    total += sum(plain.columns(body)[0] for k, body, _ in chunks if k == "LUXB")
    if name.startswith("1060000"):   # the first part alone is read row by row
        rows[name] = [r["board"].epd() for k, body, _ in chunks if k == "LUXB" for fam in plain.families(body) for r in fam["rows"]]
        print("   ", name, len(rows[name]), "rows,", {k: text[k] for k in ("pass", "part", "rows")})
check(len(names) == 9 and total > n > 0, f"nine files with {total:,} rows, {n:,} of them from this time")
sets = [set(x) for x in rows.values()]
both = max(len(sets[a] & sets[b]) / len(sets[a]) for a, b in ((0, 1), (0, 2), (1, 2)))
check(len(sets) == 3 and all(len(a) == len(b) for a, b in zip(sets, rows.values())), "no row comes twice in a pass")
check(both < 0.01, f"two passes over the same games share {both:.2%} of their rows, where two positions lead to the same one")
check(leela_notebook.main(0.2, Judge(), whole, score.HELD, 3) == 0, "another day finds nothing left to do")
check(files() == before and threading.active_count() == threads, "no folder and no thread is left")
shutil.rmtree(whole.at)
shutil.rmtree(stopped.at)
print("NOTEBOOK PASSES" if not bad else f"NOTEBOOK FAILS: {bad}")
sys.exit(bool(bad))
