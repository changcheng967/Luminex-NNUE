"""Turns our own scored positions that stand in binpacks alone into luxpack files, and joins small files into large ones for our public dataset.

    python t4/relux.py                       every part of step, tree, own and off whose luxpack file is missing, then the joined files, as far as the job has time
    python t4/relux.py --parts 2 --test      the first two parts of each, and nothing goes into the store

A part's new file is held row by row against its binpack before it goes into the store as NAME-luxpack: the same positions and clocks in the same order, no value further off than half a step of the format, and
the move that our engine has found where one was looked for. What these old files do not have was never kept: Leela's chances to win, draw and lose, her shares for the moves and the games' numbers.

The joined files are the packages hub-FOLDER-KIND, one version for each file of about 100 MB. KIND is `whole` where a row has all that Leela said and `values` where it has her value alone. A joined file holds
the blocks of its parts as they stand and names the parts in its own text, so a part goes into one of them only. Later the last parts wait until another file is full, unless none can follow."""
import argparse, json, os, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import score, store

HERE = os.path.dirname(os.path.abspath(__file__))
FULL = 100_000_000   # bytes of a joined file
KINDS = {   # package: the folder of the dataset, the tests that its games come from, the bytes of a part, and what luxpack take calls its rows
    "step": ("own-steps", score.ROOTS, 3 * score.UNIT, 2), "tree": ("own-searches", score.ROOTS, score.UNIT, 3), "own": ("own-games", score.TESTS, score.PART, 0),
    "still": ("own-sharp", score.ROOTS, score.UNIT, 6), "off": ("off-path", {}, 1, 2),
    "own-held": ("held-out", score.HELD, score.PART, 0), "tree-held": ("held-out", score.HELD, score.UNIT, 3), "off-held": ("held-out", {}, 1, 2)}   # no run trains on these, and they stay files of their own
LEFT_OUT = "won, drawn and lost, her shares for the moves and the number of the game: they were not kept when these rows were scored"


def tool(folder):
    path = os.path.join(folder, "luxpack")
    subprocess.run(["g++", "-O3", "-march=native", "-std=c++20", os.path.join(HERE, "..", "luxpack", "tool.cpp"), "-o", path, "-lzstd"], check=True)
    return path


def rows(path):
    b, out, at = np.fromfile(path, np.uint8), [], 0
    while at < len(b):
        n = int.from_bytes(b[at + 4:at + 8].tobytes(), "little")
        out.append(b[at + 8:at + 8 + n].reshape(-1, 34))
        at += 8 + n
    return np.concatenate(out)


Q = np.linspace(0, 1, 1_000_001)[:-1]
CP = 660.6 * Q / (1 - 0.9751875 * Q ** 10)


def differs(a, b):
    """What is wrong with the rows b, which come back out of a luxpack file, beside the binpack's rows a. Empty when nothing is"""
    if len(a) != len(b):
        return f"{len(b)} rows in place of {len(a)}"
    word = lambda x, i: x[:, i].astype(np.int64) << 8 | x[:, i + 1]
    value = lambda x: np.where(word(x, 26) & 1, -1, 1) * np.interp((word(x, 26) + 1) // 2, CP, Q)
    sought = (word(a, 28) & 0x3FFF) == 9999
    wrong = {"positions": (a[:, :24] != b[:, :24]).any(1), "clocks": np.minimum(word(a, 30), 255) != word(b, 30), "values": np.abs(value(a) - value(b)) > 0.0017,
             "found moves": sought & (a[:, 24:26] != b[:, 24:26]).any(1), "moves out of nowhere": ~sought & b[:, 24:26].any(1)}
    return ", ".join(f"{int(x.sum())} {k}" for k, x in wrong.items() if x.any())


def told(name, number, parts):
    text = json.loads(score.told(name, number, parts))
    text["made by"] = "Luminex, https://github.com/changcheng967/Luminex, score.py, and relux.py out of the binpack that it wrote"
    text["left out"] = LEFT_OUT
    if name == "step":
        text["best moves"] = "the best answer in each position, found by Luminex in a search of 500 nodes"
        text["flags"] = "the lower one is that of this answer, since Leela's own move was not kept"
    if name in ("off", "off-held"):
        text["rows"]["2"], text["source"] = "quiet, behind one quiet move made by chance off a game of Leela's", "0, the games are not named"
        text["part"] = "the only one" if name == "off-held" else f"piece {number % 100} of stretch {number // 100} of her games"
    if name.endswith("-held"):
        text["held out"] = "no network of ours trains on these positions"
    return json.dumps(text)


def turn(name, number, lux, test):
    folder, tests, size, kind = KINDS[name]
    match = number // 1000
    with tempfile.TemporaryDirectory() as t:
        old, new, back, text = (os.path.join(t, x) for x in ("rows.binpack", "rows.luxpack", "back.binpack", "text.json"))
        store.get(name, number, "rows.binpack", old)
        with open(text, "w", encoding="utf-8") as f:
            f.write(told(name, number, -(-tests[match] // size) if match in tests else 0))
        for call in ([lux, "take", old, new, text, str(kind), str(match if match in tests else 0)], [lux, "binpack", new, back]):
            r = subprocess.run(call, capture_output=True, text=True)
            if r.returncode:
                raise RuntimeError(f"{name} {number}: {r.stderr[-300:]}")
        a = rows(old)
        if bad := differs(a, rows(back)):
            raise RuntimeError(f"{name} {number}: {bad}")
        print(f"[relux] {name} {number}: {len(a):,} rows alike, {os.path.getsize(new) / len(a):.2f} bytes each in place of 34", flush=True)
        if not test:
            store.put(f"{name}-luxpack", number, "rows.luxpack", new)


def text_of(path):
    """What a luxpack file says of itself"""
    with open(path, "rb") as f:
        head = f.read(8)
        return json.loads(f.read(int.from_bytes(head[4:], "little"))[4:])


def join(name, lux, until, test):
    """The parts of a package that no joined file has yet, in files of their own kind"""
    folder, tests, size, _ = KINDS[name]
    kinds = ("whole", "values")
    have = {k: store.steps(f"hub-{folder}-{k}") for k in kinds}
    with tempfile.TemporaryDirectory() as t:
        used = set()
        for k in kinds:
            for n, _ in have[k]:
                used |= set(json.load(open(store.get(f"hub-{folder}-{k}", n, "parts.json", os.path.join(t, "parts.json")))))
        wait = {k: [] for k in kinds}
        old = {s for s, _ in store.steps(name)}
        every = sorted(s for s, _ in store.steps(f"{name}-luxpack"))
        todo = [s for s in every if s not in used][:4 if test else None]
        with ThreadPoolExecutor(4) as pool:
            paths = list(pool.map(lambda s: store.get(f"{name}-luxpack", s, "rows.luxpack", os.path.join(t, f"{s}.luxpack")), todo))
        for s, path in zip(todo, paths):
            wait["values" if "left out" in text_of(path) else "whole"].append((s, path, os.path.getsize(path)))
        for k in kinds:
            n = max((s for s, _ in have[k]), default=0)
            while wait[k] and time.time() < until:
                part, total, kind = [], 0, text_of(wait[k][0][1])["rows"]
                while wait[k] and total < FULL and text_of(wait[k][0][1])["rows"] == kind:   # rows that were made in another way begin another file
                    part.append(wait[k].pop(0))
                    total += part[-1][2]
                last = k == "values" and not old - set(every)   # nothing of the old kind can follow once every binpack has its luxpack file
                if total < FULL and not (last or test or not have[k] or wait[k]):   # the first time nothing is left behind
                    break
                n += 1
                text = text_of(part[0][1])
                text["part"], text["parts"], text["made"] = f"file {n} of its kind", [s for s, _, _ in part], time.strftime("%Y-%m-%d", time.gmtime())
                whole, about = os.path.join(t, "joined.luxpack"), os.path.join(t, "joined.json")
                with open(about, "w", encoding="utf-8") as f:
                    f.write(json.dumps(text))
                r = subprocess.run([lux, "join", whole, about, *(p for _, p, _ in part)], capture_output=True, text=True)
                if r.returncode:
                    raise RuntimeError(r.stderr[-300:])
                print(f"[relux] {folder} {k} {n:03d}: {r.stdout.strip()}, {os.path.getsize(whole) / 1e6:.0f} MB", flush=True)
                if not test:
                    with open(about, "w") as f:
                        json.dump(text["parts"], f)
                    store.put(f"hub-{folder}-{k}", n, "rows.luxpack", whole)
                    store.put(f"hub-{folder}-{k}", n, "parts.json", about)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--parts", type=int)
    a.add_argument("--minutes", type=float, default=150)
    a.add_argument("--test", action="store_true")
    a = a.parse_args()
    until = (time.time() if a.test else store.began()) + 60 * a.minutes
    with tempfile.TemporaryDirectory() as t:
        lux = tool(t)
        todo = []
        for name in KINDS:
            there = {s for s, _ in store.steps(f"{name}-luxpack")}
            todo += [(name, s) for s, _ in sorted(store.steps(name)) if s not in there][:a.parts]
        print(f"[relux] {len(todo)} parts are to be turned", flush=True)

        def one(x):
            if time.time() > until:
                return "no time"
            try:
                turn(*x, lux, a.test)
            except (RuntimeError, OSError) as e:   # the others go on, and the next job tries this one again
                print(f"[relux] NOT DONE: {str(e)[:300]}", flush=True)
                return "wrong"
            return "done"
        with ThreadPoolExecutor(os.cpu_count() or 4) as pool:
            ends = list(pool.map(one, todo))
        print(f"[relux] {ends.count('done')} done, {ends.count('wrong')} wrong, {ends.count('no time')} without time", flush=True)
        for name in ("step", "tree", "own", "still", "off"):
            if time.time() < until:
                join(name, lux, until, a.test)
    print("[relux] OVER", flush=True)


if __name__ == "__main__":
    sys.exit(main())
