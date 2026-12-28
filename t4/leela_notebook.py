"""Leela scores positions in a notebook on one large card: a single cell that does one thing after the other and prints each of them. Nothing goes on when it ends, and our engine has no part in it.

    import leela_notebook
    leela_notebook.main(hours=1)

It takes Leela's network (336 MB) and games of our own tests, which our server has in public, about 9 MB for 16,000 of them. A quiet position of these games gives a row in every pass, each behind
another quiet move made by chance, see own.cpp. What Leela says of the rows goes into luxpack files, one for a pass, and these go to our public dataset. The key for that comes from its owner, who
types it into a hidden field when the cell asks for it. It is neither printed nor kept.

A part of the games is begun only if it can be ended in time. The stop button of the cell ends everything as well: the files that are whole have been sent by then, and the folder with all that was
fetched goes in every case. Another day goes on where the dataset ends."""
import ctypes
import getpass
import glob
import importlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO, FOLDER = "changcheng967/luminex-training-data", "own-steps"
PASSES, ROUND = 4, 1 << 14          # passes over the same games, rows on their way to the card at a time
CHANCES = (1.0, 1.0, 1.0, 1.0, 0.0, 0.35)   # every quiet position gives a row, of those with 12 men and fewer a third. The position itself gives none
ZSTD = "https://github.com/facebook/zstd/releases/download/v1.5.7/zstd-1.5.7.tar.gz"
ZSTD_SUM = "eb33e51f49a15e023950cd7825ca74a4a2b43db8354825ac24fc1b7ee09e6fa3"
SAID = "quiet, behind one quiet move made by chance off the game. Four passes over the same games take four different moves of a position"

begun, fetched = time.time(), 0


def say(text):
    print(f"{time.strftime('%H:%M:%S', time.gmtime())}  {text}", flush=True)


def took(path):
    """Counts what has been fetched"""
    global fetched
    fetched += os.path.getsize(path)
    return path


def run(*command, **more):
    r = subprocess.run([str(x) for x in command], capture_output=True, text=True, **more)
    if r.returncode:
        raise RuntimeError(f"{command[0]}: {r.stderr.strip()[-2000:] or r.stdout.strip()[-2000:]}")
    return r.stdout


def build(work):
    """own.cpp as a library. zstd's sources come along when the machine has no headers of it, and a stand-in takes the place of curl, since nothing is fetched there"""
    out, own, extra = os.path.join(HERE, "libown.so"), os.path.join(HERE, "own.cpp"), ["-lzstd"]
    probe = os.path.join(work, "probe.cpp")
    with open(probe, "w") as f:
        f.write("#include <zstd.h>\nint main() { return ZSTD_versionNumber() < 10400; }\n")
    if subprocess.run(["g++", probe, "-o", probe + ".out", "-lzstd"], capture_output=True).returncode:
        import hashlib
        path = os.path.join(work, "zstd.tar.gz")
        urllib.request.urlretrieve(ZSTD, path)
        with open(took(path), "rb") as f:
            if hashlib.sha256(f.read()).hexdigest() != ZSTD_SUM:
                raise RuntimeError("zstd's sources came with another sum than they should have")
        with tarfile.open(path) as t:
            t.extractall(work, filter="data")
        lib = os.path.join(work, "zstd-1.5.7", "lib")
        sources = [x for part in ("common", "compress", "decompress") for x in glob.glob(os.path.join(lib, part, "*.c"))]
        with ThreadPoolExecutor(os.cpu_count()) as pool:
            list(pool.map(lambda x: run("gcc", "-O3", "-fPIC", "-DZSTD_DISABLE_ASM", "-c", x, "-o", x + ".o"), sources))
        extra = ["-I", lib, *(x + ".o" for x in sources)]
        say(f"zstd is built from its sources, {len(sources)} files")
    t = time.time()
    run("g++", "-O3", "-march=native", "-std=c++20", "-shared", "-fPIC", "-pthread", "-I", os.path.join(HERE, "stand_in"), own, "-o", out, *extra)
    say(f"the helper that makes positions is built in {time.time() - t:.0f} s")


class Dataset:
    """The files in our public dataset, and the way there"""

    def __init__(self, key):
        try:
            hub = importlib.import_module("huggingface_hub")
        except ImportError:
            say("huggingface_hub is not here and is installed now")
            uv = shutil.which("uv")
            print(run(*([uv, "pip", "install", "--python", sys.executable] if uv else [sys.executable, "-m", "pip", "install"]), "huggingface_hub")[-300:], flush=True)
            importlib.invalidate_caches()
            hub = importlib.import_module("huggingface_hub")
        self.hub, self.api = hub, hub.HfApi(token=key)

    def there(self):
        return {f.rsplit("/", 1)[1] for f in self.api.list_repo_files(REPO, repo_type="dataset") if f.startswith(FOLDER + "/")}

    def add(self, paths):
        for tries in range(4):
            try:
                self.api.create_commit(repo_id=REPO, repo_type="dataset", commit_message=f"Add {len(paths)} files to {FOLDER}",
                                       operations=[self.hub.CommitOperationAdd(path_in_repo=f"{FOLDER}/{os.path.basename(p)}", path_or_fileobj=p) for p in paths])
                return True
            except Exception as e:   # whatever the site or the line has: the files are kept and go with the next ones
                say(f"the files did not go through: {type(e).__name__} {str(e).splitlines()[0][:150] if str(e) else ''}")
                time.sleep(20 * (tries + 1))
        return False


def rows_of(lib, h, texts, skip):
    """All rows of one pass and their legal moves"""
    out, about = [], np.zeros(3, np.int64)
    for text in texts:
        room = len(text) // 12 + 1000
        rows, moves, before = np.empty((room, 34), np.uint8), np.empty((room, lib.off_most()), np.int16), np.empty(room, np.int16)
        n = lib.own_rows(h, text, len(text), skip, rows.ctypes.data, moves.ctypes.data, before.ctypes.data, room, about.ctypes.data)
        out.append((rows[:n].copy(), moves[:n].copy()))
    return np.concatenate([x[0] for x in out]), np.concatenate([x[1] for x in out]), int(about[0])


class Pace:
    """A line every quarter of a minute"""

    def __init__(self):
        self.rows, self.busy, self.told = 0, 0.0, time.time()

    def add(self, n, seconds, card):
        self.rows, self.busy = self.rows + n, self.busy + seconds
        if time.time() - self.told > 15:
            self.told = time.time()
            say(f"{self.rows:,} positions scored, {self.rows / self.busy:,.0f} a second{card()}")


def scored(lib, judge, h, rows, moves, pace, card):
    """Tells the pass what Leela says of its rows"""
    import torch
    n = len(rows)
    q, d, best, levels, found = np.empty(n, np.float32), np.empty(n, np.float32), np.empty(n, np.int16), np.empty(moves.shape, np.uint8), np.full(n, -1, np.int16)
    for i in range(0, n, ROUND):
        t, part = time.time(), slice(i, min(i + ROUND, n))
        r, m = torch.from_numpy(rows[part]).to(judge.dev), torch.from_numpy(moves[part]).to(judge.dev)
        liked = torch.empty(m.shape, dtype=torch.uint8, device=judge.dev)
        a, b, c = judge(r, m, liked)
        q[part], d[part], best[part], levels[part] = a.float().cpu().numpy(), b.float().cpu().numpy(), c.short().cpu().numpy(), liked.cpu().numpy()
        pace.add(len(r), time.time() - t, card)
    lib.own_said(h, *(x.ctypes.data for x in (rows, moves)), n, *(x.ctypes.data for x in (q, d, best, levels, found)))


def main(hours=1.0, judge=None, dataset=None, tests=None, passes=PASSES):
    """The whole work. judge, dataset and tests: stand-ins for the trial without a card"""
    global begun, fetched
    begun, fetched, handles, longest, sent, waiting = time.time(), 0, [], 0.0, 0, []
    until, work, old = begun + 3600 * hours, tempfile.mkdtemp(prefix="luminex-"), tempfile.tempdir
    tempfile.tempdir = work
    try:
        say(f"Leela scores positions of our own games for {hours:g} hours at most. {os.cpu_count()} processors, {shutil.disk_usage(work).free / 1e9:.0f} GB of the disk are free")
        if dataset is None:
            dataset = Dataset(os.environ.get("HF_TOKEN") or getpass.getpass("The key that may write to the dataset (it stays hidden): "))
        there = dataset.there()
        say(f"the dataset can be read, {len(there)} files are in {FOLDER}")
        build(work)
        import score
        lib = score.library()
        lib.own_turn.restype, lib.own_turn.argtypes = None, [ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint]
        card = lambda: ""
        if judge is None:
            import torch

            import leela
            say(f"{torch.cuda.get_device_name()}, {torch.cuda.get_device_properties(0).total_memory / 1e9:.0f} GB, PyTorch {torch.__version__}. Leela's network comes now, 336 MB")
            judge = leela.Judge(took(leela.fetch(work)), batch=1024)
            say("the network is on the card. Its first look builds the kernels, which takes a minute or two")
            card = lambda: f", {torch.cuda.max_memory_reserved() / 1e9:.0f} GB of the card in use"
        pace, chance = Pace(), np.minimum(np.array(CHANCES) * 2.0 ** 32, 2.0 ** 32 - 1).astype(np.uint32)
        parts = [(1000 * t + k, t, k, -(-size // (3 * score.UNIT))) for t, size in (tests or score.ROOTS).items() for k in range(-(-size // (3 * score.UNIT)))]
        name = lambda number, turn: f"{number}-{turn}.luxpack"
        parts = [p for p in parts if any(name(p[0], turn) not in there for turn in range(passes))]
        say(f"{len(parts)} parts of the games are left, each with {passes} passes")
        for number, test, k, many in parts:
            if time.time() + 1.15 * longest > until:
                say(f"no time for another part, which takes {longest / 60:.0f} minutes")
                break
            t, tar = time.time(), os.path.join(work, f"{test}.tar")
            new = not os.path.exists(tar)
            texts = list(score.pgns(test, k, many))
            fetched += os.path.getsize(tar) if new else 0
            turns = [turn for turn in range(passes) if name(number, turn) not in there]
            for turn in turns:
                handles.append(lib.own_open(number, chance.ctypes.data, test))
                lib.own_turn(handles[-1], turn, passes)
            with ThreadPoolExecutor(min(len(turns), os.cpu_count())) as pool:   # all passes over the same games at once, and none goes on when this line is over
                made = list(pool.map(lambda h: rows_of(lib, h, texts, score.SKIP), handles))
            total = sum(len(rows) for rows, _, _ in made)
            say(f"test {test}, part {k + 1} of {many}: {made[0][2]:,} games give {total:,} positions in {time.time() - t:.0f} s")
            for turn, h, (rows, moves, _) in zip(turns, handles, made):
                scored(lib, judge, h, rows, moves, pace, card)
                path, text = os.path.join(work, name(number, turn)), json.loads(score.told(FOLDER, number, many))
                text.update({"rows": {"2": SAID}, "pass": f"{turn + 1} of {passes}", "made by": "Luminex, https://github.com/changcheng967/Luminex, leela_notebook.py"})
                if lib.own_write(h, path.encode(), json.dumps(text).encode(), 1, 2) != len(rows):
                    raise RuntimeError(f"a file has not all its rows: {lib.feed_error().decode()[:300]}")
                waiting.append(path)
            while handles:
                lib.own_close(handles.pop())
            size = sum(os.path.getsize(p) for p in waiting)
            if dataset.add(waiting):
                sent += size
                for p in waiting:
                    os.remove(p)
                waiting = []
            if k + 1 == many or not any(p[1] == test and p[2] > k for p in parts):
                os.remove(tar)
            longest = max(longest, time.time() - t)
            say(f"done in {(time.time() - t) / 60:.1f} minutes, {size / 1e6:.0f} MB for these {total:,} positions. So far {fetched / 1e9:.2f} GB have come, {sent / 1e9:.2f} GB have gone to the dataset, "
                f"{sum(os.path.getsize(f) for f in glob.glob(os.path.join(work, '**', '*'), recursive=True) if os.path.isfile(f)) / 1e9:.2f} GB lie on the disk, {(until - time.time()) / 60:.0f} minutes are left")
        if waiting and dataset.add(waiting):
            waiting = []
        say(f"OVER: {pace.rows:,} positions in {(time.time() - begun) / 60:.0f} minutes" + (f", {len(waiting)} files could not be sent" if waiting else ""))
        return pace.rows
    except KeyboardInterrupt:
        say("stopped by hand. What has been sent stays, the part that was at work is begun anew another day")
    finally:
        if handles:
            while handles:
                lib.own_close(handles.pop())
        judge = None
        tempfile.tempdir = old
        shutil.rmtree(work, ignore_errors=True)
        if "torch" in sys.modules and sys.modules["torch"].cuda.is_available():
            sys.modules["torch"].cuda.empty_cache()
        say("everything that was fetched is deleted, nothing goes on")
