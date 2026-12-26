"""Leela's games of test91 with values a step AWAY from those that her own search found.

    python t4/twins.py away50=0.5 away100=1.0      one package in the store for each, a file for each month of MONTHS

The games exist under two sets of values: one look of a strong network (BT4), from which our networks learn, and the value that Leela's search gave while she played. The second one is nearer to
the truth, and a network that learned from it was 12 Elo weaker (TEST 1073), as others were that learned from a stronger network's look. A search finds tactics by itself, so labels that hold more
of them teach the static value to count them twice. Hence the opposite step: value less so many times what the search corrected, in expected scores.
The sizes stay. Before the step the search's values go through a curve that gives them the sizes of the first set, after it the result goes through one of its own, each for every readout's number
of men, so that the sets differ in what they say of a position and not in how large their values are."""
import argparse
import concurrent.futures
import ctypes
import os
import re
import tempfile
import time
import urllib.request

import numpy as np

import feed
import store

MONTHS = ("2025-11", "2026-02", "2026-03", "2026-04", "2026-05", "2026-06", "2026-07")   # 13 GB, without the largest month. The control reads the same ones
HOME = f"{feed.SITE}/datasets/xushawn/t91-lgs/resolve/main/binpacks"
SIZES, PIECE, SAMPLE = 1501, 32 << 20, 64 << 20


def addresses(ym):
    month = f"{ym}-{feed.MONTHS[int(ym[5:]) - 1]}"
    return f"{HOME}/v6-bt4/test91-{month}-150gb6p.v6.relabel-BT4-tf13tune-histfix.binpack", f"{HOME}/v6/test91-{month}-150gb6p.v6.binpack"


def piece(url, first, last):
    """Bytes first to last of a file, and its size"""
    for k in range(6):
        try:
            q = urllib.request.Request(url, headers={"Range": f"bytes={first}-{last}", "User-Agent": "binpack-feed/1"})
            with urllib.request.urlopen(q, timeout=60) as r:
                data, size = r.read(), int(r.headers["Content-Range"].rsplit("/", 1)[1])
            if len(data) == min(last, size - 1) - first + 1:
                return data, size
        except OSError as e:
            print(f"[twins] {type(e).__name__} at byte {first:,}, again in {2 ** k} s", flush=True)
        time.sleep(2 ** k)
    raise RuntimeError(f"byte {first:,} of {url.rsplit('/', 1)[1]} did not come")


def fetch(url, path, most=None):
    """A file, or its first bytes, in memory that is mapped from the disk. 64 bytes more can be read behind its end, as the decoder needs it"""
    size = piece(url, 0, 0)[1]
    size = min(size, most or size)
    a = np.memmap(path, np.uint8, "w+", shape=size + 64)

    def one(at):
        data = np.frombuffer(piece(url, at, min(at + PIECE, size) - 1)[0], np.uint8)
        a[at:at + len(data)] = data

    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        list(pool.map(one, range(0, size, PIECE)))
    return a, size


def library():
    lib = feed.built("twins.cpp")
    p, n, u, d = ctypes.c_void_p, ctypes.c_int64, ctypes.c_uint64, ctypes.c_double
    lib.twins_count.restype, lib.twins_count.argtypes = n, [p, u, p, u, d, p, p]
    lib.twins_write.restype, lib.twins_write.argtypes = n, [p, u, p, u, ctypes.c_int, p, p, p, p]
    return lib


def match(have, want):
    """Where each size stands in `want` that has its rank in `have`, for each readout. Sizes the loss cuts stay cut"""
    out = np.empty((8, SIZES), np.float32)
    for k in range(8):
        rank = [(np.cumsum(h) - h / 2) / h.sum() for h in (have[k] + 1e-6, want[k] + 1e-6)]
        out[k] = np.interp(rank[0], rank[1], np.arange(SIZES))
    out[:, -1] = SIZES - 1
    return out


def count(lib, pairs, steps, curve):
    def one(pair):
        (a, na), (b, nb) = pair
        sizes = np.zeros((3, 8, SIZES), np.int64)
        if lib.twins_count(a.ctypes.data, na, b.ctypes.data, nb, steps, curve.ctypes.data, sizes.ctypes.data) < 0:
            raise RuntimeError("the two files are not of the same games")
        return sizes

    with concurrent.futures.ThreadPoolExecutor(os.cpu_count()) as pool:
        return sum(pool.map(one, pairs)).astype(np.float64)


def curves(lib, pairs, steps):
    """The curve for the search's values, and one for each step's result"""
    same = np.tile(np.arange(SIZES, dtype=np.float32), (8, 1))
    look, searched, _ = count(lib, pairs, 0.0, same)
    first = match(searched, look)
    return first, np.stack([match(count(lib, pairs, s, first)[2], look) for s in steps])


def write(lib, pair, steps, first, moved, paths):
    (a, na), (b, nb) = pair
    where, far = (ctypes.c_char_p * len(paths))(*[p.encode() for p in paths]), np.array(steps, np.float64)
    size = lib.twins_write(a.ctypes.data, na, b.ctypes.data, nb, len(paths), far.ctypes.data, first.ctypes.data, moved.ctypes.data, where)
    if size < 0:
        raise RuntimeError(f"{paths[0]} could not be written")
    return size


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("sets", nargs="+", help="NAME=STEPS, below nought for a step towards the search")
    a.add_argument("--months", nargs="+", default=MONTHS)
    a = a.parse_args()
    names, steps = zip(*((n, float(s)) for n, s in (x.split("=") for x in a.sets)))
    if not all(re.fullmatch("[a-z]+[0-9]+", n) for n in names):
        raise SystemExit("a set's name is letters and a number, like away50")
    lib, t = library(), time.time()
    with tempfile.TemporaryDirectory() as work:
        def pair(ym, folder, most=None):
            return [fetch(url, os.path.join(folder, f"{ym}_{k}"), most) for k, url in enumerate(addresses(ym))]

        with tempfile.TemporaryDirectory() as aside, concurrent.futures.ThreadPoolExecutor(3) as pool:
            sample = list(pool.map(lambda ym: pair(ym, aside, SAMPLE), a.months))
            first, moved = curves(lib, sample, steps)
        for k in range(8):
            print(f"[twins] {4 * k + 1} to {4 * k + 4} men: a value of 100, 300, 800 of the search counts as {first[k][100]:.0f}, {first[k][300]:.0f}, {first[k][800]:.0f}, after the step "
                  + " and ".join(f"{m[k][100]:.0f}, {m[k][300]:.0f}, {m[k][800]:.0f}" for m in moved), flush=True)
        have = [{s for s, _ in store.steps(n)} for n in names]

        def month(ym):
            number = int(ym.replace("-", ""))
            if all(number in h for h in have):
                return
            both, paths = pair(ym, work), [os.path.join(work, f"{n}_{ym}") for n in names]
            size = write(lib, both, steps, first, moved, paths)
            print(f"[twins] {ym}: {sum(n for _, n in both) / 1e9:.2f} GB read, {size / 1e9:.2f} GB written, {time.time() - t:.0f} s since the start", flush=True)
            del both
            for k in range(2):
                os.remove(os.path.join(work, f"{ym}_{k}"))
            for n, p in zip(names, paths):
                store.put(n, number, "games.binpack", p)
                os.remove(p)

        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            list(pool.map(month, a.months))
    print(f"[twins] over after {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()
