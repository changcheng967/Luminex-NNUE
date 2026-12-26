"""Checks feed.py and feed.cpp on the machine that trains and measures them, in about three minutes. From the root of the repository:

    apt-get update -qq && apt-get install -y -qq g++ libcurl4-openssl-dev ca-certificates > /dev/null && python t4/feed_test.py [FOLDER]

FOLDER (/tmp) takes the window's file and what the test needs. The parts:
    1  the machine, both libraries
    2  chunks from random places of the files: do neighbouring stretches fit together, is a chunk's start always found
    3  the same chunks through trainer/binpack2lcr.cpp with nnue-pytorch's reader, and thinned by a second program in numpy: every record
       must be the same, byte for byte (but for the hash, in whose place the weight stands)
    4  positions a second with 1, 2, 3 and 4 threads, beside the old tool's
    5  the held-out sets: where January's tail begins, that it is the known one, and that the feeder stops before it
    6  Hugging Face: all files there, its limits, bytes a second with 1, 2, 4 and 6 connections, and the disk
    7  the feeder as a trainer uses it: at full speed, then at the pace of 3 million rows a second, a look at the records, and files that
       are missing or have changed
The last line says whether all checks passed. The exit code is 1 if not."""
import ctypes
import glob
import http.client
import io
import json
import mmap
import os
import random
import re
import resource
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import feed  # noqa: E402

READER = "ed84cc1fd2255faa0f33dcfa7839c9b6b4bb49b8"   # nnue-pytorch, for its binpack reader
AGENT = {"User-Agent": "binpack-feed/1"}
START, FAILED, PASSED = time.time(), [], []
GOLD, MIX1, MIX2 = (np.uint64(x) for x in (0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9, 0x94D049BB133111EB))
ROOM = 900_000                                        # records that a chunk gives at most
OUT = [np.empty((ROOM, 32), np.uint8) for _ in range(2)]


def say(text):
    print(f"{time.time() - START:6.1f}  {text}", flush=True)


def check(name, good, detail=""):
    (PASSED if good else FAILED).append(name)
    say(f"{'ok  ' if good else 'FAIL'} {name}{': ' if detail else ''}{detail}")


def part(text):
    print(flush=True)
    say(f"== {text}")


# ---------------------------------------------------------------- 1

def machine(folder):
    info = open("/proc/cpuinfo").read()
    flags = re.search(r"flags\s*:(.*)", info).group(1).split()
    name, mhz, cache, cores = (re.search(rf"{x}\s*:(.*)", info).group(1).strip() for x in ("model name", "cpu MHz", "cache size", "cpu cores"))
    say(f"{time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())} UTC, {os.cpu_count()} threads of {name}, {cores} cores, {mhz} MHz, cache {cache}")
    say("has " + ", ".join(x for x in ("avx2", "bmi2", "abm", "movbe", "avx512f", "aes") if x in flags))
    say(f"{memory():.1f} GB of memory and {shutil.disk_usage(folder).free / 1e9:.1f} GB of {folder} free, Python {sys.version.split()[0]}, numpy {np.__version__}")


def memory():
    return int(re.search(r"MemAvailable:\s*(\d+)", open("/proc/meminfo").read()).group(1)) / 1e6


def build(folder):
    """feed.cpp and, meanwhile, the old tool with the reader that it needs. Gives the old tool's path or None"""
    tool, p = os.path.join(folder, "binpack2lcr"), None
    try:
        raw = urllib.request.urlopen(urllib.request.Request(f"https://codeload.github.com/official-stockfish/nnue-pytorch/tar.gz/{READER}", headers=AGENT), timeout=60).read()
        with tarfile.open(fileobj=io.BytesIO(raw)) as tar:
            for m in tar.getmembers():
                if "/data_loader/cpp/" in m.name and m.isfile():
                    path = os.path.join(folder, "reader", m.name.split("/data_loader/cpp/")[1])
                    os.makedirs(os.path.dirname(path), exist_ok=True)
                    with open(path, "wb") as f:
                        f.write(tar.extractfile(m).read())
        source = os.path.join(HERE, "..", "trainer", "binpack2lcr.cpp")
        p = subprocess.Popen(["g++", "-O2", "-march=native", "-std=c++20", "-pthread", "-I", os.path.join(folder, "reader"), "-o", tool, source],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    except (OSError, tarfile.TarError) as e:
        check("nnue-pytorch's reader is here", False, str(e))
    t = time.time()
    so = os.path.join(HERE, "libfeed.so")
    if os.path.exists(so):
        os.remove(so)
    lib = feed.library()
    curl = ctypes.CDLL("libcurl.so.4")
    curl.curl_version.restype = ctypes.c_char_p
    say(f"feed.cpp built in {time.time() - t:.0f} s by {subprocess.run(['g++', '--version'], capture_output=True, text=True).stdout.splitlines()[0]}, {curl.curl_version().decode()}")
    if p:
        text = p.communicate()[0]
        check("the old tool builds", p.returncode == 0, text.strip()[-1500:])
        return lib, tool if p.returncode == 0 else None
    return lib, None


# ---------------------------------------------------------------- 2

def pull(f, a, b):
    """The chunks that begin in bytes a to b of a file, with their headers, one after the other. And: first byte, last byte, chunks, bytes that came, failures"""
    out, info = np.empty(b - a + (3 << 20), np.uint8), np.zeros(8, np.int64)
    n = LIB.feed_pull(feed.line(f).encode(), a, b, out.ctypes.data, out.nbytes, info.ctypes.data)
    if n < 0:
        raise RuntimeError(f"{f[1]} from {a:,} to {b:,} did not come: {LIB.feed_error().decode()}")
    return out[:n], info


def together(jobs):
    """Runs functions side by side and gives their results. The first error is raised"""
    got = [None] * len(jobs)

    def run(k):
        try:
            got[k] = jobs[k]()
        except Exception as e:   # raised below, in the thread that waits
            got[k] = e
    threads = [threading.Thread(target=run, args=(k,)) for k in range(len(jobs))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for g in got:
        if isinstance(g, Exception):
            raise g
    return got


def chunks(data):
    """Where the chunks of a row begin and how long they are, without their headers"""
    out, at = [], 0
    while at < len(data):
        if data[at:at + 4].tobytes() != b"BINP":
            raise RuntimeError(f"no header at byte {at:,} of {len(data):,}")
        n = int.from_bytes(data[at + 4:at + 8].tobytes(), "little")
        out.append((at + 8, n))
        at += 8 + n
    if at != len(data):
        raise RuntimeError("the last chunk is cut")
    return out


def samples():
    F = {f[1]: f for f in feed.files()}
    dice, M = random.Random(time.time_ns()), 1 << 20

    def some(name, mb):
        a = dice.randrange(F[name][4] - mb * M)
        return lambda: pull(F[name], a, a + mb * M)
    names = [("t91_2025-12", 4), ("t80_2024-04", 4), ("t91_2026-06", 4), ("t80_2024-01", 4), (f"searched_{dice.randrange(1, 239):03d}", 6), (f"random_{dice.randrange(8):03d}", 4)]
    t = time.time()
    got = together([some(*x) for x in names])
    for (name, _), (data, info) in zip(names, got):
        say(f"{name}: {info[2]} chunks of {info[3] / 1e6:.1f} MB from byte {info[0]:,}, {min(n for _, n in chunks(data)):,} to {max(n for _, n in chunks(data)):,} bytes each")
    say(f"{sum(int(i[3]) for _, i in got) / 1e6:.0f} MB in {time.time() - t:.1f} s")
    f = F["t80_2024-05"]   # one long stretch against the two halves of it, and the start of a file
    a = dice.randrange(f[4] - 16 * M)
    (x, i), (y, j), (z, k), (w, l) = together([lambda: pull(f, a, a + 7 * M), lambda: pull(f, a + 7 * M, a + 12 * M),
                                               lambda: pull(f, a, a + 12 * M), lambda: pull(f, 0, 3 * M)])
    check("neighbouring stretches fit together", i[1] == j[0] and np.array_equal(np.concatenate((x, y)), z), f"{i[2]} and {j[2]} chunks, {k[2]} in one piece")
    check("a file's first chunk is found", l[0] == 0 and len(chunks(w)) == l[2] > 1, f"{l[2]} chunks in the first 3 MB")
    end, last = f[3], pull(f, f[3] - 3 * M, f[3])[1]
    check("and its last", last[1] == end, f"it ends at byte {last[1]:,} of {end:,}")
    return {"games": np.concatenate([d for d, _ in got[:4]]), "searched": got[4][0], "random": got[5][0]}


# ---------------------------------------------------------------- 3

def decode(data, odds, mode, split=0, state=0):
    """All chunks of a row by feed.cpp: the records of the first and of the second kind, positions read, marked ones, kept ones, the generator's state"""
    a, b, c, total, st = [], [], np.zeros(4, np.int64), np.zeros(4, np.int64), np.array([state], np.uint64)
    for at, n in chunks(data):
        k = LIB.feed_decode(data[at:].ctypes.data, n, odds, st.ctypes.data, mode, split, OUT[0].ctypes.data, OUT[1].ctypes.data, ROOM, c.ctypes.data)
        if k < 0:
            raise RuntimeError(f"broken chunk at byte {at:,}")
        a.append(OUT[0][:k].copy())
        b.append(OUT[1][:c[3]].copy())
        total += c
    return np.concatenate(a), np.concatenate(b), total, int(st[0])


def reference(data, tool, folder, threads):
    """The same by binpack2lcr, and what it says of its speed"""
    path = os.path.join(folder, "sample.binpack")
    data.tofile(path)
    r = subprocess.run([tool, path, os.path.join(folder, "ref"), str(threads)], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"binpack2lcr: {r.stderr}")
    parts = sorted(glob.glob(os.path.join(folder, "ref.*.lcr")))
    rec = np.concatenate([np.fromfile(p, np.uint8) for p in parts]).reshape(-1, 32)
    for p in [path, *parts]:
        os.remove(p)
    return rec, r.stderr.strip()


def labels(rec):
    return np.frombuffer(rec[:, 24:26].tobytes(), np.int16).astype(np.int32)


def weights(rec):
    return np.frombuffer(rec[:, 28:32].tobytes(), np.float32)


def thin(rec, table, state):
    """What thin.cpp did, in numpy: a quiet record stays with the chance of its cell and gets 1 over it"""
    first, more, chance, weight = table
    with np.errstate(over="ignore"):
        s = np.uint64(state) + np.arange(1, len(rec) + 1, dtype=np.uint64) * GOLD
        z = (s ^ (s >> np.uint64(30))) * MIX1
        z = (z ^ (z >> np.uint64(27))) * MIX2
        z ^= z >> np.uint64(31)
    cell = first[np.minimum(np.abs(labels(rec)), 1500)].astype(np.int64) + more[rec[:, 27] & 63]
    stay = ((rec[:, 26] & 6) == 0) & ((z >> np.uint64(32)) < chance[cell])
    out = rec[stay].copy()
    out[:, 28:32] = np.frombuffer(weight[cell[stay]].tobytes(), np.uint8).reshape(-1, 4)
    return out, int(s[-1])


def same(what, mine, theirs, width=32):
    if mine.shape != theirs.shape:
        check(what, False, f"{len(mine):,} records, {len(theirs):,} should be")
        k = min(len(mine), len(theirs))
        mine, theirs = mine[:k], theirs[:k]
    bad = np.flatnonzero((mine[:, :width] != theirs[:, :width]).any(1))
    check(what, len(mine) > 1000 and not len(bad), f"{len(mine):,} records, {len(bad):,} differ in the first {width} bytes")
    for k in bad[:3]:
        print(f"        record {k:,}\n        mine   {mine[k].tobytes().hex()}\n        theirs {theirs[k].tobytes().hex()}", flush=True)


def digest(rec):
    """A number for each record, so that sets of records can be compared"""
    w = np.frombuffer(rec.tobytes(), np.uint64).reshape(-1, 4)
    h = np.zeros(len(rec), np.uint64)
    with np.errstate(over="ignore"):
        for k in range(4):
            h = (h ^ w[:, k]) * MIX1
            h ^= h >> np.uint64(29)
    return np.sort(h)


def equality(data, tool, folder, odds):
    quiet = {}
    for name in ("games", "searched", "random"):
        table = feed.chances() if name == "games" else (np.zeros(1501, np.uint8), np.zeros(64, np.uint8), np.array([2 ** 32 - 1], np.uint32), np.ones(1, np.float32))
        split = 13 if name == "searched" else 0
        ref, text = reference(data[name], tool, folder, 1)
        say(f"{name}, the old tool: {text}")
        mine, few, n, _ = decode(data[name], odds[name], 2, split)
        kind = ref[:, 26] >> 1 & 3
        quiet[name] = float((kind == 0).mean())
        if split:   # two kinds, each in its order
            same(f"{name}: all positions with {split} men and more", mine, ref[ref[:, 27] >= split], 28)
            same(f"{name}: all positions with fewer", few, ref[ref[:, 27] < split], 28)
        else:
            same(f"{name}: all positions, captures and checks among them", mine, ref, 28)
        check(f"{name}: positions counted", n[0] - n[1] == len(ref) == n[2], f"{n[0]:,}, {n[1]:,} of them marked as ones to skip ({n[1] / n[0]:.1%}). Of the "
              f"others {quiet[name]:.4f} are quiet, {(kind == 2).mean():.4f} in check, {(ref[:, 27] < 13).mean():.4f} have 12 men and fewer. {len(data[name]) / n[0]:.2f} bytes a position")
        want, last = thin(ref, table, 7)
        mine, few, n, st = decode(data[name], odds[name], 1, split, 7)
        if split:
            same(f"{name}: what stays, 13 men and more", mine, want[want[:, 27] >= split])
            same(f"{name}: what stays, fewer", few, want[want[:, 27] < split])
        else:
            same(f"{name}: what the chances let stay", mine, want)
        check(f"{name}: what stays is counted", n[2] == len(want) and st == last, f"{len(want):,} of {len(ref):,}, {len(want) / len(ref):.4f}, "
              f"with their weights {weights(want).astype(np.float64).sum() / len(ref):.4f}. A chunk gives {len(want) / len(chunks(data[name])):,.0f}")
        other, few2, _, _ = decode(data[name], odds[name], 0, split, 7)
        moved = float((other[:, :8] != mine[:, :8]).any(1).mean()) if len(other) == len(mine) else 0.0
        check(f"{name}: shuffled, the same records", moved > 0.9 and np.array_equal(digest(other), digest(mine)) and np.array_equal(digest(few2), digest(few)),
              f"{moved:.1%} stand in another place")
    return quiet


def seers(board, square, black):
    """The men of one side that look at a square, by their types. board: square to (type, whether he is Black's)"""
    out, x, y = [], square % 8, square // 8
    there = lambda dx, dy: board.get(8 * (y + dy) + x + dx) if 0 <= x + dx < 8 and 0 <= y + dy < 8 else None   # noqa: E731
    for dx in (-1, 1):
        if there(dx, 1 if black else -1) == (0, black):
            out.append(0)
    for dx, dy in ((1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)):
        if there(dx, dy) == (1, black):
            out.append(1)
    for dx, dy in ((1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, 1), (-1, -1), (1, -1)):
        for k in range(1, 8):
            man = there(k * dx, k * dy)
            if not (0 <= x + k * dx < 8 and 0 <= y + k * dy < 8) or man:
                break
        if man and man[1] == black and (man[0] == 4 or man[0] == (2 if dx and dy else 3) or (man[0] == 5 and k == 1)):
            out.append(man[0])
    return out


def settled(board, us):
    """Whether the side to move, us being Black, is not in check, can take no man for nothing or for one that is worth less than he is, and can promote no pawn"""
    worth = (1, 3, 3, 5, 9, 100)
    if seers(board, next(s for s, m in board.items() if m == (5, us)), not us):
        return False
    for s, (t, black) in board.items():
        if black != us and t != 5:
            mine = seers(board, s, us)
            if mine and (not seers(board, s, not us) or min(worth[m] for m in mine) < worth[t]):
                return False
        if (t, black) == (0, us) and s // 8 == (1 if us else 6):
            to = s - 8 if us else s + 8
            if to not in board or any(board.get(to + d, (0, us))[1] != us for d in (-1, 1) if 0 <= s % 8 + d < 8):
                return False
    return True


def answered(row):
    """The record of the position behind the best answer that a row of 34 bytes names, or None if that is not quiet. Square by square"""
    squares = [s for s in range(64) if int.from_bytes(row[:8].tobytes(), "big") >> s & 1]
    codes = [int(row[8 + k // 2]) >> 4 * (k % 2) & 15 for k in range(len(squares))]
    white = 15 not in codes
    plain = {12: None, 13: (3, False), 14: (3, True), 15: (5, True)}   # a pawn after its double step, rooks that may castle, Black's king with Black to move
    board = {s: (plain[c] or (0, s // 8 == 4)) if c > 11 else (c >> 1, bool(c & 1)) for s, c in zip(squares, codes)}
    move, score = int(row[24]) << 8 | int(row[25]), int(row[26]) << 8 | int(row[27])
    score = score >> 1 ^ -(score & 1)
    a, b, kind = move >> 8 & 63, move >> 2 & 63, move >> 14
    man = board.pop(a)
    if kind == 2:
        rook, way = board.pop(b), 1 if b > a else -1
        board[a + 2 * way], board[a + way] = man, rook
    elif kind == 0:
        board[b] = man
    else:
        raise ValueError("a best answer that promotes or takes en passant")
    if not settled(board, white):   # Black is to move now if White was
        return None
    men, packed = sorted(board), bytearray(16)
    for k, s in enumerate(men):
        packed[k // 2] |= board[s][0] + 6 * board[s][1] << 4 * (k % 2)
    return sum(1 << s for s in men).to_bytes(8, "little") + bytes(packed) + (-score).to_bytes(2, "little", signed=True) + bytes([not white, len(men)]) + np.float32(1).tobytes()


def goes(board, a, b):
    """Whether the man on square a may go to the empty square b"""
    (t, black), dx, dy = board[a], b % 8 - a % 8, b // 8 - a // 8
    if t == 0:
        way = -1 if black else 1
        return dx == 0 and (dy == way or (dy == 2 * way and a // 8 == (6 if black else 1) and a + 8 * way not in board)) and 0 < b // 8 < 7
    if t == 1:
        return sorted((abs(dx), abs(dy))) == [1, 2]
    if t == 5:
        return max(abs(dx), abs(dy)) == 1
    if (dx and dy and abs(dx) != abs(dy)) or (t == 2 and not (dx and dy)) or (t == 3 and dx and dy):
        return False
    step = 8 * (dy > 0) - 8 * (dy < 0) + (dx > 0) - (dx < 0)
    return all(s not in board for s in range(a + step, b, step))


def behind(data, odds, many=3000):
    """The positions behind quiet moves of a game's positions, each against the one that it comes from, square by square"""
    at, n = chunks(data)[0]
    c, st = np.zeros(4, np.int64), np.array([7], np.uint64)
    k = LIB.feed_decode(data[at:].ctypes.data, n, odds, st.ctypes.data, 6, 0, OUT[0].ctypes.data, OUT[1].ctypes.data, ROOM, c.ctypes.data)
    before, after = OUT[0][:k].copy(), OUT[1][:c[3]].copy()
    men = lambda r: {s: ((int(r[8 + j // 2]) >> 4 * (j % 2) & 15) % 6, (int(r[8 + j // 2]) >> 4 * (j % 2) & 15) > 5)   # noqa: E731
                     for j, s in enumerate(np.flatnonzero(np.unpackbits(r[:8], bitorder="little")).tolist())}
    i, wrong, moved, same = -1, 0, [0] * 6, 0
    for j, r in enumerate(after[:many]):
        b = men(r)
        while True:   # a group's own position is the next that differs from its first one by one man's place alone and has its label with the sign turned
            if j % feed.GROUP == 0:
                i += 1
                a = men(before[i])
            gone, come = a.keys() - b.keys(), b.keys() - a.keys()
            if j % feed.GROUP or (len(gone) == len(come) == 1 and all(a[s] == b[s] for s in a.keys() & b.keys()) and labels(r[None])[0] == -labels(before[i][None])[0]):
                break
        if len(gone) != 1 or len(come) != 1 or any(a[s] != b[s] for s in a.keys() & b.keys()):
            wrong += 1
            continue
        (f,), (t,), black = gone, come, not before[i][26] & 1
        good = a[f] == b[t] and a[f][1] == black and goes(a, f, t) and not seers(b, next(s for s, m in b.items() if m == (5, black)), not black) and settled(b, not black)
        if not good or r[26] != black or r[27] != before[i][27] or labels(r[None])[0] != -labels(before[i][None])[0] or weights(r[None])[0] != -1:
            wrong += 1
            if wrong < 4:
                say(f"     wrong: {a[f]} from {f} to {t}, {'Black' if black else 'White'} has moved, before it {sorted(a.items())}")
        moved[a[f][0]] += 1
        same += j % feed.GROUP > 0 and np.array_equal(r, after[j - 1])
    check("behind quiet moves", not wrong and len(after) % feed.GROUP == 0 and len(after) > many and min(moved) > 0, f"{len(after) // feed.GROUP:,} of {k:,} have such a group, {wrong} of the first "
          f"{many:,} positions are wrong, {same / many:.1%} are the one before them again, moves of pawns, knights, bishops, rooks, queens, kings: " + ", ".join(f"{m / many:.1%}" for m in moved))


def answers(data, odds):
    """The positions behind the best answers to random moves"""
    at, n = chunks(data)[0]
    n = min(n, 6000 * 34)
    c, st, rows = np.zeros(4, np.int64), np.array([7], np.uint64), data[at:at + n].reshape(-1, 34)
    k = LIB.feed_decode(data[at:].ctypes.data, n, odds, st.ctypes.data, 5, 0, OUT[0].ctypes.data, OUT[1].ctypes.data, ROOM, c.ctypes.data)
    want = [r for r in map(answered, rows) if r]
    same("behind the best answers", OUT[1][:c[3]].copy(), np.frombuffer(b"".join(want), np.uint8).reshape(-1, 32))
    check("behind the best answers, the others stay as they are", k == c[2] == len(rows), f"{k:,} of {len(rows):,}, and {c[3] / len(rows):.1%} have a quiet position behind the answer")
    late, _ = pull(next(f for f in feed.files(more=["late"]) if f[1] == "late_0"), 0, 2 << 20)
    at, n = chunks(late)[0]
    rows = late[at:at + n].reshape(-1, 34)
    mark = (rows[:, 28].astype(int) << 8 | rows[:, 29]) & 0x3FFF
    place = mark - 9000 >> 3
    want = rows[(place == 3) | (place == 4) | ((place == 2) & (mark & 1 == 1))]
    k = LIB.feed_decode(late[at:].ctypes.data, n, odds, st.ctypes.data, 1, 0, OUT[0].ctypes.data, OUT[1].ctypes.data, ROOM, c.ctypes.data)
    check("after late moves and bad captures alone", k == len(want) > 1000 and np.array_equal(OUT[0][:k, :8], want[:, 7::-1]) and c[0] - c[1] == k, f"{k:,} of {len(rows):,} in a search")


# ---------------------------------------------------------------- 4

def speed(data, tool, folder, odds):
    for name, threads in (("games", (1, 2, 3, 4)), ("searched", (1, 4))):
        for k in threads:
            c = np.zeros(2, np.int64)
            s = LIB.feed_bench(data[name].ctypes.data, data[name].nbytes, odds[name], k, 1.6, c.ctypes.data)
            say(f"{name}, {k} thread(s): {c[0] / s / 1e6:6.1f}M positions a second read, {c[1] / s / 1e6:6.2f}M kept, {s * k / c[0] * 1e9:5.1f} ns a position and thread")
    if tool:
        say(f"the old tool, 4 threads: {reference(data['games'], tool, folder, 4)[1]}")


# ---------------------------------------------------------------- 5

def held_out(odds):
    listed = feed.files()
    f = next(x for x in listed if x[1] == f"t91_{feed.JANUARY}")
    size, end = f[3], f[4]
    data, info = pull((*f[:4], size, f[5]), size - (40 << 20), size)   # this test alone looks at the held-out part
    begin, at = [], int(info[0])
    for _, n in chunks(data):
        begin.append(at)
        at += 8 + n
    cut = max(b for b in begin if size - b >= 32 << 20)   # as split_tail.py found it
    between = sum(end <= b < cut for b in begin)
    check("the feeder stops before January's tail", at == size and end <= cut - (2 << 20) and between >= 1,
          f"the tail begins at byte {cut:,}, the feeder reads up to {end:,}, {(cut - end) / 1e6:.1f} MB and {between} whole chunks lie between")
    rec, _, n, _ = decode(data[cut - begin[0]:], odds, 2)
    kind, result = rec[:, 26] >> 1 & 3, rec[:, 26] >> 4 & 3
    got = [len(rec), *[int((kind == k).sum()) for k in range(3)], *[int((result == k).sum()) for k in (2, 1, 0)], sum(b >= cut for b in begin)]
    known = [10947134, 9138998, 1379638, 428498, 2109135, 6666976, 2171023, 35]   # positions, quiet, capture, check, won, drew, lost, chunks: the lines of every run so far
    check("January's tail is the held-out set DISJOINT", got == known, f"positions, quiet, captures, checks, won, drew, lost, chunks: {got}")
    size = {s: [x[4] / 1e9 for x in listed if x[0] == s] for s in feed.SOURCES}
    check("file 000 of the searched positions is not listed", not any(".000." in x[2] for x in listed if x[0] == "searched") and len({x[2] for x in listed}) == len(listed),
          ", ".join(f"{len(v)} files of {k} with {sum(v):.1f} GB" for k, v in size.items()))


# ---------------------------------------------------------------- 6

def site():
    listed, there = feed.files(more=list(feed.MORE), older=1e12), {}
    for name in sorted({f[2].split("/datasets/")[1].split("/resolve/")[0] for f in listed}):
        with urllib.request.urlopen(urllib.request.Request(f"{feed.SITE}/api/datasets/{name}/tree/main?recursive=true&limit=1000", headers=AGENT), timeout=60) as r:
            there.update({f"{feed.SITE}/datasets/{name}/resolve/main/{e['path']}": e["size"] for e in json.load(r) if e["type"] == "file"})
    bad = [f"{f[1]} {f[3]:,} and there {there.get(f[2])}" for f in listed if there.get(f[2]) != f[3]]
    check("all files are there with the known sizes", not bad, f"{len(listed)} files" if not bad else ", ".join(bad[:5]))
    h = http.client.HTTPSConnection("huggingface.co", timeout=20)
    h.request("GET", listed[0][2].removeprefix("https://huggingface.co"), headers={"Range": "bytes=0-0", **AGENT})
    r = h.getresponse()
    to = r.headers.get("Location", "")
    life = re.search(r"Expires=(\d+)", to)
    say(f"an address: {r.status} to {to.split('/')[2] if to.count('/') > 2 else to}, good for {int(life.group(1)) - time.time() if life else 0:.0f} s, "
        f"limits {r.headers.get('RateLimit')} {r.headers.get('RateLimit-Policy')}")


def net_speed(seconds=4.0):
    big = [f for f in feed.files() if f[4] > 1e9]
    for n in (1, 2, 4, 6):
        end, took = time.time() + seconds, []

        def work():
            while time.time() < end:
                f = random.choice(big)
                a, t = random.randrange(f[4] // (32 << 20)) * (32 << 20), time.time()
                took.append((int(pull(f, a, min(a + (32 << 20), f[4]))[1][3]), time.time() - t))
        t = time.time()
        together([work] * n)
        s = time.time() - t
        each = sorted(x for _, x in took)
        say(f"{n} connection(s): {sum(b for b, _ in took) / s / 1e6:6.1f} MB a second, {len(took)} stretches of 32 MB in {each[0]:.1f} to {each[-1]:.1f} s each")


def disk_speed(folder, seconds=2.5):
    path, n = os.path.join(folder, "disk.test"), 1 << 20
    try:
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_DIRECT, 0o600)
        os.unlink(path)
        m = mmap.mmap(-1, n)
        m.write(os.urandom(n))
        t = time.time()
        many = 0
        while many < 2048 and time.time() - t < seconds:
            os.pwrite(fd, m, many * n)
            many += 1
        text = f"disk, past the cache: {many * n / (time.time() - t) / 1e6:.0f} MB a second written"
        for k in (1, 3):
            end, got = time.time() + seconds, []

            def work():
                b = mmap.mmap(-1, n)
                while time.time() < end:
                    got.append(os.preadv(fd, [b], random.randrange(many) * n))
            t = time.time()
            together([work] * k)
            text += f", {sum(got) / (time.time() - t) / 1e6:.0f} read in pieces of 1 MB from random places by {k} thread(s)"
        os.close(fd)
        say(text)
    except OSError as e:
        say(f"the disk cannot be measured: {e}")


# ---------------------------------------------------------------- 7

ROWS = {"games": 101581, "sfm": 8349, "sfe": 3447, "rm": 17695}   # of a batch of 131,072, as in the last run on the old trainer
WORTH = np.array([1, 3, 3, 5, 9, 0, -1, -3, -3, -5, -9, 0] + [0] * 4)


def look(kind, rec, share, quiet):
    """What stands in a buffer that fill() has filled"""
    whole, rec = rec, rec[:300_000]
    flags, men, label = rec[:, 26], rec[:, 27], labels(rec)
    codes = np.stack((rec[:, 8:24] & 15, rec[:, 8:24] >> 4), 2).reshape(-1, 32)
    there = np.arange(32) < men[:, None]
    squares = np.unpackbits(rec[:, :8], axis=1)
    legal = (men == squares.sum(1)) & (men >= 2) & (codes < 12).all(1) & ((codes == 0) | there).all(1)
    for king in (5, 11):
        legal &= ((codes == king) & there).sum(1) == 1
    check(f"{kind}: every record is a quiet position with two kings", legal.all() and not (flags & 6).any() and not (flags >> 6).any(),
          f"{len(rec):,} looked at, {(~legal).sum():,} are none, {((flags & 6) != 0).sum():,} not quiet")
    if kind == "games":
        first, more, _, weight = feed.chances()
        good = np.array_equal(weights(rec), weight[first[np.minimum(np.abs(label), 1500)].astype(int) + more[men]]) and ((flags & 8) != 0).all()
        back = float(weights(whole).astype(np.float64).mean()) * share
        check("games: weights and results", good and abs(back / quiet - 1) < 0.03,
              f"{share:.4f} stay, their weights together {back:.4f} of the positions read, {quiet:.4f} of part 3's were quiet")
    else:
        low, high = {"sfm": (13, 32), "sfe": (2, 12)}.get(kind, (2, 32))
        good = low <= men.min() and men.max() <= high and (weights(rec) == (-1 if kind == "any" else 1)).all() and not (flags & 56).any()
        check(f"{kind}: men, weights and results", good, f"{men.min()} to {men.max()} men")
    white = (flags & 1) == 1
    edge = (WORTH[codes] * there).sum(1) * np.where(white, 1, -1)
    up = np.abs(edge) == 9
    won = float(((label * np.sign(edge))[up] >= 800).mean()) if up.any() else 1.0
    check(f"{kind}: a queen up is a win", up.sum() < 100 or won > 0.9, f"{won:.1%} of {up.sum():,}")
    if kind == "any":   # neighbours in a group come from the same position, groups are strangers to each other
        whole, squares = whole[::feed.GROUP], squares[::feed.GROUP]
    other = np.random.default_rng(1).permutation(len(squares))
    beside, far = ((squares[1:] != squares[:-1]).sum(1) <= 6).mean(), ((squares != squares[other]).sum(1) <= 6).mean()
    near = max(float(((squares[k:] != squares[:-k]).sum(1) <= 6).mean()) for k in range(1, 5))
    w = np.frombuffer(whole[:, :24].tobytes(), np.uint64).reshape(-1, 3)
    double = len(whole) - len(np.unique(w[:, 0] * GOLD ^ w[:, 1] * MIX1 ^ w[:, 2] * MIX2))
    check(f"{kind}: neighbours are strangers", near < far + 0.01,
          f"{beside:.3%} of neighbours differ in 6 squares or fewer, {far:.3%} of any two, {double:,} of {len(whole):,} stand there twice")
    text = f"     labels under 100: {(np.abs(label) < 100).mean():.1%}, beyond 1,500: {(np.abs(label) > 1500).mean():.1%}, {men.mean():.1f} men, White to move {white.mean():.1%}"
    say(text + (f", won {((flags >> 4 & 3) == 2).mean():.1%}, drawn {((flags >> 4 & 3) == 1).mean():.1%}" if kind == "games" else ""))


def usage():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


def spin(seconds):
    """Rounds of a plain Python loop a second, and its longest halt in milliseconds"""
    n, worst, t = 0, 0.0, time.perf_counter()
    end, last = t + seconds, t
    while last < end:
        sum(range(200))
        now = time.perf_counter()
        worst, last, n = max(worst, now - last), now, n + 1
    return n / seconds, worst * 1e3


def as_a_trainer(folder, quiet):
    alone = spin(1.0)
    t = time.time()
    f = feed.Feed(seed=time.time_ns(), folder=folder, listed=feed.files(more=["late"]))
    many = {"games": 1 << 20, "sfm": 1 << 17, "sfe": 1 << 17, "rm": 1 << 18, "rr": 1 << 17, "ex": 1 << 17, "any": 1 << 17}
    view, first = {}, {}
    for k, n in many.items():
        raw = np.empty(32 * n + 32, np.uint8)
        at = -raw.ctypes.data % 32   # from a multiple of 32 on, as in pinned memory
        view[k] = raw[at:at + 32 * n].reshape(-1, 32)

    def pour(kind, until, pace=0.0):
        """Fills one buffer after the other until a time, at most `pace` records a second"""
        begun, n = time.time(), 0
        while time.time() < until:
            f.fill(kind, view[kind].ctypes.data, many[kind], patience=120.0)
            first.setdefault(kind, time.time() - t)
            n += many[kind]
            if pace:
                time.sleep(max(0.0, min(begun + n / pace, until) - time.time()))
        return n / (time.time() - begun)

    say("at full speed for 25 s, a thread for each kind asks for more all the time")
    a, cpu, begun = f.stats(), usage(), time.time()
    rate = together([lambda k=k: pour(k, begun + 25) for k in feed.KINDS])
    s, wall = f.stats(), time.time() - begun
    say("the first buffers were full after " + ", ".join(f"{first[k]:.1f} s ({k}, {many[k]:,})" for k in feed.KINDS))
    came = sum(s[x]["bytes"] - a[x]["bytes"] for x in feed.SOURCES) / wall / 1e6
    say("records a second: " + ", ".join(f"{k} {r / 1e6:.2f}M" for k, r in zip(feed.KINDS, rate)))
    say(f"{came:.0f} MB a second came, {(usage() - cpu) / wall:.2f} processors were busy, {memory():.1f} GB of memory are free")
    for x in feed.SOURCES:
        y = s[x]
        say(f"  {x}: {y['raw'] / max(1e-9, y['seconds']) / 1e6:.1f}M positions a second and decoder at work, {y['disk']:.1f} s at the disk, "
            f"{y['fresh']:.0f} chunks wait unread, {y['requests']:.0f} range requests")
    print(f, flush=True)
    for k in feed.KINDS:
        look(k, view[k], f.share(k), quiet)
    own = {k: ROWS[k] * f.factor(k, ROWS[k], 131072) * float(weights(view[k]).astype(np.float64).mean()) for k in tuple(ROWS)}
    want = {"games": 0.925 * quiet, "sfm": 0.02, "sfe": 0.01, "rm": 0.045}
    own, want = ({k: v / sum(d.values()) for k, v in d.items()} for d in (own, want))
    check("the shares of the loss's weight", all(abs(own[k] / want[k] - 1) < 0.03 for k in own), ", ".join(f"{k} {own[k]:.2%} ({want[k]:.2%} in the old run)" for k in own))

    pace = {"games": 0.775 * 3e6, "sfm": 0.0637 * 3e6 / 4, "sfe": 0.0263 * 3e6 / 4, "rm": 0.135 * 3e6 / 4}
    say("at the pace of 3 million rows a second for 12 s: a new record for every row of games, one for four rows of the others, and a Python loop beside it")
    a, cpu, begun = f.stats(), usage(), time.time()
    *rate, beside = together([lambda k=k: pour(k, begun + 12, pace[k]) for k in tuple(ROWS)] + [lambda: spin(11.0)])
    s, wall = f.stats(), time.time() - begun
    net, dec = ({k: s[k][w] - a[k][w] for k in tuple(ROWS)} for w in ("network", "decoders"))
    held = all(r > 0.93 * pace[k] or net[k] > 0.5 for k, r in zip(tuple(ROWS), rate))   # a slow network is no fault of the feeder's
    check("the pace is held" + (", but for waiting on the network" if max(net.values()) > 0.5 else ""), held,
          ", ".join(f"{k} {r / 1e6:.3f}M of {pace[k] / 1e6:.3f}M" for k, r in zip(tuple(ROWS), rate)))
    came = sum(s[x]["bytes"] - a[x]["bytes"] for x in feed.SOURCES) / wall / 1e6
    say(f"  {(usage() - cpu - 11.0) / wall:.2f} processors for the feeder with {came:.0f} MB a second from the net, seconds waited for the network and the "
        f"decoders: {', '.join(f'{k} {net[k]:.1f} and {dec[k]:.1f}' for k in tuple(ROWS))}")
    say(f"  a Python loop: {alone[0] / 1e3:.0f}K rounds a second and {alone[1]:.1f} ms at the longest halt alone, {beside[0] / 1e3:.0f}K and {beside[1]:.1f} ms beside the feeder")
    print(f, flush=True)
    t = time.time()
    f.close()
    say(f"closed in {time.time() - t:.1f} s")
    check("a closed feeder says so", raises(lambda: f.fill("games", 0, 1)))

    say("how much the whole way gives when nothing has to come any more: a window in memory, read over and over")
    small = [x for x in feed.files() if x[1] == "t91_2026-06"]
    for k in (1, 2, 3):
        g = feed.Feed(seed=k, folder=None, listed=small, window={"games": 150e6}, rate={"games": 0.0}, ring={"games": 1e6}, decoders=k)
        g.fill("games", view["games"].ctypes.data, many["games"], patience=60.0)
        while g.stats()["games"]["bytes"] < 140e6 and g.stats()["age"] < 15:
            time.sleep(0.1)
        cpu, t, n = usage(), time.time(), 0
        while time.time() - t < 2:
            g.fill("games", view["games"].ctypes.data, many["games"], patience=60.0)
            n += many["games"]
        s = time.time() - t
        say(f"  {k} decoder(s): {n / s / 1e6:.1f}M records of games a second, {(usage() - cpu) / s:.2f} processors busy")
        g.close()

    say("one good file beside one that is not there, one with another size and one with another sum: three messages have to come")
    a = small[0]
    bad = [(a[0], "missing", a[2].replace("2026-06", "2026-13"), *a[3:]), (a[0], "other_size", a[2], a[3] - 1, a[4] - 1, ""), (a[0], "other_sum", *a[2:5], "0" * 64)]
    g = feed.Feed(seed=1, folder=None, listed=[a, *bad], window={"games": 400e6}, connections=4, decoders=1)
    g.fill("games", view["games"].ctypes.data, many["games"], patience=60.0)
    for _ in range(100):   # until each of them has been tried
        if g.stats()["games"]["lost"] >= 3:
            break
        time.sleep(0.1)
    s = g.stats()["games"]
    check("the good file goes on without them", s["lost"] >= 3 and s["given"] == many["games"] and s["broken"] == 0, f"{s['lost']:.0f} stretches lost, {s['given']:,.0f} records given")
    g.close()


def raises(what):
    try:
        what()
    except RuntimeError:
        return True
    return False


def main():
    global LIB
    root = sys.argv[1] if len(sys.argv) > 1 else "/tmp"
    folder = os.path.join(root, f"feed_test.{os.getpid()}")
    os.makedirs(folder)
    plain = [np.zeros(1501, np.uint8), np.zeros(64, np.uint8), np.array([2 ** 32 - 1], np.uint32), np.ones(1, np.float32)]
    try:
        part("1 the machine")
        machine(folder)
        LIB, tool = build(folder)
        one = LIB.feed_chances(*[x.ctypes.data for x in plain], 1)
        odds = {"games": feed.table(), "searched": one, "random": one}
        quiet = {"games": 0.8315}   # of the old runs, if part 3 cannot run
        data = None
        steps = [("2 chunks from the net", lambda: samples()), ("3 the same records as the old tool", lambda: equality(data, tool, folder, odds) if tool else quiet),
                 ("", lambda: answers(data["random"], one)), ("", lambda: behind(data["games"], odds["games"])),
                 ("4 speed of the decoder", lambda: speed(data, tool, folder, odds)), ("5 the held-out sets", lambda: held_out(odds["games"])), ("6 Hugging Face and the disk", site),
                 ("", net_speed), ("", lambda: disk_speed(folder)), ("7 as a trainer uses it", lambda: as_a_trainer(folder, quiet["games"]))]
        for name, step in steps:
            if name:
                part(name)
            try:
                got = step()
                if name.startswith("2"):
                    data = got
                elif name.startswith("3"):
                    quiet = got
            except Exception as e:   # the other parts are still worth their time
                check(name or step.__name__, False, f"{type(e).__name__}: {e}")
                import traceback
                traceback.print_exc()
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    print(flush=True)
    say(f"{len(PASSED)} checks passed, {len(FAILED)} failed{': ' + ', '.join(FAILED) if FAILED else ''}")
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
