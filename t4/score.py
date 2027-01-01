"""Lets Leela's network score positions that no public set holds, and puts them into the project's store, where the trainer finds them.

    python t4/score.py NAME [--minutes M] [--rows N]            one quiet move off Leela's games
    python t4/score.py NAME --own [--card K OF | --held] [--minutes M]   out of the engine's own test games
    python t4/score.py NAME --step [--card K OF | --held] [--minutes M]  one quiet move off those games
    python t4/score.py NAME --tree [--card K OF | --held] [--minutes M]  met by our engine's own search
    python t4/score.py NAME --still [--card K OF | --held] [--minutes M] of those the sharp ones, with the value of their best quiet move
    python t4/score.py --changed [--card K OF | --held] [--minutes M] [--parts N]    of those games, after a change that no move makes

FROM LEELA'S GAMES. A job takes stretches of 16 MB from random places of her games of all years. offpath.cpp picks one position of 64 there, makes a quiet move by chance and keeps what is
quiet behind it. leela.py gives each its value and the best answer. What a game's own label said is not used, so the older games are as good as the newer ones here, although their labels are
not. The held-out part of January 2026 is never read, see feed.py.

FROM OUR OWN GAMES, which our server has in public, one file for each test. own.cpp takes the positions of the kinds in which our network errs more than Stockfish's (kings on opposite wings, a
king without pawns before him, a pawn far ahead, locked pawns, all with more than twelve men), a part of the other middlegames and few of the rest, and one quiet move off a third of them. A
unit of work is a test's file or a part of a large one, and a job takes the first ones that the store does not have. Of several cards each has units of its own. --step makes a quiet move by chance
in six of ten positions of many more games, whatever their kind, and keeps what is quiet behind it and nothing else: our own form of the positions off Leela's games. What such positions teach grows with
their number and not with how often each is shown (run F2). Our engine finds the best answer to each such move in a short search, and the row carries it with the ply 9999, as xushawn's rows have it: so
the feeder also gets the position behind the answer, whose label costs nothing.

FROM OUR OWN SEARCHES. A network is asked about positions that no game would reach, so a part of what it learns has to come from inside a search. Up to now that part came out of Stockfish's
searches. Here our own engine, built from its public source, searches positions of our own games with main's network and names one of so many positions that it asks the network about.

WITHOUT THE CAPTURE. Two of five positions that a search asks the network about are sharp: the side to move can win something by one capture. What such a position is worth is of no use there, since the search
tries the captures itself. What it wants to know is what the mover has if it lets them be: the value of the best quiet move. So --still takes these positions, our engine finds that move in a short search,
and Leela says what the position behind it is worth. Half of them are decided whatever is played, and since such a row teaches next to nothing most of those are left out. This is ours, and until December 29, 2026 no network of ours had learned anything of such positions.

CHANGED BY CHANCE. In games everything hangs together: where a king stands, which pawns are left and who is ahead go with each other, so a network can not tell what each of them is worth. What helped it
most was one quiet move by chance, which takes one man out of that order. --changed goes further, see own_changed() in own.cpp: a man is gone, or one of each side (package gone), a king stands elsewhere
(king), another man does (man), the other side is to move (pass), or two or three quiet moves by chance have been made in a row (walk). Each part of a test's games gives one of these five, in turn.
--parts N stops at the first N parts, a fifth of them for each, about 250,000 rows a part.

Rows off her games go into the store as xushawn's t80-randmove has them: a binpack in which each row stands alone, 34 bytes with the ply 9998, Leela's value as the score and the move that she likes most.
Rows out of our own games and searches go into a file of our own format, the package NAME-luxpack. There they stand beside the games that they come from, with all that Leela says of them: won, drawn and
lost and her liking for every legal move, see luxpack/README.md. A row whose best move takes a man is no quiet position, the feeder leaves it out. Every file is a version of its package. Until December
28, 2026 the same rows went into a binpack as well, with 8100 and their kinds as the ply, see own.cpp. relux.py turns what is left of those into luxpack.
A job on Leela's games writes one about every forty minutes, one on our own a file for each unit. It begins no unit that it could not end in time, since the next job would have to begin that one
anew. Then its exit code is 4, and the next job may follow at once."""
import argparse
import bz2
import ctypes
import glob
import io
import json
import os
import queue
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import feed
import store

STRETCH, SHARE = 16 << 20, 1 / 64
CHUNK = (1 << 20) // 34   # rows in a chunk
BATCH, ROUND = 256, 2048    # rows for the network at a time, its fastest number on a T4, and on their way to the card
SAVE = 40 * 60
SERVER = "https://bench.luminexchess.com/api/pgns"
PART = 20 << 20   # bytes of a test's file in a unit
# tests with many games between recent versions, and the bytes of their files: the newest first, those at a real clock before the ones with a fixed number of nodes
TESTS = {1055: 36997120, 1014: 125501440, 943: 9195520, 878: 23572480, 742: 24268800, 595: 64860160, 592: 65474560, 594: 28764160, 575: 66007040, 574: 15861760, 573: 19015680,
         569: 41728000, 555: 28272640, 546: 28139520, 543: 27965440, 516: 38809600, 510: 60262400, 490: 28456960}
HELD = {1060: 3665920}   # no run trains on this test's positions, they go into a package of their own and say what a run has learned of the kind
CHANCES = (1.0, 0.35, 0.06, 0.33, 1.0, 1.0)   # that a position is chosen: a rare kind, another one with 13 to 23 men, any other, then that it gives a row with a quiet move made, and that it gives one
                                              # itself. The last one comes on top for 12 men and fewer
STEPS = (0.6, 0.6, 0.6, 1.0, 0.0, 0.35)       # half of our games' positions have 12 men and fewer, a third of those that our searches ask about
SKIP = 6                            # plies behind the opening that many games share
CHANGES = {   # packages of positions changed by chance, in own.cpp's order, and what their files say of them
    "gone": "a man but a king taken off by chance, half of the time one of each side", "king": "a king put on another square by chance, on one of his first two ranks as long as there are 13 men",
    "man": "another man put on another square by chance", "pass": "the other side to move", "walk": "two or three quiet moves made by chance, one after the other"}
CHANGE = (0.2, 0, 0, 0, 0, 0.35)    # the chance of a position to be changed, and what comes on top for 12 men and fewer

# tests out of whose games our engine's searches begin and quiet moves are made, in turn one that opened with two moves by chance and one with openings that people play, and the bytes of their files
ROOTS = {303: 50964480, 1055: 36997120, 290: 42987520, 595: 64860160, 196: 39864320, 592: 65474560, 156: 30330880, 575: 66007040, 291: 23367680, 510: 60262400, 191: 16875520,
         516: 38809600, 152: 20357120, 569: 41728000, 202: 13332480, 435: 38215680, 83: 39413760, 1014: 125501440, 65: 38563840, 594: 28764160, 45: 36239360, 555: 28272640, 54: 36761600,
         546: 28139520, 41: 18370560, 543: 27965440, 297: 17090560, 490: 28456960, 67: 14448640, 477: 29777920, 347: 14100480, 474: 29306880, 335: 13240320, 470: 28149760, 157: 12738560,
         455: 28344320, 286: 12410880, 448: 27719680, 85: 11612160, 742: 24268800, 294: 11520000, 441: 23316480, 128: 10885120, 422: 20039680, 293: 10752000, 715: 19701760, 47: 9328640,
         476: 19240960, 573: 19015680, 544: 16568320, 484: 16199680, 574: 15861760, 478: 15749120, 437: 14120960, 423: 13905920, 425: 13895680, 413: 12840960, 489: 12646400,
         551: 12328960, 589: 11878400}
ENGINE = "600db4625b5868929bf0db5a6da28acedb525094"   # in changcheng967/Luminex: main of January 1, 2027, with the option TreeRows
NETWORK = ("https://github.com/changcheng967/Luminex/releases/download/engine-archives/luminex_gen1024y_01q_i8.nnue", "56923e0db3e0cefc4847f9e89bee44fc9d08392598b997d9764466ca09c37037")   # main's
NODES, EACH, PLAYERS, SEEKERS = 300_000, 200, 3, 4    # a search's nodes, 60,000 until January 1, 2027, how many positions stand behind one that it names, engines at once, and those that seek the
                                                      # best quiet moves. Networks know single rows by heart and nothing of their neighbours, so a search may give many
ANSWER = 500                                          # nodes to find the best answer to a move made by chance
QUIET, DECIDED, OUT = 300, 200, 4                     # nodes to find a sharp position's best quiet move, the score from which on it is decided, and one of so many such stays. On December 29, 2026
                                                      # one look behind that move was 3 points of 100 under what small searches of Leela's found, with a mean square of 95 around it. 500 nodes gave
                                                      # 89, 2,000 gave 64, her own favourite quiet move 165, the best of her four 84 and that of all these moves 49. At 200 and more nine of ten
                                                      # were decided for her too
PROFILE = ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", "r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N2N2/PP2BPPP/R1BQ1RK1 w - - 0 9",
           "2r2rk1/1bqnbppp/pp1ppn2/8/2PNP3/1PN1BP2/P2QB1PP/2RR2K1 b - - 3 15", "8/5pk1/6p1/1R5p/r6P/5PP1/5K2/8 w - - 0 45", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1")   # searched for the engine's profile
ROOT, UNIT = (0.0024, 0.0008), 3 << 20                # the chances of a game's position to be searched, with 13 men and more and with fewer, and the bytes of a test's file in a unit

_LIB = None


def library():
    global _LIB
    if _LIB is None:
        lib = feed.built("own.cpp")   # which holds offpath.cpp and search.cpp too
        p, n, u = ctypes.c_void_p, ctypes.c_int64, ctypes.c_uint64
        lib.off_rows.restype, lib.off_rows.argtypes = n, [p, u, u, ctypes.c_uint32, p, p, p, n]
        lib.own_open.restype, lib.own_open.argtypes, lib.own_close.restype, lib.own_close.argtypes = p, [u, p, n], None, [p]
        lib.own_said.restype, lib.own_said.argtypes = None, [p, p, p, n, p, p, p, p, p]
        lib.own_write.restype, lib.own_write.argtypes = n, [p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
        lib.own_rows.restype, lib.own_rows.argtypes = n, [p, p, u, ctypes.c_int, p, p, p, n, p]
        lib.own_roots.restype, lib.own_roots.argtypes = n, [p, p, u, ctypes.c_int, p, n]
        lib.own_met.restype, lib.own_met.argtypes = n, [p, p, u, p, p, p, p, p, n, p]
        lib.own_sharp.restype, lib.own_sharp.argtypes = None, [p]
        lib.own_ask.restype, lib.own_ask.argtypes, lib.own_behind.restype, lib.own_behind.argtypes = n, [p, p, u, p, n], None, [p, p, p, n, p, p]
        lib.own_changed.restype, lib.own_changed.argtypes = n, [p, p, u, ctypes.c_int, ctypes.c_int, p, p, p, n, p]
        lib.own_lines.restype, lib.own_lines.argtypes = n, [p, n, p, n]
        lib.feed_pull.restype, lib.feed_pull.argtypes = n, [ctypes.c_char_p, u, u, p, n, p]
        lib.feed_error.restype = ctypes.c_char_p
        _LIB = lib
    return _LIB


def off(chunks, seed, share):
    """Rows, their legal moves and what the position before was worth to the side that is to move now, out of chunks with their headers. share: the part of the games' positions that gives a row"""
    lib = library()
    room = int(len(chunks) * share) + 1000   # a byte of games holds less than half a position
    rows, moves, before = np.empty((room, 34), np.uint8), np.empty((room, lib.off_most()), np.int16), np.empty(room, np.int16)
    n = lib.off_rows(chunks.ctypes.data, len(chunks), seed, int(share * 2 ** 32), rows.ctypes.data, moves.ctypes.data, before.ctypes.data, room)
    if n < 0:
        raise RuntimeError("a chunk of games is broken")
    return rows[:n], moves[:n], before[:n], np.full(n, -1, np.int16), None


def pull(f, k, room=STRETCH + (4 << 20)):
    """The chunks, with their headers, that begin in the k-th stretch of a file out of feed.files()"""
    out, info = np.empty(room, np.uint8), np.zeros(5, np.int64)
    n = library().feed_pull(feed.line(f).encode(), k * STRETCH, (k + 1) * STRETCH, out.ctypes.data, room, info.ctypes.data)
    if n < 0:
        raise RuntimeError(f"{f[1]}, stretch {k}: {library().feed_error().decode()}")
    return out[:n]


class Games:
    """Rows from random stretches of all games, made ahead by two threads"""

    def __init__(self, seed):
        listed = [f for f in feed.files(older=1e13) if f[0] == "games"]
        every = [(f, k) for f in listed for k in range(f[4] // STRETCH)]
        self.order = [every[i] for i in np.random.default_rng(seed).permutation(len(every))]
        print(f"[score] {len(listed)} files, {len(every):,} stretches", flush=True)
        self.seed, self.at, self.turn, self.ready, self.over = seed, 0, threading.Lock(), queue.Queue(4), False
        for _ in range(2):
            threading.Thread(target=self.work, daemon=True).start()

    def work(self):
        while not self.over:
            with self.turn:
                k, self.at = self.at, self.at + 1
            f, stretch = self.order[k]
            try:
                self.ready.put(off(pull(f, stretch), self.seed + k, SHARE))
            except RuntimeError as e:   # another stretch does as well
                print(f"[score] {str(e)[:200]}", flush=True)


def pgns(test, k=0, parts=1):
    """The texts of a test's games, or of the k-th part of them. The store keeps the file, so our server is asked for it once"""
    path = os.path.join(tempfile.gettempdir(), f"{test}.tar")
    if not os.path.exists(path):
        if test in [s for s, _ in store.steps("pgn")]:
            store.get("pgn", test, "games.tar", path)
        else:
            with urllib.request.urlopen(urllib.request.Request(f"{SERVER}/{test}/", headers={"User-Agent": "binpack-feed/1"}), timeout=300) as r, open(path + ".part", "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            os.replace(path + ".part", path)
            if store.TOKEN:
                store.put("pgn", test, "games.tar", path)
    with tarfile.open(path) as t:
        for i, m in enumerate(sorted((m for m in t if m.isfile()), key=lambda m: m.name)):
            if i % parts == k:
                b = t.extractfile(m).read()
                yield bz2.decompress(b) if b[:3] == b"BZh" else b


def places(moves, words):
    """Where the moves that an engine has named stand in the lists of legal ones, -1 for one that is not there. Castling is the king's way for the engine and his way onto the rook in the lists"""
    way = np.array([[ord(c) for c in w[:4]] for w in words], np.int64)
    go, to = way[:, 0] - 97 + 8 * (way[:, 1] - 49), way[:, 2] - 97 + 8 * (way[:, 3] - 49)
    same = ((moves & 0xFFF) == (go | to << 6)[:, None]) & ((moves >> 12 & 3) != 2)
    castled = (np.abs(to - go) == 2) & (go % 56 == 4)
    same |= castled[:, None] & (moves == (go | np.where(to > go, to + 1, to - 2) << 6 | 2 << 12)[:, None])
    return np.where(same.any(1), same.argmax(1), -1).astype(np.int16)


class Own:
    """Rows of our own games, each with the place of the best answer among its moves, or -1 where Leela shall name it, and what keeps their games for a luxpack file. Between two units come a unit's number
    and that"""

    kinds = 1, 2   # what a row on the line and one beside it are in a luxpack file, see told()

    def __init__(self, name, seed, card=(0, 1), tests=TESTS, part=PART, chances=CHANCES, most=None):
        self.name, self.chances, self.place = name, chances, threading.local()
        self.every = [(1000 * t + k, t, k, n) for t, size in tests.items() for n in (-(-size // part),) for k in range(n)][:most]
        mine = self.every[card[0]::card[1]]
        done = {x: {s for y in (x, x + "-luxpack") for s, _ in store.steps(y)} for x in {self.package(u[0]) for u in mine}}   # units of before December 29 are binpacks too
        self.units = [u for u in mine if u[0] not in done[self.package(u[0])]]
        self.seed, self.ready, self.over = seed, queue.Queue(8), False
        print(f"[score] {len(self.units)} units of {len(mine)} are left", flush=True)
        threading.Thread(target=self.work, daemon=True).start()

    def package(self, number):
        """Where a unit's files go"""
        return self.name

    def rows(self, h, text, number, *to):
        return library().own_rows(h, text, len(text), SKIP, *to)

    def open(self, number, chances):
        chance = np.minimum(np.array(chances) * 2.0 ** 32, 2.0 ** 32 - 1).astype(np.uint32)   # with a name, or Python frees it before it is read
        return library().own_open(self.seed + number, chance.ctypes.data, number // 1000)

    def player(self):
        """This thread's own engine"""
        if not hasattr(self.place, "player"):
            self.place.player = Player(*self.program)
        return self.place.player

    def answered(self, pool, rows, moves):
        """What our engine would answer in each row's position"""
        room = ctypes.create_string_buffer(100 * len(rows))
        size = library().own_lines(rows.ctypes.data, len(rows), room, len(room))
        return places(moves, list(pool.map(lambda fen: self.player().answer(fen), room.raw[:size].decode().splitlines())))

    def work(self):
        answers = self.chances is STEPS
        self.program = engine() if answers else None
        with ThreadPoolExecutor(PLAYERS) as pool:
            self.walk(pool if answers else None)
        self.ready.put(None)

    def walk(self, pool):
        for number, test, k, parts in self.units:
            h = self.open(number, self.chances)
            about = np.zeros(3, np.int64)
            for text in pgns(test, k, parts):
                room = len(text) // 12 + 1000   # a move and what the engine said of it take more
                rows, moves, before = np.empty((room, 34), np.uint8), np.empty((room, library().off_most()), np.int16), np.empty(room, np.int16)
                n = self.rows(h, text, number, rows.ctypes.data, moves.ctypes.data, before.ctypes.data, room, about.ctypes.data)
                for i in range(0, n, 8192):
                    r, m = rows[i:min(i + 8192, n)], moves[i:min(i + 8192, n)]
                    self.ready.put((r, m, before[i:min(i + 8192, n)], self.answered(pool, r, m) if pool else np.full(len(r), -1, np.int16), h))
            print(f"[score] test {test}, part {k + 1} of {parts}: {about[0]:,} games, {about[1]} broken, {about[2]:,} positions", flush=True)
            self.ready.put((number, h))


class Changed(Own):
    """Positions of our own games changed by chance, each unit in another way"""

    kinds = 4, 4

    def how(self, number):
        return next(i for i, u in enumerate(self.every) if u[0] == number) % len(CHANGES)

    def package(self, number):
        return list(CHANGES)[self.how(number)]

    def rows(self, h, text, number, *to):
        return library().own_changed(h, text, len(text), SKIP, self.how(number), *to)


def engine():
    """Our engine as a program and main's network, out of their public places"""
    import net
    folder = os.path.join(tempfile.gettempdir(), "engine")
    path, network = os.path.join(folder, "luminex"), net.fetch(folder, *NETWORK)
    if os.path.exists(path):
        return path, network
    with urllib.request.urlopen(f"https://codeload.github.com/changcheng967/Luminex/tar.gz/{ENGINE}", timeout=120) as r, tarfile.open(fileobj=io.BytesIO(r.read())) as t:
        t.extractall(folder, filter="data")
    t0, flags = time.time(), ["-O3", "-DNDEBUG", "-march=native", "-std=c++23", "-fno-exceptions", "-fno-rtti", "-fno-strict-aliasing", f'-DLUMINEX_DEFAULT_NET="{os.path.basename(network)}"']
    sources = glob.glob(os.path.join(folder, "*", "src", "*.cpp"))

    def build(out, compiler, *more):
        with ThreadPoolExecutor(4) as pool:
            for r in pool.map(lambda x: subprocess.run([compiler, *flags, *more, "-c", x, "-o", x + ".o"], capture_output=True, text=True), sources):
                if r.returncode:
                    raise RuntimeError(r.stderr[-3000:])
        subprocess.run([compiler, *more, *(x + ".o" for x in sources), "-o", out, "-pthread"], check=True)

    try:   # with a profile of searches like the scorer's own clang's program is a seventh faster than that of g++, and the card waits for it
        first, data, clang = path + ".first", os.path.join(folder, "profile"), ("clang++-23", "-flto=thin", "-fuse-ld=lld", "-fno-pie", "-no-pie", "-Qunused-arguments")
        build(first, *clang, f"-fprofile-instr-generate={data}.%m.raw")
        p = Player(first, network)
        for fen in PROFILE:
            for line in p.met(fen, 20_000, 100):
                p.answer(line.split(" moves")[0], QUIET)
        p.p.communicate("quit\n", timeout=60)
        subprocess.run(["llvm-profdata-23", "merge", "-o", data, *glob.glob(data + ".*.raw")], check=True)
        build(path + ".new", *clang, f"-fprofile-instr-use={data}")
    except (OSError, RuntimeError, subprocess.SubprocessError) as e:
        print(f"[score] no clang here, or not all of it, so g++ builds the engine: {type(e).__name__} {str(e)[-200:]}", flush=True)
        build(path + ".new", "g++")
    os.replace(path + ".new", path)
    print(f"[score] the engine is built in {time.time() - t0:.0f} s", flush=True)
    return path, network


class Player:
    """One engine that searches a position after the other"""

    def __init__(self, path, network):
        self.p = subprocess.Popen([path], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self.ask(f"setoption name Hash value 16\nsetoption name NNUEFile value {network}\nisready", "readyok")

    def ask(self, text, last):
        """The positions that it names before a line that begins with `last`, and that line. The last score of a search stays in `said`"""
        self.p.stdin.write(text + "\n")
        self.p.stdin.flush()
        met = []
        for line in self.p.stdout:
            if line.startswith("row "):
                met.append(line[4:])
            elif " score " in line:
                self.said = line
            elif line.startswith(last):
                return met, line
        raise RuntimeError("the engine has ended")

    def met(self, fen, nodes, each):
        return self.ask(f"setoption name TreeRows value {each}\nposition fen {fen}\ngo nodes {nodes}", "bestmove")[0]

    def answer(self, fen, nodes=ANSWER, among=""):
        """Its best move, or the best one of some"""
        return self.ask(f"position fen {fen}\ngo nodes {nodes}" + (f" searchmoves {among}" if among else ""), "bestmove")[1].split()[1]

    def worth(self):
        """The score of its last search in centipawns, a mate as a very large one"""
        kind, x = self.said.split(" score ")[1].split()[:2]
        return int(x) if kind == "cp" else 10000 if int(x) > 0 else -10000


class Tree(Own):
    """Rows of positions that our own searches have met"""

    kinds, nodes, each = (3, 3), NODES, EACH

    def sought(self, pool, h, text):
        """A list with a move for each line of the text, None for one that is left out, or None when all are taken and Leela names the moves"""

    def work(self):
        self.program = engine()
        with ThreadPoolExecutor(PLAYERS) as pool, ThreadPoolExecutor(SEEKERS) as quick:
            for number, test, k, parts in self.units:
                h, about, roots, t0 = self.open(number, (*ROOT, 0, 0, 0, 1)), np.zeros(3, np.int64), [], time.time()
                for text in pgns(test, k, parts):
                    room = ctypes.create_string_buffer(len(text))
                    size = library().own_roots(h, text, len(text), SKIP, room, len(text))
                    roots += room.raw[:size].decode().splitlines()
                wait, given = [], 0
                for i, met in enumerate(pool.map(lambda fen: self.player().met(fen, self.nodes, self.each), roots), 1):
                    wait += [f"root {roots[i - 1]}\n", *met]
                    if len(wait) > 20000 or i == len(roots):
                        text = "".join(wait).encode()
                        rows, moves, before = np.empty((len(wait), 34), np.uint8), np.empty((len(wait), library().off_most()), np.int16), np.empty(len(wait), np.int16)
                        best, of = self.sought(quick, h, text), np.empty(len(wait), np.int32)
                        take = np.array([b is not None for b in best], np.uint8) if best else None
                        n = library().own_met(h, text, len(text), take.ctypes.data if best else None, rows.ctypes.data, moves.ctypes.data, before.ctypes.data, of.ctypes.data, len(wait), about.ctypes.data)
                        self.ready.put((rows[:n], moves[:n], before[:n], places(moves[:n], [best[k] for k in of[:n]]) if best and n else np.full(n, -1, np.int16), h))
                        wait, given = [], given + n
                print(f"[score] test {test}, part {k + 1} of {parts}: {len(roots):,} searches met {about[0]:,} positions, {about[1]} unreadable, {given:,} of the wanted kind and new, {about[2]:,} came another way than was said, {time.time() - t0:.0f} s", flush=True)
                self.ready.put((number, h))
        self.ready.put(None)


class Sharp(Tree):
    """Those of them where something can be won by one capture. No network learns from such rows, but every network is asked about them"""

    kinds = 5, 5

    def open(self, number, chances):
        h = super().open(number, chances)
        library().own_sharp(h)
        return h


class Still(Sharp):
    """The same with their best quiet move, which our engine finds in a short search"""

    kinds, nodes, each = (6, 6), 20_000, 30

    def sought(self, pool, h, text):
        room = ctypes.create_string_buffer(800 * text.count(b"\n"))
        size = library().own_ask(h, text, len(text), room, len(room))
        return list(pool.map(self.quiet, room.raw[:size].decode().splitlines()))

    def quiet(self, line):
        fen, _, calm = line.partition(" moves ")
        if not calm:
            return None
        p = self.player()
        move = p.answer(fen, QUIET, calm)
        return move if abs(p.worth()) < DECIDED or zlib.crc32(fen.encode()) % OUT == 0 else None


def without_captures(judge, rows, moves, found):
    """For sharp positions: won less lost and drawn after the quiet move that our engine has found, for the side that makes it, the move's place and no shares"""
    import torch
    if (found < 0).any():
        raise RuntimeError("a row without its quiet move")
    behind, known = np.empty((len(rows), 34), np.uint8), np.empty(len(rows), np.float32)
    library().own_behind(rows.ctypes.data, moves.ctypes.data, found.ctypes.data, len(rows), behind.ctypes.data, known.ctypes.data)
    q, d, _ = judge(torch.from_numpy(behind).cuda())
    known = torch.from_numpy(known).cuda()
    over = known < 5   # a mate or a stalemate
    return torch.where(over, known, -q.float()), torch.where(over, (known == 0).float(), d.float()), torch.from_numpy(found).cuda().long(), torch.zeros(moves.shape, dtype=torch.uint8, device="cuda")


def finished(rows, moves, q, best, answer):
    """The rows, on the card, with Leela's value and move in the words of the format. answer: the move's place where our engine has looked for it, else -1"""
    import torch

    import leela
    cp = leela.centipawns(q).round().clamp(-30000, 30000).int()
    sought = answer >= 0
    best = torch.where(sought, answer, best)
    rows[sought, 28], rows[sought, 29] = 9999 >> 8, 9999 & 255
    word = torch.where(cp < 0, -2 * cp - 1, 2 * cp)
    m = moves.gather(1, best[:, None])[:, 0].int()
    kind = m >> 12
    way = kind << 14 | (m & 63) << 8 | (m >> 6 & 63) << 2
    for at, x in ((24, way), (26, word)):
        rows[:, at], rows[:, at + 1] = (x >> 8 & 255).byte(), (x & 255).byte()
    return rows


def told(name, number, parts):
    """What a luxpack file says of itself"""
    return json.dumps({
        "format": "luxpack, see https://github.com/changcheng967/Luminex-NNUE",
        "made by": "Luminex, https://github.com/changcheng967/Luminex, score.py",
        "teacher": "one look of BT4-1024x15x32h-swa-6147500, a network of the Leela Chess Zero project, in 16-bit floating point, the position alone without the moves before it",
        "licence": "ODbL 1.0, as the teacher's network and data",
        "rows": {"1": "a position of the game, quiet: no check, and nothing to win by one capture or promotion", "2": "quiet, behind one quiet move made by chance off the game",
                 "3": "quiet, one of so many that a search of Luminex asked its network about",
                 **({"4": "quiet, a position of the game after a change by chance: " + CHANGES[name]} if name in CHANGES else {}),
                 **({"5": "sharp, one of so many that a search of Luminex asked its network about: no check, and something to win by one capture or promotion"} if name.startswith("sharp") else {}),
                 **({"6": f"the same kind of sharp position with what it is worth without the capture: found and best are the quiet move that Luminex liked most in a search of {QUIET} nodes, the value is the teacher's of the position behind it, for the side that makes the move. No shares. Of those with a score of {DECIDED} and more there one in {OUT}"}
                    if name.startswith("still") else {})},
        "source": "the number of a test of ours, its games are at https://bench.luminexchess.com/api/pgns/NUMBER/. number: the game's place in this part of them, for rows of kind 3 that of the position",
        "package": name, "part": f"{number % 1000 + 1} of {parts} of test {number // 1000}", "made": time.strftime("%Y-%m-%d", time.gmtime())})


class File:
    """A binpack that grows by whole chunks"""

    def __init__(self):
        self.folder = tempfile.mkdtemp()
        self.path = os.path.join(self.folder, "rows.binpack")
        self.f, self.rows, self.wait, self.begun = open(self.path, "wb"), 0, [], time.time()

    def add(self, rows, last=False):
        self.wait.append(rows)
        have = np.concatenate(self.wait)
        n = len(have) if last else len(have) // CHUNK * CHUNK
        for at in range(0, n, CHUNK):
            part = have[at:min(at + CHUNK, n)]
            self.f.write(b"BINP" + (34 * len(part)).to_bytes(4, "little") + part.tobytes())
        self.rows += n
        self.wait = [have[n:]]

    def close(self):
        self.add(np.empty((0, 34), np.uint8), last=True)
        self.f.close()


def main():
    import torch

    import leela
    a = argparse.ArgumentParser()
    a.add_argument("name", nargs="?", default="changed")
    a.add_argument("--own", action="store_true")
    a.add_argument("--step", action="store_true")
    a.add_argument("--tree", action="store_true")
    a.add_argument("--sharp", action="store_true")
    a.add_argument("--still", action="store_true")
    a.add_argument("--changed", action="store_true")
    a.add_argument("--card", type=int, nargs=2, default=(0, 1))
    a.add_argument("--held", action="store_true")
    a.add_argument("--minutes", type=float, default=168)
    a.add_argument("--rows", type=int, default=10 ** 12)
    a.add_argument("--parts", type=int)
    a = a.parse_args()
    until, job = store.began() + 60 * a.minutes, int(os.environ.get("CI_JOB_ID", 0))
    ours = a.own or a.step or a.tree or a.sharp or a.still or a.changed
    if ours:   # what the last unit needs lies behind the time at which the others stop
        until += 60 * 8
    source = (Changed(a.name, job, a.card, HELD if a.held else ROOTS, 3 * UNIT, CHANGE, a.parts) if a.changed else (Still if a.still else Sharp if a.sharp else Tree)(a.name, job, a.card, HELD if a.held else ROOTS, UNIT) if a.tree or a.sharp or a.still else Own(a.name, job, a.card, HELD if a.held else ROOTS, 3 * UNIT, STEPS) if a.step else
              Own(a.name, job, a.card, HELD if a.held else TESTS) if a.own else Games(job))
    if ours and not source.units:
        return
    judge = leela.Judge(leela.fetch(tempfile.gettempdir()), batch=BATCH)
    out, part, done, t0, change, wait = File(), 0, 0, None, 0.0, []
    begun, longest, late, saver, saving = time.time(), 0.0, False, ThreadPoolExecutor(1), None

    def save(out, number, tale, whole):
        """A unit's two files, while the card goes on with the next one"""
        name = source.package(number)
        path, parts = os.path.join(out.folder, "rows.luxpack"), next(u[3] for u in source.units if u[0] == number)
        written = library().own_write(tale, path.encode(), told(name, number, parts).encode(), *source.kinds) if out.rows and whole else 0
        if written == out.rows > 0:
            print(f"[score] {written:,} rows in {os.path.getsize(path) / written:.2f} bytes each, {os.path.getsize(out.path) / written:.2f} as a binpack", flush=True)
            store.put(f"{name}-luxpack", number, "rows.luxpack", path)
        elif out.rows:   # better in a binpack than not at all
            store.put(name, number, "rows.binpack", out.path)
            print(f"[score] no luxpack file: {written:,} of {out.rows:,} rows, {library().feed_error().decode()[:200]}", flush=True)
        library().own_close(tale)
        shutil.rmtree(out.folder)

    while time.time() < until and done < a.rows and not late:
        got = source.ready.get(timeout=900)
        if got is None:
            break
        over = isinstance(got[0], int)   # a unit of our own games
        wait += [] if over else [got]
        have = sum(len(w[0]) for w in wait)
        n = min(have if over else have // ROUND * ROUND, a.rows - done)   # the network takes whole batches alone, so the rest waits for more
        if n:
            tale = wait[0][4]   # all that waits is of one unit
            rows, moves, before, answer = (np.concatenate(x) for x in list(zip(*wait))[:4])
            wait = [(rows[n:], moves[n:], before[n:], answer[n:], tale)]
            r, m, a1 = (torch.from_numpy(x[:n]).pin_memory().cuda(non_blocking=True) for x in (rows, moves, answer))
            levels = torch.empty(m.shape, dtype=torch.uint8, device="cuda") if tale else None
            q, d, best, levels = without_captures(judge, rows[:n], moves[:n], answer[:n]) if a.still else (*judge(r, m, levels), levels)
            if tale:
                q1, d1, b1, l1 = q.float().cpu().numpy(), d.float().cpu().numpy(), best.short().cpu().numpy(), levels.cpu().numpy()
                library().own_said(tale, rows.ctypes.data, moves.ctypes.data, n, q1.ctypes.data, d1.ctypes.data, b1.ctypes.data, l1.ctypes.data, answer.ctypes.data)
            out.add(finished(r, m, q, best, a1.long()).cpu().numpy())
            if t0 is None:   # the first pass builds the kernels
                t0, done0 = time.time(), done + n
            done += n
            old = torch.from_numpy(before[:n].astype(np.float32)).cuda()
            change += float((torch.sigmoid(leela.centipawns(q) / 400) - torch.sigmoid(old / 400)).sum())
        if over:
            (number, tale), wait = got, []
            out.close()
            if saving:
                saving.result()   # what went wrong there ends the job here
            saving, out = saver.submit(save, out, number, tale, have == n), File()
            begun, longest = time.time(), max(longest, time.time() - begun)
            late = begun + 1.1 * longest > until
        if not ours and time.time() - out.begun > SAVE:
            part += 1
            out.close()
            store.put(a.name, 100 * job + part, "rows.binpack", out.path)
            out = File()
        if done // 1_000_000 != (done - n) // 1_000_000 or done >= a.rows:
            print(f"[score] {done:,} rows, {(done - done0) / max(1e-9, time.time() - t0):,.0f} a second" + ("" if ours else f", a move costs {change / done:.4f} of expected score in the mean"), flush=True)
    source.over = True
    out.close()
    if out.rows and not ours:   # a unit that is not over begins anew in another job
        store.put(a.name, 100 * job + part + 1, "rows.binpack", out.path)
    if saving:
        saving.result()
    print(f"[score] OVER: {done:,} rows" + (f", no time for another unit of {longest / 60:.0f} minutes" if late else ""), flush=True)
    sys.stdout.flush()
    os._exit(4 if late else 0)   # the threads may stand in a download


if __name__ == "__main__":
    sys.exit(main())
