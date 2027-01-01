"""Training positions for the T4's trainer: fresh, shuffled records of 32 bytes in the caller's memory, streamed from Hugging Face by feed.cpp.

    feed = Feed(seed=step)                              begins at once, on threads that know nothing of Python
    feed.fill("games", buffer.data_ptr(), len(buffer))  returns when the buffer is full. It waits without the GIL, so call it from a thread
    feed.factor("games", rows, batch)                   by what a record's own weight is multiplied in the loss
    print(feed)                                         what came, what stayed and what was waited for
    feed.close()

Nine kinds of records, quiet positions alone (the best move takes nothing and the side to move is not in check), none that its maker marks
as one to skip:
    games   Leela's games of 17 months, thinned by a table of chances. Bytes 28 to 31 hold 1 over the chance as a float
    sfm     positions from inside Stockfish's search with Leela's values, 13 men and more
    sfe     the same with 12 men and fewer
    rm      positions one random move off Leela's games
    rr      the positions behind the best answer to that move, from the side that made the mistake
    ex      positions of the sets in MORE that a run asks for
    sh      positions of our own searches in which something can be won at once, each with the value of its best quiet move, see score.py --still
    sb      the positions behind these moves, which are what Leela has looked at
    ea      the positions behind the move that Leela likes most in those of `ex` that stand in our own format, with her value of the one before and the sign turned
The last eight have the weight 1.0 there, where binpack2lcr.cpp writes a hash that nobody needs any more, and bits 3 to 5 of byte 26 stay
clear, because nobody knows the result of a game that was not played. All other bytes are what binpack2lcr.cpp writes.

WHAT IS NEVER READ: the last 36 MiB of January 2026 (its last 32 MiB, from the start of a chunk on, are the held-out set DISJOINT) and file 000
of the searched positions (the held-out set TREE lies in it).

THE WINDOW. The files have 1,090 GB, a job's disk has 33. So a file on the disk holds 20 GB of them at any time: 9 of the games, 6 of the
searched positions and all 5 of those after a random move. They come in stretches of 32 MB from random places of all files, so all months are
there at any time. The window fills at full speed in the first minutes, then new chunks of 1 MB come at `rate` and take the place of those that
were read most often. A chunk is read a second time only after a ring's worth of other records, and then it is thinned with new draws. Every
stretch is fetched once before any comes a second time. Another seed gives another order.
A megabyte of games gives about 105,000 records. The other files are rows of single positions of 34 bytes, a megabyte of them gives about
16,300 sfm and 14,500 sfe, or 30,800 rm.

HOW MUCH TO ASK FOR. About as many records as are drawn from a ring, so that each is drawn once. More costs processor time and brings chunks back
sooner. If draws from a ring are random and new records fall on random places, one record of two is written over before anybody has drawn it,
if they fall on the oldest places one of three, and none if the places are drawn once each in a random order and those that were drawn are filled anew.
The order in a buffer needs no more care: a chunk's records stand in random order and 64 chunks are dealt at once, so the forty positions that
a game has left are spread over millions of others.

THE WEIGHTS. The former trainer gave sfm 0.02, sfe 0.01 and rm 0.045 of the weight and the games the rest, counted over all positions read, and
then gave captures and checks no weight in the loss. Those are 17 percent of the games' positions and none of the other three kinds. So what
counted in the loss were 2.4, 1.2 and 5.3 percent and 91.1 for the games. factor() keeps exactly that.

HUGGING FACE. No login. It allows 3,000 questions for an address in five minutes, we ask once an hour and file. Its data come from a CDN that takes
range requests, six connections at most. Since November 2026 its documents speak of an allowance for bytes too, without a number for clients
without a login, so `rate` holds the feeder down after its first minutes: 11 MB a second are 140 GB in a job of three hours. A request that
fails is repeated after 1, 2, 4 seconds and so on. A file that cannot be had is left alone for a while, with a message, and the others go on.
The data are the Leela Chess Zero project's and its community's, relabelled by xushawn, under the Open Database License."""
import atexit
import ctypes
import json
import os
import re
import shutil
import ssl  # noqa: F401  Python's own OpenSSL has to be in the process before curl brings the system's
import subprocess
import tempfile
import urllib.request

import numpy as np

import store

HERE = os.path.dirname(os.path.abspath(__file__))
SITE = "https://huggingface.co"
KINDS = ("games", "sfm", "sfe", "rm", "rr", "ex", "sh", "sb", "ea")
SOURCES = ("games", "searched", "random", "extra", "sharp")
SOURCE = {"games": "games", "sfm": "searched", "sfe": "searched", "rm": "random", "rr": "random", "ex": "extra", "sh": "sharp", "sb": "sharp", "ea": "extra"}
WEIGHT = {"sfm": 0.02, "sfe": 0.01, "rm": 0.045}                              # shares of the weight before captures and checks fall out, the games have the rest
CHUNK = {"games": 105_000, "sfm": 16_300, "sfe": 14_500, "rm": 30_800, "rr": 15_000, "ex": 30_800, "sh": 60_000, "sb": 30_000, "ea": 30_800}   # about how many records a chunk gives

WINDOW = {"games": 9.0e9, "searched": 6.0e9, "random": 5.4e9, "extra": 0.0, "sharp": 0.0}    # bytes on the disk. All files after a random move fit
RATE = {"games": 8e6, "searched": 3e6, "random": 0.0, "extra": 0.0, "sharp": 0.0}            # bytes a second once the window has been filled
MEMORY = {"games": 3.0e9, "searched": 1.5e9, "random": 1.0e9, "extra": 0.5e9, "sharp": 0.5e9}  # the same without a disk
RING = {"games": 100e6, "sfm": 20e6, "sfe": 20e6, "rm": 20e6, "rr": 10e6, "ex": 10e6, "sh": 10e6, "sb": 10e6, "ea": 10e6}      # records on the card, see THE WINDOW

# bytes of the files, December 2026. A file that has another size by now is left out, with a message
T91 = {"2025-11": 3906715062, "2025-12": 7666258506, "2026-01": 5051528565, "2026-02": 2439059849, "2026-03": 1316671715, "2026-04": 1119953825,
       "2026-05": 1571867246, "2026-06": 1446321586, "2026-07": 1526376947, "2026-08": 432909354, "2026-10": 334927808}
T91_SEARCH = {"2025-11": 3402787754, "2025-12": 6599604651, "2026-02": 2078105095, "2026-03": 1124221385, "2026-04": 957284675, "2026-05": 1342524564, "2026-06": 1235123802,
              "2026-07": 1304037582, "2026-08": 369760003, "2026-10": 286341852}   # the same games with the value that Leela's own search gave to the best move
T80 = {"2024-01": 9253615038, "2024-02": 8325815095, "2024-03": 10555979821, "2024-04": 14818926227, "2024-05": 10646987310, "2024-06": 9516044713}
MORE = {   # further sets of positions with Leela's values, each position a row of its own: about 40, 21 and 20 million
    "siblings": (("sibling-groups-bt4", "sibling-groups-3cand-quiet.0.binpack", 1358376498),),   # after one of the three best quiet moves
    "candidates": (("nnue-candidate-data", "parents/one-random-move-ltc-and-tree-parents.binpack", 252629380), ("nnue-candidate-data", "parents/random-move-then-best-reply.binpack", 127402714),
                   ("nnue-candidate-data", "games/two-random-moves-bt4.binpack", 127042858), ("nnue-candidate-data", "moves/rank2-5-quiet-move.binpack", 117212968),
                   ("nnue-candidate-data", "parents/old-game-rows-depth6-filtered.binpack", 113288964)),
    "late": tuple(("sf-searchtree-moveidx", f"sf-searchtree-moveidx-n200k.{k:03d}.relabel-BT4-tf13tune.binpack", size)   # inside a search after a late move or a bad capture, see unwanted() in feed.cpp
                  for k, size in enumerate((222125854, 251638154, 251856630, 255542560, 224407568, 249352310, 254444802, 253950918)))}
OLDER = {   # Leela's games of older years. Their labels were made without the right moves before the position, a tenth of them is clearly off, so they are for the first part of a long run alone
    "vondele/linrock_relabel_1": (("test60-2021-11-nov-12tb7p.min-v2", 3424624984), ("test60-2021-12-dec-12tb7p.min-v2", 3214349890), ("test77-2021-12-dec-16tb7p.v6-dd.min", 18385327867),
                                  ("test78-2022-01-to-05-jantomay-16tb7p.v6-dd.min", 21492671398), ("test78-2022-06-to-09-juntosep-16tb7p.v6-dd.min", 10632973051),
                                  ("test79-2022-04-apr-16tb7p.v6-dd.min", 8475816547), ("test79-2022-05-may-16tb7p.v6-dd.min", 6518121179), ("test80-2022-06-jun-16tb7p.v6-dd.min", 12873163930),
                                  ("test80-2022-07-jul-16tb7p.v6-dd.min", 13728281953), ("test80-2022-08-aug-16tb7p.v6-dd.min", 10942344039), ("test80-2022-09-sep-16tb7p.v6-dd.min", 11939821863),
                                  ("test80-2022-10-oct-16tb7p.v6-dd", 69105297401), ("test80-2022-11-nov-16tb7p.v6-dd.min", 13280433826)),
    "vondele/linrock_relabel_2": (("test80-2023-01-jan-16tb7p.v6-sk20.min", 12698871197), ("test80-2023-02-feb-16tb7p.v6-dd.min", 10359292788), ("test80-2023-03-mar-2tb7p.v6-sk16.min", 14732039950),
                                  ("test80-2023-04-apr-2tb7p.v6-sk16.min", 15079776962), ("test80-2023-05-may-2tb7p.v6.min", 15274946491), ("test80-2023-06-jun-2tb7p.min-v2.v6", 17983836266),
                                  ("test80-2023-07-jul-2tb7p.min-v2.v6", 16521032727), ("test80-2023-08-aug-2tb7p.v6.min", 7294509271), ("test80-2023-09-sep-2tb7p.min-v2.v6", 8627821314),
                                  ("test80-2023-10-oct-2tb7p.min-v2.v6", 7981817319), ("test80-2023-11-nov-2tb7p.min-v2.v6", 7214046403), ("test80-2023-12-dec-2tb7p.min-v2.v6", 7987875858)),
    "vondele/from_kaggle_1_relabel": tuple((f"leela96-filt-v2.min.split_{k}", size) for k, size in enumerate((19550050458, 19548579082, 19549769139, 19549070571, 19548894060)))}
STORED = {"off": "random", "step": "random", "own": "extra", "tree": "extra",   # packages in the project's own store that score.py makes, and the source that they join
          "gone": "extra", "king": "extra", "man": "extra", "pass": "extra", "walk": "extra",   # our own games' positions changed by chance
          "step-luxpack": "random", "own-luxpack": "extra", "tree-luxpack": "extra", "gone-luxpack": "extra", "king-luxpack": "extra", "man-luxpack": "extra", "pass-luxpack": "extra",
          "walk-luxpack": "extra", "still-luxpack": "sharp",                     # the same rows in our own format
          "away50": "games", "away100": "games"}                               # the games of seven months with other values, made by twins.py
DATASET, FOLDERS = "changcheng967/luminex-training-data", {"own-steps": "random"}   # our public dataset, and the source that a folder's luxpack files join. Those alone that a notebook has written,
                                                                                    # NUMBER-PASS.luxpack: the others are the store's
RANDOM = (615448796, 614437942, 615293076, 615135384, 639619588, 639658450, 639959418, 663480334)
SEARCHED = [int(x) for x in """
4206226852 4213514622 4218994274 4211848082 4175653984 4173622096 4216034178 4233816860 4219857772 4181462456 4582804784 4241728228 4200919256
4195911432 4203602594 706410686 4141842270 4212053516 4225435038 4216143090 1054532308 4191371864 4207309458 4199396204 4202268954 4186216998
4198980272 4211093700 4201406840 4214338696 4205825870 4181959368 4201339572 4211654936 4202011212 4212320502 4231237790 4185916372 4229918148
4192206066 4195602012 4196054460 4199565138 4190855924 4226468348 4206028120 4247523390 4208477138 4187004696 4212735780 4187417296 4226103864
4238995946 4213145214 4196486304 4219381458 4185742860 4156943372 4210047530 4214181750 4185459588 4222820180 4201069242 4239375034 4184371774
4228403244 4251402654 4208057462 4166789246 4251420776 4226462618 4205655104 4175194236 4223869330 4184104094 4199498520 4218117338 4204605132
4178212682 4203565498 4211745554 4220881688 4214948764 4207965714 4205895560 4186653854 4195321276 4210947856 4189427722 4226526452 4219526930
4182995792 4204037734 4203143732 4219378238 4219896020 4190963090 4154863676 4220224870 4235002624 4163487848 4186415302 4238630022 4221116350
4238364746 4178727168 4210841850 4228807954 4205619622 4190342614 4245179016 4223929016 4178341278 4203672734 4201042752 4169930882 4215687476
4214969638 4213438244 4218240962 4219520246 4195135092 4220738500 4227396664 4200517494 4179397520 4218783584 4215071000 4208391534 4547922550
4214978316 4210941318 4172545492 4217874776 4194631810 4184049858 4163962276 4225785728 4180367092 4203376580 4228172000 4175327742 4202988232
4242889282 4207688926 4210198660 4198538662 4180220674 4174394612 4173409002 4185847198 4208241228 4199190006 4170086956 4220584870 4218973246
4223919370 4244910322 4207384878 4196310568 4213056296 4178013430 4191494674 4179962534 4188169090 4200113686 4158105436 4184075384 4201374988
4226430390 4191487426 4242477252 4196473212 4200188908 4201213892 4207156152 4236176410 4251029816 4224915916 4221006532 4186633286 4176464564
4173968966 4199205324 4209198386 4224873828 4240039986 4176757778 4183373930 4203208510 4245593278 4210810496 4228260092 4227029218 4188267234
4230004142 4220516960 4250307562 4220344400 4171793502 4203738258 4202991714 4215216114 4196741782 4248423966 4218586182 4190626950 4228153106
4168571322 4199068586 4243324288 4242463282 4200246564 4260824540 4187198304 4183702652 4224263416 4212326198 4220874690 4216756362 4188357518
4222453850 4219968000 4202256240 4217703748 4217844992 4208998042 4206283332 4221949024 4178098744 4189861656 4198055258 4205157480 4219817828
4196383538 4203273268 4224081944 3853436994""".split()]   # files 001 to 238

MONTHS = "jan feb mar apr may jun jul aug sep oct nov dec".split()
JANUARY, KEPT_BACK = "2026-01", 36 << 20
JANUARY_SUM = "d545ec7511a7c17b546572d00dcdc435cba21f71c37b8451144fb99cb1f36e80"   # where the held-out part begins is known for this very file alone

# The chance of a quiet position of Leela's games to stay, by the size of its label (a line of edges, then a line for each band) and by the number of
# men (a line of edges, then a column for each band). Table games3 of 2026-12-24: the chance follows the size of the error that a network of ours made
# on such positions, about 1 of 3 positions stay. Drawing by what a position still teaches: Katharopoulos and Fleuret 2018
GAMES3 = """
25 50 100 150 200 300 400 600 800 1000 1200 1499
6 9 13 18 22 26 30
0.2167 0.2419 0.3198 0.3386 0.3199 0.3014 0.1877 0.0800
0.0994 0.5860 0.4935 0.4360 0.4021 0.3181 0.2203 0.0800
0.1825 0.6529 0.5069 0.5249 0.4371 0.3663 0.2230 0.0864
0.2462 0.5610 0.5415 0.5565 0.4654 0.4313 0.2967 0.1190
0.1739 0.5299 0.5530 0.5942 0.5689 0.5524 0.3582 0.1690
0.2804 0.4976 0.5706 0.6187 0.7400 0.6405 0.5384 0.2977
0.2754 0.5681 0.7111 0.8022 0.9178 0.9007 0.7267 0.4501
0.3944 0.7830 1.0000 1.0000 1.0000 1.0000 1.0000 0.8259
0.5211 1.0000 1.0000 1.0000 1.0000 1.0000 1.0000 0.9990
0.8901 1.0000 1.0000 1.0000 1.0000 1.0000 1.0000 1.0000
0.7469 1.0000 1.0000 1.0000 1.0000 1.0000 1.0000 0.6667
0.7930 1.0000 1.0000 1.0000 1.0000 1.0000 1.0000 0.8460
0.1599 0.6472 0.9395 1.0000 1.0000 1.0000 1.0000 0.6405
"""


def folder(name, site=SITE):
    """[(path, bytes)] of a folder of our dataset"""
    out, url = [], f"{site}/api/datasets/{DATASET}/tree/main/{name}?limit=1000"
    while url:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "binpack-feed/1"}), timeout=60) as r:
            out += [(x["path"], x["size"]) for x in json.load(r) if re.search(r"/\d+-\d+\.luxpack$", x["path"])]
            url = next((x.split(";")[0].strip(" <>") for x in (r.headers.get("Link") or "").split(",") if 'rel="next"' in x), None)
    return sorted(out)


def files(site=SITE, more=(), older=0, seed=0, t91=None, random=None):
    """Every file that may be read: source, name, address, bytes, bytes from its start on that may be read, sum (empty when it does not matter). more: names in MORE, STORED or FOLDERS, "step-luxpack:extra" for one that joins another source than its own. older: bytes of
    the files in OLDER that join the games, or a little more, others for another seed. t91: "bt4" or "search" for the games of test91 alone, without January, under those labels, a list of months
    for these alone, or a package of STORED that takes the place of all games. random: so many of the files in RANDOM alone"""
    out = []
    months, more = t91 if isinstance(t91, list) else T91, [*more, *([t91] if isinstance(t91, str) and t91 in STORED else [])]

    def add(source, name, dataset, path, size, end=None, sha256=""):
        out.append((source, name, f"{site}/datasets/{dataset}/resolve/main/{path}", size, size if end is None else end, sha256))

    for ym, size in T91_SEARCH.items() if t91 == "search" else ():
        add("games", f"t91_{ym}", "xushawn/t91-lgs", f"binpacks/base/test91-{ym}-{MONTHS[int(ym[5:]) - 1]}.base.binpack", size)
    for ym, size in T91.items() if isinstance(t91, list) or t91 in (None, "bt4") else ():
        if t91 and ym == JANUARY or ym not in months:
            continue
        month = f"{ym}-{MONTHS[int(ym[5:]) - 1]}"
        held = {"end": size - KEPT_BACK, "sha256": JANUARY_SUM} if ym == JANUARY else {}
        add("games", f"t91_{ym}", "xushawn/t91-lgs", f"binpacks/v6-bt4/test91-{month}-150gb6p.v6.relabel-BT4-tf13tune-histfix.binpack", size, **held)
    for ym, size in T80.items() if not t91 else ():
        month = f"{ym}-{MONTHS[int(ym[5:]) - 1]}"
        add("games", f"t80_{ym}", "xushawn/test80-bt4-relabel", f"test80-{month}-2tb7p.min-v2.v6.relabel-BT4-tf13tune-histfix.binpack", size)
    for k, size in enumerate(SEARCHED, 1):   # from 1 on, file 000 is not to be read
        add("searched", f"searched_{k:03d}", "xushawn/sf-searchtree-bt4", f"sf-searchtree-n200k.{k:03d}.relabel-BT4-tf13tune.binpack", size)
    for k, size in enumerate(RANDOM[:random]):
        add("random", f"random_{k:03d}", "xushawn/t80-randmove", f"t80-randmove.{k:03d}.relabel-BT4-tf13tune.binpack", size)
    old = [(dataset, *f) for dataset, many in OLDER.items() for f in many]
    for i in np.random.default_rng(seed).permutation(len(old)):
        if older <= 0:
            break
        dataset, name, size = old[i]
        add("games", f"older_{name}", dataset, f"{name}.relabel-BT4-tf13tune.binpack", size)
        older -= size
    for name in more:
        name, _, to = name.partition(":")
        for step, number in store.steps(name) if name in STORED else ():
            f = json.loads(store.ask("GET", f"/packages/{number}/package_files"))[0]
            out.append((to or STORED[name], f"{name}_{step}", f"{store.API}/projects/{store.PROJECT}/packages/generic/{name}/0.0.{step}/{f['file_name']}", f["size"], f["size"], ""))
        for path, size in folder(name, site) if name in FOLDERS else ():
            out.append((to or FOLDERS[name], f"{name}_{path.rsplit('/', 1)[1]}", f"{site}/datasets/{DATASET}/resolve/main/{path}", size, size, ""))
        for k, (dataset, path, size) in enumerate(MORE.get(name, ())):
            add("extra", f"{name}_{k}", f"xushawn/{dataset}", path, size)
    return out


def line(f):
    """A file as feed.cpp wants to hear of it"""
    return "\t".join([str(SOURCES.index(f[0])), *map(str, f[1:])])


def chances(text=GAMES3, by=None, draw=None):
    """The table's four arrays: the first cell of each label size's band (0 to 1500), what a number of men (0 to 63) adds to it, each cell's chance of
    2 to the 32 and its weight, 1 over the chance as it is drawn. by: how much a position counts, a number for each of the eight bands of men. The
    chance goes with it as far as it can, the weight has the rest. draw: what the chances of each band are multiplied by, while the band counts as before"""
    rows = [x.split() for x in text.splitlines() if x.strip() and not x.startswith("#")]
    labels, men, p = [int(x) for x in rows[0]], [int(x) for x in rows[1]], np.array([[float(x) for x in r] for r in rows[2:]])
    if p.shape != (len(labels) + 1, 8) or len(men) != 7 or labels != sorted(labels) or men != sorted(men) or len(p) > 16 or not ((p > 0) & (p <= 1)).all():
        raise ValueError(f"no table of chances: {len(labels)} edges of labels, {len(men)} of men, chances {p.shape}")
    by, draw = (np.ones(8) if x is None else np.array(x, dtype=np.float64) for x in (by, draw))
    for x in (by, draw):
        if x.shape != (8,) or not (x > 0).all():
            raise ValueError(f"eight numbers above nought, one for each band of men, and not {x}")
    chance = np.minimum(np.floor((p * by * draw).ravel() * 2.0 ** 32), 2.0 ** 32 - 1).astype(np.uint32)
    first, more = 8 * np.digitize(np.arange(1501), labels), np.digitize(np.arange(64), men)
    return first.astype(np.uint8), more.astype(np.uint8), chance, (np.tile(by, len(p)) * 2.0 ** 32 / chance.astype(np.float64)).astype(np.float32)


def built(name):
    """A C++ file beside this one as a library, built when that is not there or older"""
    src, so = os.path.join(HERE, name), os.path.join(HERE, f"lib{name.removesuffix('.cpp')}.so")
    parts = [src, os.path.join(HERE, "feed.cpp"), os.path.join(HERE, "..", "luxpack", "luxpack.h")]
    if not os.path.exists(so) or os.path.getmtime(so) < max(map(os.path.getmtime, parts)):
        tmp, cxx = f"{so}.{os.getpid()}", os.environ.get("CXX", "g++")
        need = "It needs a compiler and the headers of curl and zstd: apt-get install -y g++ libcurl4-openssl-dev libzstd-dev ca-certificates"
        if shutil.which(cxx) is None:
            raise RuntimeError(f"no {cxx} to build {name} with. {need}")
        r = subprocess.run([cxx, "-O3", "-march=native", "-std=c++20", "-shared", "-fPIC", "-pthread", src, "-o", tmp, "-lcurl", "-lzstd"], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(f"{cxx} on {name}: {r.stderr.strip()[-3000:]}\n{need}")
        os.replace(tmp, so)
    return ctypes.CDLL(so)


_LIB = None


def library():
    """feed.cpp as a library"""
    global _LIB
    if _LIB is None:
        lib = built("feed.cpp")
        p, n, i, d = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.c_double
        for name, res, args in (("feed_error", ctypes.c_char_p, []), ("feed_chances", p, [p, p, p, p, i]), ("feed_chances_free", None, [p]),
                                ("feed_open", p, [ctypes.c_char_p, p, p, ctypes.c_uint64, i, i, ctypes.c_uint64, ctypes.c_char_p]), ("feed_fill", n, [p, i, p, n, d]),
                                ("feed_stats", None, [p, p]), ("feed_close", None, [p]), ("feed_decode", n, [p, ctypes.c_uint32, p, p, i, i, p, p, n, p]),
                                ("feed_bench", d, [p, ctypes.c_uint64, p, i, d, p]), ("feed_pull", n, [ctypes.c_char_p, ctypes.c_uint64, ctypes.c_uint64, p, n, p]), ("feed_loud", None, [p, n, p])):
            f = getattr(lib, name)
            f.restype, f.argtypes = res, args
        _LIB = lib
    return _LIB


def table(text=GAMES3, by=None, draw=None):
    """A table of chances in the library's memory"""
    a = chances(text, by, draw)
    return library().feed_chances(*[x.ctypes.data for x in a], len(a[2]))


class Feed:
    """The feeder at work.

    seed         another one gives another order of the files' stretches and other draws, for instance the global step at which a job begins
    folder       where the window's file lies. None keeps it in memory
    window, rate, ring   dicts that replace entries of WINDOW (MEMORY without a folder), RATE and RING
    decoders     threads that decode, at a lower priority than the trainer's own
    connections  to Hugging Face, all sources together
    odds, by, draw   the text of a table of chances for the games, how much a position counts in each of its bands of men, and how much more often such a one is drawn at the same count
    loud         the games and the searched positions give those in which the side to move can win something at once, 1: whatever Leela plays there, 2: where her move takes nothing
    calm         no source gives a position whose best move gives check
    lift         what the value of an even sharp position gets on top, from -1 to 1. Their labels stand behind a quiet move that is not always the best one, see QUIET in score.py
    listed       other files, a list as files() gives it"""

    COUNTS = ("raw", "read", "kept", "chunks", "readings", "broken", "seconds", "disk", "bytes", "requests", "failed", "lost", "full", "slots", "fresh", "passes")

    def __init__(self, seed, folder=tempfile.gettempdir(), window=None, rate=None, ring=None, decoders=2, connections=6, stretch=32 << 20, odds=GAMES3, listed=None, loud=0, by=None, calm=False, lift=0.0, draw=None):
        lib = library()
        window, rate, ring = ({**a, **(b or {})} for a, b in ((MEMORY if folder is None else WINDOW, window), (RATE, rate), (RING, ring)))
        listed = files() if listed is None else listed
        for s in ("extra", "sharp") if folder is not None else ():   # the further sets fit in whole
            window[s] = max(window[s], 1.08 * sum(f[3] for f in listed if f[0] == s))
        if folder is not None:
            os.makedirs(folder, exist_ok=True)
            free, want = shutil.disk_usage(folder).free - 4e9, sum(window.values())
            if want > free:   # 4 GB stay free for others
                print(f"[feed] {folder} has {free / 1e9 + 4:.1f} GB free, the window shrinks from {want / 1e9:.1f} to {max(free, 1e9) / 1e9:.1f} GB", flush=True)
                window = {k: v * max(free, 1e9) / want for k, v in window.items()}
        if window["random"] < 1.06 * sum(f[3] for f in listed if f[0] == "random"):   # it cannot hold them all, so they have to come and go
            rate["random"] = max(rate["random"], 1e6)
        apart = {"games": ring["games"] / CHUNK["games"], "searched": max(ring["sfm"] / CHUNK["sfm"], ring["sfe"] / CHUNK["sfe"]), "random": max(ring["rm"] / CHUNK["rm"], ring["rr"] / CHUNK["rr"]),
                 "extra": max(ring["ex"] / CHUNK["ex"], ring["ea"] / CHUNK["ea"]), "sharp": max(ring["sh"] / CHUNK["sh"], ring["sb"] / CHUNK["sb"])}
        sets = np.array([[window[s], window[s], rate[s], apart[s], 13 if s == "searched" else 0, 3 if calm else loud if s in ("games", "searched") else 0, lift if s == "sharp" else 0] for s in SOURCES], dtype=np.float64)
        odds = table(odds, by, draw)
        self.h = lib.feed_open("\n".join(line(f) for f in listed).encode(), sets.ctypes.data, odds, int(seed) & (1 << 64) - 1,
                               int(decoders), int(connections), int(stretch), (folder or "").encode())
        lib.feed_chances_free(odds)
        if not self.h:
            raise RuntimeError(f"feeder: {lib.feed_error().decode()}")
        self.lib = lib
        atexit.register(self.close)

    def fill(self, kind, address, records, patience=600.0):
        """Fills memory at an address with records of a kind and returns when it is full, or raises when nothing comes for `patience` seconds. A multiple
        of 32 for an address is a little faster. One call at a time for a kind, different kinds go side by side"""
        got = self.lib.feed_fill(self._open(), KINDS.index(kind), address, int(records), float(patience))
        if got != records:
            raise RuntimeError(f"feeder, {kind}: {got:,} of {records:,} records. {self.lib.feed_error().decode()}\n{self if self.h else ''}")

    def stats(self):
        """All counts since the start.
        For a source: raw positions decoded, read (those not marked as one to skip), kept (those that stay), chunks that came, readings of chunks,
        broken chunks, the decoders' seconds at work and at the disk, bytes from the network, range requests, failed ones, stretches lost, the
        window's full places and all of them, chunks in it that are still fresh, passes over the files begun.
        For a kind: records given, seconds that fill() waited for the network and for the decoders, blocks of records ready.
        asked: questions to the site for an address. age: seconds since the start"""
        a = np.zeros(len(SOURCES) * len(self.COUNTS) + 4 * len(KINDS) + 2)
        self.lib.feed_stats(self._open(), a.ctypes.data)
        out = {s: dict(zip(self.COUNTS, a[len(self.COUNTS) * k:].tolist())) for k, s in enumerate(SOURCES)}
        at = len(SOURCES) * len(self.COUNTS)
        out.update({k: dict(zip(("given", "network", "decoders", "ready"), a[at + 4 * j:].tolist())) for j, k in enumerate(KINDS) if k != "games"})
        out["games"].update(zip(("given", "network", "decoders", "ready"), a[at:].tolist()))
        out["asked"], out["age"] = a[-2:].tolist()
        return out

    def share(self, kind):
        """What stays of the positions read, the mean chance. For the games about a third, for the others the share of quiet positions, which is 1.
        There is none before the first buffer has been filled"""
        s = self.stats()[SOURCE[kind]]
        if not s["read"]:
            raise RuntimeError(f"the feeder has read no {SOURCE[kind]} yet")
        return s["kept"] / s["read"]

    def factor(self, kind, rows, batch):
        """A row's weight in the loss is its record's own (bytes 28 to 31) times this number, when `rows` of a batch's positions are of this kind. The
        former trainer's shares of the weight, see THE WEIGHTS"""
        return WEIGHT.get(kind, 1.0 - sum(WEIGHT.values())) * batch / rows * self.share(kind)

    def __str__(self):
        s = self.stats()
        parts = [f"[feed] {s['age']:.0f} s"]
        for name in SOURCES:
            x = s[name]
            kinds = [k for k in KINDS if SOURCE[k] == name]
            net, dec = (sum(s[k][w] for k in kinds) for w in ("network", "decoders"))
            text = ", ".join(f"{s[k]['given'] / 1e6:.1f}M {k}" for k in kinds) + f" given, {x['kept'] / max(1.0, x['read']):.4f} of {x['read'] / 1e6:.0f}M stay"
            text += f", {x['bytes'] / 1e9:.2f} GB came, window {x['full']:.0f} of {x['slots']:.0f} chunks, {x['readings']:.0f} readings of {x['chunks'] - x['fresh']:.0f}"
            text += f", waited {net:.1f} s for the network and {dec:.1f} for the decoders"
            if x["failed"] + x["lost"] + x["broken"]:
                text += f", {x['failed']:.0f} requests failed, {x['lost']:.0f} stretches lost, {x['broken']:.0f} chunks broken"
            parts.append(text)
        return " | ".join(parts)

    def close(self):
        """Ends the threads. The window's file is gone with them"""
        h, self.h = self.h, None
        if h:
            self.lib.feed_close(h)
            atexit.unregister(self.close)

    def _open(self):
        if not self.h:
            raise RuntimeError("the feeder is closed")
        return self.h
