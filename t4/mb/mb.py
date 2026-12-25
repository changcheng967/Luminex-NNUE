"""Micro measurements on one Tesla T4, which decide the shape of the trainer's kernels (they stand in mb.h). From the repository's root:

    python t4/mb/mb.py            all seven tests, under 100 seconds
    python t4/mb/mb.py 1 4        only these two

Every line of the table is one kernel: a run to warm up, then five runs of about 40 ms, timed by the card's own events. The results are compared with a PyTorch reference, and a line says FAIL when
they differ or when there was almost nothing to compare. The tests run in a second process. When a test takes the card's context down or hangs, the first process starts a new one for the
tests after it, so a fault costs that test alone."""
import ctypes
import os
import queue
import statistics
import subprocess
import sys
import threading
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
MARK = "\x01"               # begins a line of the second process that is meant for the first alone
WANT, RUNS = 40.0, 5        # milliseconds a timed run should take, and timed runs a line
SECONDS, SILENCE = 95, 75   # no line begins later than this, and so long without a word means that the second process hangs
M32 = 0xFFFFFFFF
ODD = 2654435761 - 2**32    # Knuth's multiplier: word i of a filled array is i times this, so its value tells where it was read
VIEWS, MEN, RELATIONS = 262144, 20, 26.5   # one training step: views, and rows of the board table and of the relation table a view
BOARD = VIEWS * MEN * 32    # rows of 64 bytes that the board table's 32 tiles need in a step
torch = cuda = None         # imported in the second process alone

LEGEND = """
thr    threads a block, one block on each multiprocessor
regs   registers a thread
ms     a run, median of five
GB/s   of the whole card, for the bytes the test is about
B/clk  the same bytes a clock and multiprocessor. A clock is counted by the card itself, in the kernel
G/s    billions of operations a second of the whole card, what an operation is stands under "of"
/clk   operations a clock and multiprocessor
step   milliseconds that one training step would need for this work at this speed: 262,144 views with 20 rows in 32 tiles of the board table,
       26.5 rows of 512 bytes of the relation table, one pass of the optimizer over the board table
MHz    the multiprocessors' clock as the driver reports it (NVML), mean over the runs
own    the clock from the card's own counter and the time. Where the two differ by more than 3 percent the line says so
W      power at the end of the runs. The card renews that number every 100 ms
cap    what held the clock down meanwhile: P the power limit, T heat, H the hardware's slowdown, A the application clocks, . nothing
"""
WIDE = 62
HEAD = f"{'':<{WIDE}} {'thr':>5} {'regs':>4} {'ms':>5} {'GB/s':>7} {'B/clk':>6} {'G/s':>8} {'/clk':>7} {'of':<7} {'step':>6} {'MHz':>5} {'own':>5} {'W':>3} {'cap':<4} check"


class Lost(Exception):
    """The card's context is gone, nothing more can run in this process."""


class Nvml(threading.Thread):
    """The multiprocessors' clock, the power and the reasons for a lower clock, read every two milliseconds through NVIDIA's management library."""

    def __init__(self):
        super().__init__(daemon=True)
        self.lib, self.dev, self.seen = ctypes.CDLL("libnvidia-ml.so.1"), ctypes.c_void_p(), []
        if self.lib.nvmlInit_v2() or self.lib.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(self.dev)):
            raise RuntimeError("NVML finds no card")
        new = "nvmlDeviceGetCurrentClocksEventReasons"
        self.reasons = new if hasattr(self.lib, new) else "nvmlDeviceGetCurrentClocksThrottleReasons"

    def get(self, name, *args, kind=ctypes.c_uint):
        v, f = kind(), getattr(self.lib, name, None)   # a driver may lack one of them
        return v.value if f and f(self.dev, *args, ctypes.byref(v)) == 0 else None

    def run(self):
        while True:
            now = time.perf_counter()
            self.seen.append((now, self.get("nvmlDeviceGetClockInfo", 1), self.get("nvmlDeviceGetPowerUsage"), self.get(self.reasons, kind=ctypes.c_ulonglong)))
            time.sleep(0.002)

    def between(self, a, b):
        """(mean MHz, watts at the end, letters of what held the clock down) between two times"""
        s = [x for x in self.seen if a <= x[0] <= b]
        self.seen = []
        mhz, milliwatts = [x[1] for x in s if x[1] is not None], [x[2] for x in s if x[2] is not None][-3:]
        why = 0
        for x in s:
            why |= x[3] or 0
        letters = "".join(c for c, bits in (("P", 0x4), ("T", 0x60), ("H", 0x88), ("A", 0x2)) if why & bits)
        return (statistics.mean(mhz) if mhz else None), (statistics.mean(milliwatts) / 1000 if milliwatts else None), (letters or ".") if s else "?"

    def facts(self):
        ecc = ctypes.c_uint(), ctypes.c_uint()
        has = self.lib.nvmlDeviceGetEccMode(self.dev, ctypes.byref(ecc[0]), ctypes.byref(ecc[1])) == 0
        watt = self.get("nvmlDeviceGetEnforcedPowerLimit")
        most, wish, now = ([self.get(f"nvmlDeviceGet{name}", k) for k in (1, 2)] for name in ("MaxClockInfo", "ApplicationsClock", "ClockInfo"))   # multiprocessors and memory
        return (f"MHz of the multiprocessors and of the memory: at most {most[0]} and {most[1]}, application clocks {wish[0]} and {wish[1]}, now {now[0]} and {now[1]}. "
                f"Power limit {watt / 1000 if watt else '?'} W, {self.get('nvmlDeviceGetTemperature', 0)} degrees, error correction {('off', 'on')[ecc[0].value] if has else '?'}")


class Card:
    def __init__(self, until):
        p = torch.cuda.get_device_properties(0)
        self.until, self.sm, self.wrong, self.left_out, self.mod = until, p.multi_processor_count, 0, 0, None
        self.clock = torch.zeros(3 * 3072 * 40, dtype=torch.int64, device="cuda")   # three numbers a block, see stop() in mb.h
        a, b = ctypes.c_int(), ctypes.c_int()
        cuda._nvrtc().nvrtcVersion(ctypes.byref(a), ctypes.byref(b))
        print(f"{p.name}, compute capability {p.major}.{p.minor}, {self.sm} multiprocessors, {p.total_memory / 2**30:.1f} GB, PyTorch {torch.__version__}, NVRTC {a.value}.{b.value}", flush=True)
        x, t = torch.ones(1 << 24, device="cuda"), time.time()
        while time.time() - t < 1.0:   # the clocks are up after this
            for _ in range(20):
                x.mul_(1.0)
            torch.cuda.synchronize()
        self.nvml = None
        try:
            nvml = Nvml()
            print(nvml.facts(), flush=True)
            nvml.start()
            self.nvml = nvml
        except Exception as e:   # the table is worth having without it: the card counts its clocks by itself
            print(f"FAIL: no clock and no power from NVML: {type(e).__name__}: {e}", flush=True)

    def alive(self):
        try:
            return int(torch.ones(4, device="cuda").sum()) == 4
        except Exception:
            return False

    def load(self, number, title):
        with open(os.path.join(HERE, "mb.h"), encoding="utf-8") as f:
            self.mod = cuda.Module(f.read(), {"TEST": number}, "mb.h")
        print(f"\n{number}. {title} (compiled in {self.mod.seconds:.1f} s)\n{HEAD}", flush=True)

    def timed(self, launch, reps, runs):
        """milliseconds of so many launches one after another"""
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(runs + 1)]
        ev[0].record()
        for e in ev[1:]:
            launch(reps)
            e.record()
        ev[-1].synchronize()
        return [a.elapsed_time(b) for a, b in zip(ev, ev[1:])]

    def enough(self, launch, reps, limit):
        """how many repetitions take WANT milliseconds"""
        while True:
            ms = max(self.timed(launch, reps, 1)[0], 0.001)
            if ms >= WANT / 8 or reps >= limit:
                return max(1, min(limit, round(reps * WANT / ms)))
            reps = min(limit, int(reps * min(64.0, WANT / 4 / ms)) + 1)   # at least twice as many

    def spans(self, blocks):
        """(multiprocessors that worked, mean cycles between the first start and the last end on one of them) in the last launch"""
        c = self.clock[:3 * blocks].view(-1, 3).cpu()
        each = []
        for sm in c[:, 2].unique().tolist():
            m = c[c[:, 2] == sm]
            each.append(int(m[:, 1].max() - m[:, 0].min()))
        return len(each), statistics.mean(each)

    def line(self, what, name, threads, args, work, of, size=0, step=0, shared=0, carveout="shared", grid=None, before=None, after=None, note=None, first=8, limit=1 << 30):
        """One line of the table. args(reps): the kernel's arguments. work: operations of the whole card in one repetition, size: bytes of one, step: operations of a training step.
        before(launch) and after(reps) compare with the reference: they give None, a remark, or a text that begins with FAIL. grid(reps): blocks, one a multiprocessor without it."""
        if time.time() > self.until:
            self.left_out += 1
            return
        try:
            k = self.mod.kernel(name, shared=shared, carveout=carveout)
            blocks = grid or (lambda reps: self.sm)

            def launch(reps):
                k(*args(reps), grid=blocks(reps), block=threads)

            said = [before(launch)] if before else []
            reps = self.enough(launch, first, limit)
            for again in (True, False):
                a = time.perf_counter()
                ms = self.timed(launch, reps, RUNS + 1)[1:]
                b = time.perf_counter()
                mid = statistics.median(ms)
                if 20 <= mid <= 60 or not again:
                    break
                reps = max(1, min(limit, round(reps * WANT / mid)))
            mhz, watt, cap = self.nvml.between(a, b) if self.nvml else (None, None, "?")
            sms, span = self.spans(blocks(reps))
            if after:
                said.append(after(reps))
            if mid < WANT / 8:
                said.append("FAIL: too short to mean anything")
            rate = work * reps / mid * 1e3
            per, own = work * reps / sms / span, span / ms[-1] / 1e3
            said = [x for x in said if x]
            if any(x.startswith("FAIL") for x in said):
                self.wrong += 1
            elif before or after:
                said.insert(0, "ok")
            if note:
                said.append(note(rate))
            if sms != self.sm:
                said.append(f"ran on {sms} multiprocessors")
            if mhz and abs(own / mhz - 1) > 0.03:
                said.append("THE TWO CLOCKS DIFFER")
            if max(ms) > 1.05 * min(ms):
                said.append(f"runs from {min(ms):.1f} to {max(ms):.1f} ms")
            if k.attribute(3):
                said.append(f"{k.attribute(3)} bytes a thread spilled")

            def cell(v, form):
                return format(v, form) if v else format("-", ">" + form[1:].split(".")[0])

            print(f"{what:<{WIDE}} {threads:>5} {k.attribute(4):>4} {mid:>5.1f} {cell(rate * size / 1e9, '>7.1f')} {cell(per * size, '>6.1f')} {rate / 1e9:>8.2f} {per:>7.3f} {of:<7} "
                  f"{cell(step / rate * 1e3, '>6.2f')} {cell(mhz, '>5.0f')} {own:>5.0f} {cell(watt, '>3.0f')} {cap:<4} {', '.join(said)}", flush=True)
        except Exception as e:
            self.wrong += 1
            text = (str(e).strip() or "?").splitlines()[0][:220]
            print(f"{what:<{WIDE}} {threads:>5} FAIL: {type(e).__name__}: {text}", flush=True)
            if not self.alive():
                raise Lost(f"the card's context is gone after {name}") from e


def wrap(v):
    """int64 numbers modulo 2 to the 32nd, as int32"""
    return (((v + (1 << 31)) & M32) - (1 << 31)).to(torch.int32).contiguous()


def unsigned(v):
    return v.to(torch.int64) & M32


def same(got, want, least=0.5):
    """None when all values are right and at least this share of them is not zero"""
    if got.shape != want.shape:
        return f"FAIL: shapes {tuple(got.shape)} and {tuple(want.shape)}"
    full, wrong = int((want != 0).sum()), int((got != want).sum())
    if full < least * want.numel():
        return f"FAIL: only {full:,} of {want.numel():,} expected values are not zero"
    return f"FAIL: {wrong:,} of {want.numel():,} values are wrong" if wrong else None


def bank_rows(warps, views, rows, groups, kind):
    """[warps * views, 20] numbers of rows for the views of so many warps. The rows that a warp's views read at the same time differ. Shared memory has 32 banks of 4 bytes, so a row lies on one
    of 2 groups of banks (64 bytes) or of 4 (32 bytes), by its number. kind: random, equal (the whole warp on one group) or turns (the groups in turn, so all banks are in use alike)."""
    n = warps * MEN
    if kind == "random":
        r = torch.rand(n, rows, device="cuda").argsort(1)[:, :views]
    else:
        group = torch.randint(0, groups, (n, 1), device="cuda")
        if kind == "turns":
            group = (group + torch.arange(views, device="cuda")) % groups
        r = torch.rand(n, rows // groups, device="cuda").argsort(1)[:, :views] * groups + group
    return r.reshape(warps, MEN, views).transpose(1, 2).reshape(warps * views, MEN).to(torch.int32).contiguous()


def test1(card):
    card.load(1, "Rows of 64 bytes (half rows: 32) read from a tile of 48 KB in shared memory and added up in registers, as the forward pass does. A view has 20 rows")
    sm = card.sm
    tile = torch.randint(0, 2**31 - 1, (12288,), dtype=torch.int32, device="cuda")
    wide = tile.to(torch.int64)
    out = torch.zeros(sm * 1024, 4, dtype=torch.int32, device="cuda")
    for threads in (1024, 512):
        for w, many, by in ((4, 4, "4 threads by 16 bytes"), (2, 8, "8 threads by 8 bytes"), (1, 16, "16 threads by 4 bytes"), (4, 2, "half rows, 2 threads by 16 bytes")):
            words, views = w * many, threads // many           # of a row, of a block
            quarter = 3072 // words                            # rows in a quarter of the tile. read_rows() takes a row number in all four of them
            four = wide.view(4, quarter, words).sum(0)

            def got():
                return unsigned(out[:sm * threads, :w].reshape(sm, views, words))

            for kind, says in (("random", "random rows"), ("equal", "a warp on the same banks"), ("turns", "no bank conflict")):
                if kind == "equal" and words < 16:
                    continue
                rows = bank_rows(sm * threads // 32, 32 // many, quarter, 32 // words, kind).view(sm, views, MEN)

                def after(reps):
                    r = rows.long()
                    return same(got(), ((reps + 1) // 2 * four[r].sum(2) + reps // 2 * four[quarter - 1 - r].sum(2)) & M32)

                card.line(f"{by}, {says}", f"read_{w}x{many}_{threads}", threads, lambda reps: (tile, rows, out, card.clock, reps), sm * views * MEN * 4, "rows", words * 4, BOARD * 16 // words,
                          shared=49152, after=after)
            if words < 16:
                continue
            rows = torch.randint(0, 768, (sm, views, MEN), device="cuda")
            places = torch.zeros(sm, views, 12, dtype=torch.int64, device="cuda")
            places[:, :, :MEN // 2] = rows[:, :, 0::2] * 64 + (rows[:, :, 1::2] * 64 << 16)
            lists = wrap(places)

            def after(reps):
                one = wide.view(768, 16)[rows].sum(2)   # [sm, views, 16]: one list's sum. Round r of view v takes list v + r
                run = torch.cat((torch.zeros_like(one[:, :1]), torch.cat((one, one), 1).cumsum(1)), 1)
                v = torch.arange(views, device="cuda")
                return same(got(), (reps // views * one.sum(1, keepdim=True) + run[:, v + reps % views] - run[:, v]) & M32)

            card.line(f"{by}, random, their list in the cache", f"list_{w}_{threads}", threads, lambda reps: (tile, lists, out, card.clock, reps), sm * views * MEN, "rows", 64, BOARD, shared=49152,
                      after=after)


HOT = 14   # the row of a White pawn on g2


def view_rows(blocks, views, a_warp, kind):
    """[blocks, views, 20] rows of 0 to 767, all of a view different. kind: random, shared (80 percent of the views have the row HOT, each at a place of its own), at once (all of them at
    the same place, so they come together) or turns (neighbours in a warp of a_warp views on rows of different parity, so no two share a bank)."""
    n = blocks * views
    if kind == "turns":
        odd = torch.randint(0, 2, (n // a_warp, 1, MEN), device="cuda") + torch.arange(a_warp, device="cuda").view(1, -1, 1)
        r = torch.rand(n, 384, device="cuda").argsort(1)[:, :MEN] * 2 + (odd % 2).reshape(n, MEN)
    elif kind == "random":
        r = torch.rand(n, 768, device="cuda").argsort(1)[:, :MEN]
    else:
        r = torch.rand(n, 767, device="cuda").argsort(1)[:, :MEN]
        r = r + (r >= HOT).long()   # the others
        who = (torch.rand(n, device="cuda") < 0.8).nonzero().squeeze(1)
        place = torch.randint(0, MEN, (n,), device="cuda") if kind == "shared" else torch.full((n,), MEN // 2, device="cuda")
        r[who, place[who]] = HOT
    return r.reshape(blocks, views, MEN).to(torch.int32).contiguous()


def test2(card):
    card.load(2, "Rows of 64 bytes added into the tile in shared memory, as the backward pass does. A view has 20 rows of 16 words. Shared row: 80 percent of the views "
                 "have the row of a pawn on g2 among theirs, at once: all at the same place of their lists. The 32-bit add is one instruction, the 64-bit and the float add "
                 "are loops of compare and swap in NVRTC's code for this card")
    sm = card.sm
    out = torch.zeros(sm * 12288, dtype=torch.int32, device="cuda")
    three, two = ("random", "shared", "at once"), ("random", "at once")
    kinds = (("add_u32", 1, "atomicAdd unsigned, 16 threads", three + ("turns",)), ("add_old", 1, "atomicAdd unsigned, old value used", ("random", "turns")),
             ("add_u64", 2, "atomicAdd 64-bit unsigned, 8 threads", three), ("add_plain", 1, "load, add, store, 16 threads by 4", two),
             ("add_plain128", 4, "load, add, store, 4 threads by 16", two), ("add_f32", 1, "atomicAdd float, 16 threads", three))
    says = {"random": "random rows", "shared": "shared row", "at once": "shared row at once", "turns": "no bank conflict"}
    for threads in (1024, 512):
        for name, w, how, ways in kinds:
            views = threads * w // 16
            v, i = torch.arange(views, device="cuda"), torch.arange(16, device="cuda")
            g = (1 + ((v[:, None] + i) & 3)).view(1, views, 1, 16).expand(sm, views, MEN, 16).reshape(-1, 16)   # what a view adds to its rows, as in add_rows()
            for kind in ways:
                rows = view_rows(sm, views, 2 * w, kind)
                at = (rows.long() + 768 * torch.arange(sm, device="cuda").view(-1, 1, 1)).flatten()
                once = torch.zeros(sm * 768, 16, dtype=torch.int64, device="cuda").index_add_(0, at, g)

                def after(reps):
                    have = out.view(torch.float32).to(torch.int64) if name == "add_f32" else unsigned(out)
                    have, want = have.view(sm * 768, 16), once * reps
                    if "plain" not in name:
                        return same(have, want, 0.3)
                    if int(have.sum()) == 0 or bool((have > want).any()):
                        return "FAIL: the sums are no part of the right ones"
                    return f"loses {100 * (1 - int(have.sum()) / int(want.sum())):.1f}% of the sums"

                card.line(f"{how}, {says[kind]}", f"{name}_{threads}", threads, lambda reps: (rows, out, card.clock, reps), sm * views * MEN, "rows", 64, BOARD * (2 if name == "add_f32" else 1),
                          shared=49152, after=after)


FACTOR = 1664525   # the generator's, see mb.h


def draws(groups, steps, count):
    """[steps, groups] the rows that mb.h draws: seeded(), next() and below()"""
    x = torch.arange(1, groups + 1, dtype=torch.int64, device="cuda")
    x = ((x ^ (x >> 16)) * 0x85EBCA6B) & M32
    x = ((x ^ (x >> 13)) * 0xC2B2AE35) & M32
    x = x ^ (x >> 16)
    rows = []
    for _ in range(steps):
        x = (x * FACTOR + 1013904223) & M32
        rows.append((x * count) >> 32)
    return torch.stack(rows)


def filled(words, times=ODD):
    """int32 words, word i holds i times an odd number"""
    return torch.arange(words, dtype=torch.int32, device="cuda").mul_(times)


def test3(card):
    card.load(3, "Random rows read from global memory by loads of 16 bytes, by the size of the working set. First level cache of 32 KB where nothing else is said")
    sm, KB, MB = card.sm, 1 << 10, 1 << 20
    table = filled(1 << 28)
    out = torch.zeros(sm * 1024, 4, dtype=torch.int32, device="cuda")
    for size, says, row, carveout in ((16 * KB, "16 KB (first level)", 64, "shared"), (16 * KB, "16 KB, first level of 64 KB", 64, "cache"), (48 * KB, "48 KB, first level of 64 KB", 64, "cache"),
                                      (512 * KB, "512 KB (second level)", 64, "shared"), (2 * MB, "2 MB", 64, "shared"), (3 * MB, "3 MB", 64, "shared"),
                                      (8 * MB, "8 MB (twice the second level)", 64, "shared"), (64 * MB, "64 MB", 64, "shared"), (1024 * MB, "1 GB", 64, "shared"),
                                      (3 * MB, "3 MB", 512, "shared"), (64 * MB, "64 MB", 512, "shared"), (1024 * MB, "1 GB", 512, "shared")):
        count, groups, words = size // row, sm * 1024 // (row // 16), row // 4

        def before(launch):
            launch(4)
            base = draws(groups, 16, count).sum(0) * words   # the numbers of the rows' first words, added over the 16 draws
            want = ((base[:, None] + 16 * torch.arange(words, device="cuda")) * ODD) & M32
            return same(unsigned(out.view(groups, words)), want)

        card.line(f"rows of {row} bytes, {says}", f"global_{row}", 1024, lambda reps: (table, out, card.clock, reps, count, FACTOR), groups * 4, "rows", row,
                  BOARD if row == 64 else VIEWS * RELATIONS, carveout=carveout, before=before)


def test4(card):
    card.load(4, "Random rows of 64 bytes added into global memory, one atomic add a thread and row. All three kinds are one instruction here")
    sm = card.sm
    for size, says in ((1 << 20, "1 MB"), (1 << 27, "128 MB")):
        table, count = torch.zeros(size // 4, dtype=torch.int32, device="cuda"), size // 64
        for name, threads, how in (("global_add_u32", 16, "atomicAdd unsigned, 16 threads"), ("global_add_u64", 8, "atomicAdd 64-bit unsigned, 8 threads"),
                                   ("global_add_f32", 16, "atomicAdd float, 16 threads")):
            groups, real, done = sm * 1024 // threads, name.endswith("f32"), [0]
            size_of = 64 // threads   # bytes an add. A row of the relation table has 256 lanes in 512 bytes, two lanes in 32 bits. A float holds one

            def args(reps):
                done[0] += reps   # one launch more
                return table, card.clock, reps, count, FACTOR

            def before(launch):
                table.zero_()
                launch(4)
                have = (table.view(torch.float32).to(torch.int64) if real else table.to(torch.int64)).view(count, 16)
                want = torch.zeros(count, dtype=torch.int64, device="cuda").index_add_(0, draws(groups, 16, count).flatten(), torch.ones(groups * 16, dtype=torch.int64, device="cuda"))
                said = same(have, want[:, None].expand(count, 16), 0.005)
                table.zero_()
                done[0] = 0
                return said

            def after(reps):
                have = int(table.view(torch.float32).sum(dtype=torch.float64)) if real else int(table.sum(dtype=torch.int64))
                want = done[0] * 4 * groups * 16   # every draw adds 1 to 16 words
                return None if have == want else f"FAIL: the table sums to {have:,}, {want:,} were added"

            card.line(f"{how}, {says}", name, 1024, args, groups * 4 * threads, "adds", size_of, VIEWS * RELATIONS * (256 if real else 512 // size_of), before=before,
                      after=after)


def test5(card):
    card.load(5, "The optimizer's traffic: five arrays of int16, tiles of 48 KB, all five read and four written back. GB/s of both together")
    tiles = 3072
    words = tiles * 12288
    times = (ODD, 1103515245, 69069, 1812433253, 1566083941)   # odd factors below 2 to the 31st that fill the five arrays

    def shorts(i):
        return filled(words, times[i]).view(torch.int16)

    for name, threads, rounds, says in (("update_10_512", 512, 10, "41 fma a weight"), ("update_10_1024", 1024, 10, "41 fma a weight"), ("update_0_512", 512, 0, "1 fma a weight")):
        a, b, c, d, x = (shorts(i) for i in range(5))
        done = [0]

        def args(reps):
            done[0] += reps   # one launch more
            return a, b, c, d, x, card.clock, tiles, 1.0, 1.0

        def after(reps):
            for i, now in enumerate((a, b, c, d)):
                want = shorts(i).to(torch.int32) + done[0] * rounds
                if i == 0:
                    want += done[0] * x.to(torch.int32)
                said = same(now.to(torch.int32) & 0xFFFF, want & 0xFFFF)
                if said:
                    return said + f" in array {i + 1}"
            return None

        card.line(f"a tile a block, {says}", name, threads, args, words * 2, "weights", 18, words * 2, shared=49152 if threads == 512 else 0, grid=lambda reps: tiles * reps, after=after,
                  first=1, limit=40)


def test6(card):
    card.load(6, "The tensor cores: 16 by 8 times 8 by 8 in half precision, sums in full, all operands in registers (mma.sync.aligned.m16n8k8)")
    sm = card.sm
    A, B = (torch.randint(-1, 2, s, device="cuda").float() for s in ((16, 8), (8, 8)))
    lane = torch.arange(32, device="cuda")
    q, s = lane >> 2, lane & 3

    def pair(low, high):
        """two half floats in a word"""
        low, high = (v.half().contiguous().view(torch.int16).to(torch.int64) & 0xFFFF for v in (low, high))
        return low + (high << 16)

    a = wrap(torch.stack((pair(A[q, 2 * s], A[q, 2 * s + 1]), pair(A[q + 8, 2 * s], A[q + 8, 2 * s + 1])), 1))
    b = wrap(pair(B[2 * s, q], B[2 * s + 1, q]))
    D = A @ B
    one = torch.stack((D[q, 2 * s], D[q, 2 * s + 1], D[q + 8, 2 * s], D[q + 8, 2 * s + 1]), 1).view(1, 32, 1, 4)
    for threads in (1024, 512):
        out = torch.zeros(sm * threads, 2, 4, device="cuda")

        def after(reps):
            return same(out.view(sm * threads // 32, 32, 2, 4), (one * (8 * reps)).expand(sm * threads // 32, 32, 2, 4))

        card.line(f"{threads // 32} warps", f"mma_{threads}", threads, lambda reps: (a, b, out, card.clock, reps), sm * threads // 32 * 16, "mma", shared=49152 if threads == 512 else 0, after=after,
                  note=lambda rate: f"{rate * 2048 / 1e12:.1f} TFLOPS")


def test7(card):
    card.load(7, "Conversions, one a lane, each followed by one integer instruction")
    sm = card.sm
    out = torch.zeros(sm * 1024, 8, dtype=torch.int32, device="cuda")
    noise = torch.randint(0, 2**31 - 1, (sm * 1024, 8), dtype=torch.int32, device="cuda")
    real, bits = (lambda x: x.view(torch.float32)), (lambda f: f.contiguous().view(torch.int32))
    near_one, near_million = noise & 0x7FFFFF | 0x3F800000, noise & 0x7FFFFF | 0x49800000   # floats from 1 to 2, and from 2 to the 20th to twice that, in steps of an eighth

    def to_float(x):
        return x ^ (bits(x.to(torch.float32)) & 0x3FFFFF)

    def to_int(x):
        return x ^ (torch.round(real(x)).to(torch.int32) & 0x3FFFFF)

    def nearest(x):
        return x ^ (bits(torch.round(real(x))) & 0x3FFFFF)

    def fma(x):
        f = real(x).to(torch.float64)
        return x ^ (bits((f * f + f).to(torch.float32)) & 0x7FFFFF)

    for name, says, start, after_one in (
            ("fma", "fma, to compare with", near_one, fma),
            ("int_float", "int to float", noise, lambda x: x + bits(x.to(torch.float32))),
            ("short_float", "short to float", noise, lambda x: x + bits(((x << 16) >> 16).to(torch.float32))),
            ("float_int", "float to int, rounded", near_million, to_int),
            ("rint", "rintf", near_million, nearest),
            ("half_float", "half to float", noise & 0x03FFFFFF | 0x3C000000, lambda x: x ^ (bits((x >> 16).to(torch.int16).view(torch.float16).to(torch.float32)) & 0x7F0000)),
            ("float_half", "float to half", near_one, lambda x: x ^ (real(x).to(torch.float16).contiguous().view(torch.int16).to(torch.int32) & 0x1FFF)),
            ("hand_int_float", "int to float by an int add and a float subtraction", noise & 0x3FFFFF, to_float),
            ("hand_float_int", "float to int by a float add and an int subtraction", near_million, to_int),
            ("hand_rint", "rintf by a float add and a float subtraction", near_million, nearest)):
        start = start.contiguous()

        def before(launch):
            launch(3)
            x = start
            for _ in range(6):   # two conversions of each value in a repetition
                x = after_one(x)
            said = same(out, x)
            return said if said or not torch.equal(x, start) else "FAIL: the reference changes nothing"

        card.line(says, f"cvt_{name}", 1024, lambda reps: (start, out, card.clock, reps), sm * 1024 * 16, "lanes", before=before)


TESTS = {"1": test1, "2": test2, "3": test3, "4": test4, "5": test5, "6": test6, "7": test7}


def second(until, names):
    """Runs the tests one after another and tells the first process where it is."""
    global torch, cuda
    sys.path.insert(0, os.path.dirname(HERE))
    import torch
    import cuda
    torch.manual_seed(1)
    card = Card(until)
    for n in names:
        print(f"{MARK}begin {n}", flush=True)
        card.wrong, lost = 0, False
        try:
            TESTS[n](card)
        except Lost as e:
            print(f"FAIL: test {n}: {e}", flush=True)
            card.wrong, lost = card.wrong + 1, True
        except (Exception, SystemExit) as e:
            traceback.print_exc(file=sys.stdout)
            print(f"FAIL: test {n}: {type(e).__name__}", flush=True)
            card.wrong, lost = card.wrong + 1, not card.alive()
        print(f"{MARK}end {n} {card.wrong} {card.left_out}", flush=True)
        card.left_out = 0
        if lost:
            os._exit(3)
        torch.cuda.empty_cache()
    os._exit(0)


def first(names):
    """Starts the second process, passes on what it says, and starts it again for the tests after one that broke it."""
    began, left, bad, left_out = time.time(), list(names), [], 0
    print(LEGEND, flush=True)
    while left:
        p = subprocess.Popen([sys.executable, "-u", os.path.abspath(__file__), "--second", str(began + SECONDS), *left], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
        said = queue.Queue()

        def listen(pipe=p.stdout, to=said):
            for text in pipe:
                to.put(text)
            to.put(None)

        threading.Thread(target=listen, daemon=True).start()
        now, ended = None, 0
        while True:
            try:
                text = said.get(timeout=SILENCE)
            except queue.Empty:
                print(f"FAIL: not a word for {SILENCE} seconds, stopped", flush=True)
                p.kill()
                break
            if text is None:
                break
            if not text.startswith(MARK):
                print(text, end="", flush=True)
                continue
            what, name, *numbers = text[1:].split()
            if what == "begin":
                now = name
            else:
                now, ended = None, ended + 1
                left_out += int(numbers[1])
                if int(numbers[0]):
                    bad.append(name)
        p.wait()
        left = left[ended:]
        if left and (now or not ended):   # it broke in the middle of a test, or before the first one
            print(f"FAIL: the process ended with {p.returncode} in {'test ' + now if now else 'its start'}", flush=True)
            if not now and not ended:
                bad += left
                break
            if now:
                bad.append(now)
                left = left[1:]
    print(f"\n{time.time() - began:.0f} seconds. " + (f"FAIL in test {', '.join(bad)}, see above." if bad else "Every check passed.")
          + (f" {left_out} lines left out, the time was up." if left_out else ""), flush=True)
    return 1 if bad or left_out else 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["--second"]:
        second(float(sys.argv[2]), sys.argv[3:])
    chosen = sys.argv[1:] or list(TESTS)
    if any(n not in TESTS for n in chosen):
        raise SystemExit(__doc__)
    sys.exit(first(chosen))
