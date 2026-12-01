#!/usr/bin/env python3
"""Luminex speed probe for a fresh machine (2026-12-01): where an engine node's time goes on THIS CPU (made for the
EPYC 7702, the OpenBench fleet's chip), down to functions and source lines, with nothing set up beforehand.

    python3 box_probe.py          (or paste the whole file into a notebook cell)

It needs only Python 3 and the C library's headers (most Linux images have them); no root, no git, no make, no perf.
About 15-20 minutes: 5-10 to set up (a 1.2 GB download, streamed, never stored), then about 6 minutes of measuring.
Everything goes into ~/lux_box_probe/ (the toolchain into ~/.local/llvm-23.1.6); it ends by printing the report and
saving it as ~/lux_box_probe/report.txt: paste that back.

  1. the machine: CPU, the vCPUs this container may use (affinity, cgroup quota), caches, memory, 2 MB pages;
  2. setup: clang 23.1.6 (LLVM's own Linux build: clang, lld, llvm-symbolizer, libc++, the headers), cmake and ninja
     from pip, Luminex main at a fixed commit (a GitHub tarball), its network (checked against the sha256 that
     .github/scripts/ci.sh pins); one build (x86-64-v3, what OpenBench builds on this CPU, plus debug symbols, which
     change no code) and a check that it searches the commit's bench node count;
  3. speed with the network, the way OpenBench plays (Threads=1, Hash=16): one copy alone, then one copy a usable
     vCPU, all at once;
  4. the network's own timers (NNUE_PROFILE): forward pass, accumulator catch-up and its parts, the rest;
  5. a sampling profile of every copy at once: a small library preloaded into each engine reads the instruction
     pointer 1,000 times a CPU-second (SIGPROF), and llvm-symbolizer turns the samples into functions and source
     lines, inlined code included. This splits "the rest" (search, move generation) that the timers cannot.
Knobs (environment): PROBE_SECONDS (each speed step, default 20), PROBE_SAMPLE_SECONDS (default 60),
PROBE_NODES (default 500000), PROBE_MAX_COPIES (default: every usable vCPU), PROBE_COMMIT (default: main below).
"""
import hashlib
import importlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request

HOME = os.path.expanduser("~")
W = os.path.join(HOME, "lux_box_probe")
COMMIT = os.environ.get("PROBE_COMMIT", "b996acf169ec7c6a75fdda65d1b56cce0a55208c")   # main, 2026-11-30
COMMIT_BENCH = 1866426 if COMMIT.startswith("b996acf") else None
LLV = "23.1.6"
LL = os.path.join(HOME, ".local", f"llvm-{LLV}")
LLVM_URL = f"https://github.com/llvm/llvm-project/releases/download/llvmorg-{LLV}/LLVM-{LLV}-Linux-X64.tar.zst"
NODES = int(os.environ.get("PROBE_NODES", 500000))
STEP = float(os.environ.get("PROBE_SECONDS", 20))
SAMPLE_STEP = float(os.environ.get("PROBE_SAMPLE_SECONDS", 60))
MAX_COPIES = int(os.environ.get("PROBE_MAX_COPIES", 0))
FENS = """r1b2rk1/2p1qpp1/2pp1n1p/p7/Pb2PB2/2NB4/1PP2PPP/R2Q1RK1 w - - 0 13
r1bqkb1r/p1p3pp/2n2p2/2p5/3pP3/BP1P1NP1/P4P1P/RN1QK2R w KQkq - 3 11
r2qkbr1/1p1n1p2/4pp2/pPp2b1p/N1B5/P3PN2/3P1PPP/R2Q1RK1 w q - 4 13
2kr1b1r/pppqp1pp/2n2p1n/3p1b2/3P1N2/1PN2PP1/P1P1P1BP/R1BQ1RK1 w - - 0 10
r1b4r/1pp1k1pp/3b1n2/pP3p2/PnPNp3/4P3/1B1NBPPP/R3K2R w KQ - 1 15
rnb1kbnr/ppp3p1/8/4ppNp/4P3/2P2P2/PP4PP/RNB1KB1R b KQ - 0 8
2r1k2r/p1qp1p2/4p2p/1P2P1p1/Pb5P/2p1BR2/2Q2PP1/3R2K1 w k - 1 27
r1b3k1/3n1p1p/2p1p1p1/P2pP3/3P4/1N4PP/1r2B1P1/1R2R1K1 b - - 3 28
2r5/5k2/4p2p/p2n2p1/1pBP1b2/1P2BP1P/P4P2/4R1K1 b - - 3 28
r2qr1k1/3n2bp/4b1p1/2Bn1p2/P1NPp2P/2P3P1/P1Q1BPN1/R3K2R w KQ - 1 20
4r1rk/1p3p2/p1p3pp/P2p4/1P1PnP1P/3BP2q/4QP1R/6RK b - - 2 33
2r2rk1/pR3p1p/4b1p1/8/3q4/3B2P1/PP2QP1P/R5K1 b - - 2 24
r4rk1/pp3pp1/1bp4p/P2pPn2/8/1NP5/1P3PPP/R1B1R1K1 b - - 0 20
2kr4/2p2pQ1/pp2q3/8/3n4/P1N5/1B3P2/K6R w - - 4 32
7k/6p1/3b1r1p/8/6K1/3Q2P1/5r1P/8 w - - 22 63
2r1qk2/4b1pQ/p3pp1p/1pp4P/2P1P1P1/1PB5/P4P2/3R2K1 b - - 0 26
8/8/8/5R2/5b1p/5k1P/8/5K2 b - - 0 133
7R/6p1/1p3k2/1PbKp3/7P/3B4/5P1P/r7 b - - 9 45
8/5p1p/2k5/Pp1p2B1/3P2b1/1KP3P1/8/8 w - - 82 73
2k5/2p5/4p2p/3rP3/8/7R/KPP5/8 b - - 3 43""".split("\n")

TSC_C = r"""#include <stdio.h>
#include <time.h>
#include <x86intrin.h>
int main(void) {
    struct timespec a, b, req = {0, 500000000};
    clock_gettime(CLOCK_MONOTONIC, &a);
    unsigned long long t0 = __rdtsc();
    nanosleep(&req, 0);
    unsigned long long t1 = __rdtsc();
    clock_gettime(CLOCK_MONOTONIC, &b);
    printf("%.0f\n", (t1 - t0) / ((b.tv_sec - a.tv_sec) + (b.tv_nsec - a.tv_nsec) / 1e9));
    return 0;
}
"""
# Preloaded into each engine with LUX_SAMPLES=<path>: SIGPROF every 1 ms of CPU time records the interrupted
# instruction pointer; at exit the samples (hex) and the executable mappings go to <path>.<pid>.
SAMPLER_C = r"""#define _GNU_SOURCE
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>
#include <ucontext.h>
#include <unistd.h>
#define CAP (1u << 22)
static uint64_t *buf;
static uint32_t n;
static void on_prof(int sig, siginfo_t *si, void *ctx) {
    (void)sig; (void)si;
    uint32_t i = __atomic_fetch_add(&n, 1, __ATOMIC_RELAXED);
    if (i < CAP) buf[i] = (uint64_t)((ucontext_t *)ctx)->uc_mcontext.gregs[REG_RIP];
}
static void dump(void) {
    const char *out = getenv("LUX_SAMPLES");
    struct itimerval off;
    memset(&off, 0, sizeof off);
    setitimer(ITIMER_PROF, &off, NULL);
    if (!out || !buf) return;
    char path[4096], line[2048];
    snprintf(path, sizeof path, "%s.%d", out, (int)getpid());
    FILE *f = fopen(path, "w");
    if (!f) return;
    FILE *m = fopen("/proc/self/maps", "r");
    if (m) { while (fgets(line, sizeof line, m)) if (strstr(line, " r-xp ")) fprintf(f, "#%s", line); fclose(m); }
    uint32_t k = n < CAP ? n : CAP;
    for (uint32_t i = 0; i < k; ++i) fprintf(f, "%llx\n", (unsigned long long)buf[i]);
    fclose(f);
}
__attribute__((constructor)) static void start(void) {
    if (!getenv("LUX_SAMPLES")) return;
    buf = (uint64_t *)malloc(sizeof(uint64_t) * CAP);
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = on_prof;
    sa.sa_flags = SA_SIGINFO | SA_RESTART;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGPROF, &sa, NULL);
    struct itimerval it = {{0, 1000}, {0, 1000}};
    setitimer(ITIMER_PROF, &it, NULL);
    atexit(dump);
}
"""
REPORT = []


def say(line=""):
    print(line, flush=True)
    REPORT.append(line)


def sh(cmd, cwd=None, env=None, check=True):
    r = subprocess.run(cmd, shell=True, cwd=cwd, env=env, capture_output=True, text=True)
    if check and r.returncode != 0:
        print(r.stdout[-3000:], r.stderr[-3000:], sep="\n")
        raise SystemExit(f"FAILED: {cmd}")
    return r.stdout.strip()


def read(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


# ---------------------------------------------------------------- 1. the machine
def usable_cpus():
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    quota = None
    cm = read("/sys/fs/cgroup/cpu.max")
    if cm and not cm.startswith("max"):
        q, p = cm.split()[:2]
        quota = int(q) / int(p)
    else:
        q, p = read("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"), read("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
        if q and p and int(q) > 0:
            quota = int(q) / int(p)
    return n, quota


def system_report():
    say("== 1. the machine")
    info = read("/proc/cpuinfo") or ""
    model = re.search(r"^model name\s*:\s*(.*)$", info, re.M)
    say(f"   CPU: {model.group(1) if model else 'unknown'}")
    for line in sh("LC_ALL=C lscpu 2>/dev/null", check=False).split("\n"):
        k = line.split(":")[0].strip()
        if k in ("CPU(s)", "Thread(s) per core", "Core(s) per socket", "Socket(s)", "NUMA node(s)", "L1d cache",
                 "L2 cache", "L3 cache", "CPU max MHz", "Hypervisor vendor"):
            say("   " + re.sub(r"\s+", " ", line.strip()))
    flags = (re.search(r"^flags\s*:(.*)$", info, re.M) or [None, ""])[1].split()
    say("   SIMD: " + " ".join(f for f in ("avx2", "bmi2", "avx512f", "avx512bw", "avx512_vnni", "avx_vnni")
                               if f in flags))
    n, quota = usable_cpus()
    shown = len(re.findall(r"^processor\s*:", info, re.M))
    say(f"   vCPUs: {shown} shown, {n} in this process's affinity, cgroup quota "
        f"{'none' if quota is None else f'{quota:g} CPUs'}")
    mem = read("/proc/meminfo") or ""
    for k in ("MemTotal", "MemAvailable"):
        m = re.search(rf"^{k}:\s*(.*)$", mem, re.M)
        if m:
            say(f"   {k}: {m.group(1)}")
    say(f"   THP: {read('/sys/kernel/mm/transparent_hugepage/enabled') or 'not readable'}; kernel "
        f"{sh('uname -r', check=False)}; python {sys.version.split()[0]}; free in home "
        f"{shutil.disk_usage(HOME).free / 1e9:.1f} GB")
    la = os.getloadavg()
    say(f"   load average {la[0]:.2f} {la[1]:.2f} {la[2]:.2f}")
    cpus = n if quota is None else max(1, min(n, int(quota)))
    return min(cpus, MAX_COPIES) if MAX_COPIES > 0 else cpus


# ---------------------------------------------------------------- 2. setup
def pip_install(*pkgs):
    py = sys.executable
    if shutil.which("uv") and subprocess.run(["uv", "pip", "install", "-q", "--python", py, *pkgs],
                                             capture_output=True).returncode == 0:
        return
    in_venv = sys.prefix != sys.base_prefix
    tries = [[py, "-m", "pip", "install", "-q", *pkgs]] if in_venv else [
        [py, "-m", "pip", "install", "-q", "--user", *pkgs],
        [py, "-m", "pip", "install", "-q", "--user", "--break-system-packages", *pkgs]]
    for t in tries:
        if subprocess.run(t, capture_output=True).returncode == 0:
            return
    if subprocess.run([py, "-m", "pip", "--version"], capture_output=True).returncode != 0:
        subprocess.run([py, "-m", "ensurepip", "--user"], capture_output=True)
        for t in tries:
            if subprocess.run(t, capture_output=True).returncode == 0:
                return
    raise SystemExit(f"FAILED: pip could not install {' '.join(pkgs)} (no pip here? try: {py} -m ensurepip --user)")


def add_paths():
    for d in (os.path.join(HOME, ".local", "bin"), os.path.join(sys.prefix, "bin"), os.path.join(LL, "bin")):
        if d not in os.environ.get("PATH", "").split(":"):
            os.environ["PATH"] = d + ":" + os.environ.get("PATH", "")


def setup_tools():
    say("\n== 2. setup")
    add_paths()
    need = [] if importlib.util.find_spec("zstandard") else ["zstandard"]
    need += [p for p in ("cmake", "ninja") if not shutil.which(p)]
    if need:
        pip_install(*need)
        add_paths()
        importlib.invalidate_caches()
        import site
        if site.getusersitepackages() not in sys.path:   # a --user install made after start-up
            sys.path.append(site.getusersitepackages())
    for tool in ("cmake", "ninja"):
        if not shutil.which(tool):
            raise SystemExit(f"FAILED: {tool} not found after pip install")
    say(f"   cmake {sh('cmake --version').split()[2]}, ninja {sh('ninja --version')}")
    clang = os.path.join(LL, "bin", "clang++")
    if not (os.path.exists(clang) and os.path.exists(os.path.join(LL, "bin", "llvm-symbolizer"))):
        stream_llvm()
    say(f"   {sh(clang + ' --version').splitlines()[0]} in {LL}")
    return os.path.join(LL, "bin", "clang"), clang, pick_stdlib()


def stream_llvm():
    import zstandard
    top = f"LLVM-{LLV}-Linux-X64/"
    exact = {"bin/clang", "bin/clang++", "bin/lld", "bin/ld.lld", "bin/llvm-symbolizer", "bin/llvm-profdata"}
    prefixes = ("lib/clang/", "include/c++/", "include/x86_64-unknown-linux-gnu/", "lib/x86_64-unknown-linux-gnu/")
    if shutil.disk_usage(HOME).free < 2.0e9:
        raise SystemExit("FAILED: clang 23 needs about 2 GB free in the home directory")
    part = LL + ".part"
    shutil.rmtree(part, ignore_errors=True)
    os.makedirs(part)
    say(f"   clang {LLV}: streaming LLVM's Linux build (1.2 GB, never stored) into {LL} ...")
    t = time.time()
    req = urllib.request.Request(LLVM_URL, headers={"User-Agent": "luminex-box-probe"})
    kept = 0
    with urllib.request.urlopen(req, timeout=120) as resp:
        reader = zstandard.ZstdDecompressor(max_window_size=2 ** 31).stream_reader(resp)
        with tarfile.open(fileobj=reader, mode="r|") as tf:
            for m in tf:
                if not m.name.startswith(top):
                    continue
                rel = m.name[len(top):]
                if rel in exact or re.fullmatch(r"bin/clang-\d+", rel) or rel.startswith(prefixes):
                    m.name = rel
                    try:
                        tf.extract(m, part, filter="tar")
                    except TypeError:
                        tf.extract(m, part)
                    kept += 1
    for b in ("clang", "clang++", "ld.lld", "llvm-symbolizer"):
        if not os.path.exists(os.path.join(part, "bin", b)):
            raise SystemExit(f"FAILED: the LLVM download did not give bin/{b}")
    shutil.rmtree(LL, ignore_errors=True)
    os.rename(part, LL)
    say(f"   {kept} files kept, {sh('du -sh ' + LL).split()[0]} on disk, {time.time() - t:.0f} s")


def pick_stdlib():
    """The first C++ standard library that builds and runs C++23 code (<format>) with clang 23 and lld: the system's
    libstdc++ (GCC 13 or newer), else LLVM's libc++ linked in (its ABI library last on the line), else libc++ with
    LLVM's own runtime and unwinder. Returns the CMake options that make the engine's build use it."""
    bindir = os.path.join(LL, "bin")
    for name in ("clang++.cfg", "clang.cfg"):          # an earlier version of this probe wrote these: none now
        if os.path.exists(os.path.join(bindir, name)):
            os.remove(os.path.join(bindir, name))
    test, exe = os.path.join(W, "fmt.cpp"), os.path.join(W, "fmt")
    with open(test, "w") as f:
        f.write('#include <format>\n#include <cstdio>\nint main() { std::puts(std::format("{}", 23).c_str()); }\n')
    modes = [("the system libstdc++", "", "", ""),
             ("LLVM's libc++, linked in", "-stdlib=libc++", "-static-libstdc++",
              "-Wl,-Bstatic -lc++abi -Wl,-Bdynamic"),
             ("LLVM's libc++ with LLVM's runtime", "-stdlib=libc++",
              "-static-libstdc++ -rtlib=compiler-rt -unwindlib=libunwind -static-libgcc",
              "-Wl,-Bstatic -lc++abi -lunwind -Wl,-Bdynamic")]
    last = ""
    for label, cxxflags, ldflags, libs in modes:
        cmd = (f"{os.path.join(bindir, 'clang++')} -std=c++23 -O2 -fuse-ld=lld {cxxflags} {ldflags} {test} "
               f"-o {exe} {libs}")
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        if r.returncode == 0 and subprocess.run([exe], capture_output=True, text=True).stdout.strip() == "23":
            say(f"   C++ library: {label}")
            opts = []
            if cxxflags:
                opts.append(f'-DLUX_EXTRA_CXX="{cxxflags}"')
            if ldflags:
                opts.append(f'-DCMAKE_EXE_LINKER_FLAGS="{ldflags}"')
            if libs:
                opts.append(f'-DCMAKE_CXX_STANDARD_LIBRARIES="{libs}"')
            return opts
        last = r.stderr
    raise SystemExit("FAILED: clang 23 cannot build and run a C++23 program here. Last error:\n" + last[-1500:] +
                     "\n(missing C library headers? on Debian/Ubuntu with root: apt-get install libc6-dev)")


def fetch(url, path):
    req = urllib.request.Request(url, headers={"User-Agent": "luminex-box-probe"})
    with urllib.request.urlopen(req, timeout=120) as r, open(path, "wb") as f:
        shutil.copyfileobj(r, f)


def get_source_and_net():
    src = os.path.join(W, "src")
    tgz = os.path.join(W, "src.tar.gz")
    if not os.path.exists(os.path.join(src, "CMakeLists.txt")) or read(os.path.join(W, "src.commit")) != COMMIT:
        shutil.rmtree(src, ignore_errors=True)
        fetch(f"https://codeload.github.com/changcheng967/Luminex/tar.gz/{COMMIT}", tgz)
        with tarfile.open(tgz) as tf:
            for m in tf.getmembers():
                m.name = m.name.split("/", 1)[1] if "/" in m.name else ""
            members = [m for m in tf.getmembers() if m.name]
            try:
                tf.extractall(src, members=members, filter="tar")
            except TypeError:
                tf.extractall(src, members=members)
        os.remove(tgz)
        with open(os.path.join(W, "src.commit"), "w") as f:
            f.write(COMMIT)
    ci = read(os.path.join(src, ".github", "scripts", "ci.sh")) or ""
    url = re.search(r"^pin_url=(\S+)", ci, re.M).group(1)
    sha = re.search(r"^pin_sha256=([0-9a-f]{64})", ci, re.M).group(1)
    net = os.path.join(W, os.path.basename(url))
    if not os.path.exists(net) or hashlib.sha256(open(net, "rb").read()).hexdigest() != sha:
        fetch(url, net)
    if hashlib.sha256(open(net, "rb").read()).hexdigest() != sha:
        raise SystemExit("FAILED: the network's sha256 does not match ci.sh's pin")
    say(f"   Luminex {COMMIT[:7]} (GitHub tarball); network {os.path.basename(net)} "
        f"({os.path.getsize(net) / 1e6:.1f} MB, sha256 checked)")
    return src, net


def build(cc, cxx, stdlib_opts, src, cpus):
    b = os.path.join(W, "build")
    shutil.rmtree(b, ignore_errors=True)
    t = time.time()
    extra = next((o.split("=", 1)[1].strip('"') for o in stdlib_opts if o.startswith("-DLUX_EXTRA_CXX=")), "")
    rest = " ".join(o for o in stdlib_opts if not o.startswith("-DLUX_EXTRA_CXX="))
    sh(f"cmake -S {src} -B {b} -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER={cc} "
       f"-DCMAKE_CXX_COMPILER={cxx} -DLUMINEX_MARCH=x86-64-v3 -DCMAKE_CXX_FLAGS=\"-g {extra}\" {rest}")
    sh(f"cmake --build {b} -j {max(2, cpus)}")
    exe = os.path.join(b, "luminex")
    bench = sh(f"{exe} bench 2>&1 | grep -i 'nodes searched'", check=False)
    nodes = int(re.search(r"(\d+)", bench).group(1)) if re.search(r"(\d+)", bench) else None
    ok = "" if COMMIT_BENCH is None else (" = the commit's bench" if nodes == COMMIT_BENCH
                                          else f" (EXPECTED {COMMIT_BENCH}: this build differs!)")
    say(f"   built x86-64-v3 + debug symbols in {time.time() - t:.0f} s; {bench}{ok}")
    lib = os.path.join(W, "libluxsamp.so")
    with open(os.path.join(W, "sampler.c"), "w") as f:
        f.write(SAMPLER_C)
    sh(f"{cc} -O2 -fuse-ld=lld -shared -fPIC -o {lib} {os.path.join(W, 'sampler.c')}")
    with open(os.path.join(W, "tsc.c"), "w") as f:
        f.write(TSC_C)
    sh(f"{cc} -O2 -fuse-ld=lld -o {os.path.join(W, 'tsc')} {os.path.join(W, 'tsc.c')}")
    tsc = float(sh(os.path.join(W, "tsc")))
    return exe, lib, tsc


# ---------------------------------------------------------------- 3-5. measuring
class Engine:
    def __init__(self, exe, net, env_extra=None, errfile=None, cpu=None):
        env = dict(os.environ, **(env_extra or {}))
        self.err = open(errfile, "w") if errfile else subprocess.DEVNULL
        pin = (lambda: os.sched_setaffinity(0, {cpu})) if cpu is not None else None   # before it allocates anything
        self.p = subprocess.Popen([exe], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err, text=True,
                                  bufsize=1, env=env, preexec_fn=pin)
        self.send("uci"); self.until("uciok")
        for k, v in (("Threads", 1), ("Hash", 16), ("NNUEFile", net)):
            self.send(f"setoption name {k} value {v}")
        self.send("isready"); self.until("readyok")
        self.nodes, self.seconds = 0, 0.0

    def send(self, s):
        self.p.stdin.write(s + "\n"); self.p.stdin.flush()

    def until(self, prefix, keep=None):
        for line in self.p.stdout:
            if keep is not None:
                keep.append(line)
            if line.startswith(prefix):
                return line
        raise SystemExit("FAILED: the engine closed its output")

    def search(self, fen):
        self.send("ucinewgame"); self.send("isready"); self.until("readyok")
        self.send(f"position fen {fen}")
        lines = []
        t = time.perf_counter()
        self.send(f"go nodes {NODES}")
        self.until("bestmove", lines)
        info = [l.split() for l in lines if l.startswith("info depth") and " nodes " in l]
        self.nodes += int(info[-1][info[-1].index("nodes") + 1]) if info else 0
        self.seconds += time.perf_counter() - t

    def quit(self):
        try:
            self.send("quit"); self.p.wait(timeout=30)
        except Exception:
            self.p.kill()
        if self.err is not subprocess.DEVNULL:
            self.err.close()


def run_step(exe, net, k, seconds, env_extra=None, errs=None, cpus=None):
    engines = [Engine(exe, net, env_extra, errs[i] if errs else None, cpus[i] if cpus else None) for i in range(k)]
    stop = time.time() + seconds

    def loop(i, e):
        j = i
        while time.time() < stop:
            e.search(FENS[j % len(FENS)])
            j += 1

    threads = [threading.Thread(target=loop, args=(i, e)) for i, e in enumerate(engines)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    per = [(e.nodes, e.seconds) for e in engines]
    for e in engines:
        e.quit()
    return per


def parse_prof(text):
    def g(pat):
        m = re.search(pat, text)
        return float(m.group(1)) if m else 0.0
    main_parts = {"forward pass": g(r"evals=\d+ \(([\d.]+)M cyc") * 1e6,
                  "catch-up": g(r"catch-ups=\d+ \(([\d.]+)M cyc") * 1e6,
                  "move updates": g(r"updates=\d+ \(([\d.]+)M cyc") * 1e6,
                  "full refreshes": g(r"refreshes=\d+ \(([\d.]+)M cyc") * 1e6}
    sub = {"  king refreshes": g(r"king-refreshes=(\d+)") * g(r"king-refreshes=\d+ \(([\d.]+) cyc/kr"),
           "  row updates": g(r"incrementals=(\d+)") * g(r"incrementals=\d+ \(([\d.]+) cyc/inc"),
           "  relation rows found": g(r"rows found for (\d+) plies") * g(r"plies \(([\d.]+) cyc/ply"),
           "  relation rows applied": g(r"applied in (\d+) walks") * g(r"walks \(([\d.]+) cyc/walk")}
    return main_parts, sub, g(r"evals=(\d+)")


def nnue_split(tsc, per, profs, k):
    nodes, secs = sum(n for n, _ in per), sum(s for _, s in per)
    tot = {}
    for text in profs:
        p, sub, ev = parse_prof(text)
        for key, v in list(p.items()) + list(sub.items()) + [("evals", ev)]:
            tot[key] = tot.get(key, 0.0) + v
    cyc = tsc * secs / max(1, nodes)
    say(f"   {k} copies: {nodes / max(secs, 1e-9) / 1e6:.3f} M nodes/s a copy with the timers on; "
        f"{tot.get('evals', 0) / max(1, nodes):.2f} evaluations a node; {cyc:.0f} TSC cycles a node "
        f"(TSC {tsc / 1e9:.3f} GHz)")
    keys = ["forward pass", "catch-up", "  king refreshes", "  row updates", "  relation rows found",
            "  relation rows applied", "move updates", "full refreshes"]
    for key in keys:
        v = tot.get(key, 0.0) / max(1, nodes)
        say(f"   {key:28s} {v:8.0f} ({v / cyc:5.1%})")
    rest = cyc - sum(tot.get(x, 0.0) for x in keys if not x.startswith("  ")) / max(1, nodes)
    say(f"   {'rest (search, move gen)':28s} {rest:8.0f} ({rest / cyc:5.1%})")


def symbolize(exe, files):
    """Samples -> counts by function and line, inlined frames included (llvm-symbolizer --inlining)."""
    lo = hi = None
    counts, outside = {}, {}
    for path in files:
        maps = []
        for line in open(path):
            if line.startswith("#"):
                p = line[1:].split()
                a, b = (int(x, 16) for x in p[0].split("-"))
                maps.append((a, b, p[5] if len(p) > 5 else "[anon]"))
                continue
            addr = int(line, 16)
            owner = next((m for m in maps if m[0] <= addr < m[1]), None)
            if owner and os.path.realpath(owner[2]) == os.path.realpath(exe):
                counts[addr] = counts.get(addr, 0) + 1
            else:
                name = os.path.basename(owner[2]) if owner else "[unknown]"
                outside[name] = outside.get(name, 0) + 1
    total = sum(counts.values()) + sum(outside.values())
    addrs = sorted(counts)
    sym = os.path.join(LL, "bin", "llvm-symbolizer")
    r = subprocess.run([sym, f"--obj={exe}", "--inlining", "--functions=short", "--demangle",
                        "--output-style=JSON"], input="\n".join(hex(a) for a in addrs), capture_output=True,
                       text=True)
    frames = {}
    for line, a in zip(r.stdout.splitlines(), addrs):
        try:
            frames[a] = json.loads(line).get("Symbol", [])
        except ValueError:
            frames[a] = []
    return counts, outside, frames, total


def sample_report(counts, outside, frames, total, src):
    say(f"   {total:,} samples (one a millisecond of CPU in each copy); outside the engine's code: "
        + (", ".join(f"{k} {v / total:.1%}" for k, v in sorted(outside.items(), key=lambda t: -t[1])[:5]) or "none"))

    def short(path):
        p = (path or "?").replace(src + "/", "")
        return p.split("/src/", 1)[-1] if "/src/" in p else os.path.basename(p)

    def tally(key):
        out = {}
        for a, c in counts.items():
            fr = frames.get(a) or [{}]
            k = key(fr)
            out[k] = out.get(k, 0) + c
        return sorted(out.items(), key=lambda t: -t[1])

    say("\n   by the function the time is in (inlined code counts as the inlined function):")
    for k, c in tally(lambda fr: fr[0].get("FunctionName", "?"))[:40]:
        say(f"   {c / total:6.2%}  {k[:110]}")
    say("\n   by the outermost function (the real call the time is under):")
    for k, c in tally(lambda fr: fr[-1].get("FunctionName", "?"))[:15]:
        say(f"   {c / total:6.2%}  {k[:110]}")
    say("\n   by source line (innermost frame):")
    for k, c in tally(lambda fr: f"{short(fr[0].get('FileName'))}:{fr[0].get('Line', 0)}  "
                                  f"{(fr[0].get('FunctionName') or '?')[:60]}")[:60]:
        say(f"   {c / total:6.2%}  {k}")
    say("\n   by source file:")
    for k, c in tally(lambda fr: short(fr[0].get("FileName")))[:15]:
        say(f"   {c / total:6.2%}  {k}")


# ---------------------------------------------------------------- A/B mode (PROBE_MODE=ab)
# PROBE_AB="name=REF[:pgo][:pin|:spread],...": REF a commit or branch of changcheng967/Luminex ("main" = the commit
# above); pgo = a profile-guided build (trained on bench + game positions with the network, as the OpenBench client
# trains); pin = each copy on its own vCPU of NUMA node 0, set before the engine allocates; spread = alternating
# nodes. Every variant must search the same nodes (bench); then PROBE_ROUNDS rounds, the order reversed each round.
AB_DEFAULT = "base=main,pin=main:pin,spread=main:spread,pgo=main:pgo,pgo+pin=main:pgo:pin"


def node_cpus():
    allowed = os.sched_getaffinity(0)
    nodes = {}
    base = "/sys/devices/system/node"
    for d in sorted(os.listdir(base)) if os.path.isdir(base) else []:
        if re.fullmatch(r"node\d+", d):
            cl = read(os.path.join(base, d, "cpulist")) or ""
            cpus = []
            for part in cl.split(","):
                if "-" in part:
                    a, b = part.split("-")
                    cpus += range(int(a), int(b) + 1)
                elif part.strip():
                    cpus.append(int(part))
            nodes[int(d[4:])] = [c for c in cpus if c in allowed]
    return nodes or {0: sorted(allowed)}


def pin_plan(how, k):
    nodes = node_cpus()
    if how == "pin":
        return nodes[min(nodes)][:k]
    if how == "spread":
        lists = [nodes[n] for n in sorted(nodes)]
        out, i = [], 0
        while len(out) < k:
            for l in lists:
                if i < len(l) and len(out) < k:
                    out.append(l[i])
            i += 1
        return out
    return None


def source_for(ref):
    sha = COMMIT if ref == "main" else ref
    d = os.path.join(W, f"src-{sha[:12]}")
    if not os.path.exists(os.path.join(d, "CMakeLists.txt")):
        tgz = d + ".tar.gz"
        fetch(f"https://codeload.github.com/changcheng967/Luminex/tar.gz/{sha}", tgz)
        with tarfile.open(tgz) as tf:
            top = tf.getmembers()[0].name.split("/")[0]
            for m in tf.getmembers():
                m.name = m.name.split("/", 1)[1] if "/" in m.name else ""
            members = [m for m in tf.getmembers() if m.name]
            try:
                tf.extractall(d, members=members, filter="tar")
            except TypeError:
                tf.extractall(d, members=members)
        os.remove(tgz)
        with open(os.path.join(d, ".top"), "w") as f:
            f.write(top)
    return d, (read(os.path.join(d, ".top")) or sha).split("-")[-1][:10]


def cmake_build(cc, cxx, stdlib_opts, src, bdir, cpus, cxxflags="", ldflags=""):
    shutil.rmtree(bdir, ignore_errors=True)
    extra = next((o.split("=", 1)[1].strip('"') for o in stdlib_opts if o.startswith("-DLUX_EXTRA_CXX=")), "")
    std_ld = next((o.split("=", 1)[1].strip('"') for o in stdlib_opts if o.startswith("-DCMAKE_EXE_LINKER_FLAGS=")), "")
    libs = [o for o in stdlib_opts if o.startswith("-DCMAKE_CXX_STANDARD_LIBRARIES=")]
    sh(f"cmake -S {src} -B {bdir} -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER={cc} "
       f"-DCMAKE_CXX_COMPILER={cxx} -DLUMINEX_MARCH=x86-64-v3 -DCMAKE_CXX_FLAGS=\"{extra} {cxxflags}\" "
       f"-DCMAKE_EXE_LINKER_FLAGS=\"{std_ld} {ldflags}\" {' '.join(libs)}")
    sh(f"cmake --build {bdir} -j {max(2, cpus)}")
    return os.path.join(bdir, "luminex")


def bench_of(exe, env=None):
    out = sh(f"{exe} bench 2>&1 | grep -i 'nodes searched'", env=env, check=False)
    m = re.search(r"(\d+)", out)
    return int(m.group(1)) if m else None


def build_variant(cc, cxx, stdlib_opts, ref, pgo, net, cpus):
    src, short = source_for(ref)
    tag = f"{short}{'-pgo' if pgo else ''}"
    if not pgo:
        return cmake_build(cc, cxx, stdlib_opts, src, os.path.join(W, f"b-{tag}"), cpus), short
    prof = os.path.join(W, f"prof-{short}")
    shutil.rmtree(prof, ignore_errors=True)
    os.makedirs(prof)
    gen = cmake_build(cc, cxx, stdlib_opts, src, os.path.join(W, f"b-{short}-gen"), cpus,
                      "-fprofile-instr-generate", "-fprofile-instr-generate")
    env = dict(os.environ, LLVM_PROFILE_FILE=os.path.join(prof, "%p.profraw"))
    bench_of(gen, env)
    e = Engine(gen, net, {"LLVM_PROFILE_FILE": os.path.join(prof, "%p.profraw")})
    for fen in FENS[:14]:
        e.send("ucinewgame"); e.send("isready"); e.until("readyok")
        e.send(f"position fen {fen}"); e.send("go nodes 300000"); e.until("bestmove")
    e.quit()
    pd = os.path.join(prof, "luminex.profdata")
    sh(f"{os.path.join(LL, 'bin', 'llvm-profdata')} merge -o {pd} {os.path.join(prof, '*.profraw')}")
    use = cmake_build(cc, cxx, stdlib_opts, src, os.path.join(W, f"b-{tag}"), cpus,
                      f"-fprofile-instr-use={pd} -Wno-profile-instr-unprofiled -Wno-profile-instr-out-of-date")
    return use, short


def run_ab(cc, cxx, stdlib_opts, net, cpus):
    spec = os.environ.get("PROBE_AB", AB_DEFAULT)
    rounds = int(os.environ.get("PROBE_ROUNDS", 3))
    variants = []
    builds = {}
    say(f"\n== 3. A/B: {spec}; {rounds} rounds of {STEP:.0f} s, {cpus} copies at once")
    nodes = node_cpus()
    say("   NUMA nodes (usable vCPUs): " + ", ".join(f"node {n}: {len(c)}" for n, c in sorted(nodes.items())))
    for item in spec.split(","):
        name, rest = item.split("=", 1)
        parts = rest.split(":")
        ref, pgo = parts[0], "pgo" in parts[1:]
        how = "pin" if "pin" in parts[1:] else "spread" if "spread" in parts[1:] else None
        key = (ref, pgo)
        if key not in builds:
            t = time.time()
            exe, short = build_variant(cc, cxx, stdlib_opts, ref, pgo, net, cpus)
            builds[key] = (exe, short, bench_of(exe))
            say(f"   built {ref} ({short}){' + PGO' if pgo else ''} in {time.time() - t:.0f} s: bench {builds[key][2]}")
        variants.append((name, builds[key][0], how))
    benches = {b[2] for b in builds.values()}
    if len(benches) > 1:
        say(f"   NOTE: the builds search different trees (benches {sorted(benches)}): compare speed only")
    res = {name: [] for name, _, _ in variants}
    order = list(range(len(variants)))
    for r in range(rounds):
        for i in (order if r % 2 == 0 else order[::-1]):
            name, exe, how = variants[i]
            per = run_step(exe, net, cpus, STEP, cpus=pin_plan(how, cpus))
            v = sum(n / max(s, 1e-9) for n, s in per) / len(per)
            res[name].append(v)
            say(f"   round {r + 1}: {name:12s} {v / 1e6:.3f} M nodes/s a copy")
    base = res[variants[0][0]]
    bm = sum(base) / len(base)
    say("\n   variant        M nodes/s a copy (mean, min-max)      v the first")
    for name, _, _ in variants:
        v = res[name]
        m = sum(v) / len(v)
        say(f"   {name:12s}   {m / 1e6:.3f}  ({min(v) / 1e6:.3f}-{max(v) / 1e6:.3f})            x{m / bm:.3f}")


def main():
    os.makedirs(W, exist_ok=True)
    os.chdir(W)
    if subprocess.run("pgrep -f '[c]lient.py' > /dev/null", shell=True).returncode == 0 and \
            os.environ.get("PROBE_ANYWAY") != "1":
        raise SystemExit("An OpenBench client seems to be running here: stop it first (the probe measures the whole "
                         "machine), then run this again. (PROBE_ANYWAY=1 runs it regardless.)")
    say(f"Luminex box probe, {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}")
    cpus = system_report()
    cc, cxx, stdlib_opts = setup_tools()
    src, net = get_source_and_net()
    if os.environ.get("PROBE_MODE") == "ab":
        run_ab(cc, cxx, stdlib_opts, net, cpus)
        with open(os.path.join(W, "report_ab.txt"), "w") as f:
            f.write("\n".join(REPORT) + "\n")
        say(f"\nDONE: the report is in {os.path.join(W, 'report_ab.txt')}: paste it back.")
        return
    exe, lib, tsc = build(cc, cxx, stdlib_opts, src, cpus)

    say(f"\n== 3. speed with the network (Threads=1, Hash=16, go nodes {NODES}, {len(FENS)} game positions)")
    one = run_step(exe, net, 1, STEP)
    alone = one[0][0] / max(one[0][1], 1e-9)
    say(f"   one copy alone: {alone / 1e6:.3f} M nodes/s")
    full = run_step(exe, net, cpus, STEP)
    each = sum(n / max(s, 1e-9) for n, s in full) / len(full)
    say(f"   {cpus} copies at once: {each / 1e6:.3f} M nodes/s a copy ({each / alone:.0%} of alone), "
        f"{each * cpus / 1e6:.2f} M nodes/s in all")

    say(f"\n== 4. the network's timers (NNUE_PROFILE), {cpus} copies at once")
    errs = [os.path.join(W, f"prof_{i}.txt") for i in range(cpus)]
    per = run_step(exe, net, cpus, STEP, {"NNUE_PROFILE": "1"}, errs)
    nnue_split(tsc, per, [read(f) or "" for f in errs], cpus)

    say(f"\n== 5. sampling profile, {cpus} copies at once for {SAMPLE_STEP:.0f} s")
    for f in os.listdir(W):
        if f.startswith("samples."):
            os.remove(os.path.join(W, f))
    per = run_step(exe, net, cpus, SAMPLE_STEP, {"LD_PRELOAD": lib, "LUX_SAMPLES": os.path.join(W, "samples")})
    each_s = sum(n / max(s, 1e-9) for n, s in per) / len(per)
    say(f"   {each_s / 1e6:.3f} M nodes/s a copy while sampled ({each_s / each:.1%} of unsampled)")
    files = [os.path.join(W, f) for f in os.listdir(W) if f.startswith("samples.")]
    if not files:
        say("   no sample files were written (LD_PRELOAD refused here?)")
    else:
        counts, outside, frames, total = symbolize(exe, files)
        sample_report(counts, outside, frames, total, src)

    with open(os.path.join(W, "report.txt"), "w") as f:
        f.write("\n".join(REPORT) + "\n")
    say(f"\nDONE: the report is in {os.path.join(W, 'report.txt')}: paste it back.")


if __name__ == "__main__":
    main()
