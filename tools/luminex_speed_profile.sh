#!/bin/bash
# Luminex speed profile for a scratch machine like the OpenBench workers (EPYC 7702, Zen 2). No root needed.
#
# Run:     bash luminex_speed_profile.sh [REF] [NODES]      (defaults: main, 500000 nodes a position)
# Time:    about 10 minutes on 16 cores, plus LLVM's 1.2 GB download on a fresh machine.
# Needs:   python3, curl, tar, about 4 GB free in $HOME, and nothing else running on the machine.
# Result:  ~/luxprof/report.txt, printed at the end, and ~/luxprof/details.txt.gz. Send both back, or paste the report.
#          Nothing is sent anywhere by this script.
#
# What it does:
#   1. Sets up clang 23 with lld and LLVM's tools, and cmake, as the OpenBench worker script does (without root: LLVM's own
#      Linux build into ~/.local).
#   2. Downloads Luminex and its pinned network and builds it exactly as the workers do: the same options and the client's
#      profile-guided recipe, plus debug info, which leaves the machine code as it is.
#   3. Measures what this CPU charges for each operation the engine is made of: loads by data size, network rows, vector
#      and bit instructions, missed branches. Once alone and once with every core busy.
#   4. Searches 30 positions at fixed nodes with the network, one thread and Hash 16 a copy, as the tests play: with 1, a
#      quarter, half and all of the cores busy. Samples one copy 4,000 times a second, alone and under full load (no perf).
#   5. Runs the same searches on a build that counts every source line and branch, so each line gets its runs a node and
#      its cycles a run beside its share of the time.
#
# Settings by environment: LUXPROF_COPIES (default: the usable cores, 16 at most), LUXPROF_FORCE=1 (run beside a
# worker), LUXPROF_FRESH=1 (ignore a clang that is already here and set up LLVM's own build).
set -uo pipefail
REF=${1:-main}
NODES=${2:-500000}
W="$HOME/luxprof"
R="$W/report.txt"
mkdir -p "$W" "$HOME/.local/bin"
export PATH="$HOME/.local/bin:$PATH"
cd "$W" || exit 1
START=$(date +%s)
: > "$R"
say() { echo "[$(( $(date +%s) - START ))s] $*"; }
rep() { echo "$*" >> "$R"; }
fail() { say "FAIL: $*"; rep "FAIL: $*"; exit 1; }

# ---------------------------------------------------------------- 0. the machine
PRETTY_NAME="unknown Linux"; ID=""
[ -r /etc/os-release ] && . /etc/os-release
if [ "$(id -u)" = 0 ]; then SUDO=""
elif command -v sudo > /dev/null && sudo -n true 2> /dev/null; then SUDO=sudo
else SUDO=none; fi
[ "${LUXPROF_FRESH:-}" = 1 ] && SUDO=none
PY=$(command -v python3) || fail "python3 is missing"
for t in curl tar awk grep; do command -v "$t" > /dev/null || fail "$t is missing"; done
CPUS=$("$PY" - <<'PY'
import os
n, q = len(os.sched_getaffinity(0)), None
try:
    a, b = open("/sys/fs/cgroup/cpu.max").read().split()
    q = None if a == "max" else int(a) / int(b)
except Exception:
    try:
        a = int(open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read())
        b = int(open("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read())
        q = a / b if a > 0 else None
    except Exception:
        pass
print(max(1, min(n, int(q)) if q else n))
PY
)
COPIES=${LUXPROF_COPIES:-$CPUS}; [ "$COPIES" -gt 16 ] && [ -z "${LUXPROF_COPIES:-}" ] && COPIES=16
MEM_MB=$(awk '/MemAvailable/ {print int($2 / 1024)}' /proc/meminfo)
[ $((COPIES * 600)) -gt "$MEM_MB" ] && COPIES=$((MEM_MB / 600))
[ "$COPIES" -ge 1 ] || fail "too little free memory ($MEM_MB MB)"
MODEL=$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | sed 's/^ *//')
say "machine: $MODEL, $CPUS usable cores of $(nproc --all) shown, $MEM_MB MB free, $PRETTY_NAME, $( [ "$SUDO" = none ] && echo 'no root' || echo root )"
rep "LUMINEX SPEED PROFILE $(date -u '+%Y-%m-%d %H:%M UTC')"
rep "machine: $MODEL | usable cores $CPUS of $(nproc --all) | copies at full load $COPIES | $PRETTY_NAME | kernel $(uname -r)"
rep "flags: $(grep -m1 '^flags' /proc/cpuinfo | tr ' ' '\n' | grep -E '^(avx2|bmi2|avx512f|avx512bw|avx512_vnni|avx_vnni)$' | tr '\n' ' ')| huge pages: $(cat /sys/kernel/mm/transparent_hugepage/enabled 2> /dev/null)"
command -v lscpu > /dev/null && rep "caches: $(lscpu | grep -E '^ *(L1d|L2|L3|NUMA node\(s\)|Thread|Core|Socket)' | tr -s ' ' | sed 's/^ //' | tr '\n' ';')"
if pgrep -f "[c]lient.py" > /dev/null 2>&1 || pgrep "fastchess" > /dev/null 2>&1; then
    [ "${LUXPROF_FORCE:-}" = 1 ] || fail "an OpenBench worker is running here, stop it first (or set LUXPROF_FORCE=1)"
fi
FREE_KB=$(df -Pk "$HOME" | awk 'NR == 2 {print $4}')
[ "$FREE_KB" -ge 4000000 ] || fail "about 4 GB free is needed in $HOME (free: $((FREE_KB / 1024)) MB)"

pipi() {   # pip install for this Python: a venv as it is, else --user, else past PEP 668
    if command -v uv > /dev/null && uv pip install -q -U --python "$PY" "$@" 2> /dev/null; then return 0; fi
    "$PY" -m pip --version > /dev/null 2>&1 || "$PY" -m ensurepip --user > /dev/null 2>&1
    if "$PY" -c 'import sys; sys.exit(sys.prefix == sys.base_prefix)'; then "$PY" -m pip install -q -U "$@"
    else "$PY" -m pip install -q -U --user "$@" 2> /dev/null \
         || "$PY" -m pip install -q -U --user --break-system-packages "$@"; fi
}

# ---------------------------------------------------------------- 1. the toolchain
UNZST='import sys, zstandard; zstandard.ZstdDecompressor(max_window_size=2**31).copy_stream(sys.stdin.buffer, sys.stdout.buffer)'
fetch_llvm() {   # fetch_llvm VERSION: the parts of LLVM's own Linux build that compiling and symbolizing need
    local top="LLVM-$1-Linux-X64" d="$HOME/.local/llvm-$1"
    rm -rf "$d.part"; mkdir -p "$d.part"
    curl -fsSL --retry 3 "https://github.com/llvm/llvm-project/releases/download/llvmorg-$1/$top.tar.zst" 2>> "$W/llvm.log" \
        | "$PY" -c "$UNZST" 2>> "$W/llvm.log" \
        | tar -x -C "$d.part" --strip-components=1 --wildcards --wildcards-match-slash \
            "$top/bin/clang" "$top/bin/clang++" "$top/bin/clang-[0-9]*" "$top/bin/lld" "$top/bin/ld.lld" \
            "$top/bin/llvm-profdata" "$top/bin/llvm-symbolizer" "$top/bin/llvm-objdump" "$top/bin/llvm-cov" "$top/bin/llvm-cxxfilt" \
            "$top/lib/clang/*" "$top/include/c++/*" "$top/include/x86_64-unknown-linux-gnu/*" \
            "$top/lib/x86_64-unknown-linux-gnu/*" 2>> "$W/llvm.log"
    if [ -x "$d.part/bin/clang" ] && [ -x "$d.part/bin/ld.lld" ] && [ -x "$d.part/bin/llvm-cov" ]; then
        rm -rf "$d"; mv "$d.part" "$d"; return 0
    fi
    rm -rf "$d.part"; return 1
}
: > "$W/llvm.log"
if [ "${LUXPROF_FRESH:-}" != 1 ] && command -v clang++-23 > /dev/null && command -v ld.lld-23 > /dev/null; then
    say "clang 23 is already here"
elif [ "$SUDO" != none ] && [ "$ID" = ubuntu ]; then
    say "installing clang 23 from apt.llvm.org"
    $SUDO apt-get update -qq
    $SUDO apt-get install -y -qq cmake make curl wget lsb-release gnupg software-properties-common python3-pip > /dev/null
    curl -fsSL --retry 3 https://apt.llvm.org/llvm.sh -o "$W/llvm.sh" && $SUDO bash "$W/llvm.sh" 23 > /dev/null
    $SUDO apt-get install -y -qq clang-23 lld-23 llvm-23 > /dev/null
    command -v clang++-23 > /dev/null || fail "apt.llvm.org gave no clang++-23"
else
    "$PY" -c "import zstandard" 2> /dev/null || pipi zstandard || fail "cannot install the Python module zstandard"
    NEWEST=$(curl -fsSL --retry 3 "https://api.github.com/repos/llvm/llvm-project/releases?per_page=100" 2> /dev/null \
             | grep -oE '"tag_name": *"llvmorg-23\.[0-9]+\.[0-9]+"' | grep -oE '23\.[0-9]+\.[0-9]+' | sort -t. -k2,2n -k3,3n | tail -n 1)
    LL=""
    for v in $NEWEST 23.1.8 23.1.7; do
        if [ -x "$HOME/.local/llvm-$v/bin/clang" ] && [ -x "$HOME/.local/llvm-$v/bin/llvm-cov" ]; then LL="$HOME/.local/llvm-$v"; break; fi
        say "clang $v from LLVM's own Linux build (a 1.2 GB download, unpacked as it streams)"
        if fetch_llvm "$v"; then LL="$HOME/.local/llvm-$v"; break; fi
        say "LLVM $v did not unpack, trying the next one"
    done
    [ -n "$LL" ] || { tail -n 5 "$W/llvm.log"; fail "no LLVM 23 build could be downloaded"; }
    ln -sf "$LL/bin/clang" "$HOME/.local/bin/clang-23"
    ln -sf "$LL/bin/clang++" "$HOME/.local/bin/clang++-23"
    ln -sf "$LL/bin/ld.lld" "$HOME/.local/bin/ld.lld-23"
    hash -r
fi
CDIR=$(dirname "$(readlink -f "$(command -v clang++-23)")")
tool() {   # tool NAME: beside clang, then with -23, then plain
    local t
    for t in "$CDIR/$1" "$(command -v "$1-23" 2> /dev/null)" "$(command -v "$1" 2> /dev/null)"; do
        [ -n "$t" ] && [ -x "$t" ] && { echo "$t"; return 0; }
    done
    return 1
}
PROFDATA=$(tool llvm-profdata) || fail "llvm-profdata is missing beside clang 23 (try LUXPROF_FRESH=1)"
SYMB=$(tool llvm-symbolizer) || fail "llvm-symbolizer is missing beside clang 23 (try LUXPROF_FRESH=1)"
OBJD=$(tool llvm-objdump) || fail "llvm-objdump is missing beside clang 23 (try LUXPROF_FRESH=1)"
COV=$(tool llvm-cov) || fail "llvm-cov is missing beside clang 23 (try LUXPROF_FRESH=1)"
# lld and a fixed-address executable, the workers' setup. libstdc++ first, LLVM's libc++ where the system's is too old
LLD=$(command -v ld.lld-23)
printf '#include <format>\n#include <cstdio>\nint main() { std::puts(std::format("{}", 23).c_str()); }\n' > "$W/fmt.cpp"
OK=""
for STDLIB in "" "-stdlib=libc++ -static-libstdc++" "-stdlib=libc++ -static-libstdc++ -rtlib=compiler-rt -unwindlib=libunwind -static-libgcc"; do
    printf -- '-Qunused-arguments\n-fno-pie\n-no-pie\n--ld-path=%s\n%s\n' "$LLD" "$STDLIB" > "$W/clang.cfg"
    for f in clang++.cfg clang.cfg; do
        if [ -w "$CDIR" ]; then cp "$W/clang.cfg" "$CDIR/$f"
        elif [ "$SUDO" != none ] && [ ! -e "$CDIR/$f" ]; then $SUDO cp "$W/clang.cfg" "$CDIR/$f"; fi
    done
    if clang++-23 -std=c++23 -O2 "$W/fmt.cpp" -o "$W/fmt" 2> "$W/fmt.log" && [ "$("$W/fmt")" = 23 ]; then OK=1; break; fi
done
[ -n "$OK" ] || { tail -n 5 "$W/fmt.log"; fail "clang 23 cannot build and run a C++23 program here"; }
command -v cmake > /dev/null || { say "cmake from pip"; pipi cmake; hash -r; command -v cmake > /dev/null || fail "no cmake"; }
GEN=""
if ! command -v make > /dev/null; then
    command -v ninja > /dev/null || { say "ninja from pip (there is no make)"; pipi ninja; hash -r; command -v ninja > /dev/null || fail "no make and no ninja"; }
    GEN="-GNinja"
fi
say "toolchain ready: $(clang++-23 --version | head -n 1)"
rep "toolchain: $(clang++-23 --version | head -n 1) | $(cmake --version | head -n 1)${STDLIB:+ | $STDLIB}"

# ---------------------------------------------------------------- 2. the engine, its network and the workers' build
API=https://api.github.com/repos/changcheng967/Luminex/commits
curl -fsSL --retry 3 "$API/$REF" -o "$W/commit.json" 2> /dev/null || fail "cannot find $REF on github.com/changcheng967/Luminex"
SHA=$("$PY" -c 'import json, sys; print(json.load(open(sys.argv[1]))["sha"])' "$W/commit.json")
WANT=$("$PY" -c 'import json, re, sys; m = re.findall(r"^Bench: *(\d+) *$", json.load(open(sys.argv[1]))["commit"]["message"], re.M); print(m[-1] if m else "")' "$W/commit.json")
rm -rf "$W/src"; mkdir -p "$W/src" "$W/net"
curl -fsSL --retry 3 "https://codeload.github.com/changcheng967/Luminex/tar.gz/$SHA" | tar -xz -C "$W/src" --strip-components=1 \
    || fail "cannot download Luminex $SHA"
say "Luminex $REF = ${SHA:0:12}, fetching its network"
NET=$(cd "$W/src" && bash .github/scripts/ci.sh fetch-net "$W/net" 2> "$W/net.log" | sed 's/ (OpenBench.*//' | tail -n 1)
[ -s "$NET" ] || { tail -n 3 "$W/net.log"; fail "cannot fetch the pinned network"; }
rep "engine: $REF = $SHA | net $(basename "$NET") $(sha256sum "$NET" | cut -c1-16)"

FLAGS=" $(grep -m1 '^flags' /proc/cpuinfo | cut -d: -f2) "
has() { local f; for f in "$@"; do case "$FLAGS" in *" $f "*) ;; *) return 1 ;; esac; done; }
if has avx512f avx512cd avx512bw avx512dq avx512vl avx512_vnni; then MARCH=cascadelake
elif has avx512f avx512cd avx512bw avx512dq avx512vl; then MARCH=x86-64-v4
else MARCH=x86-64-v3; fi
build() {   # build DIR FLAGS, as the client's PGO build passes them
    rm -rf "${W:?}/$1"
    if ! { CXXFLAGS="$2" CFLAGS="$2" LDFLAGS="$2" cmake $GEN -S "$W/src" -B "$W/$1" -DCMAKE_BUILD_TYPE=Release \
               -DCMAKE_CXX_COMPILER=clang++-23 -DLUMINEX_MARCH=$MARCH -DLUMINEX_NATIVE=OFF \
           && cmake --build "$W/$1" --target luminex -j "$CPUS"; } > "$W/$1.log" 2>&1; then
        grep -m5 -iE "error" "$W/$1.log"; tail -n 5 "$W/$1.log"; fail "the build in $1 failed"
    fi
}
cat > "$W/drive.py" <<'PY'
# drive.py EXE NET POSITIONS NODES OUT SHIFT: one engine searches every position at NODES nodes (one thread, Hash 16).
# OUT gets "nodes seconds", OUT.err the engine's stderr, OUT.mem its memory. LUXPROF_CHILD ("A=1;B=2") is set for the
# engine alone, so a preloaded sampler never touches this script.
import os, re, subprocess, sys, time
exe, net, posf, nodes, out, shift = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5], int(sys.argv[6])
fens = [l.strip() for l in open(posf) if l.strip()]
fens = fens[shift % len(fens):] + fens[:shift % len(fens)]
env = dict(os.environ)
for kv in env.pop('LUXPROF_CHILD', '').split(';'):
    if '=' in kv:
        k, v = kv.split('=', 1)
        env[k] = v
p = subprocess.Popen([exe], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(out + '.err', 'w'),
                     text=True, bufsize=1, env=env)
def send(s):
    p.stdin.write(s + '\n')
    p.stdin.flush()
def until(token):
    last = ''
    for line in p.stdout:
        if line.startswith('info') and ' nodes ' in line:
            last = line
        if line.startswith(token):
            return last
    raise SystemExit('the engine stopped before ' + token)
send('uci'); until('uciok')
send('setoption name NNUEFile value ' + net)
send('setoption name Threads value 1'); send('setoption name Hash value 16')
send('isready'); until('readyok')
total, secs = 0, 0.0
for f in fens:
    send('ucinewgame'); send('position fen ' + f); send('isready'); until('readyok')
    t = time.perf_counter()
    send('go nodes %d' % nodes)
    last = until('bestmove')
    secs += time.perf_counter() - t
    m = re.search(r'\bnodes (\d+)', last)
    total += int(m.group(1)) if m else 0
try:
    open(out + '.mem', 'w').write(open('/proc/%d/smaps_rollup' % p.pid).read())
except Exception:
    pass
send('quit')
p.wait(timeout=120)
open(out, 'w').write('%d %.4f\n' % (total, secs))
PY
cat > "$W/train.txt" <<'FENS'
r2n1rk1/ppq1ppbp/6p1/1PP2n2/Q1Pp3P/5B2/PB1NPP2/R3K2R w KQ - 1 15
r2qkb1r/1pp1pppp/p1n2n2/3p1b2/P2P4/2P2N2/1P2PPPP/RNBQKB1R w KQkq - 1 6
r3k2r/pp1nqp2/2pbpnpp/3p4/2PP4/N2QP3/PP1N1PPP/R1B2RK1 w kq - 4 12
r3k1nr/pp1n1pp1/1qp1b3/2b1p2p/2B5/P3PN2/1PQN1PPP/R1B1K2R b KQkq - 3 10
rnbqkb1r/p4ppp/2p1pn2/1p1p4/2P5/1P3NP1/P2PPPBP/RNBQK2R w KQkq - 0 6
3r1r2/2qbb2k/1pp1p2p/p1n1Ppp1/2PN1P2/4QBPP/P3P3/B1R2RK1 b - - 0 24
rnb1k2r/pp2bpp1/2pp1nqp/4p3/4P3/1BNP1Q2/PPP1NPPP/R1B1K2R b KQkq - 4 9
r1bqkb1r/p3pppp/n1p2n2/3p4/P7/2P2N2/1P1NPPPP/R1BQKB1R w KQkq - 0 8
8/2b1k3/p1p2p2/n1Pp1p1p/P2P3P/2RNrNP1/r4PK1/1R6 w - - 4 45
1k1r3r/1p3pp1/p2n4/3pN2p/P2PpP2/1Pq1P2P/6P1/R2Q1RK1 w - - 1 21
r4rk1/1ppn2bp/p3q1p1/P3pp2/4P3/2P1B3/1PQN1PPP/R4RK1 w - - 0 17
8/pp4k1/2p2np1/q2p3p/3P1QbP/2P2NP1/PP3P2/6K1 w - - 0 37
4r1k1/p5p1/7p/1bP1Bp2/5P2/8/6PP/4R1K1 b - - 0 39
8/1p3k2/4p1p1/3p4/p2B2PP/P4PK1/1P6/3b4 w - - 18 62
FENS
say "instrumented build ($MARCH)"
build build-gen "-fprofile-instr-generate"
rm -rf "$W/pgo"; mkdir -p "$W/pgo"
say "profile training, the client's workload: the bench, then 14 game positions at 300K nodes with the network"
LLVM_PROFILE_FILE="$W/pgo/%p.profraw" "$W/build-gen/luminex" bench > /dev/null 2>&1 || fail "the instrumented bench failed"
LLVM_PROFILE_FILE="$W/pgo/%p.profraw" "$PY" "$W/drive.py" "$W/build-gen/luminex" "$NET" "$W/train.txt" 300000 "$W/pgo/train" 0 \
    || fail "the profile training failed"
"$PROFDATA" merge -o "$W/pgo/luminex.profdata" "$W"/pgo/*.profraw > "$W/pgo/merge.log" 2>&1 || fail "llvm-profdata could not merge the profile"
say "profiled build with debug info"
build build-pgo "-fprofile-instr-use=$W/pgo/luminex.profdata -Wno-profile-instr-unprofiled -Wno-profile-instr-out-of-date -g"
BIN="$W/luminex-pgo"; cp "$W/build-pgo/luminex" "$BIN"
GOT=$("$BIN" bench 2>&1 | grep -i 'nodes searched' | tail -n 1 | tr -dc '0-9')
[ -n "$GOT" ] || fail "the built engine does not run"
NOTE="equal to the commit's"; [ -z "$WANT" ] && NOTE="the commit names none"
[ -n "$WANT" ] && [ "$GOT" != "$WANT" ] && NOTE="DIFFERENT from the commit's $WANT"
say "bench $GOT, $NOTE"
rep "build: -march=$MARCH, the client's PGO recipe plus -g | bench $GOT, $NOTE"
say "a build that counts every source line and branch"
build build-cov "-fprofile-instr-generate -fcoverage-mapping"

# ---------------------------------------------------------------- 3. the workload and the sampler
cat > "$W/positions.txt" <<'FENS'
r1bqk2r/ppp1bppp/3p1n2/8/3QP3/2N5/PPP1BPPP/R1B1K2R w KQkq - 0 1
r1bqk1nr/pppp1pp1/2n4p/2b5/2BPP3/5N2/PP3PPP/RNBQK2R b KQkq - 0 1
rnbqkbnr/p2p1ppp/4p3/2pP4/2B1P3/8/PP3PPP/RNBQK1NR b KQkq - 0 1
rnbqkbnr/pp3ppp/3p4/2pPp3/2P5/2N5/PP2PPPP/R1BQKBNR b KQkq - 0 1
r1bqkb1r/pp1p1ppp/2n1pn2/2p3N1/2B1P3/8/PPPP1PPP/RNBQK2R w KQkq - 0 1
rn1qkb1r/ppp1pppp/5n2/3P4/6b1/2N5/PPPP1PPP/R1BQKBNR w KQkq - 0 1
rnbqkbnr/pp1p1ppp/4p3/8/2B1P3/2p2N2/PP3PPP/RNBQK2R b KQkq - 0 1
rnbqk2r/pp1p1ppp/4pn2/8/1b1PP3/2NB4/PP3PPP/R1BQK1NR b KQkq - 0 1
r1bqk2r/1pp2ppp/p1p2n2/4N3/1b2P3/2NP4/PPP2PPP/R1BQK2R b KQkq - 0 1
rn1qkbnr/pp2pppp/6b1/3p4/3P2P1/5N1P/PPP2P2/RNBQKB1R w KQkq - 0 1
rn1qkb1r/ppp1pppp/5n2/5b2/3P4/2N2N2/PPP2PPP/R1BQKB1R w KQkq - 0 1
r1bqk1nr/pppp1pp1/2n4p/2b1p3/2B1P3/2P2N2/PP1P1PPP/RNBQ1RK1 b kq - 0 1
r1b1kbnr/ppppqppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 1
rnbqkb1r/ppp2ppp/4Pn2/8/8/2N5/PPPP1PPP/R1BQKBNR b KQkq - 0 1
r1bqkbnr/ppp1pppp/2n5/1B6/3P4/2N5/PPP2PPP/R1BQK1NR b KQkq - 0 1
r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P4/2PBPN2/PP1N1PPP/R1BQ1RK1 w - - 0 8
2r1k2r/pp4pp/8/q4p2/1b1P2b1/2N2PP1/PPQK4/R5NR b k - 2 21
r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP3PPP/R1BQKB1R w KQ - 0 8
r2n1rk1/ppq1ppbp/6p1/1PP2n2/Q1Pp3P/5B2/PB1NPP2/R3K2R w KQ - 1 15
r3k2r/pp1nqp2/2pbpnpp/3p4/2PP4/N2QP3/PP1N1PPP/R1B2RK1 w kq - 4 12
3r1r2/2qbb2k/1pp1p2p/p1n1Ppp1/2PN1P2/4QBPP/P3P3/B1R2RK1 b - - 0 24
rnb1k2r/pp2bpp1/2pp1nqp/4p3/4P3/1BNP1Q2/PPP1NPPP/R1B1K2R b KQkq - 4 9
1k1r3r/1p3pp1/p2n4/3pN2p/P2PpP2/1Pq1P2P/6P1/R2Q1RK1 w - - 1 21
r4rk1/1ppn2bp/p3q1p1/P3pp2/4P3/2P1B3/1PQN1PPP/R4RK1 w - - 0 17
8/2b1k3/p1p2p2/n1Pp1p1p/P2P3P/2RNrNP1/r4PK1/1R6 w - - 4 45
8/pp4k1/2p2np1/q2p3p/3P1QbP/2P2NP1/PP3P2/6K1 w - - 0 37
4r1k1/p5p1/7p/1bP1Bp2/5P2/8/6PP/4R1K1 b - - 0 39
8/1p3k2/4p1p1/3p4/p2B2PP/P4PK1/1P6/3b4 w - - 18 62
8/5pk1/6p1/3R4/5P2/6KP/r7/8 w - - 0 40
8/5k2/3p4/1p1Pp2p/pP2Pp1P/P4P1K/8/8 w - - 0 50
FENS
cat > "$W/sampler.c" <<'C'
/* A sampling profiler loaded with LD_PRELOAD: no root, no perf. Each thread the engine starts gets a high-resolution
   timer (a CPU-time timer would stop at the kernel's tick, 250 a second). SIGPROF stores the interrupted address and the
   word at the stack pointer, which inside a leaf function such as memcpy is the return address. An address right after a
   syscall instruction is a thread that waits, counted apart. At exit /proc/self/maps and the pairs go to $SAMPLE_OUT.<pid>. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <time.h>
#include <ucontext.h>
#include <unistd.h>
#define MAX_SAMPLES (1 << 21)
static unsigned long *pcs;
static long nsamples, nidle, hz = 1000;
static int enabled;
static void on_sample(int sig, siginfo_t *si, void *ctx) {
    greg_t *regs = ((ucontext_t *)ctx)->uc_mcontext.gregs;
    const unsigned char *pc = (const unsigned char *)regs[REG_RIP];
    long i;
    (void)sig; (void)si;
    if (pc[-2] == 0x0F && pc[-1] == 0x05) { __atomic_fetch_add(&nidle, 1, __ATOMIC_RELAXED); return; }
    i = __atomic_fetch_add(&nsamples, 1, __ATOMIC_RELAXED);
    if (i < MAX_SAMPLES) {
        pcs[2 * i] = (unsigned long)pc;
        pcs[2 * i + 1] = *(unsigned long *)regs[REG_RSP];
    }
}
static void arm_this_thread(void) {
    struct sigevent sev; struct itimerspec its; timer_t timer;
    memset(&sev, 0, sizeof sev);
    sev.sigev_notify = SIGEV_THREAD_ID;
    sev.sigev_signo = SIGPROF;
    sev._sigev_un._tid = (int)syscall(SYS_gettid);
    if (timer_create(CLOCK_MONOTONIC, &sev, &timer) != 0) return;
    its.it_interval.tv_sec = 0;
    its.it_interval.tv_nsec = 1000000000L / hz;
    its.it_value = its.it_interval;
    timer_settime(timer, 0, &its, NULL);
}
struct start { void *(*fn)(void *); void *arg; };
static void *trampoline(void *p) {
    struct start s = *(struct start *)p;
    free(p);
    if (enabled) arm_this_thread();
    return s.fn(s.arg);
}
int pthread_create(pthread_t *th, const pthread_attr_t *attr, void *(*fn)(void *), void *arg) {
    static int (*real)(pthread_t *, const pthread_attr_t *, void *(*)(void *), void *);
    struct start *s;
    if (!real) real = (int (*)(pthread_t *, const pthread_attr_t *, void *(*)(void *), void *))dlsym(RTLD_NEXT, "pthread_create");
    if (!enabled || !(s = (struct start *)malloc(sizeof *s))) return real(th, attr, fn, arg);
    s->fn = fn;
    s->arg = arg;
    return real(th, attr, trampoline, s);
}
static void dump(void) {
    const char *out = getenv("SAMPLE_OUT");
    char path[4096], line[8192];
    FILE *f, *m;
    long i, n;
    if (!enabled || !out) return;
    enabled = 0;
    snprintf(path, sizeof path, "%s.%d", out, (int)getpid());
    if (!(f = fopen(path, "w"))) return;
    if ((m = fopen("/proc/self/maps", "r"))) {
        while (fgets(line, sizeof line, m)) fprintf(f, "M %s", line);
        fclose(m);
    }
    n = nsamples < MAX_SAMPLES ? nsamples : MAX_SAMPLES;
    fprintf(f, "I %ld\n", nidle);
    for (i = 0; i < n; i++) fprintf(f, "%lx %lx\n", pcs[2 * i], pcs[2 * i + 1]);
    fclose(f);
}
__attribute__((constructor)) static void init(void) {
    const char *out = getenv("SAMPLE_OUT"), *h = getenv("SAMPLE_HZ");
    struct sigaction sa;
    if (!out || !*out) return;
    if (h && atol(h) > 0 && atol(h) <= 20000) hz = atol(h);
    if (!(pcs = (unsigned long *)malloc(2 * sizeof(unsigned long) * MAX_SAMPLES))) return;
    memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = on_sample;
    sa.sa_flags = SA_SIGINFO | SA_RESTART;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGPROF, &sa, NULL);
    enabled = 1;
    atexit(dump);
}
C
clang-23 -O2 -shared -fPIC -o "$W/libsampler.so" "$W/sampler.c" -ldl -lpthread > "$W/sampler.log" 2>&1 \
    || { tail -n 5 "$W/sampler.log"; fail "the sampler does not build"; }
cat > "$W/hw.c" <<'C'
/* What this CPU charges for the operations the engine is made of. Prints "name<TAB>core cycles", or the unit it names.
   usage: hw START   (seconds since 1970: every copy starts its measurements together) */
#define _GNU_SOURCE
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#define A1 "add %1, %0\n\t"
#define A10 A1 A1 A1 A1 A1 A1 A1 A1 A1 A1
#define A100 A10 A10 A10 A10 A10 A10 A10 A10 A10 A10
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec; }
static uint64_t rng = 88172645463325252ULL;
static uint64_t rnd(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }
static double ghz;
static volatile uint64_t sink;
static void out(const char *name, double v) { printf("%s\t%.3f\n", name, v); fflush(stdout); }
static double measure_clock(void) {   /* a chain of register adds runs at one a cycle on every x86-64 core without fused immediates */
    uint64_t x = 0, one = 1; double t0 = now(), t, ops = 0; int i;
    __asm__ volatile("" : "+r"(one));
    do { for (i = 0; i < 20000; i++) __asm__ volatile(A100 : "+r"(x) : "r"(one)); ops += 2e6; } while ((t = now()) - t0 < 0.15);
    sink += x;
    return ops / (t - t0) / 1e9;
}
static char *big(size_t bytes, int huge) {
    size_t al = (size_t)2 << 20;
    char *p = (char *)mmap(0, bytes + al, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    p = (char *)(((uintptr_t)p + al - 1) & ~(uintptr_t)(al - 1));
    madvise(p, bytes, huge ? MADV_HUGEPAGE : MADV_NOHUGEPAGE);
    memset(p, 1, bytes);
    return p;
}
static double chase(char *b, size_t bytes) {   /* one random cycle through every line: each load waits for the one before */
    size_t n = bytes / 64, i;
    uint32_t *nx = (uint32_t *)malloc(n * 4);
    void **p; double t0, t, ops = 0; int k;
    for (i = 0; i < n; i++) nx[i] = (uint32_t)i;
    for (i = n - 1; i > 0; i--) { size_t j = (size_t)(rnd() % i); uint32_t s = nx[i]; nx[i] = nx[j]; nx[j] = s; }
    for (i = 0; i < n; i++) *(void **)(b + 64 * i) = b + 64 * (size_t)nx[i];
    free(nx);
    p = (void **)b;
    for (i = 0; i < n && i < 3000000; i++) p = (void **)*p;
    t0 = now();
    do { for (k = 0; k < 50000; k++) p = (void **)*p; ops += 5e4; } while ((t = now()) - t0 < 0.12);
    sink += (uintptr_t)p;
    return (t - t0) / ops * 1e9 * ghz;
}
/* the network's row updates: 768 lanes of 16 bits (a piece-square row), 256 lanes of 8 bits (a relation row) */
#define L256(p) _mm256_load_si256((const __m256i *)(p))
#define S256(p, v) _mm256_store_si256((__m256i *)(p), v)
__attribute__((noinline)) static void add16(int16_t *a, const int16_t *r) {
    int i;
    for (i = 0; i < 768; i += 16) S256(a + i, _mm256_add_epi16(L256(a + i), L256(r + i)));
}
__attribute__((noinline)) static void move16(int16_t *o, const int16_t *in, const int16_t *r1, const int16_t *r2) {
    int i;
    for (i = 0; i < 768; i += 16) S256(o + i, _mm256_sub_epi16(_mm256_add_epi16(L256(in + i), L256(r1 + i)), L256(r2 + i)));
}
__attribute__((noinline)) static void add8(int16_t *a, const int8_t *r) {
    int i;
    for (i = 0; i < 256; i += 16) S256(a + i, _mm256_add_epi16(L256(a + i), _mm256_cvtepi8_epi16(_mm_load_si128((const __m128i *)(r + i)))));
}
static double rows(const char *table, size_t bytes, int row, int kind, int ahead) {
    enum { N = 4096 };
    static uint32_t ix[N + 64];
    static int16_t acc[8][768] __attribute__((aligned(64)));
    size_t nr = bytes / (size_t)row; double t0, t, ops = 0; int i, l;
    for (i = 0; i < N + 64; i++) ix[i] = (uint32_t)(rnd() % nr);
    t0 = now();
    do {
        for (i = 0; i < N; i++) {
            const char *r = table + (size_t)ix[i] * (size_t)row;
            if (ahead) {
                const char *q = table + (size_t)ix[i + ahead] * (size_t)row;
                for (l = 0; l < row; l += 64) _mm_prefetch(q + l, _MM_HINT_T0);
            }
            if (kind == 0) add16(acc[0], (const int16_t *)r);
            else if (kind == 1) {
                move16(acc[(i >> 1) & 7], acc[((i >> 1) + 1) & 7], (const int16_t *)r, (const int16_t *)(table + (size_t)ix[i + 1] * (size_t)row));
                i++;
            } else add8(acc[0], (const int8_t *)r);
        }
        ops += kind == 1 ? N / 2 : N;
        for (i = 0; i < 64; i++) ix[(size_t)(rnd() % N)] = (uint32_t)(rnd() % nr);
    } while ((t = now()) - t0 < 0.12);
    sink += (uint64_t)acc[0][5];
    return (t - t0) / ops * 1e9 * ghz;
}
#define TEN(o) o "%%ymm2\n\t" o "%%ymm3\n\t" o "%%ymm4\n\t" o "%%ymm5\n\t" o "%%ymm6\n\t" o "%%ymm7\n\t" o "%%ymm8\n\t" o "%%ymm9\n\t" o "%%ymm10\n\t" o "%%ymm11\n\t"
#define VEC(name, text) do { double t0 = now(), t, ops = 0; int i; \
    do { for (i = 0; i < 20000; i++) __asm__ volatile(text : : : "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11"); \
         ops += 2e5; } while ((t = now()) - t0 < 0.03); \
    out(name, (t - t0) / ops * 1e9 * ghz); } while (0)
#define SCAL(name, text, n) do { uint64_t a = 1, b = 2, c = 3, d = 4, m = 0x00FF00FF00FF00FFULL; double t0 = now(), t, ops = 0; int i; \
    do { for (i = 0; i < 20000; i++) __asm__ volatile(text : "+r"(a), "+r"(b), "+r"(c), "+r"(d) : "r"(m) : "rax", "rcx", "rdx", "rsi"); \
         ops += 20000.0 * (n); } while ((t = now()) - t0 < 0.03); \
    sink += a + b + c + d; out(name, (t - t0) / ops * 1e9 * ghz); } while (0)
int main(int argc, char **argv) {
    static const struct { const char *name; size_t kb; } CH[] = {
        {"a load that waits: 16 KB of data", 16}, {"  256 KB", 256}, {"  448 KB", 448}, {"  1 MB", 1024}, {"  2 MB", 2048}, {"  4 MB", 4096},
        {"  8 MB", 8192}, {"  16 MB", 16384}, {"  32 MB", 32768}, {"  128 MB", 131072}};
    const size_t MB = (size_t)1 << 20;
    double start = argc > 1 ? atof(argv[1]) : 0;
    char *h = big(128 * MB, 1), *s;
    struct timespec w;
    size_t i;
    rng ^= (uint64_t)getpid() * 0x9E3779B97F4A7C15ULL;
    for (;;) {
        struct timespec z = {0, 200000};
        clock_gettime(CLOCK_REALTIME, &w);
        if ((double)w.tv_sec + 1e-9 * (double)w.tv_nsec >= start) break;
        nanosleep(&z, NULL);
    }
    ghz = measure_clock();
    out("core clock, GHz", ghz);
    {
        double t0 = now(), t; uint64_t c0 = __rdtsc(), c;
        do t = now(); while (t - t0 < 0.05);
        c = __rdtsc();
        out("rdtsc clock, GHz", (double)(c - c0) / (t - t0) / 1e9);
    }
    for (i = 0; i < sizeof CH / sizeof CH[0]; i++) out(CH[i].name, chase(h, CH[i].kb << 10));
    s = big(128 * MB, 0);
    out("  128 MB on 4 KB pages", chase(s, 128 * MB));
    munmap(s, 128 * MB);
    for (i = 0; i < 128 * MB; i++) h[i] = (char)(i * 7);
    {
        double t0 = now(), t, b = 0; __m256i x = _mm256_setzero_si256(); size_t k;
        do {
            for (k = 0; k < 64 * MB; k += 128)
                x = _mm256_xor_si256(x, _mm256_xor_si256(_mm256_xor_si256(L256(h + k), L256(h + k + 32)), _mm256_xor_si256(L256(h + k + 64), L256(h + k + 96))));
            b += (double)(64 * MB);
        } while ((t = now()) - t0 < 0.15);
        sink += (uint64_t)_mm256_extract_epi64(x, 0);
        out("memory read in order, bytes a cycle", b / (t - t0) / 1e9 / ghz);
    }
    out("piece-square row (1536 B) added, from L2", rows(h, MB / 4, 1536, 0, 0));
    out("  from a 4 MB table", rows(h, 4 * MB, 1536, 0, 0));
    out("  from a 113 MB table", rows(h, 113 * MB, 1536, 0, 0));
    out("  the same, prefetched a row ahead", rows(h, 113 * MB, 1536, 0, 1));
    out("  the same, prefetched 2 rows ahead", rows(h, 113 * MB, 1536, 0, 2));
    out("quiet move: a row in, a row out, new lanes, 113 MB", rows(h, 113 * MB, 1536, 1, 0));
    out("relation row (256 B) added, from L2", rows(h, MB / 4, 256, 2, 0));
    out("  from a 14 MB table", rows(h, 14 * MB, 256, 2, 0));
    out("  the same, prefetched a row ahead", rows(h, 14 * MB, 256, 2, 1));
    out("  the same, prefetched 4 rows ahead", rows(h, 14 * MB, 256, 2, 4));
    {
        static char st[64][7168] __attribute__((aligned(64))); double t0 = now(), t, ops = 0; int k;
        do { for (k = 0; k < 4096; k++) memcpy(st[(k + 1) & 63], st[k & 63], 3072); ops += 4096; } while ((t = now()) - t0 < 0.05);
        sink += (uint64_t)st[3][9];
        out("3 KB copied to the next ply", (t - t0) / ops * 1e9 * ghz);
    }
    VEC("vpaddw, 32 bytes each", TEN("vpaddw %%ymm0, %%ymm1, "));
    VEC("vpmaddubsw", TEN("vpmaddubsw %%ymm0, %%ymm1, "));
    VEC("vpmaddwd", TEN("vpmaddwd %%ymm0, %%ymm1, "));
    VEC("vpmulhrsw", TEN("vpmulhrsw %%ymm0, %%ymm1, "));
    VEC("vpmullw", TEN("vpmullw %%ymm0, %%ymm1, "));
    VEC("vpmovsxbw from 16 bytes", TEN("vpmovsxbw %%xmm0, "));
    VEC("vpackuswb", TEN("vpackuswb %%ymm0, %%ymm1, "));
    VEC("vpsraw by a constant", TEN("vpsraw $5, %%ymm0, "));
    VEC("vpermq", TEN("vpermq $216, %%ymm0, "));
    VEC("vpshufb", TEN("vpshufb %%ymm0, %%ymm1, "));
    VEC("vfmadd231ps", TEN("vfmadd231ps %%ymm0, %%ymm1, "));
    SCAL("popcnt", "popcnt %4, %%rax\n\tpopcnt %4, %%rcx\n\tpopcnt %4, %%rdx\n\tpopcnt %4, %%rsi\n\t", 4);
    SCAL("tzcnt", "tzcnt %4, %%rax\n\ttzcnt %4, %%rcx\n\ttzcnt %4, %%rdx\n\ttzcnt %4, %%rsi\n\t", 4);
    SCAL("blsr", "blsr %4, %%rax\n\tblsr %4, %%rcx\n\tblsr %4, %%rdx\n\tblsr %4, %%rsi\n\t", 4);
    SCAL("imul, 64 bits", "imul %4, %0\n\timul %4, %1\n\timul %4, %2\n\timul %4, %3\n\t", 4);
    SCAL("pext, 32 mask bits", "pext %4, %0, %%rax\n\tpext %4, %1, %%rcx\n\tpext %4, %2, %%rdx\n\tpext %4, %3, %%rsi\n\t", 4);
    {
        enum { N = 1 << 20 };
        uint8_t *z = (uint8_t *)malloc(N); double c[2]; int m, k;
        for (m = 0; m < 2; m++) {
            uint64_t x = 0; double t0, t, ops = 0;
            for (k = 0; k < N; k++) z[k] = m ? (uint8_t)(rnd() >> 40) : 0;
            t0 = now();
            do {
                for (k = 0; k < N; k++) {
                    if (z[k] & 1) __asm__ volatile("add $3, %0" : "+r"(x));
                    else __asm__ volatile("xor $5, %0" : "+r"(x));
                }
                ops += N;
            } while ((t = now()) - t0 < 0.03);
            sink += x;
            c[m] = (t - t0) / ops * 1e9 * ghz;
        }
        out("one mispredicted branch", (c[1] - c[0]) / 0.5);
        free(z);
    }
    {
        static char q[64] __attribute__((aligned(64))); double t0 = now(), t, ops = 0; int k; __m256i v = _mm256_setzero_si256();
        do { for (k = 0; k < 20000; k++) __asm__ volatile("vmovdqa %0, (%1)\n\tvmovdqa (%1), %0\n\t" : "+x"(v) : "r"(q) : "memory"); ops += 2e4; } while ((t = now()) - t0 < 0.03);
        out("32 bytes stored, then loaded", (t - t0) / ops * 1e9 * ghz);
        t0 = now(); ops = 0;
        do { for (k = 0; k < 20000; k++) __asm__ volatile("vmovdqa %x0, (%1)\n\tvmovdqa %x0, 16(%1)\n\tvmovdqa (%1), %0\n\t" : "+x"(v) : "r"(q) : "memory"); ops += 2e4; } while ((t = now()) - t0 < 0.03);
        sink += (uint64_t)_mm256_extract_epi64(v, 1);
        out("two 16-byte stores, then one 32-byte load of both", (t - t0) / ops * 1e9 * ghz);
    }
    return 0;
}
C
clang-23 -O2 -mavx2 -mfma -mbmi -mbmi2 -mpopcnt -mlzcnt -o "$W/hw" "$W/hw.c" -lm > "$W/hw.log" 2>&1 \
    || { tail -n 5 "$W/hw.log"; fail "the hardware probe does not build"; }

pass() {   # pass NAME COPIES [CHILD_ENV of copy 0] [CHILD_ENV of the others] [PREFIX of copy 0]
    local name=$1 n=$2 child0=${3:-} child=${4:-} prefix=${5:-} i
    rm -rf "${W:?}/$name"; mkdir -p "$W/$name"
    for i in $(seq 0 $((n - 1))); do
        if [ "$i" = 0 ]; then
            LUXPROF_CHILD="$child0" $prefix "$PY" "$W/drive.py" "$BIN" "$NET" "$W/positions.txt" "$NODES" "$W/$name/c$i" "$i" &
        else
            LUXPROF_CHILD="$child" "$PY" "$W/drive.py" "$BIN" "$NET" "$W/positions.txt" "$NODES" "$W/$name/c$i" "$i" &
        fi
    done
    wait
    "$PY" - "$W/$name" "$n" <<'PY'
import os, statistics, sys
d, n = sys.argv[1], int(sys.argv[2])
v = []
for i in range(n):
    try:
        a, b = open('%s/c%d' % (d, i)).read().split()
        v.append(int(a) / float(b))
    except Exception:
        pass
if not v:
    print('NO RESULT')
else:
    print('%2d copies: %.0f nodes a second a copy (%.0f to %.0f), %.2f million in all%s' % (
        len(v), statistics.median(v), min(v), max(v), sum(v) / 1e6, '' if len(v) == n else ', %d COPIES FAILED' % (n - len(v))))
PY
}
rep ""
rep "SPEED (30 positions of $NODES nodes, one thread, Hash 16, with the network):"
SIZES=1; [ $((COPIES / 4)) -gt 1 ] && SIZES="$SIZES $((COPIES / 4))"; [ $((COPIES / 2)) -gt 1 ] && SIZES="$SIZES $((COPIES / 2))"
SIZES=$(echo $SIZES | tr ' ' '\n' | sort -nu | tr '\n' ' ')
for n in $SIZES; do
    say "speed with $n of $COPIES copies busy"
    L=$(pass "speed$n" "$n"); say "$L"; rep "  $L"
done
HZ=4000
say "speed with all $COPIES copies busy, the first one sampled"
L=$(pass full "$COPIES" "LD_PRELOAD=$W/libsampler.so;SAMPLE_OUT=$W/full/samples;SAMPLE_HZ=$HZ"); say "$L"; rep "  $L"
say "one copy alone, sampled"
pass alone 1 "LD_PRELOAD=$W/libsampler.so;SAMPLE_OUT=$W/alone/samples;SAMPLE_HZ=$HZ" > /dev/null
say "the network's cycle counters, one copy alone, then all $COPIES"
pass count1 1 "NNUE_PROFILE=1" > /dev/null
pass countn "$COPIES" "NNUE_PROFILE=1" "NNUE_PROFILE=1" > /dev/null
say "what this CPU charges for the engine's operations, alone, then on every core"
rm -rf "$W/hw1" "$W/hwn"; mkdir -p "$W/hw1" "$W/hwn"
"$W/hw" 0 > "$W/hw1/0.txt" 2> /dev/null
T0=$(($(date +%s) + 4))
for i in $(seq 0 $((COPIES - 1))); do "$W/hw" "$T0" > "$W/hwn/$i.txt" 2> /dev/null & done
wait
say "what a node runs: the same searches on the counting build, spread over the cores"
rm -rf "$W/cov"; mkdir -p "$W/cov"
"$PY" - "$W" "$COPIES" <<'PY'
import sys
W, n = sys.argv[1], int(sys.argv[2])
fens = [l for l in open(W + '/positions.txt') if l.strip()]
for i in range(n):
    if fens[i::n]:
        open('%s/cov/pos%d' % (W, i), 'w').writelines(fens[i::n])
PY
for kind in run base; do   # base: the same start and positions at one node each, taken off again
    N=$NODES; [ "$kind" = base ] && N=1
    for f in "$W"/cov/pos*; do
        i=${f##*/pos}
        LUXPROF_CHILD="LLVM_PROFILE_FILE=$W/cov/$kind$i.profraw" "$PY" "$W/drive.py" "$W/build-cov/luminex" "$NET" "$f" "$N" "$W/cov/$kind$i.n" 0 &
    done
    wait
    "$PROFDATA" merge -o "$W/cov/$kind.profdata" "$W"/cov/$kind*.profraw > "$W/cov/merge.log" 2>&1 \
        && "$COV" export -format=lcov -instr-profile="$W/cov/$kind.profdata" "$W/build-cov/luminex" > "$W/cov/$kind.lcov" 2> "$W/cov/export.log" \
        || { tail -n 3 "$W/cov/merge.log" "$W/cov/export.log" 2> /dev/null; rep "the counts of the $kind searches could not be read"; }
done
PERF=no
EV=cycles,instructions,branches,branch-misses,cache-references,cache-misses,L1-dcache-loads,L1-dcache-load-misses,dTLB-loads,dTLB-load-misses
if command -v perf > /dev/null && perf stat -e cycles -- true 2>&1 | grep -qE '[0-9] +cycles'; then
    say "perf's hardware counters on one copy under full load"
    mkdir -p "$W/perf"
    pass perfn "$COPIES" "" "" "perf stat -x, -o $W/perf/stat.txt -e $EV --" > /dev/null
    PERF=yes
fi

# ---------------------------------------------------------------- 4. the report
say "reading the samples"
cat > "$W/report.py" <<'PY'
# report.py W BIN SYMBOLIZER OBJDUMP PERF: joins the samples (alone and under full load) with the counts of the counting
# build and the hardware probe. Prints the report, and writes everything it knows to W/details.txt.gz.
import bisect, collections, glob, gzip, json, os, re, statistics, subprocess, sys
W, BIN, SYMB, OBJD, PERF = sys.argv[1:6]
Counter = collections.Counter
def med(v):
    return statistics.median(v) if v else 0.0
def table_of(d):
    a, order = collections.defaultdict(list), []
    for f in sorted(glob.glob(d + '/*.txt')):
        head = ''
        for line in open(f):
            k, _, v = line.rstrip('\n').rpartition('\t')
            if not k:
                continue
            if not k.startswith('  '):
                head = k
            if (head, k) not in a:
                order.append((head, k))
            a[head, k].append(float(v))
    return order, {k: med(v) for k, v in a.items()}
order, H1 = table_of(W + '/hw1')
_, HN = table_of(W + '/hwn')
CLOCK = ('core clock, GHz', 'core clock, GHz')
TSC = ('rdtsc clock, GHz', 'rdtsc clock, GHz')
ghz1, ghzn = H1.get(CLOCK, 0), HN.get(CLOCK, 0) or H1.get(CLOCK, 0)
print()
print('WHAT THIS CPU CHARGES (core cycles each, one copy alone | every core busy, medians):')
for k in order:
    print('  %-52s %9.2f | %9.2f' % (k[1], H1[k], HN.get(k, 0)))

def counters(d):
    a = collections.defaultdict(list)
    for f in glob.glob(d + '/c*.err'):
        t = open(f, errors='replace').read()
        m = re.search(r'evals=(\d+) \([\d.]+M cyc, (\d+) cyc/eval\)', t)
        if not m or int(m.group(1)) == 0:
            continue
        evals = int(m.group(1))
        a['forward a eval'].append(int(m.group(2)))
        m = re.search(r'catch-ups=(\d+) \(([\d.]+)M cyc\)', t)
        if m:
            a['catch-up a eval'].append(float(m.group(2)) * 1e6 / evals)
        m = re.search(r'king-refreshes=(\d+) \((\d+) cyc/kr\)', t)
        if m:
            a['king refresh each'].append(int(m.group(2)))
            a['king refreshes per 1000 evals*'].append(1000.0 * int(m.group(1)) / evals)
        m = re.search(r'rows found for (\d+) plies \((\d+) cyc/ply\) \| applied in (\d+) walks \((\d+) cyc/walk\): '
                      r'(\d+) perspective-plies, ([\d.]+) rows each', t)
        if m:
            a['relation find a ply'].append(int(m.group(2)))
            a['relation apply a walk'].append(int(m.group(4)))
            a['relation plies an eval*'].append(int(m.group(1)) / evals)
            a['relation rows a perspective-ply*'].append(float(m.group(6)))
    return {k: med(v) for k, v in a.items()}
one, many = counters(W + '/count1'), counters(W + '/countn')
r1, rn = (ghz1 / H1[TSC] if H1.get(TSC) else 1.0), (ghzn / HN[TSC] if HN.get(TSC) else 1.0)
print()
print("THE NETWORK'S OWN COUNTERS (core cycles, one copy alone | every copy busy, a star marks a count):")
for k in one or many:
    f1, fn = (1.0, 1.0) if k.endswith('*') else (r1, rn)
    print('  %-34s %10.1f | %10.1f' % (k, one.get(k, 0) * f1, many.get(k, 0) * fn))
mem = {}
for line in open(W + '/full/c0.mem') if os.path.exists(W + '/full/c0.mem') else []:
    m = re.match(r'(Rss|AnonHugePages|FilePmdMapped|ShmemPmdMapped):\s+(\d+) kB', line)
    if m:
        mem[m.group(1)] = int(m.group(2)) // 1024
if mem:
    print('  memory of one copy: ' + ', '.join('%s %d MB' % kv for kv in mem.items()))
if PERF == 'yes' and os.path.exists(W + '/perf/stat.txt'):
    v = {}
    for line in open(W + '/perf/stat.txt'):
        q = line.strip().split(',')
        if len(q) > 2 and re.fullmatch(r'\d+(\.\d+)?', q[0]):
            v[q[2].split(':')[0]] = float(q[0])
    n = float(open(W + '/perfn/c0').read().split()[0]) if os.path.exists(W + '/perfn/c0') else 0
    if n and v:
        print()
        print('PERF, a node of one copy under full load (its start included): ' + ', '.join('%s %.2f' % (k, x / n) for k, x in v.items()))
        if v.get('cycles') and v.get('instructions'):
            print('  instructions a cycle %.2f' % (v['instructions'] / v['cycles']))

# ------------------------------------------------ the samples
binreal = os.path.realpath(BIN)
raw = open(BIN, 'rb').read(18)
fixed = raw[16] == 2   # ELF type EXEC: the addresses are the file's own
def load(d):
    c, foreign, idle, n = Counter(), Counter(), 0, 0
    for f in glob.glob(d + '/samples.*'):
        maps, pairs = [], Counter()
        for line in open(f):
            if line.startswith('M '):
                q = line[2:].split()
                lo, hi = (int(x, 16) for x in q[0].split('-'))
                maps.append((lo, hi, int(q[2], 16), q[5] if len(q) > 5 else ''))
            elif line.startswith('I '):
                idle += int(line[2:])
            else:
                a, b = line.split()
                pairs[int(a, 16), int(b, 16)] += 1
        maps.sort()
        los = [m[0] for m in maps]
        base = min([lo - off for lo, hi, off, p in maps if p and os.path.realpath(p) == binreal] or [0])
        seen = {}
        def module(a):
            k = a >> 12
            if k not in seen:
                i = bisect.bisect_right(los, a) - 1
                p = maps[i][3] if i >= 0 and a < maps[i][1] else '?'
                seen[k] = 'BIN' if p and os.path.realpath(p) == binreal else os.path.basename(p) or 'anonymous'
            return seen[k]
        for (pc, ret), k in pairs.items():
            n += k
            m = module(pc)
            if m == 'BIN':
                c[None, pc if fixed else pc - base] += k
            else:
                foreign[m] += k
                c[m, (ret if fixed else ret - base) - 1 if module(ret) == 'BIN' else None] += k   # inside the call
    return c, foreign, idle, n
S1, F1, idle1, N1 = load(W + '/alone')
SN, FN, idlen, NN = load(W + '/full')
def nps(d):
    try:
        a, b = open(W + '/' + d + '/c0').read().split()
        return int(a) / float(b)
    except Exception:
        return 0.0
nps1, npsn = nps('alone'), nps('full')
cpn1 = ghz1 * 1e9 / nps1 if nps1 else 0.0
cpnn = ghzn * 1e9 / npsn if npsn else 0.0

# ------------------------------------------------ the machine code
text, syms = {}, []
r = subprocess.run([OBJD, '-d', '--no-show-raw-insn', '-M', 'intel', BIN], capture_output=True, text=True, errors='replace')
for line in r.stdout.splitlines():
    m = re.match(r'^ *([0-9a-f]+):\s+(\S.*)$', line)
    if m:
        text[int(m.group(1), 16)] = re.sub(r'\s+', ' ', re.sub(r'\s*(#.*|<.*>)$', '', m.group(2))).replace(' ptr ', ' ')
        continue
    m = re.match(r'^([0-9a-f]+) <(.+)>:$', line)
    if m:
        syms.append((int(m.group(1), 16), m.group(2)))
ia = sorted(text)
syms.sort()
sa = [s[0] for s in syms]
def symbol(a):
    i = bisect.bisect_right(sa, a) - 1
    return syms[i] if i >= 0 else (0, '?')
def symend(s):
    i = bisect.bisect_right(sa, s)
    return sa[i] if i < len(sa) else (ia[-1] + 1 if ia else s)

# ------------------------------------------------ source positions
Frame = collections.namedtuple('Frame', 'name mangled file line sfile sline')
def ask(addrs, flag):
    out = {}
    r = subprocess.run([SYMB, '--obj=' + BIN, '--output-style=JSON', '--inlining', flag],
                       input=''.join('0x%x\n' % a for a in addrs), capture_output=True, text=True, errors='replace')
    t = r.stdout.strip()
    try:
        items = json.loads(t) if t.startswith('[') else [json.loads(l) for l in t.splitlines() if l.strip()]
    except Exception as e:
        print('SYMBOLIZER OUTPUT NOT READ: %s: %s' % (e, t[:200]))
        return out
    for j in items:
        out[int(j.get('Address', '0x0'), 16)] = j.get('Symbol', [])
    return out
def symbolize(addrs):
    addrs = sorted(addrs)
    if not addrs:
        return {}
    d, m, out = ask(addrs, '--demangle'), ask(addrs, '--no-demangle'), {}
    for a in addrs:
        x, y = d.get(a, []), m.get(a, [])
        out[a] = [Frame(p.get('FunctionName') or '?', q.get('FunctionName') or '?', p.get('FileName') or '', p.get('Line') or 0,
                        p.get('StartFileName') or '', p.get('StartLine') or 0) for p, q in zip(x, y)] or [Frame('?', '?', '', 0, '', 0)]
    return out
def ours(p):
    return '/luxprof/src/' in p
def mine(fr):   # our innermost code: an intrinsic's header or the standard library's hides it otherwise
    return next((x for x in fr if ours(x.file)), fr[0])
need = {a for lib, a in list(S1) + list(SN) if a is not None}
frames = symbolize(need)
NONE = [Frame('?', '?', '', 0, '', 0)]
line_of = {}
back = {}
for a in need:   # code the compiler merged carries line 0: take the line of the instructions just before it
    m = mine(frames[a])
    if m.line == 0 and ours(m.file):
        i = bisect.bisect_left(ia, a)
        back[a] = ia[max(0, i - 12):i][::-1]
extra = symbolize({x for v in back.values() for x in v})
for a, v in back.items():
    for x in v:
        q = mine(extra.get(x, NONE))
        if q.line and q.mangled == mine(frames[a]).mangled:
            line_of[a] = q.line
            break
def cut(s, stop):   # the position of the first STOP outside <...>, or of the last one with stop = ' '
    depth, at = 0, -1
    for i, ch in enumerate(s):
        op = s[max(0, i - 9):i]
        if ch == '<' and not re.search(r'operator<?$', op):
            depth += 1
        elif ch == '>' and depth and not op.endswith('-'):
            depth -= 1
        elif ch == stop and depth == 0 and not op.endswith('operator'):
            if stop == '(':
                return i
            at = i
    return at
def short(fn, n=58):
    s = fn.replace('(anonymous namespace)::', '').replace('luminex::', '')
    lam = "'lambda" in s or '::$_' in s
    i = cut(s, '(')
    s = s[:i] if i > 0 else s
    i = cut(s, ' ')
    s = s[i + 1:]
    s = re.sub(r'<.{24,}>', '<...>', s)
    return (s + (' lambda' if lam else ''))[:n]
def path(p):
    return p.rsplit('/', 1)[-1]
SRC = {}
def source(f, l):
    if f not in SRC:
        try:
            SRC[f] = open(W + '/src/src/' + f, errors='replace').read().splitlines()
        except Exception:
            SRC[f] = []
    s = SRC[f]
    return re.sub(r'\s+', ' ', s[l - 1].strip()) if 0 < l <= len(s) else ''

# ------------------------------------------------ counts of the counting build, less those of starting up
def lcov(p):
    fn, ln, br, cur = Counter(), Counter(), {}, ''
    for s in open(p, errors='replace') if os.path.exists(p) else []:
        if s.startswith('SF:'):
            cur = path(s[3:].strip())
        elif s.startswith('FNDA:'):
            c, name = s[5:].strip().split(',', 1)
            fn[re.split(r'[:;]', name)[-1]] += int(c)
        elif s.startswith('DA:'):
            q = s[3:].strip().split(',')
            ln[cur, int(q[0])] += int(q[1])
        elif s.startswith('BRDA:'):
            l, pair, b, c = s[5:].strip().split(',')
            br.setdefault((cur, int(l), int(pair)), [0, 0])[int(b) & 1] += 0 if c == '-' else int(c)
    return fn, ln, br
fr_, lr_, br_ = lcov(W + '/cov/run.lcov')
fb_, lb_, bb_ = lcov(W + '/cov/base.lcov')
nodes = 0
for f in glob.glob(W + '/cov/run*.n'):
    nodes += int(open(f).read().split()[0])
nd = float(max(1, nodes))
calls = {k: max(0, v - fb_.get(k, 0)) / nd for k, v in fr_.items()}
runs = {k: max(0, v - lb_.get(k, 0)) / nd for k, v in lr_.items()}
branch = {k: [max(0, v[i] - bb_.get(k, [0, 0])[i]) / nd for i in (0, 1)] for k, v in br_.items()}

# ------------------------------------------------ the tables
outer, inner, lines, insn = [collections.defaultdict(lambda: [0, 0]) for _ in range(4)]
info = {}
for col, S in ((0, S1), (1, SN)):
    for (lib, a), k in S.items():
        fr = frames.get(a, NONE) if a is not None else NONE
        m = mine(fr)
        tag = '[%s] ' % lib if lib else ''
        key = tag + m.mangled
        info[key] = (tag + short(m.name), '%s:%d' % (path(m.sfile), m.sline) if m.sline else '', m.mangled if not lib else '')
        inner[key][col] += k
        l = m.line or line_of.get(a, 0)
        lines[tag, path(m.file) if ours(m.file) else path(m.file), l, short(m.name, 40)][col] += k
        if lib is None:
            s = symbol(a)
            outer[s][col] += k
            insn[a][col] += k
        else:
            outer[0, tag + ('called from ' + short(fr[-1].name) if a is not None else '')][col] += k
def cyc(v):   # cycles a node, alone and under load
    return v[0] / max(1.0, N1) * cpn1, v[1] / max(1.0, NN) * cpnn
def top(d, n):
    return sorted(d.items(), key=lambda kv: (-kv[1][1], -kv[1][0], str(kv[0])))[:n]
def num(x, w, p):
    return ('%*.*f' % (w, p, x)) if x is not None else ' ' * (w - 1) + '-'
print()
print('SAMPLES: %d of one copy alone, %d of one copy under full load (waiting: %d and %d, not counted). Outside the engine: %s' % (
    N1, NN, idle1, idlen, ', '.join('%s %.1f%%' % (k, 100.0 * v / max(1, NN)) for k, v in FN.most_common(4)) or 'none'))
print('A NODE COSTS %.0f core cycles alone (%.0f nodes a second at %.2f GHz) and %.0f under full load (%.0f at %.2f GHz).' % (
    cpn1, nps1, ghz1, cpnn, npsn, ghzn))
hot = Counter()
for a, v in insn.items():
    hot[a >> 6] += v[1]
s, k, marks = 0, 0, []
for share in (50, 80, 90, 95, 99):
    need_, it = share / 100.0 * sum(hot.values()), None
    c, n = 0, 0
    for _, v in hot.most_common():
        if c >= need_:
            break
        c += v
        n += 1
    marks.append('%d%% in %.1f KB' % (share, n * 64 / 1024.0))
print('HOT CODE (64-byte lines that hold the samples): ' + ', '.join(marks))
print()
print('BY FUNCTION AS COMPILED, inlined code counted where it ended up')
print('  share  cycles a node: alone, loaded   bytes of code')
for (a, name), v in top(outer, 26):
    c = cyc(v)
    nm = name
    if a:
        x = subprocess.run([SYMB.replace('symbolizer', 'cxxfilt'), name], capture_output=True, text=True).stdout.strip() if os.path.exists(SYMB.replace('symbolizer', 'cxxfilt')) else name
        suffix = re.search(r'(\.[A-Za-z][.\w]*|\.\d+)+$', name)
        nm = short(x, 70) + (' ' + suffix.group(0)[:24] if suffix else '')
        if '<' in x and 'search_worker' in x:   # its instantiations differ only in the template arguments
            nm += ' ' + re.sub(r'^[^<]*|\(.*$', '', x.replace('(anonymous namespace)::', ''))[:40]
    print('  %5.2f%% %8.1f %8.1f %10s   %s' % (100.0 * v[1] / max(1, NN), c[0], c[1], symend(a) - a if a else '', nm))
print()
print('BY FUNCTION AS WRITTEN, each inlined function on its own (without what it calls)')
print('  share  cycles a node: alone, loaded   calls a node   loaded cycles a call   function')
for key, v in top(inner, 85):
    c = cyc(v)
    name, at, mangled = info[key]
    n = calls.get(mangled) if mangled else None
    print('  %5.2f%% %8.1f %8.1f %12s %12s   %s  %s' % (100.0 * v[1] / max(1, NN), c[0], c[1], num(n, 12, 3),
                                                        num(c[1] / n if n and n > 0.0005 else None, 12, 1), name, at))
print()
print('BY SOURCE LINE')
print('  share  cycles a node: alone, loaded    runs a node   loaded cycles a run   line')
for (tag, f, l, fn), v in top(lines, 130):
    c = cyc(v)
    n = runs.get((f, l))
    print('  %5.2f%% %7.1f %7.1f %10s %9s  %s%s:%d  %s' % (100.0 * v[1] / max(1, NN), c[0], c[1], num(n, 10, 3),
                                                          num(c[1] / n if n and n > 0.0005 else None, 9, 1), tag, f, l, source(f, l)[:92] or fn))
print()
print('BY MACHINE INSTRUCTION (the oldest one not finished when the sample was taken: a load here waits for its data)')
print('  share  cycles a node: alone, loaded   instruction, where')
for a, v in top(insn, 90):
    c = cyc(v)
    m = mine(frames[a])
    print('  %5.2f%% %7.1f %7.1f  %-58s %s:%d %s' % (100.0 * v[1] / max(1, NN), c[0], c[1], text.get(a, '?')[:58], path(m.file),
                                                     m.line or line_of.get(a, 0), short(m.name, 30)))
print()
print('BRANCHES HARDEST TO GUESS (runs a node times the rarer side: the misses a node if a predictor knew only the odds, loops of constant length left out)')
print('  misses   runs a node   true   condition')
def steady(k, v):   # a loop that always runs the same number of times: the predictor knows it
    r = v[0] / v[1] if v[1] else 0.0
    return re.match(r'(for|while) ?\(', source(k[0], k[1])) and r > 0.9 and r < 33 and abs(r - round(r)) < 2e-3
bl = sorted(((min(v), sum(v), v[0], k) for k, v in branch.items() if sum(v) > 0.001 and not steady(k, v)), reverse=True)
seen_pairs = Counter(k[:2] for k in branch)
for lo, tot, t, (f, l, pair) in bl[:50]:
    which = ' (condition %d of the line)' % (pair + 1) if seen_pairs[f, l] > 1 else ''
    print('  %6.3f %12.3f %5.1f%%  %s:%d%s  %s' % (lo, tot, 100.0 * t / tot, f, l, which, source(f, l)[:80]))
print('  all of them together: %.1f runs a node, at most %.2f such misses' % (sum(b[1] for b in bl), sum(b[0] for b in bl)))

# ------------------------------------------------ everything, for a closer look later
with gzip.open(W + '/details.txt.gz', 'wt') as z:
    z.write('LINES: file:line, samples alone, samples loaded, runs a node, source\n')
    L = collections.defaultdict(lambda: [0, 0])
    for (tag, f, l, fn), v in lines.items():
        L[f, l][0] += v[0]
        L[f, l][1] += v[1]
    for k in sorted(set(L) | {k for k, v in runs.items() if v >= 0.01}):
        v = L.get(k, [0, 0])
        z.write('%s:%d\t%d\t%d\t%.4f\t%s\n' % (k[0], k[1], v[0], v[1], runs.get(k, 0), source(*k)))
    z.write('\nBRANCHES: file:line, condition, true a node, false a node\n')
    for k, v in sorted(branch.items()):
        if sum(v) >= 0.001:
            z.write('%s:%d\t%d\t%.4f\t%.4f\n' % (k[0], k[1], k[2], v[0], v[1]))
    z.write('\nFUNCTIONS: name, calls a node, samples alone, samples loaded\n')
    byname = {info[k][2]: v for k, v in inner.items() if info[k][2]}
    for k, v in sorted(calls.items(), key=lambda kv: -kv[1]):
        if v >= 0.001 or k in byname:
            z.write('%s\t%.4f\t%d\t%d\n' % (k, v, *byname.get(k, [0, 0])))
    z.write('\nMACHINE CODE of the functions with 0.3% of the samples or more: samples alone, loaded, address, instruction, source\n')
    for (a, name), v in top(outer, 60):
        if not a or v[1] < 0.003 * NN:
            continue
        lo, hi = bisect.bisect_left(ia, a), bisect.bisect_left(ia, symend(a))
        z.write('\n%s\t%d\t%d\n' % (name, v[0], v[1]))
        fr = symbolize(ia[lo:hi])
        for x in ia[lo:hi]:
            m = mine(fr.get(x, NONE))
            q = insn.get(x, [0, 0])
            z.write('%d\t%d\t%x\t%s\t%s:%d\n' % (q[0], q[1], x, text[x], path(m.file), m.line))
PY
"$PY" "$W/report.py" "$W" "$BIN" "$SYMB" "$OBJD" "$PERF" >> "$R" 2> "$W/report.err" || { tail -n 5 "$W/report.err"; rep "the report stopped early: $(tail -n 1 "$W/report.err")"; }
rep ""
rep "kept in $W: details.txt.gz (every line, branch and hot function in full), luminex-pgo, the samples, the build logs"
say "done. Send back $R and $W/details.txt.gz"
echo
cat "$R"
