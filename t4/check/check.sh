#!/usr/bin/env bash
# check.sh FILE.h [-DNAME=VALUE ...]: compiles a kernel file to PTX for the T4's generation (sm_75) with clang, without the CUDA toolkit and without running anything.
# It finds what NVRTC would refuse. OUT=file.ptx keeps the PTX.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
f=$1; shift
out=${OUT:-$(mktemp --suffix=.ptx)}
clang++ -x cuda --cuda-device-only -nogpuinc -nogpulib --offload-arch=sm_75 -Xclang -target-feature -Xclang +ptx65 -std=c++17 -O3 -Wall -Wno-unused-function -Wno-unknown-cuda-version \
    -include "$here/stub.h" "$@" -S -o "$out" "$f"
echo "$(basename "$f"): $(grep -c '^\.visible .entry\|\.entry ' "$out") kernels compile"
[ -n "${OUT:-}" ] || rm -f "$out"
