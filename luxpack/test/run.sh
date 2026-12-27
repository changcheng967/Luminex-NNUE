#!/usr/bin/env bash
# run.sh [DATA]: builds luxpack's checks and runs them on rows that this project has made: positions one random move off the games of test 152, scored by Leela's network. DATA keeps them between two runs
set -euo pipefail
cd "$(dirname "$0")"; D=${1:-/tmp/luxdata}; mkdir -p "$D" build
CXX=${CXX:-g++}; F="-O3 -march=native -std=c++20 -Wall -Wextra"
$CXX $F board_test.cpp -o build/board_test & $CXX $F pack_test.cpp -o build/pack_test -lzstd & $CXX -O3 -march=native -std=c++20 -pthread bar.cpp -o build/bar -lcurl & $CXX -O2 -march=native -std=c++20 -pthread match.cpp -o build/match -lcurl &
if [ ! -s "$D/families.txt" ]; then
    curl -fsSL --retry 3 -A binpack-feed/1 -o "$D/rows.binpack" https://huggingface.co/datasets/changcheng967/luminex-training-data/resolve/main/own-steps/152000.binpack
    curl -fsSL --retry 3 -A binpack-feed/1 -o "$D/games.tar" https://bench.luminexchess.com/api/pgns/152/
fi
wait
if [ ! -s "$D/families.txt" ]; then
    python3 part.py "$D/games.tar" 3 0 | build/match "$D/rows.binpack" "$D/families.part" 7000
    mv "$D/families.part" "$D/families.txt"; rm "$D/games.tar"
fi
grep -m1 "model name" /proc/cpuinfo
build/board_test
for effort in 19 3; do echo "zstd $effort"; build/pack_test "$D/rows.binpack" "$D/families.txt" 400000 $effort; done
echo "binpack, one thread, its records made:"; build/bar "$D/rows.binpack"
