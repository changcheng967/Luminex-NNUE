#!/usr/bin/env bash
# run.sh check|speed [DATA]: builds luxpack's checks or its race against binpack and runs them on rows that this project has made: positions one random move off the games of test 152, scored by Leela's
# network. DATA keeps the files between two runs
set -euo pipefail
cd "$(dirname "$0")"; what=${1:-check}; D=${2:-/tmp/luxdata}; mkdir -p "$D" build
CXX=${CXX:-g++}; F="-O3 -march=native -std=c++20 -Wall -Wextra -Wno-misleading-indentation"
if [ $what = check ]; then
    $CXX $F board_test.cpp -o build/board_test &
    $CXX $F pack_test.cpp -o build/pack_test -lzstd &
    $CXX $F ../tool.cpp -o build/luxpack -lzstd &
    $CXX -O1 -g -march=native -std=c++20 -fsanitize=address,undefined -fno-sanitize-recover=all fuzz.cpp -o build/fuzz -lzstd &
else
    $CXX -O3 -march=native -std=c++20 -pthread speed.cpp -o build/speed -lcurl -lzstd &
fi
if [ ! -s "$D/families.txt" ]; then
    $CXX -O2 -march=native -std=c++20 -pthread match.cpp -o build/match -lcurl -lzstd
    curl -fsSL --retry 3 -A binpack-feed/1 -o "$D/rows.binpack" https://huggingface.co/datasets/changcheng967/luminex-training-data/resolve/main/own-steps/152000.binpack
    curl -fsSL --retry 3 -A binpack-feed/1 -o "$D/games.tar" https://bench.luminexchess.com/api/pgns/152/
    python3 part.py "$D/games.tar" 3 0 | build/match "$D/rows.binpack" "$D/families.part" 7000
    mv "$D/families.part" "$D/families.txt"; rm "$D/games.tar"
fi
[ -s "$D/games.binpack" ] || curl -fsSL --retry 3 -A binpack-feed/1 -r 0-50331647 -o "$D/games.binpack" "https://huggingface.co/datasets/xushawn/t91-lgs/resolve/main/binpacks/v6-bt4/test91-2026-10-oct-150gb6p.v6.relabel-BT4-tf13tune-histfix.binpack"
wait
grep -m1 "model name" /proc/cpuinfo
[ $what = check ] || exec build/speed "$D/rows.binpack" "$D/families.txt" "$D/games.binpack"
build/board_test
build/pack_test "$D/rows.binpack" "$D/families.txt" 400000 19 build/test.luxpack
build/luxpack info build/test.luxpack
N=6000   # rows for the reader in plain Python, which shares no line with the header
build/luxpack rows build/test.luxpack $N > build/rows.txt & python3 ../plain.py build/test.luxpack $N > build/plain.txt & wait
cmp build/rows.txt build/plain.txt && echo "$(wc -l < build/plain.txt) rows are the same for python-chess"; head -1 build/plain.txt | cut -c1-200
build/luxpack rows build/test.luxpack 100000 > build/all.txt
for form in plain light packed; do
    build/luxpack pack build/test.luxpack build/$form.luxpack $form
    build/luxpack rows build/$form.luxpack 100000 | cmp - build/all.txt && echo "the $form form holds the same rows"
done
build/luxpack binpack build/test.luxpack build/test.binpack; ls -l build/test.luxpack build/test.binpack | awk '{print $5, $9}'
build/fuzz build/test.luxpack 1500
cd ../../t4 && python3 own_test.py 1060 2000
