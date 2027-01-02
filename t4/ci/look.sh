#!/usr/bin/env bash
# Whether the scores that two other machines have put into our dataset are Leela's as our own card hears them: rows out of each of the eight joined files, scored again. Three minutes
set -uo pipefail
python -c "import chess, zstandard" 2>/dev/null || pip install -q chess zstandard 2>&1 | tail -1
timeout 20m python t4/leela_same.py 2500 $(for k in 1 2 3 4 5 6 7 8; do echo own-steps/passes-00$k.luxpack; done) || echo "[SAME] FAILS"
echo "[SAME] OVER"
