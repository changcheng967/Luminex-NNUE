#!/usr/bin/env bash
# All that a training job does, once and short: the rings alone, then a run of 300 steps with its saved state, a second trainer that loads it, and the engine's file
set -uo pipefail
bad=0
python t4/rings.py || bad=1
bash t4/ci/train.sh V2 --minutes 4 --steps 300 --save-now || bad=1
exit $bad
