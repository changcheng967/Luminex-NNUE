#!/usr/bin/env bash
# All that a training job does, once and short: the rings alone, then three runs of 300 steps, each with its saved state, a second trainer that loads it, and the engine's file. Between them the
# first two read every kind of file that a run may ask for, and the third begins from nothing, with products of two lanes
set -uo pipefail
bad=0
python t4/rings.py || bad=1
for run in N2 W3 Z1; do
    bash t4/ci/train.sh $run --minutes 4 --steps 300 --save-now || bad=1
done
exit $bad
