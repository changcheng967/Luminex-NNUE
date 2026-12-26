#!/usr/bin/env bash
# The finishing run, once and short: when a job may start the next one, the kernels against the engine's arithmetic, then 300 steps from the shipped network with all that a job does
set -uo pipefail
bad=0
python t4/store.py || bad=1
python t4/engine_test.py "$CI_PROJECT_DIR" || bad=1
bash t4/ci/train.sh Q2 --minutes 4 --steps 300 --save-now || bad=1
exit $bad
