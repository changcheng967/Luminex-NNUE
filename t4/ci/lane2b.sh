#!/usr/bin/env bash
# One job of the second card after the full run's list on branch t4-next: the runs in t4/runs/lane2b.txt, then Leela scores positions that our own searches have met
set -uo pipefail
bash t4/ci/train.sh lane2b
code=$?
[ $code = 3 ] || exit $code
exec bash t4/ci/score.sh tree 1 2
