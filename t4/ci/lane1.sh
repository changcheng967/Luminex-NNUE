#!/usr/bin/env bash
# One job of the runs in t4/runs/lane1.txt. New code waits on the branch t4-check: a commit there that no job has looked at yet goes first, once, by its own t4/ci/look.sh. When no run is left Leela
# scores positions
set -uo pipefail
if python t4/look.py /tmp/look; then
    cd /tmp/look/* && bash t4/ci/look.sh || exit 1
    exit 0
fi
bash t4/ci/train.sh lane1
code=$?
[ $code = 3 ] || exit $code
exec bash t4/ci/newest.sh t4-score t4/ci/score.sh step 0 2
