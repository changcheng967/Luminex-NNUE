#!/usr/bin/env bash
# One job of the runs in t4/runs/lane4.txt on a fourth card, which is there until the month's minutes begin anew, and of Leela's scoring when no run is left. New experiments wait on the branch
# t4-lab, as new code does for the first two cards on t4-check. A job takes three hours at most
set -uo pipefail
[ "$(date -u +%Y%m%d%H)" -lt 2026123120 ] || exit 3
if python t4/look.py /tmp/look t4-lab; then
    cd /tmp/look/* && bash t4/ci/look.sh || exit 1
    exit 0
fi
bash t4/ci/train.sh lane4
code=$?
[ $code = 3 ] || exit $code
exec bash t4/ci/newest.sh t4-score t4/ci/score.sh tree
