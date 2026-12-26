#!/usr/bin/env bash
# One job of the runs in t4/runs/lane4.txt on a fourth card, which is there until the month's minutes begin anew, and of Leela's scoring when no run is left. A job takes three hours at most
set -uo pipefail
[ "$(date -u +%Y%m%d%H)" -lt 2026123120 ] || exit 3
bash t4/ci/train.sh lane4
code=$?
[ $code = 3 ] || exit $code
exec bash t4/ci/score.sh 0 2
