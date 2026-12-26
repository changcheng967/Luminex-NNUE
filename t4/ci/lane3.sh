#!/usr/bin/env bash
# One job of the runs in t4/runs/lane3.txt on a third card, which is there until the month's minutes begin anew, and of Leela's scoring when no run is left. A job takes three hours at most
set -uo pipefail
[ "$(date -u +%Y%m%d%H)" -lt 2026123120 ] || exit 3
bash t4/ci/train.sh lane3
code=$?
[ $code = 3 ] || exit $code
exec bash t4/ci/newest.sh t4-score t4/ci/score.sh step 1 2
