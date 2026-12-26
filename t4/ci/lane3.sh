#!/usr/bin/env bash
# One job of the runs in t4/runs/lane3.txt on a third card, which is there until the month's minutes begin anew. A job takes three hours at most
set -uo pipefail
[ "$(date -u +%Y%m%d%H)" -lt 2026123120 ] || exit 3
exec bash t4/ci/train.sh lane3
