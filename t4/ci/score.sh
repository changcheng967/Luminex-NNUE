#!/usr/bin/env bash
# score.sh KIND [K OF]: one job of Leela's scoring on card K of so many. KIND: step for positions one quiet move off our own games, tree for those that our own searches have met, own for positions of
# the games themselves. When none is left, positions one quiet move off hers. It ends with the month's extra cards
set -uo pipefail
[ "$(date -u +%Y%m%d%H)" -lt 2026123120 ] || exit 3
apt-get -o Acquire::Retries=3 update -qq
apt-get -o Acquire::Retries=3 install -y -qq g++ libcurl4-openssl-dev libzstd-dev ca-certificates > /dev/null || exit 1
python t4/score.py "$1" "--$1" --card "${2:-0}" "${3:-1}"
case $? in 0) ;; 4) exit 0 ;; *) exit 1 ;; esac   # 4: no time for another unit, the next job goes on
python t4/score.py off || exit 1
