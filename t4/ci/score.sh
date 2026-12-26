#!/usr/bin/env bash
# score.sh [K OF]: one job of Leela's scoring on card K of so many: positions out of our own games as long as there are any, then positions one quiet move off hers. It ends with the month's extra cards
set -uo pipefail
[ "$(date -u +%Y%m%d%H)" -lt 2026123120 ] || exit 3
apt-get -o Acquire::Retries=3 update -qq
apt-get -o Acquire::Retries=3 install -y -qq g++ libcurl4-openssl-dev ca-certificates > /dev/null || exit 1
python t4/score.py own-held --own --held || exit 1
python t4/score.py own --own --card "${1:-0}" "${2:-1}" || exit 1
python t4/score.py off || exit 1
