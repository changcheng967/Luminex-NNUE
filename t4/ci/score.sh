#!/usr/bin/env bash
# One job of Leela's scoring on a card: positions out of our own games as long as there are any, then positions one quiet move off hers. It ends with the month's extra cards
set -uo pipefail
[ "$(date -u +%Y%m%d%H)" -lt 2026123120 ] || exit 3
apt-get -o Acquire::Retries=3 update -qq
apt-get -o Acquire::Retries=3 install -y -qq g++ libcurl4-openssl-dev ca-certificates > /dev/null || exit 1
python t4/score.py own --own || exit 1
python t4/score.py off || exit 1
