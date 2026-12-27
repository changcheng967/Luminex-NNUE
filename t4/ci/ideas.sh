#!/usr/bin/env bash
# ideas.sh [MINUTES [IDEAS]]: what new kinds of rows would add to the network on main (Q5), half an hour for five of them side by side, see ideas.py
set -uo pipefail
apt-get -o Acquire::Retries=3 update -qq
apt-get -o Acquire::Retries=3 install -y -qq g++ libcurl4-openssl-dev ca-certificates > /dev/null || exit 1
python t4/ideas.py Q5 --data "$CI_PROJECT_DIR" --minutes "${1:-25}" ${2:+--ideas "$2"}
