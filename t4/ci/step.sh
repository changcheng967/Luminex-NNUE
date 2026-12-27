#!/usr/bin/env bash
# The lists against rows.h, one whole step against the reference pass, the relation table against plain PyTorch, rows that wait against rows that do not, and the times
set -uo pipefail
bad=0
apt-get -o Acquire::Retries=3 update -qq
apt-get -o Acquire::Retries=3 install -y -qq g++ libcurl4-openssl-dev libzstd-dev ca-certificates > /dev/null   # for the feeder
python t4/step_test.py "$CI_PROJECT_DIR" || bad=1
python t4/pairs_test.py || bad=1
python t4/lazy_test.py || bad=1
python t4/lists_test.py "$CI_PROJECT_DIR" || bad=1
exit $bad
