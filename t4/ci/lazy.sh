#!/usr/bin/env bash
# Skipping rows that a batch does not use, against stepping all of them, and the relation table's kernels
set -uo pipefail
apt-get -o Acquire::Retries=3 update -qq
apt-get -o Acquire::Retries=3 install -y -qq g++ libcurl4-openssl-dev ca-certificates > /dev/null   # for the feeder
python t4/pairs_test.py "$CI_PROJECT_DIR"
python t4/lazy_test.py
