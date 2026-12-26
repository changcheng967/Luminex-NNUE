#!/usr/bin/env bash
# How training batches use the board table's rows, and the time of the small parts around the kernels
set -uo pipefail
apt-get -o Acquire::Retries=3 update -qq
apt-get -o Acquire::Retries=3 install -y -qq g++ libcurl4-openssl-dev ca-certificates > /dev/null   # for the feeder
python t4/use_stats.py
python t4/pairs_test.py "$CI_PROJECT_DIR"
