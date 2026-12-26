#!/usr/bin/env bash
# The relation table's kernels in the order of use, against plain sums and the plain optimizer, on held-out positions and on a training batch
set -uo pipefail
apt-get -o Acquire::Retries=3 update -qq
apt-get -o Acquire::Retries=3 install -y -qq g++ libcurl4-openssl-dev ca-certificates > /dev/null   # for the feeder
python t4/pairs_test.py "$CI_PROJECT_DIR"
