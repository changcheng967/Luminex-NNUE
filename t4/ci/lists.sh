#!/usr/bin/env bash
# The lists that both tables' kernels read, against the reference on all held-out positions, then the time of their kernel
set -uo pipefail
apt-get -o Acquire::Retries=3 update -qq
apt-get -o Acquire::Retries=3 install -y -qq g++ libcurl4-openssl-dev libzstd-dev ca-certificates > /dev/null   # for the feeder
python t4/lists_test.py "$CI_PROJECT_DIR"
