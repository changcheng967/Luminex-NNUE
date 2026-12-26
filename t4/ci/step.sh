#!/usr/bin/env bash
# One whole step against the reference pass, then the time of its parts on a training batch
set -uo pipefail
apt-get -o Acquire::Retries=3 update -qq
apt-get -o Acquire::Retries=3 install -y -qq g++ libcurl4-openssl-dev ca-certificates > /dev/null   # for the feeder
python t4/step_test.py "$CI_PROJECT_DIR"
