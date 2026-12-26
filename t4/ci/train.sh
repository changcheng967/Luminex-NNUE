#!/usr/bin/env bash
run=V2   # t4/runs/V2.json says what this job trains. train.py starts the next job with this script again until the run is over
set -euo pipefail
apt-get -o Acquire::Retries=3 update -qq
apt-get -o Acquire::Retries=3 install -y -qq g++ libcurl4-openssl-dev ca-certificates > /dev/null   # for the feeder
python t4/train.py "t4/runs/$run.json" --data "$CI_PROJECT_DIR" "$@"
