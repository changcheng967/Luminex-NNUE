#!/usr/bin/env bash
# train.sh [NAME [OPTIONS]]: one job of the run that t4/runs/NAME.json describes, V2 if none is named. train.py starts the next job with the same script until the run is over
set -euo pipefail
run=${1:-V2}
[ $# -eq 0 ] || shift
apt-get -o Acquire::Retries=3 update -qq
apt-get -o Acquire::Retries=3 install -y -qq g++ libcurl4-openssl-dev ca-certificates > /dev/null   # for the feeder
python t4/train.py "t4/runs/$run.json" --data "$CI_PROJECT_DIR" "$@"
