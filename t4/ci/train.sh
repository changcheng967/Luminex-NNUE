#!/usr/bin/env bash
# train.sh [NAME [OPTIONS]]: one job of the run that t4/runs/NAME.json describes, or of the list t4/runs/NAME.txt. V2 if none is named. train.py starts the next job with the same script
set -euo pipefail
run=${1:-V2}
[ $# -eq 0 ] || shift
file=t4/runs/$run.json
[ -f "$file" ] || file=t4/runs/$run.txt
apt-get -o Acquire::Retries=3 update -qq
apt-get -o Acquire::Retries=3 install -y -qq g++ libcurl4-openssl-dev ca-certificates > /dev/null   # for the feeder
python t4/train.py "$file" --data "$CI_PROJECT_DIR" "$@"
