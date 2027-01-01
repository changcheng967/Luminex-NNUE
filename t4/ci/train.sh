#!/usr/bin/env bash
# train.sh [NAME [OPTIONS]]: one job of the run that t4/runs/NAME.json describes, or of the list t4/runs/NAME.txt. V2 if none is named. Exit code 3: nothing is left to do, so no job has to follow.
# Any other failure is 1, after which the next job goes on from the last saved state
set -uo pipefail
run=${1:-V2}
[ $# -eq 0 ] || shift
file=t4/runs/$run.json
[ -f "$file" ] || file=t4/runs/$run.txt
apt-get -o Acquire::Retries=3 update -qq
apt-get -o Acquire::Retries=3 install -y -qq g++ libcurl4-openssl-dev libzstd-dev ca-certificates > /dev/null || exit 1   # for the feeder
# a check that waits goes first here too, see card.sh, or it would have to wait for the next job. Not on card one, and not for a run that such a check starts itself, whose folder would go
if [ "$run" = card2 ]; then
    rm -rf /tmp/between
    if python t4/look.py /tmp/between; then (cd /tmp/between/* && timeout 60m bash t4/ci/look.sh) || echo "the look has failed, the card goes on"; fi
fi
python t4/train.py "$file" --data "$CI_PROJECT_DIR" "$@"
case $? in 0) ;; 3) exit 3 ;; *) exit 1 ;; esac
