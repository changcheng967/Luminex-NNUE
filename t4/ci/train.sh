#!/usr/bin/env bash
# train.sh [NAME [OPTIONS]]: one job of the run that t4/runs/NAME.json describes, or of the list t4/runs/NAME.txt. V2 if none is named. Exit code 3: nothing is left to do, so no job has to follow.
# Any other failure is 1, after which the next job goes on from the last saved state
set -uo pipefail
run=${1:-V2}
[ $# -eq 0 ] || shift
file=t4/runs/$run.json
[ -f "$file" ] || file=t4/runs/$run.txt
# A guest takes this card once, before the list's next run: the guide of branch guide-net, 46 minutes from now
if [ "$run" = lessons ] && python -c "
import os, sys
sys.path.insert(0, 't4')
import store
if store.steps('guest-guide'): sys.exit(1)
open('/tmp/guest.txt', 'w').write(os.environ.get('CI_JOB_URL', '') + '\n')
store.put('guest-guide', 1, 'job.txt', '/tmp/guest.txt')"; then
    bash t4/ci/newest.sh guide-net t4/guide/run.sh G1 --minutes $((($(date +%s) - $(date -d "$CI_JOB_STARTED_AT" +%s)) / 60 + 46)) --shapes base
    exit 0
fi
apt-get -o Acquire::Retries=3 update -qq
apt-get -o Acquire::Retries=3 install -y -qq g++ libcurl4-openssl-dev ca-certificates > /dev/null || exit 1   # for the feeder
python t4/train.py "$file" --data "$CI_PROJECT_DIR" "$@"
case $? in 0) ;; 3) exit 3 ;; *) exit 1 ;; esac
