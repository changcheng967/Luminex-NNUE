#!/usr/bin/env bash
# One job of the second card once a run of the full run's list on branch t4-next has ended or that list is done: what the list still has, the runs in t4/runs/lane2b.txt of this branch, and Leela's scoring
# of positions that our own searches have met. All in the job that is running, since a row has only so many
set -uo pipefail
minutes() { echo $((($(date +%s) - $(date -d "$CI_JOB_STARTED_AT" +%s)) / 60)); }   # of this job so far
through() {   # COMMAND: again as long as it ends a run and the job has time for the next one. Returns its last exit code
    local code=0
    while [ $code = 0 ] && [ "$(minutes)" -lt 140 ]; do "$@"; code=$?; done
    return $code
}
export ONCE=1   # train.sh of t4-next would come back here
through bash t4/ci/newest.sh t4-next t4/ci/train.sh lane2
[ $? = 3 ] || exit 0   # the job's time is over, or a run has failed and the next job tries it again
through bash t4/ci/train.sh lane2b
[ $? = 3 ] || [ "$(minutes)" -lt 150 ] || exit 0
exec bash t4/ci/score.sh tree 1 2
