#!/usr/bin/env bash
# card.sh K: one job of card K, started by cardK.sh, since the script of a row takes no arguments. The runs in t4/runs/cardK.txt one after the other as long as the job has time for another one, then
# Leela scores positions that our own searches ask the network about, half of them each. The lists are read as this branch has them at that moment.
# Cards 3 and 4 end with the month's extra minutes
set -uo pipefail
k=$1
[ "$k" -lt 3 ] || [ "$(date -u +%Y%m%d%H)" -lt 2026123120 ] || exit 3
minutes() { echo $((($(date +%s) - $(date -d "$CI_JOB_STARTED_AT" +%s)) / 60)); }   # of this job so far
# what waits on branch t4-check goes first, once: card two's next job after its push runs the t4/ci/look.sh that it finds there. Whatever comes of it, the card goes on. Card one's runs are long ones and
# wait for nothing
if [ "$k" != 1 ] && python t4/look.py /tmp/look; then (cd /tmp/look/* && timeout 60m bash t4/ci/look.sh) || echo "the look has failed, the card goes on"; fi
code=0 failed=0
while [ "$(minutes)" -lt 140 ]; do
    bash t4/ci/newest.sh "${REF:-t4-v9}" t4/ci/train.sh "card$k"; code=$?   # REF: the branch that the row was started on, so a run of days keeps its code
    [ $code != 3 ] || break
    [ $code = 0 ] || { failed=$((failed + 1)); [ $failed -lt 3 ] || break; sleep 60; }   # what was the network's fault alone goes on from the last saved state
done
[ $code != 0 ] || exit 0   # no time for another run, the next job begins it
[ $code = 3 ] || [ "$(minutes)" -lt 150 ] || exit 0   # else a run has failed early, or none is left, and the card scores in the meantime
[ "$k" != 2 ] || python t4/relux.py || echo "relux.py has failed, the scoring goes on"   # what still stands in binpacks alone becomes luxpack first, once
export STAYS=1
[ "$k" != 2 ] || exec bash t4/ci/score.sh tree 0 1   # card 1 has a run of days until January 5, so card 2 takes the units of both
exec bash t4/ci/score.sh tree $((k - 1)) 2
