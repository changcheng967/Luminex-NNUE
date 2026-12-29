#!/usr/bin/env bash
# card.sh K: one job of card K, started by cardK.sh, since the script of a row takes no arguments. The runs in t4/runs/cardK.txt one after the other as long as the job has time for another one, then
# Leela scores positions: on cards 2 and 4 those that our own searches have met, on cards 1 and 3 those a quiet move off our own games. The lists are read as this branch has them at that moment. Cards
# 3 and 4 end with the month's extra minutes
set -uo pipefail
k=$1
[ "$k" -lt 3 ] || [ "$(date -u +%Y%m%d%H)" -lt 2026123120 ] || exit 3
minutes() { echo $((($(date +%s) - $(date -d "$CI_JOB_STARTED_AT" +%s)) / 60)); }   # of this job so far
# what waits on branch t4-check goes first, once: the first card whose job begins after its push runs the t4/ci/look.sh that it finds there. Whatever comes of it, the card goes on
if python t4/look.py /tmp/look; then (cd /tmp/look/* && timeout 60m bash t4/ci/look.sh) || echo "the look has failed, the card goes on"; fi
code=0
while [ $code = 0 ] && [ "$(minutes)" -lt 140 ]; do bash t4/ci/newest.sh t4-v9 t4/ci/train.sh "card$k"; code=$?; done
[ $code = 3 ] || [ "$(minutes)" -lt 150 ] || exit 0   # else a run has failed early, or none is left, and the card scores in the meantime
[ "$k" != 2 ] || python t4/relux.py || echo "relux.py has failed, the scoring goes on"   # what still stands in binpacks alone becomes luxpack first, once
export STAYS=1
case $k in 1) set -- step 0 2 ;; 2) set -- tree 1 2 ;; 3) set -- step 1 2 ;; *) set -- tree 0 2 ;; esac
exec bash t4/ci/score.sh "$@"
