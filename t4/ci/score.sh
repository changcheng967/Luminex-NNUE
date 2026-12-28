#!/usr/bin/env bash
# score.sh KIND [K OF]: one job of Leela's scoring on card K of so many. KIND: step for positions one quiet move off our own games, tree for those that our own searches have met, own for positions of
# the games themselves. When none is left, positions one quiet move off hers. It ends with the month's extra cards
set -uo pipefail
[ "$(date -u +%Y%m%d%H)" -lt 2026123120 ] || exit 3
apt-get -o Acquire::Retries=3 update -qq
apt-get -o Acquire::Retries=3 install -y -qq g++ libcurl4-openssl-dev libzstd-dev ca-certificates > /dev/null || exit 1
minutes() { echo $((($(date +%s) - $(date -d "$CI_JOB_STARTED_AT" +%s)) / 60)); }   # of this job so far
# Positions changed by chance, five kinds: 200 parts that two cards share, half of them each. More of them than runs Y11 to Y18 of branch t4-v9 ask for. $2: when it stops, in the job's minutes
changed() {
    local begun=$SECONDS code
    python t4/score.py --changed --card "$1" 2 --parts 200 --minutes "$2"; code=$?
    case $code in 0|4) ;; *) echo "the changed positions have failed, the card goes on"; return 0 ;; esac
    [ $code = 0 ] && [ $((SECONDS - begun)) -lt 300 ] || exit 0   # after some work the next job looks at its list again. At once 0: none is left
}
case "$1 ${2:-0}" in   # three cards first take runs of branch t4-v9: the fourth the shapes that V9 could have, the first and the third those that ask what a network should learn
    "tree 0") list=shapes; changed 0 168 ;;
    "step 0") list=lessons ;;
    "step 1") list=lessons_b ;;
    *) list="" ;;
esac
if [ -n "$list" ]; then
    code=0
    while [ $code = 0 ]; do bash t4/ci/newest.sh t4-v9 t4/ci/train.sh $list; code=$?; done
    # 3: none is left. Else this job's time is over, or a run has failed, and then the card has better things to do than to try it again
    [ $code = 3 ] || [ "$(minutes)" -lt 150 ] || exit 0
fi
if [ "$list" = lessons ]; then   # its next runs wait for these positions, so it looks again after an hour
    stop=$(($(minutes) + 60)); changed 1 $((stop < 168 ? stop : 168))
fi
python t4/score.py "$1" "--$1" --card "${2:-0}" "${3:-1}"
case $? in 0) ;; 4) exit 0 ;; *) exit 1 ;; esac   # 4: no time for another unit, the next job goes on
python t4/score.py off || exit 1
