#!/usr/bin/env bash
# score.sh KIND [K OF]: one job of Leela's scoring on card K of so many. KIND: step for positions one quiet move off our own games, tree for those that our own searches have met, own for positions of
# the games themselves. When none is left, positions one quiet move off hers. It ends with the month's extra cards
set -uo pipefail
[ "$(date -u +%Y%m%d%H)" -lt 2026123120 ] || exit 3
apt-get -o Acquire::Retries=3 update -qq
apt-get -o Acquire::Retries=3 install -y -qq g++ libcurl4-openssl-dev libzstd-dev ca-certificates > /dev/null || exit 1
# Positions changed by chance, five kinds: 200 parts that two cards share, half of them each. More of them than runs Y1 to Y8 ask for
changed() { python t4/score.py --changed --card "$1" 2 --parts 200 --minutes "$2"; }
case "$1 ${2:-0}" in   # three cards first take runs of branch t4-v9: the fourth the shapes that V9 could have, the first and the third those that ask what a network should learn
    "tree 0") list=shapes
        changed 0 168; case $? in 0) ;; 4) exit 0 ;; *) echo "the changed positions have failed, the shapes go on" ;; esac ;;
    "step 0") list=lessons ;;
    "step 1") list=lessons_b ;;
    *) list="" ;;
esac
if [ -n "$list" ]; then
    code=0
    while [ $code = 0 ]; do bash t4/ci/newest.sh t4-v9 t4/ci/train.sh $list; code=$?; done
    # 3: none is left. Else this job's time is over, or a run has failed, and then the card has better things to do than to try it again
    [ $code = 3 ] || [ $(($(date +%s) - $(date -d "$CI_JOB_STARTED_AT" +%s))) -lt 9000 ] || exit 0
fi
if [ "$list" = lessons ]; then   # its next runs may wait for these positions, so it looks again after an hour and a half
    changed 1 90; case $? in 0) ;; 4) exit 0 ;; *) echo "the changed positions have failed" ;; esac
fi
python t4/score.py "$1" "--$1" --card "${2:-0}" "${3:-1}"
case $? in 0) ;; 4) exit 0 ;; *) exit 1 ;; esac   # 4: no time for another unit, the next job goes on
python t4/score.py off || exit 1
