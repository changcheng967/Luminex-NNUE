#!/usr/bin/env bash
# score.sh KIND [K OF]: one job of Leela's scoring on card K of so many. KIND: step for positions one quiet move off our own games, tree for those that our own searches have met, still for the sharp
# ones among these with what they are worth without the capture, own for positions of the games themselves. When none is left, positions one quiet move off hers. It ends with the month's extra cards
set -uo pipefail
[ -n "${STAYS:-}" ] || [ "$(date -u +%Y%m%d%H)" -lt 2026123120 ] || exit 3   # STAYS: card.sh asks, which looks at the date and at the lists itself
apt-get -o Acquire::Retries=3 update -qq
apt-get -o Acquire::Retries=3 install -y -qq g++ libcurl4-openssl-dev libzstd-dev ca-certificates > /dev/null || exit 1
# clang 23 for our engine, see engine() in score.py. Without it g++ does it
( . /etc/os-release
  python -c "import urllib.request as u; open('/etc/apt/trusted.gpg.d/llvm.asc', 'wb').write(u.urlopen('https://apt.llvm.org/llvm-snapshot.gpg.key', timeout=60).read())" &&
  echo "deb http://apt.llvm.org/$VERSION_CODENAME/ llvm-toolchain-$VERSION_CODENAME-23 main" > /etc/apt/sources.list.d/llvm.list &&
  apt-get -o Acquire::Retries=3 update -qq && apt-get -o Acquire::Retries=3 install -y -qq clang-23 lld-23 llvm-23 > /dev/null ) || rm -f /etc/apt/sources.list.d/llvm.list
minutes() { echo $((($(date +%s) - $(date -d "$CI_JOB_STARTED_AT" +%s)) / 60)); }   # of this job so far
case "$1 ${2:-0}" in   # three cards first take runs of branch t4-v9: the fourth the shapes that V9 could have, the first and the third those that ask what a network should learn
    "tree 0") list=shapes ;;
    "step 0") list=lessons ;;
    "step 1") list=lessons_b ;;
    *) list="" ;;
esac
if [ -n "$list" ] && [ -z "${STAYS:-}" ]; then
    code=0   # the runs of a night have the newest trainer, that of t4-joined. Should it fail, the card goes on with its long run as before
    while [ $code = 0 ] && [ "$(minutes)" -lt 125 ]; do bash t4/ci/newest.sh t4-joined t4/ci/train.sh "night_$list"; code=$?; done
    [ "$(minutes)" -lt 150 ] || exit 0
    code=0
    while [ $code = 0 ]; do bash t4/ci/newest.sh t4-v9 t4/ci/train.sh $list; code=$?; done
    # 3: none is left. Else this job's time is over, or a run has failed, and then the card has better things to do than to try it again
    [ $code = 3 ] || [ "$(minutes)" -lt 150 ] || exit 0
fi
python t4/score.py "$1" "--$1" --card "${2:-0}" "${3:-1}"
case $? in 0) ;; 4) exit 0 ;; *) exit 1 ;; esac   # 4: no time for another unit, the next job goes on
python t4/score.py off || exit 1
