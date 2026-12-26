#!/usr/bin/env bash
# The quick look: every gradient against the plain reference, a short run with its saved state, then the two runs that ask how sharp a floor some of the lanes can give: those with the relation
# rows, and others without them
set -uo pipefail
bad=0
apt-get -o Acquire::Retries=3 update -qq
apt-get -o Acquire::Retries=3 install -y -qq g++ libcurl4-openssl-dev ca-certificates > /dev/null
python t4/step_test.py "$CI_PROJECT_DIR" || bad=1
bash t4/ci/train.sh J1 --minutes 4 --steps 300 --save-now || bad=1
bash t4/ci/train.sh J3 --minutes 4 --steps 300 --save-now || bad=1
[ $bad = 0 ] && echo "THE QUICK LOOK PASSES" || { echo "THE QUICK LOOK FAILS"; exit 1; }
bash t4/ci/train.sh J3 || exit 1
bash t4/ci/train.sh J4 || exit 1
