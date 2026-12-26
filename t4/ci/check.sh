#!/usr/bin/env bash
# All that has to pass before the branch from which the lanes run moves on: every kernel, a short training job and a short finishing one, each with what it saves and loads
set -uo pipefail
bad=0
bash t4/ci/step.sh || bad=1
bash t4/ci/train_test.sh || bad=1
bash t4/ci/finish_test.sh || bad=1
[ $bad = 0 ] && echo "EVERYTHING PASSES" || echo "SOMETHING FAILS"
exit $bad
