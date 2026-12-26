#!/usr/bin/env bash
# All checks on the newest code, before the branch from which the lanes run moves on. Then two short runs with a loss that weighs a value more when it is too high for the side to move
set -uo pipefail
bash t4/ci/check.sh || exit 1
bash t4/ci/train.sh H1 || exit 1
bash t4/ci/train.sh H2 || exit 1
