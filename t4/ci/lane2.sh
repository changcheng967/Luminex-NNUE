#!/usr/bin/env bash
# One job of the runs in t4/runs/lane2.txt. It looks at no other branch, so that nothing holds up the long run
exec bash t4/ci/train.sh lane2
