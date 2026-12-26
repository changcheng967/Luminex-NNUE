#!/usr/bin/env bash
# The finishing run, see t4/runs/Q2.json. V2's last job starts it
exec bash t4/ci/train.sh Q2 "$@"
