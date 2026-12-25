#!/usr/bin/env bash
# What the next job on the T4 runs. The job's own file only fetches this branch and starts this script.
set -uo pipefail
date -u
python t4/step_test.py "$CI_PROJECT_DIR"
python t4/board_parts.py "$CI_PROJECT_DIR"
