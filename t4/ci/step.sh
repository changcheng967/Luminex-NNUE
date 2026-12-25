#!/usr/bin/env bash
# One whole step against the reference pass, then the time of its parts
set -uo pipefail
python t4/step_test.py "$CI_PROJECT_DIR"
python t4/board_parts.py "$CI_PROJECT_DIR"
