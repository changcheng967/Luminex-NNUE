#!/usr/bin/env bash
# The board table's kernels on made up positions, one whole step on real ones against the reference pass, then the time of the parts
set -uo pipefail
python t4/board_test.py
python t4/step_test.py "$CI_PROJECT_DIR"
python t4/board_parts.py "$CI_PROJECT_DIR"
