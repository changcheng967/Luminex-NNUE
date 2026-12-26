#!/usr/bin/env bash
# How real positions use the relation table's rows, then the table's kernels against plain PyTorch and their times
set -uo pipefail
date -u
python t4/rel_stats.py --folder /tmp/rel --save /tmp/rel/lists.pt
date -u
python t4/rel_test.py --lists /tmp/rel/lists.pt
status=$?
date -u
exit $status
