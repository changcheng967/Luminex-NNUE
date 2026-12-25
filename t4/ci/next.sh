#!/usr/bin/env bash
# What the next job on the T4 runs. The job's own file only fetches this branch and starts this script.
set -uo pipefail
date -u
python - <<'P'
import torch, sys
print(sys.version.split()[0], torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0), torch.cuda.mem_get_info())
P
which g++ gcc clang++ curl git xz; df -h . | tail -1
python t4/board_test.py
