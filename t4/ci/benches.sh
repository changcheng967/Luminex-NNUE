#!/usr/bin/env bash
# benches.sh: what waits for a card beside the runs. Each line is a name, the run whose network it needs, and a script with its options. A line runs once, when that run is over, and the store keeps
# what it printed as bench-NAME, a failure too, so that it does not hold up the next job
set -uo pipefail
ready=
while read -r name run script; do
    [ -n "$name" ] || continue
    python - "$name" "$run" <<'P' || continue
import sys
sys.path.insert(0, "t4")
import store
sys.exit(bool(store.steps("bench-" + sys.argv[1])) or not store.steps(sys.argv[2] + "-net"))
P
    if [ -z "$ready" ]; then
        apt-get -o Acquire::Retries=3 update -qq
        apt-get -o Acquire::Retries=3 install -y -qq g++ libcurl4-openssl-dev libzstd-dev ca-certificates > /dev/null < /dev/null || exit 1   # for the feeder
        ready=1
    fi
    echo "the bench $name begins on $run's network"
    timeout 45m python t4/${script%% *} "$run" --data "$CI_PROJECT_DIR" ${script#* } 2>&1 < /dev/null | tee "/tmp/bench-$name.txt"
    echo "the bench $name is over, exit code ${PIPESTATUS[0]}" | tee -a "/tmp/bench-$name.txt"
    python -c "import sys; sys.path.insert(0, 't4'); import store; store.put('bench-$name', 1, 'log.txt', '/tmp/bench-$name.txt')"
done <<'LIST'
pairs V5 bench_tuples.py --pairs --minutes 16
reach X15 bench_reach.py --minutes 25
LIST
