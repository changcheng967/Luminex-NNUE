#!/usr/bin/env bash
# The data feeder on a job's machine: its records against the plain reader's, then how fast it fetches and decodes
set -uo pipefail
date -u
apt-get update -qq && apt-get install -y -qq g++ libcurl4-openssl-dev libzstd-dev ca-certificates > /dev/null
python t4/feed_test.py
status=$?
date -u
exit $status
