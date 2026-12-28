#!/usr/bin/env bash
# How far the shipped network and V2's newest saved state are from Leela on positions of different origin
set -euo pipefail
apt-get -o Acquire::Retries=3 update -qq
apt-get -o Acquire::Retries=3 install -y -qq g++ libcurl4-openssl-dev libzstd-dev ca-certificates > /dev/null   # for the feeder's decoder
python t4/kinds.py V2
