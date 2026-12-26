#!/usr/bin/env bash
# newest.sh BRANCH SCRIPT [ARGUMENTS]: runs a script of another branch of this repository as that branch stands now. So Leela's scoring moves on without touching the code that a long run is using
set -uo pipefail
branch=$1; shift
rm -rf "/tmp/$branch" && mkdir -p "/tmp/$branch"
python -c "import io, sys, tarfile, urllib.request as u; tarfile.open(fileobj=io.BytesIO(u.urlopen('https://codeload.github.com/changcheng967/Luminex-NNUE/tar.gz/refs/heads/' + sys.argv[1], timeout=120).read())).extractall('/tmp/' + sys.argv[1], filter='data')" "$branch" || exit 1
cd "/tmp/$branch"/* && exec bash "$@"
