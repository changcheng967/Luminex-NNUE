"""Whether the branch t4-check, or another one, has a commit that no job has looked at yet. Then its files lie in FOLDER afterwards, the store remembers the commit, and the exit code is 0

    python t4/look.py FOLDER [BRANCH]"""
import io
import os
import sys
import tarfile
import urllib.error
import urllib.request

import store

branch = sys.argv[2] if len(sys.argv) > 2 else "t4-check"
try:
    with urllib.request.urlopen(f"https://codeload.github.com/changcheng967/Luminex-NNUE/tar.gz/refs/heads/{branch}", timeout=120) as r:
        files = tarfile.open(fileobj=io.BytesIO(r.read()))
except urllib.error.HTTPError as e:   # no such branch, so nothing waits
    sys.exit(f"{branch}: {e.code}")
name = "look-" + files.pax_headers["comment"][:12]   # the commit that GitHub has packed
if store.steps(name):
    sys.exit(f"{name}: a job has looked at that already")
files.extractall(sys.argv[1], filter="data")
note = os.path.join(sys.argv[1], ".note")
with open(note, "w") as f:
    f.write(os.environ.get("CI_JOB_URL", ""))
store.put(name, 1, "job.txt", note)
print(f"{name} goes first")
