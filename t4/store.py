"""What a run keeps between its jobs: files in the GitLab project's package registry, a version for every saved step. Reading needs no key, since the
project is public. Writing and starting the next job use the token that GitLab gives to each job for its own lifetime."""
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request

API = os.environ.get("CI_API_V4_URL", "https://gitlab.com/api/v4")
PROJECT = os.environ.get("CI_PROJECT_ID", urllib.parse.quote("luminex-chess/luminex-training", safe=""))
TOKEN = os.environ.get("CI_JOB_TOKEN", "")


def ask(method, path, data=None, headers=None, tries=5, timeout=120):
    """The answer's body. path begins behind /projects/ID. Tries again after a break of the line or an error of the server"""
    head = dict(headers or {})
    if TOKEN:
        head["JOB-TOKEN"] = TOKEN
    for k in range(tries):
        try:
            if hasattr(data, "seek"):
                data.seek(0)
            q = urllib.request.Request(f"{API}/projects/{PROJECT}{path}", data=data, headers=head, method=method)
            with urllib.request.urlopen(q, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            text = e.read()[:300].decode(errors="replace")
            if e.code < 500 and e.code not in (408, 429):
                raise RuntimeError(f"{method} {path.split('?')[0]}: {e.code} {text}") from None
            print(f"[store] {method} {path.split('?')[0]}: {e.code}, again in {5 * 2 ** k} s", flush=True)
        except OSError as e:
            print(f"[store] {method} {path.split('?')[0]}: {type(e).__name__}, again in {5 * 2 ** k} s", flush=True)
        time.sleep(5 * 2 ** k)
    raise RuntimeError(f"{method} {path.split('?')[0]} did not go through in {tries} tries")


def steps(run):
    """[(step, the package's number)] of a run, the newest first"""
    out = []
    for page in range(1, 20):
        got = json.loads(ask("GET", f"/packages?package_type=generic&package_name={urllib.parse.quote(run)}&per_page=100&page={page}"))
        out += [(int(p["version"].rsplit(".", 1)[1]), p["id"]) for p in got if p["name"] == run]
        if len(got) < 100:
            break
    return sorted(out, reverse=True)


def put(run, step, name, path):
    """One file of a run's step. It counts once steps() lists it, and a file half sent is never listed"""
    size, t = os.path.getsize(path), time.time()
    with open(path, "rb") as f:
        ask("PUT", f"/packages/generic/{urllib.parse.quote(run)}/0.0.{step}/{urllib.parse.quote(name)}", f, {"Content-Length": str(size), "Content-Type": "application/octet-stream"}, timeout=900)
    print(f"[store] {run} step {step}: {name}, {size / 1e6:.0f} MB in {time.time() - t:.0f} s", flush=True)


def get(run, step, name, path):
    t = time.time()
    url = f"{API}/projects/{PROJECT}/packages/generic/{urllib.parse.quote(run)}/0.0.{step}/{urllib.parse.quote(name)}"
    for k in range(5):
        try:
            with urllib.request.urlopen(url, timeout=120) as r, open(path + ".part", "wb") as f:
                want = int(r.headers.get("Content-Length") or 0)
                while part := r.read(1 << 22):
                    f.write(part)
            if want and os.path.getsize(path + ".part") != want:
                raise OSError("the file ended early")
            os.replace(path + ".part", path)
            print(f"[store] {run} step {step}: {name}, {os.path.getsize(path) / 1e6:.0f} MB in {time.time() - t:.0f} s", flush=True)
            return path
        except OSError as e:
            print(f"[store] {name}: {type(e).__name__} {str(e)[:100]}, again in {5 * 2 ** k} s", flush=True)
            time.sleep(5 * 2 ** k)
    raise RuntimeError(f"{name} of step {step} did not come")


def forget(run, keep=2):
    """Deletes all but the newest saved steps, where the job's token may do that"""
    for step, number in steps(run)[keep:]:
        try:
            ask("DELETE", f"/packages/{number}", tries=2)
            print(f"[store] {run} step {step} is deleted", flush=True)
        except RuntimeError as e:
            print(f"[store] old steps stay: {str(e)[:160]}", flush=True)
            return


def next_job(**inputs):
    """A new pipeline of this project with the given inputs, which goes on after this job"""
    form = {"token": TOKEN, "ref": os.environ.get("CI_COMMIT_REF_NAME", "main"), **{f"inputs[{k}]": v for k, v in inputs.items()}}
    got = json.loads(ask("POST", "/trigger/pipeline", urllib.parse.urlencode(form).encode()))
    print(f"[store] the next job: pipeline {got.get('id')}", flush=True)
    return got.get("id")
