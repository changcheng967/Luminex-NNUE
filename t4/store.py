"""What a run keeps between its jobs: files in the GitLab project's package registry, a version for every saved step. Reading needs no key, since the
project is public. Writing and starting the next job use the token that GitLab gives to each job for its own lifetime.

    python t4/store.py          checks next_job() against a made up project, without asking GitLab for anything"""
import datetime
import json
import os
import sys
import time
import types
import urllib.error
import urllib.parse
import urllib.request

API = os.environ.get("CI_API_V4_URL", "https://gitlab.com/api/v4")
PROJECT = os.environ.get("CI_PROJECT_ID", urllib.parse.quote("luminex-chess/luminex-training", safe=""))
TOKEN = os.environ.get("CI_JOB_TOKEN", "")
START = time.time()
MOST = 2   # pipelines of the project at a time, those that wait for a machine included. Each has a job with a card
ALIVE = {"created", "waiting_for_resource", "preparing", "waiting_for_callback", "pending", "running", "canceling"}   # what the state of such a pipeline can be


class Lost(RuntimeError):
    """No answer came. What was asked for may have happened all the same"""


def ask(method, path, data=None, headers=None, tries=5, timeout=120, open_to_all=False):
    """The answer's body. path begins behind /projects/ID. Tries again after a break of the line or an error of the server. open_to_all: goes without the token"""
    head = dict(headers or {})
    if TOKEN and not open_to_all:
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
    raise Lost(f"{method} {path.split('?')[0]} did not go through in {tries} tries")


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


def began():
    """When GitLab started this job"""
    at = os.environ.get("CI_JOB_STARTED_AT")
    return datetime.datetime.fromisoformat(at.replace("Z", "+00:00")).timestamp() if at else START


def alive(tries=1):
    """The numbers of the project's pipelines that run or wait, this job's own among them"""
    return [p["id"] for p in json.loads(ask("GET", "/pipelines?per_page=100", tries=tries, timeout=20, open_to_all=True)) if p["status"] in ALIVE]


def next_job(**inputs):
    """A new pipeline of this project with the given inputs, in this job's image, which goes on after this job. Gives its number, or None if none was started.

    The project never has more than MOST pipelines at a time, and until this job ends its own is one of them. So as long as the new one would be one too many it waits, with a look every
    30 seconds. If that is still so two minutes before GitLab ends this job, it starts nothing and says so."""
    if os.environ.get("IMAGE"):
        inputs.setdefault("image", os.environ["IMAGE"])
    form = {"token": TOKEN, "ref": os.environ.get("CI_COMMIT_REF_NAME", "main"), **{f"inputs[{k}]": v for k, v in inputs.items()}}
    what, end, lost, told = " ".join(f"{k}={v}" for k, v in inputs.items()), began() + float(os.environ.get("CI_JOB_TIMEOUT") or 10800) - 120, "", None
    while True:
        try:
            others = [p for p in alive() if str(p) != os.environ.get("CI_PIPELINE_ID")]
            why = "Beside this job's own there is " + " and ".join(f"pipeline {p}" for p in others)
        except (RuntimeError, ValueError, TypeError):   # no answer, or one that is no list
            others, why = None, "The list of the project's pipelines does not come"
        if others is not None and len(others) + 2 <= MOST:
            try:
                got = json.loads(ask("POST", "/trigger/pipeline", urllib.parse.urlencode(form).encode(), tries=1))
                print(f"[store] the next job: pipeline {got.get('id')} with {what}", flush=True)
                return got.get("id")
            except (Lost, ValueError):   # it may be there all the same, so a look at the list comes before the next try
                lost, why = " One request for it had no answer, so it may be there already.", "The request for it had no answer"
        if time.time() > end:
            print(f"[store] NO JOB IS STARTED, and this one's time is over. {why}.{lost} To start it by hand: {what}", flush=True)
            return None
        if why != told:
            told = why
            print(f"[store] the next job waits. {why}, and never more than {MOST} may run or wait at a time", flush=True)
        time.sleep(30)


def check():
    """next_job() against a made up project and a clock that only runs while somebody waits"""
    global time, TOKEN
    bad, clock, TOKEN = [], [0.0], "made up"
    time = types.SimpleNamespace(time=lambda: clock[0], sleep=lambda s: clock.__setitem__(0, clock[0] + s))
    os.environ.update(CI_PIPELINE_ID="7", CI_JOB_STARTED_AT="1970-01-01T00:00:00Z", CI_JOB_TIMEOUT="10800", IMAGE="an/image:1", CI_COMMIT_REF_NAME="main")

    def case(name, begin, there, answers, started, by):
        """there(t): the states of the other pipelines by number at a time. answers: what becomes of the requests, "lost" ones arrive but have no answer"""
        global ask
        clock[0], posts, most = begin, [], [0]

        def ask(method, path, data=None, headers=None, tries=5, timeout=120, open_to_all=False):
            now = {7: "running", 3: "success", **there(clock[0]), **{100 + i: "pending" for i, a in enumerate(posts) if a != "refused"}}
            if method == "GET":
                if None in now:
                    raise Lost("made up")
                assert open_to_all and path.startswith("/pipelines?")
                return json.dumps([{"id": k, "status": v} for k, v in now.items()]).encode()
            form = urllib.parse.parse_qs(data.decode())
            assert (method, path) == ("POST", "/trigger/pipeline") and form["inputs[run]"] == ["x.sh"] and form["inputs[image]"] == ["an/image:1"] and form["token"] == ["made up"] and form["ref"] == ["main"]
            posts.append(answers[len(posts)])
            most[0] = max(most[0], 1 + sum(v in ALIVE for v in now.values()))
            if posts[-1] == "lost":
                raise Lost("made up")
            return json.dumps({"id": 99 + len(posts)}).encode()
        got = next_job(run="x.sh")
        good = (got is not None, len(posts)) == started and most[0] <= MOST and by[0] <= clock[0] <= by[1]
        print(f"{'ok  ' if good else 'FAIL'}  {name}: {'pipeline ' + str(got) if got else 'none'} after {clock[0] - begin:.0f} s, {len(posts)} requests, at most {most[0]} at a time", flush=True)
        if not good:
            bad.append(name)

    case("nobody else is there", 100.0, lambda t: {}, ["ok"], (True, 1), (100, 100))
    for state in sorted(ALIVE):
        case(f"another one is {state} for 15 minutes", 1000.0, lambda t: {8: state if t < 1900 else "success"}, ["ok"], (True, 1), (1900, 1930))
    case("two others, one after the other", 1000.0, lambda t: {8: "running" if t < 1300 else "failed", 9: "created" if t < 2000 else "canceled"}, ["ok"], (True, 1), (2000, 2030))
    case("another one that outlives this job", 10000.0, lambda t: {8: "running"}, [], (False, 0), (10680, 10740))
    case("nobody else in the last minute", 10750.0, lambda t: {}, ["ok"], (True, 1), (10750, 10750))
    case("the list does not come for a while", 1000.0, lambda t: {None: ""} if t < 1200 else {}, ["ok"], (True, 1), (1200, 1230))
    case("the list never comes", 10500.0, lambda t: {None: ""}, [], (False, 0), (10680, 10740))
    case("a request without an answer that has worked", 10000.0, lambda t: {}, ["lost"], (False, 1), (10680, 10740))
    return bad


if __name__ == "__main__":
    wrong = check()
    print("STORE_TEST FAILED: " + ", ".join(wrong) if wrong else "STORE_TEST PASSED", flush=True)
    sys.exit(bool(wrong))
