"""One job of a training run on the T4. A file in t4/runs says what the run is. Its jobs follow each other: each goes on from the newest state in the project's package registry,
trains until its time is up, saves and starts the next one. The last one writes the engine's file and puts it there too.

    python t4/train.py t4/runs/V2.json --data FOLDER [--work DIR] [--minutes M]        FOLDER holds the held-out sets, M minutes of training end this job, else its time does
    python t4/train.py t4/runs/V2.json --data FOLDER --minutes 4 --steps 300 --save-now

The second line tries everything once under the name V2-test: it begins from the network, trains a whole short run, saves, loads the state into a second trainer, compares both, writes the
engine's file and reads it back. It starts no other job.

The recipe is that of trainer/resident_train.py and its successors: AdamW with amsgrad on one cosine to nought, the small layers at `tail` times the rate and with decay, the biases without,
the relation table at `relation` times the rate, no decay on the tables, moments at zero in the beginning. A batch takes a fixed number of records from each source. A record weighs its
source's share of the weight over its share of the rows, a game's record also 1 over the chance that it had to stay (it carries that) times the mean chance. Captures and
checks weigh nothing and are left out by the feeder.

What a run file says beside the recipe: `go_on` false lets the chain end, a job that finds it does nothing. ring: places on the card for a source's records, draws: how often one is drawn before
another takes its place, fill: the part of every ring that has to be full before the first step. choose: steps between two looks for the most used relation rows. look: steps between two
readings of the held-out sets, worst: how many times the start's loss they may show. minutes: a job's time since GitLab started it, save_minutes: time between two saves."""
import argparse
import copy
import datetime
import json
import math
import os
import sys
import tempfile
import threading
import time
import traceback

import torch

import heldout
import net as files
import store
from feed import KINDS, SOURCES, Feed
from ref import Reference
from rel import Relation
from rings import Dry, Rings
from state import load_state, save, state
from step import BETAS, EPS, Step

START, TELL, STATE = time.time(), 200, "state.bin"   # TELL: steps between two lines of the log, the only places where the loop waits for the card
RECIPE = ("name", "steps", "positions", "lr", "tail", "relation", "decay", "eps", "betas", "seed", "start")
REST = ("what", "go_on", "sources", "decoders", "fill", "choose", "look", "worst", "minutes", "save_minutes")


class Broken(Exception):
    """The run is no use any more. Nothing is saved and no job follows"""


def say(text):
    print(f"{time.strftime('%H:%M:%S', time.gmtime())}  {text}", flush=True)


# ---- the run

def read_run(path):
    with open(path, encoding="utf-8") as f:
        run = json.load(f)
    odd = sorted(set(run) ^ {*RECIPE, *REST})
    if odd:
        raise SystemExit(f"{path}: {', '.join(odd)}: missing, or not known")
    if run["eps"] != EPS or tuple(run["betas"]) != BETAS:
        raise SystemExit(f"{path}: the kernels are made for eps {EPS} and betas {BETAS}")
    return run


def shares(run):
    """Each source's records in a batch and its part of the weight. The games have what the others leave"""
    others = {kind: (round(s["rows"] * run["positions"]), s["weight"]) for kind, s in run["sources"].items() if kind != "games"}
    return {"games": (run["positions"] - sum(k for k, _ in others.values()), 1.0 - sum(w for _, w in others.values())), **others}


def recipe(run):
    """What makes a run the one it is: a state that was saved under another recipe is refused"""
    return {**{k: run[k] for k in RECIPE}, "sources": {kind: list(s) for kind, s in shares(run).items()}}


def began():
    """When GitLab started this job"""
    at = os.environ.get("CI_JOB_STARTED_AT")
    return datetime.datetime.fromisoformat(at.replace("Z", "+00:00")).timestamp() if at else START


def network(step, net):
    """The Step's weights in the form that net.write() takes. net: the network that the run began with, for its vocabularies"""
    out, t = copy.copy(net), step.tail
    out.board, out.rel = step.tables()
    out.W2, out.b2, out.W3, out.b3, out.Wo, out.bo, out.bias = t.W2, t.b2, t.W3, t.b3, t.Wo, t.bo, t.bias
    out.Wd, out.bd, out.pd = t.draw, t.draw_b, t.draw_p
    return out


class Job:
    def __init__(self, run, data, work, minutes):
        self.run, self.work, self.minutes, self.until = run, work, minutes, began() + 60 * run["minutes"]
        self.name, self.steps, self.recipe, self.shares = run["name"], run["steps"], recipe(run), shares(run)
        self.saver = self.trouble = self.feed = self.rings = self.first = self.last = self.dead = None
        self.path = lambda name: os.path.join(work, name)
        os.makedirs(work, exist_ok=True)
        self.sets = heldout.load(data)
        say("the held-out sets are here: " + ", ".join(f"{tag} {len(rec):,}" for tag, rec in self.sets.items()))

    # ---- the beginning
    def start_feeding(self, done):
        """The feeder and the rings, by a thread: they need a while, and so does the trainer's own start"""
        run, seed = self.run, self.run["seed"] * 1000003 + done
        ring = {kind: run["sources"][kind]["ring"] for kind in self.shares}

        def work():
            try:
                feed = Feed(seed=seed, folder=self.work, ring=ring, decoders=run["decoders"])
                self.rings = Rings(feed.fill, {kind: (k, ring[kind], run["sources"][kind]["draws"]) for kind, (k, _) in self.shares.items()}, seed)
                self.feed = feed
            except Exception as e:
                self.dead = e
        self.fed, self.feeding = (0.0, 0.0, 0.0, time.time()), threading.Thread(target=work, name="feeder's start", daemon=True)
        self.feeding.start()

    def new_step(self, done=0):
        run = self.run
        S = Step(self.net, run["positions"], relation=lambda s: Relation(s.board.slots, words=True, renew=run["choose"], timer=s.timer))
        S.schedule(run["lr"], self.steps, tail=run["tail"], relation=run["relation"], decay=run["decay"], done=done)
        S.choose(self.sets["TREE"][:run["positions"]])
        return S

    def begin(self, done):
        """The Step as the newest saved state left it, or with the start's weights"""
        start = self.run["start"]
        self.net = files.scale(files.read(files.fetch(self.work, start["url"], start["sha256"])), 1 / start["over"])
        self.S = self.new_step(done)
        self.told, self.told_at, self.saved_at, self.sum = done, time.time(), time.time(), torch.zeros((), device=self.S.dev)
        if done:
            path = store.get(self.name, done, STATE, self.path(STATE))
            kept = load_state(self.S, path, self.recipe)
            os.remove(path)
            self.first = kept["first"]
            now = self.look()
            if any(abs(now[tag] / kept["last"][tag] - 1) > 1e-6 for tag in now):
                raise Broken(f"the state does not show the losses it was saved with: {now} and {kept['last']}")
        else:
            self.first = self.look()
        say(f"{self.name} begins at step {done:,} of {self.steps:,}, the trainer is ready after {time.time() - START:.0f} s, {torch.cuda.memory_allocated() / 1e9:.1f} GB of the card are in use")

    def weigh(self):
        """What a record's own weight is multiplied by, for every row of a batch"""
        n, rows = self.run["positions"], []
        for kind, (k, part) in self.shares.items():
            rows.append((kind, k, part, part * n / k * self.feed.share(kind)))
        say("[rows] " + ", ".join(f"{kind} {k:,} rows ({k / n:.1%}) with {part:.1%} of the weight, {each:.3f} each" for kind, k, part, each in rows) + f", times the record's own. {self.feed.share('games'):.4f} of the games stay")
        return torch.cat([torch.full((k,), each, dtype=torch.float32, device=self.S.dev) for _, k, _, each in rows])

    # ---- the loop
    def train(self):
        self.feeding.join()
        if self.dead:
            raise RuntimeError(f"the feeder does not start: {self.dead}") from self.dead
        S, run, rings = self.S, self.run, self.rings
        rings.fill_up(run["fill"], say=say)
        each = self.weigh()
        if self.minutes:
            self.until = time.time() + 60 * self.minutes
        say(f"the first step after {time.time() - START:.0f} s, the last one before {time.strftime('%H:%M:%S', time.gmtime(self.until))}. {rings.news()}")
        begun = chosen = S.done
        self.told_at = time.time()
        while S.done < self.steps and time.time() < self.until:
            try:
                rings.take_in()
            except Dry as e:   # the weights are good, so they are saved, and another job may have more luck
                say(f"stops here: {e}")
                break
            rec = rings.batch()
            if S.done == begun or S.done - chosen >= run["choose"]:
                S.choose(rec)
                chosen = S.done
            self.sum += S.train(rec, rec[:, 28:32].contiguous().view(torch.float32).view(-1) * each, run["seed"])
            if S.done % TELL == 0:
                self.tell()
            if S.done % run["look"] == 0 and S.done < self.steps:
                self.look()
            if time.time() - self.saved_at > 60 * run["save_minutes"] and S.done < self.steps:
                self.keep()
        self.tell()
        if S.done == begun:
            raise SystemExit("this job's time was over before its first step, so no other job is started")

    def tell(self):
        """A line on the steps since the last one. Waits for the card"""
        n, S = self.S.done - self.told, self.S
        if not n:
            return
        mean = float(self.sum) / n
        if not math.isfinite(mean):
            raise Broken(f"the mean loss of the steps {self.told + 1:,} to {S.done:,} is {mean}")
        now, stats = time.time(), self.feed.stats()
        fed = sum(stats[x]["bytes"] for x in SOURCES), sum(stats[k]["network"] for k in KINDS), sum(stats[k]["decoders"] for k in KINDS), now
        came, net, dec, took = (a - b for a, b in zip(fed, self.fed))
        say(f"step {S.done:,} loss {mean:.6f}, {n / (now - self.told_at):.1f} steps a second, rate {S.lr * S.factor():.3g} | {self.rings.news()} | "
            f"{came / max(took, 1e-9) / 1e6:.0f} MB a second came, waited {net:.1f} s for the network, {dec:.1f} for the decoders")
        if self.trouble and not self.saver.is_alive():
            say(f"the last save failed, the run goes on: {self.trouble}")
            self.trouble = None
        self.sum.zero_()
        self.fed, self.told, self.told_at = fed, S.done, time.time()

    def look(self):
        """The held-out losses. They end the run when they are far worse than at its start"""
        if self.S.done > self.told:
            self.tell()
        self.last = {}
        for tag, rec in self.sets.items():
            r = heldout.measure(rec, self.S.values(rec))
            print(heldout.text(f"{tag} step {self.S.done}", r), flush=True)
            self.last[tag] = r["loss"]
        if self.feed and self.S.done:
            print(self.feed, flush=True)
        for tag, x in self.last.items():
            limit = self.run["worst"] * self.first[tag] if self.first else math.inf
            if not x < limit:
                raise Broken(f"{tag} is at {x:.9f} after {self.S.done:,} steps, the limit is {limit:.9f}")
        self.told_at = time.time()
        return self.last

    # ---- saving, and what comes after
    def keep(self, wait=False):
        """Copies the state off the card, which takes under a second, and leaves the rest to a thread: the file, the store, and older states that can go"""
        self.look()
        if self.saver:
            self.saver.join()
        step, t = self.S.done, time.time()
        kept = state(self.S, self.recipe, dict(first=self.first, last=self.last))
        say(f"step {step:,} is off the card after {time.time() - t:.2f} s")

        def work():
            try:
                path = save(self.path(f"{self.name}.{step}.state"), kept)
                if store.TOKEN:
                    store.put(self.name, step, STATE, path)
                    os.remove(path)
                    store.forget(self.name)
            except Exception as e:
                self.trouble = e
        self.trouble, self.saver = None, threading.Thread(target=work, name="saver", daemon=True)
        self.saver.start()
        self.saved_at = self.told_at = time.time()
        if wait:
            self.saver.join()
            if self.trouble:
                raise RuntimeError(f"step {step:,} is not saved, so no other job is started: {self.trouble}") from self.trouble

    def next_job(self):
        if not store.TOKEN or not os.environ.get("RUN"):
            say("this is no job of GitLab, so none follows")
            return
        ahead = [step for step, _ in store.steps(self.name) if step > self.S.done]
        if ahead:
            say(f"another job of this run has saved step {ahead[0]:,} already, so this one starts none")
            return
        store.next_job(run=os.environ["RUN"], ref=os.environ["REF"])

    def finish(self):
        """The engine's file of the weights as they are, its values' size left as trained, and its held-out losses by the engine's own arithmetic. Both go into the store.
        Gives the losses as trained and the file's"""
        S, path = self.S, self.path(f"{self.name}.nnue")
        clipped = files.write(path, network(S, self.net))
        E = Reference(files.read(path), rows=S.rows)
        trained = {tag: heldout.measure(rec, S.values(rec)) for tag, rec in self.sets.items()}
        engine = {tag: heldout.measure(rec, E.values(rec, "engine")) for tag, rec in self.sets.items()}
        lines = [f"{self.name}, {S.done:,} steps, sum {files.digest(path)}, weights clipped {clipped}", *(heldout.text(f"{tag} as trained", r) for tag, r in trained.items()),
                 *(heldout.text(f"{tag} the file", r) for tag, r in engine.items())]
        print("\n".join(lines), flush=True)
        with open(self.path("heldout.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        if store.TOKEN:
            store.put(f"{self.name}-net", S.done, f"{self.name}.nnue", path)
            store.put(f"{self.name}-net", S.done, "heldout.txt", self.path("heldout.txt"))
        return trained, engine

    def close(self):
        if self.rings and self.rings.close():
            self.feed.close()


# ---- the test

def compare(job):
    """After a short run: saves, loads into a second trainer, compares, writes the engine's file. Gives what failed"""
    bad, S, step = [], job.S, job.S.done

    def check(good, what):
        say(f"{'ok  ' if good else 'FAIL'}  {what}")
        if not good:
            bad.append(what)

    def refused(why, *a):
        try:
            load_state(T, *a)
        except ValueError as e:
            check(True, f"{why} is refused: {str(e)[:200]}")
        else:
            check(False, f"{why} is refused")

    job.keep(wait=True)
    before, path = dict(job.last), job.path(f"{job.name}.{step}.state")
    if store.TOKEN:
        check(step in [s for s, _ in store.steps(job.name)], f"the store lists step {step}")
        store.get(job.name, step, STATE, path)
    T = job.new_step()
    refused("a state for another run", path, {**job.recipe, "lr": 1.0})
    with open(path, "r+b") as f:   # one byte in the middle of the tables
        f.seek(os.path.getsize(path) // 2)
        byte = f.read(1)
        f.seek(-1, 1)
        f.write(bytes([byte[0] ^ 1]))
    refused("a file with one wrong byte", path, job.recipe)
    with open(path, "r+b") as f:
        f.seek(os.path.getsize(path) // 2)
        f.write(byte)
    load_state(T, path, job.recipe)
    after = {tag: heldout.measure(rec, T.values(rec))["loss"] for tag, rec in job.sets.items()}
    check(after == before and T.done == step, "the loaded state's held-out losses are the saved ones to the last digit: " + ", ".join(f"{tag} {after[tag]!r} and {before[tag]!r}" for tag in after))

    trained, engine = job.finish()
    near = max(abs(engine[tag]["loss"] / trained[tag]["loss"] - 1) for tag in trained)
    check(near < 0.05, f"the engine's file has the trained losses to {near:.2%}. Its readouts are rounded to int8, which they were not trained for")

    rec = job.rings.batch()   # one more step for both, which shows that the moments came back too
    weight, old = rec[:, 28:32].contiguous().view(torch.float32).view(-1), S.tables()
    for s in (S, T):
        s.choose(rec)
        s.steps = 2 * step + 1   # the run is over and its rate at nought, so it takes the rate of a run's middle
        s.train(rec, weight, job.run["seed"])
    for name, was, a, b in zip(("board table", "relation table"), old, S.tables(), T.tables()):
        moved, apart = (a - was).float(), (a - b).float()
        share = float(apart.norm() / moved.norm().clamp(min=1e-30))
        check(float((moved != 0).float().mean()) > 0.05 and share < 0.02, f"one more step moves both trainers' {name} alike: the difference is {share:.2e} of the step, which moves {float((moved != 0).float().mean()):.0%} of the weights")
    x, y = (torch.cat([s.tail.state()[k].flatten() for k in ("W2", "W3", "Wo", "b2", "b3", "bo", "bias")]) for s in (S, T))
    check(float((x - y).abs().max()) < 1e-5 and S.done == T.done, f"the small layers lie at most {float((x - y).abs().max()):.1e} apart after it")
    if store.TOKEN and not bad:   # what this test has put into the store was for the test alone
        store.forget(job.name, keep=0)
        store.forget(f"{job.name}-net", keep=0)
    return bad


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("run")
    a.add_argument("--data", required=True)
    a.add_argument("--work", default=os.path.join(tempfile.gettempdir(), "t4run"))
    a.add_argument("--minutes", type=float)
    a.add_argument("--steps", type=int)
    a.add_argument("--save-now", action="store_true")
    a = a.parse_args()
    run, test = read_run(a.run), a.save_now
    if a.steps and not test:
        raise SystemExit("--steps makes another run out of this one, so it goes with --save-now alone")
    if test:
        run["name"], run["steps"] = run["name"] + "-test", a.steps or 300
        for s in run["sources"].values():
            s["ring"] //= 10
    elif not run["go_on"]:
        say(f"{run['name']} rests: go_on is false in {a.run}")
        return 0
    say(f"{time.strftime('%Y-%m-%d', time.gmtime())}, {run['name']}: {run['what']}")
    say(f"{torch.cuda.get_device_name(0)}, PyTorch {torch.__version__}, {os.cpu_count()} processors. This job began {(START - began()) / 60:.1f} minutes ago")
    job = Job(run, a.data, a.work, a.minutes)
    saved = [] if test else store.steps(job.name)
    done = saved[0][0] if saved else 0
    if done >= job.steps and store.steps(f"{job.name}-net"):
        say(f"{job.name} is over, its network is in the store as {job.name}-net")
        return 0
    if done < job.steps:
        job.start_feeding(done)
    job.begin(done)
    if done < job.steps:
        job.S.timer.on = test
        job.train()
    if test:
        parts = job.S.timer.report()
        job.S.timer.on = False
        say("milliseconds of the card a step: " + ", ".join(f"{k} {v:.2f}" for k, v in parts.items()))
        bad = compare(job)
        job.close()
        say(f"{torch.cuda.max_memory_allocated() / 1e9:.1f} GB of the card at most, {(time.time() - START) / 60:.1f} minutes")
        say("TRAIN_TEST FAILED: " + "; ".join(bad) if bad else "TRAIN_TEST PASSED")
        return int(bool(bad))
    if done < job.steps:
        job.keep(wait=True)
    if job.S.done < job.steps:
        job.next_job()
    else:
        job.finish()
        say(f"{job.name} is over after {job.steps:,} steps")
    job.close()
    return 0


def guarded():
    """main()'s exit code. An end that was meant gets a line, anything else its trace"""
    try:
        return main()
    except Broken as e:
        say(f"THE RUN ENDS: {e}. This state is not saved and no job follows")
    except SystemExit as e:
        if isinstance(e.code, int):
            return e.code
        say(str(e.code))
    except BaseException:
        traceback.print_exc()
    return 1


if __name__ == "__main__":
    code = guarded()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)   # threads may still sit in the feeder or in a copy, and nothing is left to be done for them
