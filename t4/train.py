"""One job of a training run on the T4. A file in t4/runs says what the run is. Its jobs follow each other: each goes on from the newest state in the project's package registry,
trains until its time is up and saves. The last one writes the engine's file and puts it there too.

    python t4/train.py t4/runs/V2.json --data FOLDER [--work DIR] [--minutes M]        FOLDER holds the held-out sets, M minutes of training end this job, else its time does
    python t4/train.py t4/runs/lane2.txt --data FOLDER                                  the first run of a list that is not over
    python t4/train.py t4/runs/V2.json --data FOLDER --minutes 4 --steps 300 --save-now

A list, a lane, has the name of a run on each line. A job takes the first one that is not over and whose start is there. The project's pipeline runs one such job after the other, so a card works
through its lane by itself, and a line that is added meanwhile is taken up by a later job. A run whose losses go astray counts as over, with a note in the store in place of its network. The exit code
says what comes next: 0 or 1 another job, 3 none, since nothing is left to do.

The third line tries everything once under the name V2-test: it begins from the network, trains a whole short run, saves, loads the state into a second trainer, compares both, writes the
engine's file and reads it back.

A run whose file says `engine` true is a finishing run (step.py has more on that). The engine reads the network in whole numbers and rounds after every layer. Such a run computes just
that way, holds both tables still and lets the small layers and the first layer's bias find the best numbers for it. Its losses are those of the file that it writes, to the last digit. This is how
the former trainer's NNUE_QATL ended a run, but for the relation rows' sums, which it did not cut off where the engine does.

The recipe is that of trainer/resident_train.py and its successors: AdamW with amsgrad on one cosine to nought, the small layers at `tail` times the rate and with decay, the biases without,
the relation table at `relation` times the rate, no decay on the tables, moments at zero in the beginning. A batch takes a fixed number of records from each source. A record weighs its
source's share of the weight over its share of the rows, a game's record also 1 over the chance that it had to stay (it carries that) times the mean chance. Captures and
checks weigh nothing and are left out by the feeder.

What a run file says beside the recipe: `start` is a network file, `over` being the size of its values over those that it had in training, or {"run": NAME}, the end of another run out
of the store. As long as that one is not over, this one does nothing. ring: places on the card for a source's records, draws: how often one is drawn before another takes its place,
fill: the part of every ring that has to be full before the first step. choose: steps between two looks for the most used relation rows. look: steps between two readings of the
held-out sets, worst: how many times the start's loss they may show. minutes: a job's time since GitLab started it, where fewer leave the rest to the card's next run, save_minutes: time between two saves.

What it may say: `like` names a run whose entries stand for all that this file leaves out. `without` lists families of relation rows that the network does without, `small` a form of the
small layers for experiments, `decided` a loss that cares less for decided positions, `uneven` how much more a value weighs that is too high for the side to move, `level` (centipawns, weight) how much
less an even position weighs, `gates` a form of gates for the second layer's inputs, see board.h, `nest` which lanes give a quick
look of their own, from and to, the share of its loss and perhaps a floor, see step.py. `drawn` lets the run begin from
nothing, all weights at random ("alike": with the same rows in every block of the board table), and `start` lends its vocabularies alone. `warm`: over so many steps the rate rises in the
beginning. `more` lists sets in feed.MORE from which the source `ex` comes, and packages in feed.STORED: our own rows after a quiet move join `rm` and `rr`, those of our own games `ex`, sharp positions with the worth of their best quiet move `sh`, whose values `lift` raises, and the positions behind these moves `sb`, see feed.py. `needs`: a list leaves the
run out until each of these packages has so many files. `older` is how many GB of feed.OLDER join the games, other ones in every job. `fresh` says for a source how many MB
of its files come each second in place of feed.RATE, where a run would read the same chunks several times: {"games": 20}. It may change while a run goes on. `t91` leaves the games of test91
alone, under BT4's labels ("bt4") or the values of Leela's own search ("search"). `loud`, for a finishing run: the small layers learn positions in which the side to move can win something at once,
1 whatever Leela plays there, 2 where her move takes nothing, as in all other runs. The first layer's bias stands still as well, and the held-out sets give just such positions. `seam`: this share of the
positions right where the number of men switches the readout learns in the neighbour, see step.py. `regions` (a fact and a table of blocks): the king's places are joined into
regions and the fact chooses between two sets of rows, see REGIONS in rows.h. `plain`, for a finishing run: the file is for an engine whose activation is a lane times itself,
see PLAIN in board.h. `men`: how much a game's position counts, a number for each band of men in feed.py's table (under 6, 6 to 8, 9 to 12, 13 to 17,
18 to 21, 22 to 25, 26 to 29, more), brought to a mean of 1. `draw`: so many times as often a game's position of each of these bands is drawn, while they count as before. `teacher` (a finished run or a list of them that take turns, a share and "slopes"): so much of the slope that a position's loss has at that network's value is taken off its slope here, and a cooling run takes the share down with its rate unless "kept" stands behind, see teach.py. `calm`: no position whose best move gives check. `held`: an error of more than that pulls no harder, see HELD in tail.h, `power` is that of the error in the loss, 3 as a rule, and `curve`: whatever the power and the mix, the values keep the spread that they have at the start, see curve.py. `lanes`: the second layer reads so many lanes and no others, see narrow() in step.py. `bytes`: the engine keeps its lanes in bytes, see step.py. `told`: some men have another row by how they stand to the pawns, 1 rooks on their own first rank, 2 pawns and 3 knights on their fourth and fifth, see TOLD in rows.h. `pick`: a step looks at so many batches and learns from as many positions as one has, those with the largest gradients, each by its chance, see pick() in step.py. A run that starts from one with another number of steps to 1.0 keeps all sums as they are and moves the activation's limit, see limit_at() in net.py. `bars`: [[step, limit], ...], the run ends by itself where the mean of its calm rulers stands above the newest of these limits. `common`: the blocks of the board table learn with parts that they share, all of them ("all"), those of a number of men ("men") or "both", those of a place of the king ("kings") or all three kinds ("tree"), also those of a neighbourhood of the king ("near"), and with "ways" rows of the men by their way from the king too, see COMMON in board.h. `kin`: the rows of attacks learn with parts that they share, by the kinds of both men and the victim's square, the attacker's, or the way between them, and with "all" the other rows of that table too, see kin() in rows.py. `parts`: the rate of all these parts over that of the rows' own weights. `school`: [from, to], the run learns from positions with so many men alone, one of the three numbers of men that have a board table and readouts of their own, and what the others use stays as it is, the relation table too. `start` may have {"run": NAME, "with": {OTHER: 0, 1 or 2}}: the board rows and readouts of 26 men and more (0), of 13 to 25 (1) or of fewer (2) come from the ends of other runs, which had one start and went to such schools. `counts`: rows that tell how many men of each kind are left, see COUNTS in rows.h. `cells`: more than one row for busy attacks, by the answer to a slow question, the name of a package that cells.py has made, see CELLS in rows.h. `shapes`: more pawn shapes for the vocabulary, the name of a package that shapes.py has made. Where the run before has none, the new rows begin as the sums of the pairs of pawns in them. `touch`: rows for the exact pawns on two by two squares in which pawns touch in the place of the pairs, see TOUCH in rows.h, which begin in the same way. `wake`: a lane that moves in fewer than this share of the positions with one of the three numbers of men gets new rows there before the first step, see wake.py. `origin`: all readouts begin as this one of them. `random`: so many of the eight public files with positions after a random move, and no others. `flat` true keeps the rate where it is, so such a run never cools and is there for others to begin from:
{"run": NAME, "now": true} as `start` takes its newest saved state, {"run": NAME, "from": STEP} too, but no earlier one, and {"run": NAME, "at": STEP} a certain one, which store.forget() has to
be told to keep. `pick`: a step looks at so many batches forward and takes the positions of one back, those that teach most, see pick() in step.py. `scout` [package, batches]: with that, a tiny network out
of the store draws the positions that get a look from so many batches, see scout.py."""
import argparse
import glob
import json
import math
import os
import subprocess
import sys
import tempfile
import threading
import time
import traceback

import numpy as np
import torch

import curve
import heldout
import net as files
import store
from feed import KINDS, SOURCES, Feed
from feed import files as feed_files
from ref import Reference
from rings import Dry, Rings
from rows import attack_table
from state import held, load_state, network, read, save, state
from step import Step
from tail import QUICK
from teach import Teacher
from wake import wake

HERE = os.path.dirname(os.path.abspath(__file__))
START, TELL, STATE = time.time(), 200, "state.bin"   # TELL: steps between two lines of the log, the only places where the loop waits for the card
BATCHES = 160   # from which the curves of a loss are read
RECIPE = ("name", "steps", "positions", "lr", "tail", "relation", "decay", "eps", "betas", "seed", "start")
REST = ("what", "engine", "sources", "decoders", "fill", "choose", "look", "worst", "minutes", "save_minutes")
MAY = ("sides", "shelter", "without", "small", "decided", "uneven", "level", "gates", "nest", "drawn", "warm", "more", "older", "flat", "t91", "random", "loud", "seam", "origin", "plain", "regions", "men", "lanes", "held", "power", "curve", "calm", "needs", "bytes", "lift", "shapes", "counts", "bars", "common", "draw", "teacher", "touch", "kin", "school", "wake", "parts", "cells", "told", "pick", "scout")
FREE = ("fresh",)   # what it may say beside them and may change while the run goes on


def usual(rec, value, quick):
    """How far a quick look is from the whole network's value as a rule, for each number of men: [8, 2] a and b in a + b |its own value|, 1.25 times the mean distance, which is about its spread"""
    out, men = torch.zeros(8, 2, dtype=torch.float64), (rec[:, 27].long() - 1) >> 2
    for b in range(8):
        q, v = quick[men == b].double().cpu(), value[men == b].double().cpu()
        if len(q) > 200:
            x = torch.linalg.lstsq(torch.stack((torch.ones_like(q), q.abs().clamp(max=1500)), 1), (q - v).abs()[:, None]).solution[:, 0]
            out[b] = 1.25 * torch.stack((x[0].clamp(min=20), x[1].clamp(min=0)))
    return out


class Broken(Exception):
    """The run is no use any more. Nothing is saved"""


class Behind(Broken):
    """It stands over one of its bars, so the card takes its next run"""


def say(text):
    print(f"{time.strftime('%H:%M:%S', time.gmtime())}  {text}", flush=True)


# ---- the run

def file_of(name):
    return os.path.join(HERE, "runs", f"{name}.json")


def read_run(path):
    with open(path, encoding="utf-8") as f:
        run = json.load(f)
    if "like" in run:
        run = {**read_run(file_of(run.pop("like"))), **run}
    odd = sorted((set(run) ^ {*RECIPE, *REST}) - {*MAY, *FREE})
    if odd:
        raise SystemExit(f"{path}: {', '.join(odd)}: missing, or not known")
    return run


def before(run):
    """Name and newest saved step of the run at whose end this one begins, step 0 as long as that is not there. None for a run that begins with a file"""
    if "run" not in run["start"]:
        return None
    other = read_run(file_of(run["start"]["run"]))
    there = [step for step, _ in store.steps(other["name"])]
    if "at" in run["start"]:
        return other["name"], run["start"]["at"] if run["start"]["at"] in there else 0
    step = max(there, default=0)
    return other["name"], step if step >= run["start"].get("from", 0 if run["start"].get("now") else other["steps"]) else 0


def ready(run):
    """Whether a run may begin: the end of the one before it is there, and so many files of each package that it needs"""
    return ((before(run) or (None, 1))[1] and all(len(store.steps(name)) >= many for name, many in run.get("needs", {}).items())
            and all(max((step for step, _ in store.steps(name)), default=0) >= read_run(file_of(name))["steps"] for name in run["start"].get("with", {})))


def next_in(lane):
    """The file of the first run in a list that is not over and can go on, or None"""
    with open(lane, encoding="utf-8") as f:
        names = [line.split("#")[0].strip() for line in f]
    for name in filter(None, names):
        if not store.steps(f"{name}-net") and (store.steps(name) or ready(read_run(file_of(name)))):
            return file_of(name)


def awaited(name):
    """Whether another run begins at this one's end. The last state of a run is saved for that alone"""
    starts = [read_run(path)["start"] for path in glob.glob(file_of("*"))]
    return any(name == s.get("run") or name in s.get("with", {}) for s in starts)


def shares(run):
    """Each source's records in a batch and its part of the weight. The games have what the others leave"""
    others = {kind: (round(s["rows"] * run["positions"]), s["weight"]) for kind, s in run["sources"].items() if kind != "games"}
    return {"games": (run["positions"] - sum(k for k, _ in others.values()), 1.0 - sum(w for _, w in others.values())), **others}


def recipe(run):
    """What makes a run the one it is: a state that was saved under another recipe is refused"""
    return {**{k: run[k] for k in RECIPE}, **{k: run[k] for k in ("engine", *MAY) if run.get(k)}, "sources": {kind: list(s) for kind, s in shares(run).items()}}


def shapes_of(run, folder):
    """The shapes of pawns on two files that a run adds to the vocabulary, and the others with their numbers, see shapes.py"""
    name = run["shapes"]
    return [torch.from_numpy(np.load(store.get(name, store.steps(name)[0][0], x, os.path.join(folder, x)))) for x in ("keys.npy", "others.npy")]


def cells_of(run, folder):
    """(question, cells) of a run whose busy attacks have several rows, see cells.py and CELLS in rows.h"""
    c = torch.from_numpy(np.load(store.get(run["cells"], store.steps(run["cells"])[0][0], "cells.npy", os.path.join(folder, "cells.npy"))))
    return int(c[0]), c[1:]


def base(run, folder):
    """The network file that a run goes back to, with values of the size that they had in training. That of a run which begins at another one's end is the other one's"""
    first = run
    while "run" in run["start"]:
        run = read_run(file_of(run["start"]["run"]))
    s = run["start"]
    net = files.scale(files.read(files.fetch(folder, s["url"], s["sha256"])), 1 / s["over"])
    if first.get("shapes"):
        net = files.with_shapes(net, shapes_of(first, folder)[0])
    if first.get("touch") and not getattr(net, "touch", False):
        net = files.with_touch(net, attack_table())
    if first.get("cells"):
        net = files.with_cells(net, *cells_of(first, folder))
    if first.get("drawn"):
        return files.drawn(net, first.get("gates"), first["seed"], first["drawn"] == "alike")
    return files.gated(net, first["gates"], first["seed"]) if first.get("gates") else net


def card():
    """Its clock, power, heat and memory now. The 70 watts and the heat hold the clock down, so a step's time follows them"""
    ask = "clocks.sm,power.draw,temperature.gpu,memory.used"
    try:
        got = subprocess.run(["nvidia-smi", f"--query-gpu={ask}", "--format=csv,noheader"], capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.TimeoutExpired) as e:
        got = type(e).__name__
    return got


class Job:
    def __init__(self, run, data, work, minutes):
        self.run, self.data, self.work, self.minutes, self.until = run, data, work, minutes, store.began() + 60 * run["minutes"]
        self.name, self.steps, self.recipe, self.shares = run["name"], run["steps"], recipe(run), shares(run)
        self.saver = self.trouble = self.feed = self.rings = self.first = self.last = self.dead = self.curve = self.teacher = None
        self.path = lambda name: os.path.join(work, name)
        os.makedirs(work, exist_ok=True)
        self.sets = heldout.load(data)
        if run.get("loud"):
            self.sets = {tag: heldout.loud(rec, run["loud"]) for tag, rec in self.sets.items()}
        try:
            self.ours = heldout.ours(work)
        except Exception as e:   # a run does not hang on these
            self.ours = {}
            say(f"our own held-out positions are not here: {type(e).__name__} {e}")
        say("the held-out sets are here: " + ", ".join(f"{tag} {len(rec):,}" for tag, rec in {**self.sets, **self.ours}.items()))

    # ---- the beginning
    def start_feeding(self, done):
        """The feeder and the rings, by a thread: they need a while, and so does the trainer's own start"""
        run, seed = self.run, self.run["seed"] * 1000003 + done
        ring = {kind: run["sources"][kind]["ring"] for kind in self.shares}

        def work():
            try:
                feed = Feed(seed=seed, folder=self.work, ring=ring, decoders=run["decoders"], listed=feed_files(more=run.get("more", ()), older=1e9 * run.get("older", 0), seed=seed, t91=run.get("t91"), random=run.get("random")), loud=run.get("loud", 0), by=run.get("men"), calm=run.get("calm", False), lift=run.get("lift", 0.0), draw=run.get("draw"),
                            rate={source: 1e6 * mb for source, mb in run.get("fresh", {}).items()})
                self.rings = Rings(feed.fill, {kind: (k, ring[kind], run["sources"][kind]["draws"]) for kind, (k, _) in self.shares.items()}, seed)
                self.feed = feed
            except Exception as e:
                self.dead = e
        self.fed, self.feeding = (0.0, 0.0, 0.0, time.time()), threading.Thread(target=work, name="feeder's start", daemon=True)
        self.feeding.start()

    def new_step(self, done=0):
        run = self.run
        S = Step(self.net, run["positions"], engine=run["engine"], without=run.get("without", ()), small=run.get("small"), decided=run.get("decided"), nest=run.get("nest"), uneven=run.get("uneven", 0), level=run.get("level"), seam=run.get("seam", 0.0), plain=run.get("plain", False), held=run.get("held", 0), power=run.get("power", 3), bytes=run.get("bytes"), common=run.get("common"), kin=run.get("kin", False), school=run.get("school"), spared="slopes" in run.get("teacher", []), pick=run.get("pick", 0), scout=self.scout())
        S.schedule(run["lr"], math.inf if run.get("flat") else self.steps, tail=run["tail"], relation=run["relation"], decay=run["decay"], done=done, warm=run.get("warm", 0), betas=run["betas"],
                   eps=run["eps"], parts=run.get("parts", 1.0))
        if run.get("loud") or run.get("school"):
            S.base[0] = 0.0
        S.choose(self.sets["TREE"][:run["positions"]])
        if self.curve:
            S.tail.bend(self.curve["knots"])
        return S

    def newest_of(self, name, step):
        """The network that another run has left in the store. Its optimizer's moments stay there"""
        path = store.get(name, step, STATE, self.path(STATE))
        head, arrays = read(path)
        os.remove(path)
        if (head["about"]["name"], head["done"]) != (name, step):
            raise RuntimeError(f"what the store has as step {step:,} of {name} is step {head['done']:,} of {head['about']['name']}")
        say(f"{name} has step {step:,} at " + ", ".join(f"{tag} {x:.9f}" for tag, x in head["more"]["last"].items()) + ", and this run goes on from there")
        return held(arrays, self.net)

    def begin(self, done, other=None):
        """The Step as the newest saved state left it, or with the start's weights. other: name and step of the run whose state is the start"""
        theirs = read_run(file_of(other[0])) if other and not done else self.run   # the run whose network it begins with
        self.net = base({**self.run, "shapes": theirs.get("shapes"), "touch": theirs.get("touch"), "cells": theirs.get("cells")}, self.work)
        if other and not done:
            self.net = self.newest_of(*other)
            for name, phase in self.run["start"].get("with", {}).items():
                self.net = files.take_phase(self.net, self.newest_of(name, read_run(file_of(name))["steps"]), phase)
            one = [run["bytes"]["one"] for run in (theirs, self.run) if run.get("bytes")]
            if len(set(one)) == 2:
                self.net = files.limit_at(self.net, one[0] / one[1])
            if self.run.get("shapes") and not theirs.get("shapes"):   # the new rows say from the start what the pairs of pawns in them said
                keys, others = shapes_of(self.run, self.work)
                self.net = files.with_shapes(self.net, keys, attack_table(), others)
            if self.run.get("touch") and not theirs.get("touch"):
                self.net = files.with_touch(self.net, attack_table(), (self.run.get("bytes") or {}).get("one", 128))
            if self.run.get("cells") and not theirs.get("cells"):
                self.net = files.with_cells(self.net, *cells_of(self.run, self.work))
        if self.run.get("regions"):
            self.net.regions = self.run["regions"] if done else read_run(file_of(other[0])).get("regions") if other else None
            if self.net.regions != self.run["regions"]:
                self.net = files.joined(self.net, self.run["regions"], torch.cat(tuple(self.sets.values())))
                torch.cuda.empty_cache()
        if self.run.get("counts"):
            self.net.counts = done or other and read_run(file_of(other[0])).get("counts")
            self.net = self.net if self.net.counts else files.with_counts(self.net)
        if self.run.get("shelter"):
            kind = int(self.run["shelter"])
            self.net = self.net if done or other and int(read_run(file_of(other[0])).get("shelter", 0)) == kind else files.with_shelter(self.net, kind)
            self.net.shelter = kind
        if self.run.get("told"):
            kind = int(self.run["told"])
            self.net = self.net if done or other and int(read_run(file_of(other[0])).get("told", 0)) == kind else files.with_told(self.net, kind)
            self.net.told = kind
        if self.run.get("sides") and self.net.W3.shape[2] == files.L2:
            self.net = files.with_sides(self.net)
        self.S = self.new_step(done)
        self.told, self.told_at, self.saved_at, self.sum = done, time.time(), time.time(), torch.zeros((), device=self.S.dev)
        if done:
            path = store.get(self.name, done, STATE, self.path(STATE))
            kept = load_state(self.S, path, self.recipe)
            if "lanes" in self.run:
                self.S.close()
            os.remove(path)
            self.first, self.curve = kept["first"], kept.get("curve")
            if self.curve:
                self.S.tail.bend(self.curve["knots"])
            now = self.look()
            if any(abs(now[tag] / kept["last"][tag] - 1) > 1e-6 for tag in now):
                raise Broken(f"the state does not show the losses it was saved with: {now} and {kept['last']}")
        else:
            if "lanes" in self.run:
                closed, costs = self.S.narrow(self.run["lanes"], torch.cat(tuple(self.sets.values())))
                say(f"{len(closed)} lanes are closed. What the first 32, 64 and so on cost together: " + ", ".join(f"{sum(costs[:k]):.3g}" for k in range(32, len(costs) + 1, 32)) + f". In their order: {closed}")
            if "origin" in self.run:
                self.S.tail.from_one(self.run["origin"])
                self.S.refresh()
            if self.run.get("wake"):
                told = wake(self.S, self.net, torch.cat(tuple(self.sets.values())), self.run["wake"])
                say("lanes that slept with 26 men and more, 13 to 25 and fewer, and how many of them are awake now: " + ", ".join(f"{a} {b}" for a, b in told))
            self.first = self.look()
        if self.run.get("teacher"):
            name, share, *more = self.run["teacher"]
            turns = [name] if isinstance(name, str) else name
            names, nets, forms, same = list(dict.fromkeys(turns)), [], [], not self.run.get("seam")   # one that has several turns is here once
            for name in names:
                them, step = read_run(file_of(name)), store.steps(f"{name}-net")[0][0]
                with open(store.get(f"{name}-net", step, "heldout.txt", self.path("teacher.txt")), encoding="utf-8") as f:
                    size = float(f.read().split("its values times ")[1].split()[0])   # that file's values have the shipped network's size, see finish()
                net = files.scale(files.read(store.get(f"{name}-net", step, f"{name}.nnue", self.path("teacher.nnue"))), 1 / size)
                if self.run.get("touch") and not them.get("touch"):   # it says the same by the student's rows, so that both read the same lists
                    net, them["touch"] = files.with_touch(net, attack_table(), (them.get("bytes") or {}).get("one", 128)), True
                nets.append(net)
                forms.append(dict(bytes=them.get("bytes"), without=them.get("without", ())))
                same &= all(self.run.get(k) == them.get(k) for k in ("without", "shapes", "regions", "counts", "touch", "shelter", "cells", "told"))
            self.teacher = Teacher(nets, share, self.S, same, "slopes" if "slopes" in more else "labels", forms, "kept" in more, [names.index(name) for name in turns])
            for name, step in zip(names, self.teacher.steps):
                say(f"{name} teaches with {share:.0%} of the way, itself at " + ", ".join(f"{tag} {heldout.measure(rec, step.values(rec))['loss']:.9f}" for tag, rec in self.sets.items()))
        say(f"{self.name} begins at step {done:,} of {self.steps:,}, the trainer is ready after {time.time() - START:.0f} s, {torch.cuda.memory_allocated() / 1e9:.1f} GB of the card are in use")

    def weigh(self):
        """What a record's own weight is multiplied by, for every row of a batch"""
        n, rows = self.run["positions"], []
        for kind, (k, part) in self.shares.items():
            mean = 1.0 / self.feed.share(kind) if kind != "games" or not {"men", "calm"} & set(self.run) else self.rings.weight()   # of the records' own weights
            rows.append((kind, k, part, part * n / k / mean))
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
        if run.get("curve") and not self.curve:   # a saved state has it
            def some():
                for _ in range(BATCHES):
                    rings.take_in()
                    rec = rings.batch()
                    yield rec, rec[:, 28:32].contiguous().view(torch.float32).view(-1) * each
            self.curve = curve.read(curve.count(S.values, some(), run.get("decided")), run.get("power", 3), run.get("uneven", 0.0))
            S.tail.bend(self.curve["knots"])
        if self.curve:
            say(curve.text(self.curve))
            each = each * self.curve["pull"]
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
                many = S.choose(rec)
                if self.teacher:
                    self.teacher.arrange(rec, many)
                chosen = S.done
            weight, laid, spared = rec[:, 28:32].contiguous().view(torch.float32).view(-1) * each, None, None
            if S.done == begun:   # how a batch is made up, by the bands of men that feed.py's table has
                band = torch.bucketize(rec[:, 27].int().contiguous(), torch.tensor([6, 9, 13, 18, 22, 26, 30], device=S.dev), right=True)
                rows, worth = torch.bincount(band, minlength=8), torch.bincount(band, weight, 8)
                say("[men] of 100 rows and of the weight, under 6 men, 6 to 8, 9 to 12, 13 to 17, 18 to 21, 22 to 25, 26 to 29 and more: " + ", ".join(f"{a:.1f} {b:.1f}" for a, b in zip(
                    (100 * rows / rows.sum()).tolist(), (100 * worth / worth.sum()).tolist())))
            if self.teacher:
                with S.timer("teacher"):
                    laid, spared = self.teacher(rec, weight, S.factor())
            picked = None
            if run.get("pick"):
                if S.scout and S.done == begun:
                    say(self.scouts(rec))
                recs, weights = [rec], [weight]
                for _ in range(self.drawn() - 1):
                    rings.take_in()
                    recs.append(rings.batch())
                    weights.append(recs[-1][:, 28:32].contiguous().view(torch.float32).view(-1) * each)
                with S.timer("looks"):
                    rec, picked = S.pick(recs, weights)
                if S.done == begun:
                    say(self.picks())
            self.sum += S.train(rec, weight, run["seed"], laid, spared, picked)
            if S.done % TELL == 0:
                self.tell()
            if S.done % run["look"] == 0 and S.done < self.steps:
                if run.get("pick"):
                    say(self.picks())
                self.look()
            if time.time() - self.saved_at > 60 * run["save_minutes"] and S.done < self.steps:
                self.keep()
        self.tell()
        if S.done == begun:
            raise SystemExit("this job's time was over before its first step, so no other job is started")

    def drawn(self):
        """How many batches a step draws whose positions are picked. With a scout these are more than the network looks at"""
        return self.run["scout"][1] if self.run.get("scout") else self.run["pick"]

    def scout(self):
        """The file of the run's scout, see scout.py"""
        if self.run.get("scout"):
            name = self.run["scout"][0]
            return store.get(name, store.steps(name)[0][0], "scout.npz", self.path("scout.npz"))

    def scouts(self, rec):
        """Holds the scout's kernels against the plain network, whose weights they have"""
        import scout_test
        a = {k: torch.from_numpy(x) for k, x in np.load(self.path("scout.npz")).items()}
        lanes, facts = len(a["rows.bias"]), a["low.weight"].shape[1] - 2 * len(a["rows.bias"])
        plain = scout_test.Scout(lanes, facts).to(rec.device)
        plain.load_state_dict(a)
        with torch.no_grad():
            far = (self.S.scout(rec) / plain(*scout_test.sides(rec), torch.ones(len(rec), device=rec.device)) - 1).abs()
        if not float(far.quantile(0.99)) < 0.2:   # the table's whole steps alone make 0.07
            raise Broken(f"the scout's kernels are {float(far.quantile(0.99)):.1%} from the plain network's answers in one of 100 positions")
        return f"[PICK] a scout of {lanes} lanes draws the positions that get a look, 99 of 100 answers within {float(far.quantile(0.99)):.2%} of the plain network's"

    def picks(self):
        """A line on the positions of the last step that pick() has chosen. Waits for the card"""
        n, k, many, (sure, part) = self.run["positions"], self.run["pick"], self.drawn(), (float(x) for x in self.S.news)
        return f"[PICK] of {many * n:,} positions" + (f", {k * n:,} of them" if many > k else "") + f" looked at {n:,} go back, {sure:,.0f} of them for sure, and the gradient is as quiet as that of {part * many * n:,.0f}"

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
        if self.teacher and self.teacher.way == "slopes":
            left = self.teacher.follow()
            if S.done // TELL % 25 in (0, 1):
                say(f"the teacher leaves {left:.1%} of the gradients' size, epsilon is {S.eps:.3g}")
        self.fed, self.told, self.told_at = fed, S.done, time.time()

    def ruled(self):
        """What heldout.ruler() says of the network on our own held-out positions"""
        self.phases = {tag: [] for tag in self.ours}
        self.rulers = {tag: heldout.ruler(rec, self.S.values(rec), self.phases[tag]) for tag, rec in self.ours.items()}
        return "the logarithm of the mean square on our own held-out positions: " + (", ".join(f"{tag} {x:.4f}" for tag, x in self.rulers.items()) or "not read")

    def look(self):
        """The held-out losses. They end the run when they are far worse than at its start"""
        if self.S.done > self.told:
            self.tell()
        self.last = {}
        for tag, rec in self.sets.items():
            value = self.S.values(rec)
            r = heldout.measure(rec, value)
            print(heldout.text(f"{tag} step {self.S.done}", r), flush=True)
            self.last[tag] = r["loss"]
            if self.S.quick:
                off = self.S.quick_values - value
                far = off.abs()
                print(f"[{tag} step {self.S.done}] the quick look is {float(far.mean()):.1f} centipawns from the network's value in the mean, 90 of 100 are within {float(far.quantile(.9)):.0f}, "
                      f"99 within {float(far.quantile(.99)):.0f}. It lies above the value in {float((off > 0).float().mean()):.1%}, by 100 and more in {float((off > 100).float().mean()):.2%}, and under it by "
                      f"{float(-off[off < 0].mean()):.0f} in the others", flush=True)
            if self.run.get("gates") == "fours":
                print(f"[{tag} step {self.S.done}] {self.S.opened(rec):.1%} of the gates are open", flush=True)
        if self.S.bytes and self.S.bytes.get("says") != "turn":
            print(f"[BYTES step {self.S.done}] the windows end at " + " and ".join(f"{top - wide:.2f}, {top:.2f}" for top, wide in self.S.windows()) + ". Sums of a view outside the last ones, the board's and the relation table's: "
                  + ", ".join("{} {:.4f} {:.4f}".format(tag, *self.S.beyond(rec)) for tag, rec in {**self.sets, **self.ours}.items()), flush=True)
        print(f"[RULER step {self.S.done}] {self.ruled()}", flush=True)
        print(f"[PHASES step {self.S.done}] with 26 men and more, 13 to 25, fewer: " + ", ".join(f"{tag} " + " ".join(f"{x:.4f}" for x in each) for tag, each in self.phases.items()), flush=True)
        print(f"[FINE step {self.S.done}] the ruler with its slopes in fine steps: {heldout.finer(self.ours, self.S.values)}", flush=True)
        if self.feed and self.S.done:
            print(self.feed, flush=True)
            say("the card: " + card())
        for tag, x in self.last.items():
            limit = self.run["worst"] * self.first[tag] if self.first else math.inf
            if not x < limit:
                raise Broken(f"{tag} is at {x:.9f} after {self.S.done:,} steps, the limit is {limit:.9f}")
        bars = [limit for step, limit in self.run.get("bars", ()) if step <= self.S.done]
        calm = [self.rulers[tag] for tag in ("off", "own", "tree") if tag in self.rulers]
        if bars and calm and sum(calm) / len(calm) > bars[-1]:
            raise Behind(f"the mean of its calm rulers is {sum(calm) / len(calm):.4f} after {self.S.done:,} steps, the bar is {bars[-1]:.4f}")
        self.told_at = time.time()
        return self.last

    # ---- saving, and what comes after
    def keep(self, wait=False):
        """Copies the state off the card, which takes under a second, and leaves the rest to a thread: the file, the store, and older states that can go"""
        self.look()
        if self.saver:
            self.saver.join()
        step, t = self.S.done, time.time()
        kept = state(self.S, self.recipe, dict(first=self.first, last=self.last, curve=self.curve))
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

    def note(self, name, text):
        """A short text in the place of the run's network, which also says that the run is over"""
        with open(self.path(name), "w", encoding="utf-8") as f:
            f.write(text + "\n")
        if store.TOKEN:
            store.put(f"{self.name}-net", self.S.done, name, self.path(name))

    def finish(self):
        """The engine's file of the weights as they are, its held-out losses by the engine's own arithmetic, and the same file with values of the shipped network's size, ready to play. That one
        and the losses go into the store. Gives the losses as trained and the file's"""
        S, path, trained, engine, apart = self.S, self.path(f"{self.name}.nnue"), {}, {}, {}
        if self.run.get("small") or self.run.get("gates"):   # the engine cannot read these yet
            trained = {tag: heldout.measure(rec, S.values(rec)) for tag, rec in self.sets.items()}
            text = "\n".join([f"{self.name}, {S.done:,} steps", *(heldout.text(f"{tag} as trained", r) for tag, r in trained.items())])
            print(text, flush=True)
            self.note("heldout.txt", text)
            return trained, trained
        whole = network(self.net, *S.tables(), S.tail.state())
        whole.bytes = S.in_steps()
        clipped = files.write(path, whole)
        E = Reference(files.read(path), rows=S.rows, plain=self.run.get("plain", False))
        for tag, rec in self.sets.items():
            mine, its = S.values(rec), E.values(rec, "engine")
            if S.quick and tag == "TREE":   # positions out of a search, where a quick look is used
                sure = usual(rec, mine, S.quick_values) if len(S.nest) < 4 else torch.zeros(8, 2, dtype=torch.float64)   # a floor is sure by itself
            trained[tag], engine[tag], apart[tag] = heldout.measure(rec, mine), heldout.measure(rec, its), float((mine - its).abs().max())
        lines = [f"{self.name}, {S.done:,} steps, sum {files.digest(path)}, weights clipped {clipped}", *(heldout.text(f"{tag} as trained", r) for tag, r in trained.items()),
                 *(heldout.text(f"{tag} the file", r) for tag, r in engine.items()),
                 "the largest distance between a trainer's value and the file's, in centipawns: " + ", ".join(f"{tag} {x:.3g}" for tag, x in apart.items())]
        lines += [f"the ruler with its slopes in fine steps, the file: {heldout.finer(self.ours, lambda rec: E.values(rec, 'engine'))}", self.ruled()]
        rulers = [self.ours[tag] for tag in ("off", "own", "tree") if tag in self.ours] or [heldout.load(self.data, sets=heldout.RULER)["OWN"]]
        shipped = Reference(files.read(files.fetch(self.work, *files.MAIN)))
        k = heldout.as_large(rulers, lambda rec: E.values(rec, "engine"), lambda rec: shipped.values(rec, "engine"))
        files.write(path, files.scale(files.read(path), k))
        lines.append(f"the file for the engine: its values times {k:.5f} have the shipped network's size, sum {files.digest(path)}")
        print("\n".join(lines), flush=True)
        if store.TOKEN:
            store.put(f"{self.name}-net", S.done, f"{self.name}.nnue", path)
            if S.quick:   # its small layers, whose values get the same size
                sure[:, 0] *= k
                np.savez(self.path("quick.npz"), lanes=S.nest[:2], sure=sure.numpy(), **{n: getattr(S.quick, n).cpu().numpy() * (k if n in ("Wo", "bo") else 1) for n in QUICK})
                store.put(f"{self.name}-net", S.done, "quick.npz", self.path("quick.npz"))
        self.note("heldout.txt", "\n".join(lines))
        return trained, engine

    def close(self):
        if self.rings and self.rings.close():
            self.feed.close()


# ---- the test

def compare(job):
    """After a short run: saves, loads into a second trainer, compares, writes the engine's file. Gives what failed"""
    bad, S, step, exact = [], job.S, job.S.done, job.run["engine"]
    S.eps = job.run["eps"]   # a teacher has moved it, and the second trainer begins with the run file's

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
    if exact:
        check(near == 0, "the engine's file has the trainer's own losses to the last digit: " + ", ".join(f"{tag} {engine[tag]['loss']!r} and {trained[tag]['loss']!r}" for tag in trained))
        worse = {tag: trained[tag]["loss"] / job.first[tag] - 1 for tag in trained}
        check(sum(worse.values()) < 0.02, "and these losses together are no worse than the start's in the same arithmetic but for a little: " + ", ".join(f"{tag} {x:+.2%}" for tag, x in worse.items()))
    else:
        check(near < 0.05, f"the engine's file has the trained losses to {near:.2%}. Its readouts are rounded to int8, which they were not trained for")

    rec = job.rings.batch()   # one more step for both, which shows that the moments came back too
    weight, old, small = rec[:, 28:32].contiguous().view(torch.float32).view(-1), S.tables(), S.tail.W2.clone()
    for s in (S, T):
        s.choose(rec)
        s.steps, s.fresh = 2 * step + 1, True   # the run is over and its rate at nought, so it takes the rate of a run's middle. And both work out the lanes' units anew
        s.train(rec, weight, job.run["seed"])
    for name, was, a, b in zip(("board table", "relation table"), old, S.tables(), T.tables()):
        moved, apart = (a - was).float(), (a - b).float()
        if exact:
            check(int((was != 0).sum()) > was.numel() // 4 and not bool(moved.any()) and not bool(apart.any()),
                  f"the {name} stands still in both trainers, {float((was != 0).float().mean()):.0%} of its weights are not zero")
            continue
        share = float(apart.norm() / moved.norm().clamp(min=1e-30))
        check(float((moved != 0).float().mean()) > 0.05 and share < 1e-3, f"one more step moves both trainers' {name} alike: the difference is {share:.2e} of the step, which moves {float((moved != 0).float().mean()):.0%} of the weights")
    x, y = (torch.cat([s.tail.state()[k].flatten() for k in ("W2", "W3", "Wo", "b2", "b3", "bo", "bias")]) for s in (S, T))
    check(float((x - y).abs().max()) < 1e-5 and S.done == T.done and float((S.tail.W2 != small).float().mean()) > 0.5,
          f"the small layers lie at most {float((x - y).abs().max()):.1e} apart after it, which has moved the second one by up to {float((S.tail.W2 - small).abs().max()):.1e}")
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
    path, lane = a.run, a.run.endswith(".txt")
    if lane:
        path = next_in(a.run)
        if not path:
            say(f"nothing is left to do in {a.run}")
            return 3
    run, test = read_run(path), a.save_now
    if a.steps and not test:
        raise SystemExit("--steps makes another run out of this one, so it goes with --save-now alone")
    if test:
        run["name"], run["steps"] = run["name"] + "-test", a.steps or 300
        for s in run["sources"].values():
            s["ring"] //= 10
    say(f"{time.strftime('%Y-%m-%d', time.gmtime())}, {run['name']}: {run['what']}")
    say(f"{torch.cuda.get_device_name(0)}, PyTorch {torch.__version__}, {os.cpu_count()} processors. This job began {(START - store.began()) / 60:.1f} minutes ago")
    if not test and not a.minutes and time.time() > store.began() + 60 * run["minutes"] - 180:
        say("that leaves no time to train, the next job goes on")
        return 1
    job = Job(run, a.data, a.work, a.minutes)
    saved = [] if test else store.steps(job.name)
    done = saved[0][0] if saved else 0
    if done >= job.steps and store.steps(f"{job.name}-net"):
        say(f"{job.name} is over, its network is in the store as {job.name}-net")
        return 0
    other = None if done or test else before(run)
    if other and not other[1]:
        say(f"{job.name} begins where {other[0]} ends, and that is not there yet")
        return 3
    if done < job.steps:
        job.start_feeding(done)
    try:
        job.begin(done, other)
        if done < job.steps:
            job.S.timer.on = test
            job.train()
    except Broken as e:
        if not lane:
            raise
        say(f"THE RUN ENDS: {e}. This state is not saved")
        job.note("broken.txt", str(e))
        return 0 if isinstance(e, Behind) else 1
    if test:
        parts = job.S.timer.report()
        job.S.timer.on = False
        say("milliseconds of the card a step: " + ", ".join(f"{k} {v:.2f}" for k, v in parts.items()))
        bad = compare(job)
        job.close()
        say(f"{torch.cuda.max_memory_allocated() / 1e9:.1f} GB of the card at most, {(time.time() - START) / 60:.1f} minutes")
        say("TRAIN_TEST FAILED: " + "; ".join(bad) if bad else "TRAIN_TEST PASSED")
        return int(bool(bad))
    if done < job.steps and (job.S.done < job.steps or awaited(job.name)):
        job.keep(wait=True)
    if job.S.done == job.steps:
        job.finish()
        say(f"{job.name} is over after {job.steps:,} steps")
        if store.TOKEN:   # its network is in the store, and its states serve only a run that begins where it ends
            store.forget(job.name, keep=int(awaited(job.name)))
    job.close()
    spare = time.time() < store.began() + 60 * 150   # the run's own minutes were fewer than the job's, and another run may begin
    return int(job.S.done < job.steps and not spare)   # so that a script which takes one run after the other stops when the job's time is over


def guarded():
    """main()'s exit code. An end that was meant gets a line, anything else its trace"""
    try:
        return main()
    except Broken as e:
        say(f"THE RUN ENDS: {e}. This state is not saved")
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
