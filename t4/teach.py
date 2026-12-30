"""A finished network of ours beside Leela's labels, while a young one learns.

    teacher = Teacher(nets, 1.0, student, same, "slopes")  nets as net.read() gives them, forms: what step.py has to know of each, its bytes and without. same: all networks have the same rows
    teacher.arrange(rec, many)                    after the student's choose(rec), which has given many
    laid, spared = teacher(rec, weight, part)     for the student's train(): the batch's lists, if both read the same ones, and what is taken off each position's slope
    teacher.follow()                              after some hundreds of steps: the student's epsilon goes with the size of its gradients

Most of a label's distance to a network's value is what no look at rest can know. For the network that learns it is noise, and it makes nearly all of the gradient's. A finished network on the same rows
errs there as well, and at rest its own errors pull it nowhere: over all positions that look alike to it the slopes 3 e |e| of its loss add up to nought. So a position's slope at the student's value less
that at the teacher's still points where Leela's labels alone do, the loss and what each kind of position counts in it stay as they are, and the noise that both share is gone. The nearer the student comes the less
is left. `slopes` takes off so much of the teacher's slope, times `part`, which goes with the rate of a run that cools, so the end is Leela's alone: what the student knows and the teacher does not would
pull the wrong way for good. The gradients shrink with their noise, and epsilon with them.
Several finished networks take turns, a step each. What one of them has by chance alone the others have not, so the student hears their mean, which four of ours have 2 percent nearer to Leela than each, and
4 percent with a fifth one that had grown from nothing on its own, although that one stands 3.4 percent behind them. `turns`: which of them speaks when, one that is in there twice counts twice.
`labels` is the older way: the labels themselves lie so much of the way from Leela's score to the teacher's. It takes out less noise and changes what each kind of position counts.

Known: a number of the same kind whose mean is nought, taken off to calm an estimate (control variates), for gradients with an older state of the same network (Johnson and Zhang 2013), and that a teacher's
outputs do something like it (Safaryan and others 2023). A new network that a finished one starts off: Schmitt and others 2018 (kickstarting), and Hinton and others 2015 for a network's outputs as goals. Several teachers
that take turns, a batch each: Fukuda and others 2017, for speech"""
import math

import torch

from step import Step

CLIP = 1500.0   # as in tail.h


def scores(cp):
    return torch.sigmoid(cp / 400)


def label_of(words):   # centipawns out of a record's last word
    return ((words[:, 3] & 0xFFFF ^ 0x8000) - 0x8000).float().clamp(-CLIP, CLIP)


class Teacher:
    def __init__(self, nets, share, student, same=False, way="labels", forms=None, kept=False, turns=None):
        self.steps, self.turn, self.turns = [], 0, turns or range(len(nets))
        for net, form in zip(nets, forms or [{}] * len(nets)):
            step = Step(net, student.N, dev=student.dev, engine=True, **form)
            for k in ("lo", "mo", "ve", "mx", "big"):   # what only a step of its own would need
                setattr(step.board, k, None)
            for k in ("cc", "zs", "xr", "mask", "most", "used") if self.steps else ():   # what each forward pass fills anew
                setattr(step.board, k, getattr(self.steps[0].board, k))
            self.steps.append(step)
        self.share, self.student, self.way, self.stays = share, student, way, kept
        self.same, self.lists, self.ones, self.eps = same, [step.lists for step in self.steps], torch.ones(student.N, device=student.dev), student.eps
        self.sums, self.kept = torch.zeros(2, dtype=torch.float64, device=student.dev), None

    def arrange(self, rec, many):
        first, off = self.same and self.steps[0].lists is self.lists[0], 0.0
        for step in self.steps:
            if not self.same:
                step.choose(rec)
                continue
            own = step.forward(rec, self.ones)[2][1] if first else None   # the first time: do the student's lists say the same as its own?
            step.relation.arrange(many)
            if first:
                step.lists = self.student.lists
                off = max(off, float((step.forward(rec, self.ones, self.student.lay_out(rec))[2][1] - own).abs().max()))
        if first:
            print(f"[teacher] with the student's lists the values are {off} centipawns off at the most", flush=True)
        if off > 0.01:   # then something is wrong with them, and the run goes on with their own
            self.same = False
            for step, lists in zip(self.steps, self.lists):
                step.lists = lists
                step.choose(rec)

    def __call__(self, rec, weight, part=1.0):
        laid = self.student.lay_out(rec) if self.same else None
        said, words, share = self.steps[self.turns[self.turn % len(self.turns)]].forward(rec, self.ones, laid)[2][1], rec.view(torch.int64).view(-1, 4), self.share * (1 if self.stays else part)
        self.turn += 1
        goal = scores(label_of(words))
        if self.way == "labels":
            score = torch.lerp(goal, scores(said.clamp(-CLIP, CLIP)), share)
            words[:, 3] = words[:, 3] & ~0xFFFF | (400 * torch.logit(score.double())).round().long() & 0xFFFF
            return laid, None
        e = scores(said) - goal
        spared = 3 * share * e * e.abs()
        self.count()
        self.kept = goal, spared, weight * ((rec[:, 26] & 6) == 0)
        return laid, spared

    def count(self):
        """Adds up the squares of the last step's slopes, as they were and without what was taken off"""
        if self.kept is None or getattr(self.student, "value", None) is None:
            return
        (goal, spared, w), s = self.kept, scores(self.student.value)
        e, w = s - goal, w * s * (1 - s)
        slope = 3 * e * e.abs()
        self.sums += torch.stack((((slope - spared) * w).double().square().sum(), (slope * w).double().square().sum()))
        self.kept = None

    def follow(self):
        """Waits for the card. Gives how large the gradients are, as a part of what they would be without a teacher"""
        self.count()
        less, whole = self.sums.tolist()
        self.sums.zero_()
        if self.way == "labels" or not whole:
            return 1.0
        part = math.sqrt(less / whole)
        self.student.eps = self.eps * part
        return part
