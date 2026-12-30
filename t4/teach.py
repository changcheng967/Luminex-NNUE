"""A finished network of ours beside Leela's labels, while a young one learns.

    teacher = Teacher(net, 1.0, student, same, "slopes")   net as net.read() gives it, bytes and without: as step.py takes them, those of the finished network. same: both networks have the same rows
    teacher.arrange(rec, many)                    after the student's choose(rec), which has given many
    laid, spared = teacher(rec, weight, part)     for the student's train(): the batch's lists, if both read the same ones, and what is taken off each position's slope
    teacher.follow()                              after some hundreds of steps: the student's epsilon goes with the size of its gradients

Most of a label's distance to a network's value is what no look at rest can know. For the network that learns it is noise, and it makes nearly all of the gradient's. A finished network on the same rows
errs there as well, and at rest its own errors pull it nowhere: over all positions that look alike to it the slopes 3 e |e| of its loss add up to nought. So a position's slope at the student's value less
that at the teacher's still points where Leela's labels alone do, the loss and what each kind of position counts in it stay as they are, and the noise that both share is gone. The nearer the student comes the less
is left. `slopes` takes off so much of the teacher's slope, times `part`, which goes with the rate of a run that cools, so the end is Leela's alone: what the student knows and the teacher does not would
pull the wrong way for good. The gradients shrink with their noise, and epsilon with them.
`labels` is the older way: the labels themselves lie so much of the way from Leela's score to the teacher's. It takes out less noise and changes what each kind of position counts.

Known: a number of the same kind whose mean is nought, taken off to calm an estimate (control variates), for gradients with an older state of the same network (Johnson and Zhang 2013), and that a teacher's
outputs do something like it (Safaryan and others 2023). A new network that a finished one starts off: Schmitt and others 2018 (kickstarting), and Hinton and others 2015 for a network's outputs as goals"""
import math

import torch

from step import Step

CLIP = 1500.0   # as in tail.h


def scores(cp):
    return torch.sigmoid(cp / 400)


def label_of(words):   # centipawns out of a record's last word
    return ((words[:, 3] & 0xFFFF ^ 0x8000) - 0x8000).float().clamp(-CLIP, CLIP)


class Teacher:
    def __init__(self, net, share, student, same=False, way="labels", bytes=None, without=()):
        self.step, self.share, self.student, self.way = Step(net, student.N, dev=student.dev, engine=True, bytes=bytes, without=without), share, student, way
        self.same, self.lists, self.ones, self.eps = same, self.step.lists, torch.ones(student.N, device=student.dev), student.eps
        self.sums, self.kept = torch.zeros(2, dtype=torch.float64, device=student.dev), None

    def arrange(self, rec, many):
        if not self.same:
            self.step.choose(rec)
            return
        if self.step.lists is self.lists:   # the first time: do the student's lists say the same as its own?
            own = self.step.forward(rec, self.ones)[2][1]
        self.step.relation.arrange(many)
        if self.step.lists is self.lists:
            self.step.lists = self.student.lists
            off = float((self.step.forward(rec, self.ones, self.student.lay_out(rec))[2][1] - own).abs().max())
            print(f"[teacher] with the student's lists its values are {off} centipawns off at the most", flush=True)
            if off > 0.01:   # then something is wrong with them, and the run goes on with its own
                self.same, self.step.lists = False, self.lists
                self.step.choose(rec)

    def __call__(self, rec, weight, part=1.0):
        laid = self.student.lay_out(rec) if self.same else None
        said, words, share = self.step.forward(rec, self.ones, laid)[2][1], rec.view(torch.int64).view(-1, 4), self.share * part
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
