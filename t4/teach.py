"""A finished network of ours beside Leela's labels, while a young one learns.

    teacher = Teacher(net, 0.75, student, same)   net as net.read() gives it, bytes and without: as step.py takes them, those of the finished network. same: both networks have the same rows
    teacher.arrange(rec, many)                    after the student's choose(rec), which has given many
    rec, laid = teacher(rec, part)                the batch with labels that lie 0.75 * part of the way from Leela's score to the finished network's, and with `same` its lists, for the student's train()

Most of a label's distance to a network's value is what no look at rest can know. For the network that learns it is noise, and it makes nearly all of the gradient's. A finished network on the same rows has
none of it: what stands between the two is what the young one has yet to learn. So it learns faster and at a higher rate from both together, and since the share falls with the rate of a run that cools, the
end is Leela's alone. The gradient of the cube shrinks with the errors that are left, to a fifth at three quarters, about as exp(-2.1 share), and the optimizer's epsilon can go with it (`shrink`). A new network that a finished one starts off: Schmitt and others 2018 (kickstarting). The outputs of a network as goals: Hinton and others 2015. That they take noise out of the
gradient: Safaryan and others 2023"""
import math

import torch

from step import Step

CLIP = 1500.0   # as in tail.h


class Teacher:
    def __init__(self, net, share, student, same=False, bytes=None, without=(), shrink=0.0):
        self.step, self.share, self.student = Step(net, student.N, dev=student.dev, engine=True, bytes=bytes, without=without), share, student
        self.same, self.lists, self.ones = same, self.step.lists, torch.ones(student.N, device=student.dev)
        self.shrink, self.eps = shrink, student.eps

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

    def __call__(self, rec, part=1.0):
        laid = self.student.lay_out(rec) if self.same else None
        self.student.eps = self.eps * math.exp(-self.shrink * self.share * part)
        said, words, way = self.step.forward(rec, self.ones, laid)[2][1], rec.view(torch.int64).view(-1, 4), self.share * part
        label = ((words[:, 3] & 0xFFFF ^ 0x8000) - 0x8000).float().clamp(-CLIP, CLIP)
        score = torch.lerp(torch.sigmoid(label / 400), torch.sigmoid(said.clamp(-CLIP, CLIP) / 400), way)
        words[:, 3] = words[:, 3] & ~0xFFFF | (400 * torch.logit(score.double())).round().long() & 0xFFFF
        return rec, laid
