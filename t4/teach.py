"""A finished network of ours beside Leela's labels, while a young one learns.

    teacher = Teacher(net, 0.75, positions)      net as net.read() gives it, bytes and without: as step.py takes them, those of the finished network
    teacher.arrange(rec)                         once, with a batch: how its kernels share out the rows
    rec = teacher(rec, part)                     the batch with labels that lie 0.75 * part of the way from Leela's score to the finished network's

Most of a label's distance to a network's value is what no look at rest can know. For the network that learns it is noise, and it makes nearly all of the gradient's. A finished network on the same rows has
none of it: what stands between the two is what the young one has yet to learn. So it learns faster and at a higher rate from both together, and since the share falls with the rate of a run that cools, the
end is Leela's alone. A new network that a finished one starts off: Schmitt and others 2018 (kickstarting). The outputs of a network as goals: Hinton and others 2015. That they take noise out of the
gradient: Safaryan and others 2023"""
import torch

from step import Step

CLIP = 1500.0   # as in tail.h


class Teacher:
    def __init__(self, net, share, positions=131072, dev="cuda", bytes=None, without=()):
        self.step, self.share, self.ones = Step(net, positions, dev=dev, engine=True, bytes=bytes, without=without), share, torch.ones(positions, device=dev)

    def arrange(self, rec):
        self.step.choose(rec)

    def __call__(self, rec, part=1.0):
        said, words, way = self.step.forward(rec, self.ones)[2][1], rec.view(torch.int64).view(-1, 4), self.share * part
        label = ((words[:, 3] & 0xFFFF ^ 0x8000) - 0x8000).float().clamp(-CLIP, CLIP)
        score = torch.lerp(torch.sigmoid(label / 400), torch.sigmoid(said.clamp(-CLIP, CLIP) / 400), way)
        words[:, 3] = words[:, 3] & ~0xFFFF | (400 * torch.logit(score.double())).round().long() & 0xFFFF
        return rec
