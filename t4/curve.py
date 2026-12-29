"""The curve by which a loss of another power than the cube reads a network's values.

Where a network cannot see through a position it says what its loss asks for: of positions that are won three times in ten and lost else the cube makes 0.40, the square 0.30. So another power gives the
values another spread, and the margins of our search are made for the cube's. Two networks of December 2026 lost 29 Elo (the square) and 10 (the fourth power) that way. This curve keeps the spread. The loss
does not read a value v as logistic(v / 400) any more but as the score that positions with this value have under the new power, for each readout by itself. At the start such a loss asks for no other
spread, so what it teaches is which position is the better one.

    kept = read(count(S.values, batches), 2)        batches gives (rec, weight), kept has the knots for tail.Tail.bend() and `pull`, by which the weights are multiplied

The knots are logarithms of the odds. Positions to which a network gives one value have one centre under the cube, x, and one under the new power, y, and the curve leads from every x to its y. So what the
cube would put at x the new loss puts there too, whether or not the network has come to rest. For the power 3 this is the logistic function itself. `pull` brings the gradient to the size that the cube's has, since Adam's epsilon is made for that."""
import torch

import heldout

STEP, KNOTS, PARTS = 50.0, 65, 1024   # centipawns between two knots, their number (the middle one is nought), and the parts in which scores are counted
ENOUGH = 3000                         # so many positions make a knot good. Beyond the last good one a curve goes on as it went before
LEAST = 0.2                           # of the logistic function's slope, that a curve always has


def count(values, batches):
    """How often, by weight, a score stands at a knot of a readout [8, KNOTS, PARTS], and the number of positions there [8, KNOTS]. A value between two knots counts for both, by how near it is"""
    many = sizes = None
    for rec, weight in batches:
        v, (label, kind) = values(rec), heldout.labels(rec)
        y, weight = torch.sigmoid(label / heldout.SCALE), weight.double() * (kind == 0)   # quiet positions alone, as in step.shares()
        if many is None:
            many, sizes = torch.zeros(8 * KNOTS * PARTS, dtype=torch.float64, device=v.device), torch.zeros(8 * KNOTS, dtype=torch.float64, device=v.device)
        at = (v / STEP + (KNOTS - 1) / 2).clamp(0, KNOTS - 1.001)
        k, part, score = at.long(), at.frac().double(), (y * PARTS).long().clamp(max=PARTS - 1)
        row = ((rec[:, 27].long() - 1) >> 2) * KNOTS + k
        for off, share in ((0, 1 - part), (1, part)):
            many.index_add_(0, (row + off) * PARTS + score, weight * share)
            sizes.index_add_(0, row + off, share * (weight > 0))
    return many.view(8, KNOTS, PARTS), sizes.view(8, KNOTS)


def centre(many, power):
    """The score that a loss of this power asks for where the scores in many [..., PARTS] are mixed"""
    y = (torch.arange(PARTS, dtype=torch.float64, device=many.device) + 0.5) / PARTS
    low, high = torch.zeros_like(many[..., 0]), torch.ones_like(many[..., 0])
    for _ in range(40):
        mid = (low + high) / 2
        off = mid[..., None] - y
        much = (many * off.sign() * off.abs() ** (power - 1)).sum(-1) > 0
        low, high = torch.where(much, low, mid), torch.where(much, mid, high)
    return (low + high) / 2


def through(at, x, y):
    """Straight lines through the points (x, y), x rising, read at the places `at`. The outer four lines give the way beyond the ends"""
    k = torch.searchsorted(x, at).clamp(1, len(x) - 1)
    inside = y[k - 1] + (at - x[k - 1]) * (y[k] - y[k - 1]) / (x[k] - x[k - 1])
    before, after = (y[0] + (at - x[0]) * (y[4] - y[0]) / (x[4] - x[0])), (y[-1] + (at - x[-1]) * (y[-1] - y[-5]) / (x[-1] - x[-5]))
    return torch.where(at < x[0], before, torch.where(at > x[-1], after, inside))


def read(counted, power):
    many, sizes = counted
    dev = many.device
    plain = ((torch.arange(KNOTS, dtype=torch.float64, device=dev) - (KNOTS - 1) / 2) * STEP / heldout.SCALE).expand(8, KNOTS)
    cube, new = (torch.logit(centre(many, p), 1e-4) for p in (3, power))
    knots = plain.clone()
    for b in range(8):
        good = sizes[b] >= ENOUGH
        if int(good.sum()) < 8:
            raise ValueError(f"the readout {b} has only {int(good.sum())} knots with {ENOUGH} positions and more")
        x = cube[b, good]
        x = torch.cummax(x, 0)[0] + 1e-6 * torch.arange(len(x), device=dev)   # the ends are noisy
        knots[b] = through(plain[b], x, new[b, good])
    rise = (knots[:, 1:] - knots[:, :-1]).clamp(min=LEAST * STEP / heldout.SCALE)   # a curve that fell would turn the loss round
    middle = KNOTS // 2
    first = knots[:, middle] - rise[:, :middle].sum(1)
    knots = torch.cat((first[:, None], first[:, None] + rise.cumsum(1)), 1)
    y = (torch.arange(PARTS, dtype=torch.float64, device=dev) + 0.5) / PARTS

    def size(at, power):   # the mean square of the gradient that a value gets
        s = torch.sigmoid(at)
        slope = torch.gradient(at, dim=1)[0] / STEP * s * (1 - s)
        return float((many * (power * (s[..., None] - y).abs() ** (power - 1) * slope[..., None]).square()).sum())

    return dict(power=power, knots=knots.tolist(), pull=(size(plain, 3) / size(knots, power)) ** 0.5)


def text(kept):
    """What the loss makes of some values, as the centipawns for which the logistic function has the same score"""
    at = (-800, -400, -200, -100, -50, 0, 50, 100, 200, 400, 800)
    lines = [f"the loss of the power {kept['power']} reads values by curves, its pull is taken times {kept['pull']:.4f}. Centipawns  " + " ".join(f"{v:>5}" for v in at)]
    for b, row in enumerate(kept["knots"]):
        lines.append(f"    {4 * b + 1:2} to {4 * b + 4:2} men are read as " + " " * 57 + " ".join(f"{400 * row[int(v / STEP) + KNOTS // 2]:5.0f}" for v in at))
    return "\n".join(lines)


if __name__ == "__main__":   # a check that needs no card
    g = torch.Generator().manual_seed(1)
    n = 4000000
    rec = torch.zeros((n, 32), dtype=torch.uint8)
    rec[:, 27] = torch.randint(1, 33, (n,), generator=g).byte()
    v = torch.randn(n, generator=g) * 400
    won = (torch.rand(n, generator=g) < torch.sigmoid(v / 400)).float()   # decided positions that the network knows by their odds alone, and the cube would make sqrt(odds) of them
    label = torch.where(won > 0, 1500, -1500).short()
    rec[:, 24:26] = label[:, None].contiguous().view(torch.uint8).view(-1, 2)
    kept = read(count(lambda x: v, [(rec, torch.ones(n))]), 2)
    print(text(kept))
    low, high = (1 / (1 + 2.718281828 ** (s * 3.75)) for s in (1, -1))
    p = torch.sigmoid(torch.linspace(-3, 3, 41, dtype=torch.float64))
    square, odds = p * high + (1 - p) * low, (p / (1 - p)).sqrt()
    cube, line = (low + odds * high) / (1 + odds), (torch.arange(KNOTS, dtype=torch.float64) - 32) * 50
    off = max(float((400 * through(torch.logit(cube), line / 400, torch.tensor(row, dtype=torch.float64)) - 400 * torch.logit(square)).abs().max()) for row in kept["knots"])
    print(f"what the cube puts at {400 * float(torch.logit(cube[0])):.0f} to {400 * float(torch.logit(cube[-1])):.0f} centipawns is read as what the square makes of it, to {off:.1f} centipawns")
    same = torch.tensor(read(count(lambda x: v, [(rec, torch.ones(n))]), 3)["knots"]) * 400
    print(f"the cube's own curve is the logistic function to {float((same - line).abs().max()):.2g} centipawns")
    assert off < 40 and (same - line).abs().max() < 1   # the ends of the first are beyond the last good knots
