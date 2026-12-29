"""The curve by which a loss reads a network's values, so that a run with another loss or another mix of positions leaves the values their spread.

Where a network cannot see through a position it says what its loss asks for: of positions that are won three times in ten and lost else the cube makes 0.40, the square 0.30. So another power of the
error gives the values another spread, and so does another mix, while the margins of our search are made for the one that they have. Two networks of December 2026 lost 29 Elo (the square) and 10 (the
fourth power) that way. With a curve the loss does not read a value v as logistic(v / 400) but as the score that the start network's positions with this value have under the run's own loss and mix, for
each readout by itself. Such a loss asks the start for no other spread, and what it teaches is which position is the better one.

    kept = read(count(S.values, batches), 2)        batches gives (rec, weight), kept has the knots for tail.Tail.bend() and `pull`, by which the weights are multiplied

The knots are logarithms of the odds. For a network that has come to rest under the cube on the same mix the curve of the power 3 is the logistic function itself. `pull` brings the gradient to the size that
it has under the cube without a curve, since Adam's epsilon is made for that."""
import torch

import heldout

STEP, KNOTS, PARTS = 50.0, 65, 1024   # centipawns between two knots, their number (the middle one is nought), and the parts in which scores are counted
ENOUGH = 2000                         # so many positions make a knot good. Beyond the last good one a curve goes on as it went before, and a readout with too few good ones takes its neighbour's
LEAST = 0.2                           # of the logistic function's slope, that a curve always has


def count(values, batches, decided=None):
    """How often, by weight, a score stands at a knot of a readout [8, KNOTS, PARTS], and the number of positions there [8, KNOTS]. A value between two knots counts for both, by how near it is. decided is
    the run's, see DECIDED in tail.h"""
    many = sizes = None
    for rec, weight in batches:
        v, (label, kind) = values(rec), heldout.labels(rec)
        y, weight = torch.sigmoid(label / heldout.SCALE), weight.double() * (kind == 0)   # quiet positions alone, as in step.shares()
        if decided:
            weight = torch.where((torch.minimum(v.abs(), label.abs()) >= decided[0]) & (v * label > 0), weight * decided[1], weight)
        if many is None:
            many, sizes = torch.zeros(8 * KNOTS * PARTS, dtype=torch.float64, device=v.device), torch.zeros(8 * KNOTS, dtype=torch.float64, device=v.device)
        at = (v / STEP + (KNOTS - 1) / 2).clamp(0, KNOTS - 1.001)
        k, part, score = at.long(), at.frac().double(), (y * PARTS).long().clamp(max=PARTS - 1)
        row = ((rec[:, 27].long() - 1) >> 2) * KNOTS + k
        for off, share in ((0, 1 - part), (1, part)):
            many.index_add_(0, (row + off) * PARTS + score, weight * share)
            sizes.index_add_(0, row + off, share * (weight > 0))
    return many.view(8, KNOTS, PARTS), sizes.view(8, KNOTS)


def pull(off, power, uneven):
    """What an error does to a value, see POWER and UNEVEN in tail.h"""
    return off.sign() * off.abs() ** (power - 1) * torch.where(off > 0, 1 + uneven, 1.0)


def centre(many, power, uneven=0.0):
    """The score that such a loss asks for where the scores in many [..., PARTS] are mixed"""
    y = (torch.arange(PARTS, dtype=torch.float64, device=many.device) + 0.5) / PARTS
    low, high = torch.zeros_like(many[..., 0]), torch.ones_like(many[..., 0])
    for _ in range(40):
        mid = (low + high) / 2
        much = (many * pull(mid[..., None] - y, power, uneven)).sum(-1) > 0
        low, high = torch.where(much, low, mid), torch.where(much, mid, high)
    return (low + high) / 2


def read(counted, power, uneven=0.0):
    many, sizes = counted
    dev = many.device
    plain = ((torch.arange(KNOTS, dtype=torch.float64, device=dev) - (KNOTS - 1) / 2) * STEP / heldout.SCALE).expand(8, KNOTS)
    knots, x = torch.logit(centre(many, power, uneven), 1e-4), torch.arange(KNOTS, device=dev)
    for b in range(7, -1, -1):
        good = (sizes[b] >= ENOUGH).nonzero()[:, 0]
        if len(good) < 8 and b < 7:
            knots[b] = knots[b + 1]
            continue
        a, z = int(good[0]), int(good[-1])
        before, after = knots[b, a] + (x - a) * (knots[b, a + 4] - knots[b, a]) / 4, knots[b, z] + (x - z) * (knots[b, z] - knots[b, z - 4]) / 4
        knots[b] = torch.where(x < a, before, torch.where(x > z, after, knots[b]))
    rise = (knots[:, 1:] - knots[:, :-1]).clamp(min=LEAST * STEP / heldout.SCALE)   # a curve that fell would turn the loss round
    middle = KNOTS // 2
    first = knots[:, middle] - rise[:, :middle].sum(1)
    knots = torch.cat((first[:, None], first[:, None] + rise.cumsum(1)), 1)
    y = (torch.arange(PARTS, dtype=torch.float64, device=dev) + 0.5) / PARTS

    def size(at, power, uneven=0.0):   # the mean square of the gradient that a value gets
        s = torch.sigmoid(at)
        slope = torch.gradient(at, dim=1)[0] / STEP * s * (1 - s)
        return float((many * (power * pull(s[..., None] - y, power, uneven) * slope[..., None]).square()).sum())

    return dict(power=power, uneven=uneven, knots=knots.tolist(), pull=(size(plain, 3) / size(knots, power, uneven)) ** 0.5)


def text(kept):
    """What the loss makes of some values, as the centipawns for which the logistic function has the same score"""
    at = (-800, -400, -200, -100, -50, 0, 50, 100, 200, 400, 800)
    lines = [f"the loss of the power {kept['power']}, uneven by {kept['uneven']}, reads values by curves, its pull is taken times {kept['pull']:.4f}. Centipawns  " + " ".join(f"{v:>5}" for v in at)]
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
    counted = count(lambda x: v, [(rec, torch.ones(n))])
    kept = read(counted, 2)
    print(text(kept))
    low, high = (1 / (1 + 2.718281828 ** (s * 3.75)) for s in (1, -1))
    line = (torch.arange(KNOTS, dtype=torch.float64) - 32) * 50
    p = torch.sigmoid(line / 400)
    odds = (p / (1 - p)).sqrt()
    half = p / (p + (1 - p) / 2)   # too high weighs a half, so a win pulls twice as hard as a loss
    for power, uneven, want in ((2, 0.0, p * high + (1 - p) * low), (3, 0.0, (low + odds * high) / (1 + odds)), (2, -0.5, half * high + (1 - half) * low)):
        off = 400 * (torch.tensor(read(counted, power, uneven)["knots"], dtype=torch.float64) - torch.logit(want))[:, 20:45].abs().max()
        print(f"the power {power}, uneven {uneven}: the curves are the true ones between -600 and 600 to {float(off):.1f} centipawns")
        assert off < 30
