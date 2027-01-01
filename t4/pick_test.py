"""step.py's pick() on the run's own batches: does the gradient of the picked positions stay that of all that were looked at, and how quiet is it?
    python t4/pick_test.py FOLDER [RUN]        the folder with the held-out sets. RUN is a run with `pick`, V83 as a rule, and the network is V75's end
For each of SETS times four batches: the small layers' gradient on each of the batches, and on the one that pick() makes of them. Their differences should scatter around nought, and the picked one's
noise from set to set should be near that of four batches. Then what a second forward pass over the picked ones would leave for the way back, against what gather() brings out of the looks. With a scout its
kernels are held against the plain network first"""
import os
import sys
import tempfile
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import net as files   # noqa: E402
import store   # noqa: E402
from train import Job, read_run, say   # noqa: E402

SETS, NAMES = 80, ("W3", "b3", "Wo", "bo", "b2")


def main():
    work, run = tempfile.mkdtemp(), read_run(f"t4/runs/{sys.argv[2] if len(sys.argv) > 2 else 'V83'}.json")
    job = Job(run, sys.argv[1], work, None)
    job.start_feeding(0)
    job.net = files.read(store.get("V75-net", store.steps("V75-net")[0][0], "V75.nnue", os.path.join(work, "V75.nnue")))
    job.feeding.join()
    if job.dead:
        raise job.dead
    job.rings.fill_up(0.25, say=say)
    job.S = S = job.new_step(0)
    each, rows, many = job.weigh(), [], job.drawn()   # so many batches a step draws

    def draw():
        job.rings.take_in()
        rec = job.rings.batch()
        return rec, rec[:, 28:32].contiguous().view(torch.float32).view(-1) * each

    def slopes(rec, weight, lift=None):
        S.lift = lift
        g = S.forward(rec, weight)[2][4]
        S.lift = None
        return torch.cat([g[k].reshape(-1) for k in NAMES]).double()

    def calm(rec, weight):
        return (weight * ((rec[:, 26] & 6) == 0)).sum()

    ok = True
    if S.scout:
        from scout_test import Scout as Plain
        from scout_test import sides
        a = {k: torch.from_numpy(x) for k, x in np.load(os.path.join(work, "scout.npz")).items()}
        plain, rec = Plain(len(a["rows.bias"]), a["low.weight"].shape[1] - 2 * len(a["rows.bias"])).cuda(), draw()[0]
        plain.load_state_dict(a)
        with torch.no_grad():
            far = (S.scout(rec) / plain(*sides(rec), torch.ones(len(rec), device=S.dev)) - 1).abs()
        torch.cuda.synchronize()
        t = time.time()
        for _ in range(50):
            S.scout(rec)
        torch.cuda.synchronize()
        ok = float(far.quantile(0.99)) < 0.2   # the table's whole steps alone make 0.07
        say(f"{'ok  ' if ok else 'FAIL'} the scout's kernels: 99 of 100 answers within {float(far.quantile(0.99)):.2%} of the plain network's, all within {float(far.max()):.1%}. {S.scout.lanes} lanes take {(time.time() - t) / 50 * 1000:.2f} ms a batch")
    for _ in range(SETS):
        sets = [draw() for _ in range(many)]
        plain = [slopes(*x) for x in sets]
        rec, picked = S.pick(*zip(*sets))
        size = calm(rec, picked.weight) / sum(calm(*x) for x in sets)   # a forward pass shares out the weight of its own batch, a step that picks the whole's
        rows.append(torch.stack((plain[0], torch.stack(plain).mean(0), slopes(rec, picked.weight, picked.lift) * size)))
    one, whole, mine = torch.stack(rows, 1)
    off = mine - whole
    z = off.mean(0) / (off.std(0) / SETS ** 0.5).clamp(min=1e-30)
    used = one.std(0) > 0
    z, noise = z[used], [x[:, used].var(0) for x in (one, whole, mine)]
    quiet = [float((noise[0] / x).median()) for x in noise]
    # the numbers move together, so how far all of them lie off is held against the same differences with signs by chance
    d = off[:, used] / off[:, used].std(0)
    signs = torch.randint(0, 2, (400, SETS), device=d.device, generator=torch.Generator(d.device).manual_seed(1)).double() * 2 - 1
    far, by_chance = d.mean(0).square().sum(), (signs @ d / SETS).square().sum(1)
    chance = float((by_chance >= far).double().mean())
    along = (mine * whole).sum(1) / whole.square().sum(1)
    good = ok
    ok = chance > 0.01 and quiet[2] > 2
    sure, part = (float(x) for x in S.news)
    say(f"{'ok  ' if ok else 'FAIL'} the picked positions' gradient: {int(used.sum()):,} numbers of the small layers over {SETS} times {many} batches. {float((z.abs() > 2).double().mean()):.1%} of them lie more than two "
        f"errors from the whole's, all together as far as {chance:.0%} of the same differences with signs by chance. Along the whole's it is {float(along.mean()):.4f} +- {float(along.std()) / SETS ** 0.5:.4f} times as large. As quiet as {quiet[2]:.2f} batches where all {many} are {quiet[1]:.2f}, by pick()'s own count {part * many:.2f}. {sure:,.0f} go back for sure")
    _, o = S.lay_out(rec)
    S.board.sort_out(o, S.lists.lists)
    S.board.gather(o.view_slot, picked.places)
    mine = S.board.roots()[o.view_slot.long()]   # bytes, 268 MB
    S.lift = picked.lift
    _, o, out = S.forward(rec, picked.weight)
    S.lift = None
    other, size = S.board.roots()[o.view_slot.long()], float(out[0].norm() / picked.gz.norm())
    apart, angle = torch.maximum(mine, other) - torch.minimum(mine, other), float((out[0].double() * picked.gz.double()).sum() / (out[0].double().norm() * picked.gz.double().norm()))
    equal, on = (int((x).sum()) / mine.numel() for x in (apart == 0, mine > 4))
    same = equal > 0.999 and angle > 0.9999 and 0.97 < size < 1.03 and on > 0.05
    say(f"{'ok  ' if same else 'FAIL'} what gather() brings: {equal:.5%} of {apart.numel():,} roots are those of a second forward pass, the largest distance {int(apart.max())}, "
        f"{on:.0%} of them above nought. The gradients point the same way ({angle:.7f}), theirs {size:.4f} times as large")
    ok = ok and same and good
    sets, times = [draw() for _ in range(many)], []
    for picks in (False, True):
        for k in range(30):
            if k == 10:
                torch.cuda.synchronize()
                t = time.time()
            if picks:
                rec, picked = S.pick(*zip(*sets))
                S.train(rec, None, 1, picked=picked)
            else:
                S.train(*sets[k % len(sets)], 1)
        torch.cuda.synchronize()
        times.append((time.time() - t) / 20 * 1000)
    say(f"[PICK] a plain step takes {times[0]:.1f} ms, one that picks {times[1]:.1f}, {times[1] / times[0]:.2f} times as long. So it learns {quiet[2] * times[0] / times[1]:.2f} times as much a second")
    S.timer.on = True
    for _ in range(10):
        rec, picked = S.pick(*zip(*sets))
        S.train(rec, None, 1, picked=picked)
    say("[PICK] such a step by its parts, milliseconds: " + ", ".join(f"{k} {x:.1f}" for k, x in S.timer.report().items()))
    job.close()
    sys.stdout.flush()
    os._exit(not ok)   # threads may still sit in the feeder


if __name__ == "__main__":
    main()
