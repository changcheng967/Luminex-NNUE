"""How many of a batch's uses of relation rows would come from shared memory if each part of the views had hot rows of its own, chosen on other batches. The views stand sorted by
cell (the own king's place, the phase, the side to move, the bucket), so a zone is a run of neighbouring cells.
    python t4/zones.py"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import net as files   # noqa: E402
import sample   # noqa: E402
from board import CELLS   # noqa: E402
from step import NREL, Step   # noqa: E402

N, dev = 131072, "cuda"
S = Step(files.scale(files.read(files.fetch("/tmp/net")), 1 / 0.9685), N)
rec = sample.batch(N * 8)


def uses(part):
    """The cell of every use and its row, and the number of views in each cell"""
    r, o = S.lay_out(part)
    at = o.view_slot.long()
    key = torch.empty(2 * N, dtype=torch.int16, device=dev)
    S.k_cells(r, key, N, grid=(N + 127) // 128, block=128)
    cell = (key >> 2).long()
    on = torch.arange(S.rel.shape[1], device=dev) < S.cnt[at].view(-1, 1)
    return cell.view(-1, 1).expand_as(on)[on], S.rel[at][on].long(), torch.bincount(cell, minlength=CELLS)


train = [uses(rec[i * N:(i + 1) * N]) for i in range(7)]
cell, row, _ = uses(rec[7 * N:])
views = sum(x[2] for x in train)
all_rows = torch.zeros(NREL, dtype=torch.int64, device=dev)
for c, r, _ in train:
    all_rows += torch.bincount(r, minlength=NREL)
rank = torch.empty(NREL, dtype=torch.int64, device=dev)
rank[torch.argsort(all_rows, descending=True)] = torch.arange(NREL, device=dev)
total = len(row)
print(f"{total / 2 / N:.1f} rows a view, {int((views > 0).sum())} cells in use, the largest one has {float(views.max() / views.sum()):.1%} of the views")
for hot in (1015, 760):
    print(f"{hot} rows for all views: {float((rank[row] < hot).float().mean()):.1%} of the uses")
    for zones in (20, 40, 80, 160, 320):
        zone = ((torch.cumsum(views, 0) - views / 2) / views.sum() * zones).long().clamp(max=zones - 1)
        used = len(torch.unique(zone[views > 0]))
        count = torch.zeros(zones * NREL, dtype=torch.int32, device=dev)
        for c, r, _ in train:
            count.index_add_(0, zone[c] * NREL + r, torch.ones(len(r), dtype=torch.int32, device=dev))
        top = torch.topk(count.view(zones, NREL), hot, dim=1).indices
        mine = torch.zeros((zones, NREL), dtype=torch.bool, device=dev).scatter_(1, top, True)
        near = mine[zone[cell], row]
        far = rank[row][~near]
        print(f"   {zones} zones ({used} of them with views): {float(near.float().mean()):.1%} of the uses, {float((~near).sum()) / 2 / N:.1f} others a view, of these {float((far >= 32768).float().sum()) / 2 / N:.2f} beyond place 32,768. "
              f"The least common global place among the zones' rows is {int(rank[top].max()):,}, {float((rank[top] < 8192).float().mean()):.1%} of them stand before place 8,192", flush=True)
        del count, mine
sys.stdout.flush()
os._exit(0)
