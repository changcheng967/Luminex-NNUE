"""A batch as a training run draws it, for timings: fresh positions from the feeder in the shares of a run file. Needs g++ and libcurl's headers as the feeder does.

    rec = sample.batch(131072)            uint8 [n, 32] on the card"""
import json
import os

import torch

from feed import Feed

HERE = os.path.dirname(os.path.abspath(__file__))


def batch(n, run="V2", seed=1, folder=None):
    with open(os.path.join(HERE, "runs", run + ".json"), encoding="utf-8") as f:
        sources = json.load(f)["sources"]
    many = {k: round(s["rows"] * n) for k, s in sources.items() if "rows" in s}
    many = {"games": n - sum(many.values()), **many}
    feed, parts = Feed(seed=seed, folder=folder), []
    for kind, k in many.items():
        host = torch.empty((k, 32), dtype=torch.uint8, pin_memory=True)
        feed.fill(kind, host.data_ptr(), k)
        parts.append(host.cuda())
    feed.close()
    rec = torch.cat(parts)
    return rec[torch.randperm(n, device="cuda", generator=torch.Generator("cuda").manual_seed(seed))].contiguous()
