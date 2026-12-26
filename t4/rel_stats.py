"""How unevenly real positions use the rows of the relation table, which decides the shape of rel.h's kernels. From the root of the repository:

    python t4/rel_stats.py [--save FILE] [--records FILE.lcr ...] [--folder FOLDER] [--month 2026-05] [--megabytes 64] [--batches 8]

Without --records it fetches the head of a month of Leela's games from Hugging Face and decodes it with trainer/binpack2lcr.cpp (it needs a C++ compiler and gets one with apt if there is none).
Batches are quiet positions drawn at random from all of the records. It prints
    the share of the uses that the most used rows hold, in the batch that showed which they are and in the batches after it
    how many rows have no user in a batch of 131,072 and of 65,536 positions, and how many are used again after a batch without them
    the longest list of a view
    how evenly the most used rows go into sets
    what the kernels' lists look like for these positions, and the megabytes that they move
--save writes three batches' lists in the order of the board's slots for t4/rel_test.py --lists."""
import argparse
import glob
import io
import os
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import net as files   # noqa: E402
from board import slots_for   # noqa: E402
from rel import ROWS, RS, Relation, share_out   # noqa: E402
from rows import Rows   # noqa: E402

READER = "https://codeload.github.com/official-stockfish/nnue-pytorch/tar.gz/ed84cc1fd2255faa0f33dcfa7839c9b6b4bb49b8"   # its binpack reader
GAMES = "https://huggingface.co/datasets/xushawn/t91-lgs/resolve/main/binpacks/v6-bt4/test91-{0}-{1}-150gb6p.v6.relabel-BT4-tf13tune-histfix.binpack"
FAMILIES = (("attacks", 54472), ("pairs of pawns", 1488), ("pawn shapes", 37821 + 1296), ("balance", 16279), ("passed pawns", 10368))
TOPS = (1, 256, 760, 1520, 3800, 7600, 15200, 30400)
dev = "cuda"


def get(url, limit=None, tries=6):
    """A file, or its first bytes"""
    for k in range(tries):
        try:
            ask = urllib.request.Request(url, headers={"User-Agent": "rel-stats/1", **({"Range": f"bytes=0-{limit - 1}"} if limit else {})})
            with urllib.request.urlopen(ask, timeout=60) as r:
                raw = r.read(limit) if limit else r.read()
            if limit is None or len(raw) == limit:
                return raw
            print(f"{url}: {len(raw):,} of {limit:,} bytes came", flush=True)
        except OSError as e:
            print(f"{url}, try {k + 1} of {tries}: {e}", flush=True)
        time.sleep(3 * (k + 1))
    raise SystemExit(f"FAIL: {url} did not come")


def compiler():
    for name in ("g++", "clang++"):
        if shutil.which(name):
            return name
    subprocess.run("apt-get update -qq && apt-get install -y -qq g++ > /dev/null", shell=True, check=True)
    return "g++"


def decoded(folder, month, megabytes):
    """The records of a month's first megabytes, as files"""
    out = sorted(glob.glob(os.path.join(folder, f"{month}.*.lcr")))
    if out:
        return out
    name = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")[int(month[5:]) - 1]
    raw, end = get(GAMES.format(month, name), megabytes << 20), 0
    while end + 8 <= len(raw) and raw[end:end + 4] == b"BINP":   # a binpack is a row of chunks: these four letters, the size, the data. The last one is cut off
        size = 8 + int.from_bytes(raw[end + 4:end + 8], "little")
        if end + size > len(raw):
            break
        end += size
    if not end:
        raise SystemExit("FAIL: that is no binpack")
    pack, tool = os.path.join(folder, f"{month}.binpack"), os.path.join(folder, "binpack2lcr")
    with open(pack, "wb") as f:
        f.write(raw[:end])
    with tarfile.open(fileobj=io.BytesIO(get(READER))) as tar:
        for m in tar.getmembers():
            if m.isfile() and "/data_loader/cpp/" in m.name:
                path = os.path.join(folder, "reader", m.name.split("/data_loader/cpp/", 1)[1])
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "wb") as f:
                    f.write(tar.extractfile(m).read())
    subprocess.run([compiler(), "-O2", "-march=native", "-std=c++20", "-pthread", "-I", os.path.join(folder, "reader"), "-o", tool, os.path.join(HERE, "..", "trainer", "binpack2lcr.cpp")], check=True)
    subprocess.run([tool, pack, os.path.join(folder, month), str(os.cpu_count())], check=True)
    return sorted(glob.glob(os.path.join(folder, f"{month}.*.lcr")))


def in_slots(rel, cnt, key, men, slots):
    """The views' lists as the board's slots have them: cells one after the other, those with fewer men first, and empty slots after a cell's end up to a whole group of 16"""
    k, order = torch.sort(key * 4 + ((men - 1) & 3), stable=True)
    cell = (k >> 2).long()
    many = torch.bincount(cell, minlength=96 * 16)
    groups = (many + 15) >> 4
    slot = (torch.cumsum(groups, 0) - groups)[cell] * 16 + torch.arange(len(k), device=dev) - (torch.cumsum(many, 0) - many)[cell]
    out, n = torch.full((slots, RS), ROWS, dtype=torch.int32, device=dev), torch.zeros(slots, dtype=torch.int32, device=dev)
    out[slot], n[slot] = rel[order], cnt[order].int()
    return out, n


def counted(rel, cnt):
    on = torch.arange(RS, device=dev) < cnt.view(-1, 1)
    return torch.bincount(rel[on].long(), minlength=ROWS)


def shares(many, order):
    c = torch.cumsum(many[order].double(), 0) / many.sum()
    return ", ".join(f"{k} {float(c[k - 1]):.1%}" for k in TOPS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", nargs="*")
    ap.add_argument("--folder", default="/tmp/rel")
    ap.add_argument("--month", default="2026-05")
    ap.add_argument("--megabytes", type=int, default=64)
    ap.add_argument("--batches", type=int, default=8)
    ap.add_argument("--positions", type=int, default=131072)
    ap.add_argument("--save")
    a = ap.parse_args()
    os.makedirs(a.folder, exist_ok=True)
    paths = a.records or decoded(a.folder, a.month, a.megabytes)
    rec = np.concatenate([np.fromfile(p, np.uint8).reshape(-1, 32) for p in paths])
    quiet = np.flatnonzero((rec[:, 26] & 6) == 0)
    n, slots = a.positions, slots_for(a.positions)
    print(f"{len(rec):,} positions, {len(quiet):,} of them quiet, from {', '.join(os.path.basename(p) for p in paths[:4])}{' and more' if len(paths) > 4 else ''}", flush=True)
    if len(quiet) < 2 * n:
        raise SystemExit("FAIL: too few positions to say anything")
    net = files.read(files.fetch(a.folder))
    rows, random = Rows(net.pawn, net.baln, dev), np.random.default_rng(1)
    many, half, lists, longest, over, total = [], [], [], 0, 0, 0
    for b in range(a.batches):
        some = torch.from_numpy(rec[quiet[random.integers(len(quiet), size=n)]]).to(dev).contiguous()
        _, rel, cnt, key = rows(some)
        many.append(counted(rel, cnt))
        first = torch.arange(n, device=dev).repeat(2) < n // 2   # both views of the first half
        half.append(counted(rel[first], cnt[first]))
        longest, over, total = max(longest, int(cnt.max())), over + int((cnt > 64).sum()), total + int(cnt.sum())
        if b < 3:
            lists.append(in_slots(rel, cnt, key, some[:, 27].repeat(2).int(), slots))
    many, half = torch.stack(many), torch.stack(half)
    views, B = 2 * n * a.batches, a.batches
    if total < 10 * views or int((many.sum(0) > 0).sum()) < 10000:
        raise SystemExit(f"FAIL: {total:,} uses of {int((many.sum(0) > 0).sum()):,} rows in {views:,} views, that is no real batch")
    print(f"\n{B} batches of {n:,} positions: {total / views:.2f} rows a view, {longest} at most, {over} of {views:,} views have more than 64")
    edges = np.cumsum([0] + [k for _, k in FAMILIES])
    print("uses a view and rows in use by family: " + ", ".join(f"{name} {float(many[:, x:y].sum()) / views:.2f} ({float((many[:, x:y] > 0).sum()) / B:,.0f} of {y - x:,})" for (name, _), x, y in zip(FAMILIES, edges, edges[1:])))
    order = torch.argsort(many[0], descending=True, stable=True)
    print("share of the uses held by the most used rows, in the batch that shows which they are: " + shares(many[0], order))
    print("                                                      in the batches after it:       " + shares(many[1:].sum(0), order))
    print(f"the most used row is in {float(many[:, order[0]].double().mean()) / (2 * n):.1%} of the views, row 256 in {float(many[:, order[255]].double().mean()) / (2 * n):.2%}, row 1,016 in "
          f"{float(many[:, order[1015]].double().mean()) / (2 * n):.2%}, row 30,656 has {float(many[1:, order[30400:30912]].double().mean()):.1f} users in a batch")
    for name, c, size in (("131,072" if n == 131072 else f"{n:,}", many, n), (f"{n // 2:,}", half, n // 2)):
        none = (c == 0).sum(1).double()
        back = ((c[1:] > 0) & (c[:-1] == 0)).sum(1).double()
        print(f"rows without a user in a batch of {name} positions: {float(none.mean()):,.0f} of {ROWS:,} ({float(none.mean()) / ROWS:.1%}), {float(back.mean()):,.0f} rows have users that had none in the batch before, "
              f"{float((c == 1).sum(1).double().mean()):,.0f} have a single one")
    print(f"rows without a user in all {B} batches: {int((many.sum(0) == 0).sum()):,}")
    print("\nsets of 760 rows, made even on the first batch: the fullest set over the mean")
    for k in (5, 10, 20, 40):
        top = order[:760 * k]
        where, _, load = share_out(many[0][top].cpu().numpy(), k)
        later = np.stack([np.bincount(where, weights=many[b][top].cpu().numpy(), minlength=k) for b in range(1, B)])
        print(f"    {k:2} sets: {load.max() / load.mean():.4f} in that batch, {float((later.max(1) / later.mean(1)).mean()):.4f} in the others")

    print("\nthe kernels' lists for these batches, chosen on the first and made for the second")
    for shape in (dict(), dict(common=128), dict(common=512), dict(lists=20), dict(lists=60)):
        r = Relation(slots, **shape)
        r.choose(*lists[0])
        r.lists(*lists[1])
        r.check()
        x, used = r.numbers(), int((many[1] > 0).sum())
        full, r.lazy = r.traffic(lists[1][1], used), True
        lazy, hot = r.traffic(lists[1][1], used), x["common"] + x["own"]
        # a lazy table also reads and writes the rows that come back after a batch without them, and one in 128 by turns
        back = (float(((many[1:] > 0) & (many[:-1] == 0)).sum(1).double().mean()) + ROWS / 128) * 9 * 512 / 1e6
        print(f"    {r.n_lists} sets, {r.n_common} common rows and {r.n_own} own ones: {x['common'] / (hot + x['rare']):.1%} of the uses are common, {x['own'] / (hot + x['rare']):.1%} own, {x['rare'] / (hot + x['rare']):.2%} rare "
              f"({x['rare']:,}), {hot / x['units']:.2f} uses a unit, longest list {x['uneven']:.3f} of the mean ({x['longest']:,} units), fullest window of a set {x['fullest']:,} uses\n"
              f"        MB a step: " + ", ".join(f"{k[4:]} {v:.0f}" for k, v in full.items()) + f", together {sum(full.values()):.0f} | lazy: step {lazy['rel step']:.0f} and catching up {back:.0f}, "
              f"together {sum(lazy.values()) + back:.0f}, {sum(full.values()) - sum(lazy.values()) - back:.0f} MB less, {(sum(full.values()) - sum(lazy.values()) - back) / 250:.2f} ms at 250 GB/s", flush=True)
        del r
        torch.cuda.empty_cache()
    if a.save:
        os.makedirs(os.path.dirname(os.path.abspath(a.save)), exist_ok=True)
        torch.save(dict(slots=slots, batches=[(cnt.to(torch.uint8).cpu(), rel[torch.arange(RS, device=dev) < cnt.view(-1, 1)].cpu()) for rel, cnt in lists]), a.save)
        print(f"\nthree batches' lists are in {a.save}, {os.path.getsize(a.save) / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
