"""leela.py against lc0's own values, how fast the card is at it, and what both make of rows that xushawn's set holds.

    python t4/leela_test.py [NETWORK]

leela_ref.tsv: 2,700 positions with what lc0 v0.32.1 said of them (won less lost, for the side to move): 1,500 with castling rights, 500 without, 243 where a pawn can be taken en passant
and 457 with moves on the clock."""
import os
import sys
import tempfile
import time

import numpy as np
import torch

import feed
import leela
import score

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = {p: k for k, p in enumerate("PpNnBbRrQqKk")}
bad = 0


def check(good, what):
    global bad
    bad += not good
    print(f"  {'ok' if good else 'WRONG'}: {what}", flush=True)


def row(fen):
    """A position as a binpack writes it"""
    board, turn, rights, step, clock = fen.split()[:5]
    code, s = {}, 56
    for c in board:
        if c == "/":
            s -= 16
        elif c.isdigit():
            s += int(c)
        else:
            code[s], s = CODE[c], s + 1
    for right, at, k in (("Q", 0, 13), ("K", 7, 13), ("q", 56, 14), ("k", 63, 14)):
        if right in rights:
            code[at] = k
    if step != "-":
        s = ord(step[0]) - 97 + 8 * (int(step[1]) - 1)
        code[s + 8 if s < 32 else s - 8] = 12
    if turn == "b":
        code[next(s for s, k in code.items() if k == 11)] = 15
    out = bytearray(34)
    out[:8] = sum(1 << s for s in code).to_bytes(8, "big")
    for k, s in enumerate(sorted(code)):
        out[8 + k // 2] |= code[s] << 4 * (k & 1)
    out[30:32] = int(clock).to_bytes(2, "big")
    return bytes(out)


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else leela.fetch(tempfile.gettempdir())
    lines = [x.rstrip("\n").split("\t") for x in open(os.path.join(HERE, "leela_ref.tsv"))]
    rows = torch.from_numpy(np.frombuffer(b"".join(row(f) for f, _ in lines), np.uint8).reshape(-1, 34).copy()).cuda()
    want = torch.tensor([float(q) for _, q in lines], dtype=torch.float64).cuda()
    kinds = (("with castling rights", 0, 1500), ("without", 1500, 2000), ("with a pawn to take en passant", 2000, 2243), ("with moves on the clock", 2243, 2700))
    many = rows.repeat(8, 1)
    t = time.time()
    judge = leela.Judge(path, fuse=False)
    print(f"the network is read in {time.time() - t:.0f} s: {len(judge.layers)} layers, {judge.heads} heads, {sum(x.numel() for a in judge.layers for x in a.qkv) / 1e6:.0f}M numbers in Q, K and V", flush=True)
    for fuse, batch in ((False, 256), (False, 512), (False, 1024), (True, 512), (True, 1024)):
        judge.batch, judge.run = batch, torch.compile(judge.body) if fuse else judge.body
        t = time.time()
        q, d, _ = judge(rows)
        first = time.time() - t
        cp = lambda x: leela.centipawns(x).clamp(-1500, 1500)
        off = (cp(q) - cp(want)).abs()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        n = len(many) // batch * batch
        t = time.time()
        judge(many[:n])
        torch.cuda.synchronize()
        t = time.time() - t
        name = f"batch {batch}, {'compiled' if fuse else 'plain'}"
        check(float(off.mean()) < 2 and float(off.max()) < 60, f"{name}: {float(off.mean()):.3f} centipawns from lc0 in the mean, {float(off.max()):.1f} at most. "
              + ", ".join(f"{k} {float(off[a:b].mean()):.3f}" for k, a, b in kinds))
        print(f"  {name}: {n / t:,.0f} positions a second ({first:.0f} s the first time), {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)

    # rows of xushawn's: his values are those of a sister of this network, his moves its best ones
    judge.batch = 512
    f = next(f for f in feed.files() if f[1] == "random_003")
    data = score.pull(f, 7)
    at, some = 0, []
    while at < len(data) and sum(map(len, some)) < 30000:
        n = int(data[at + 4:at + 8].view("<u4")[0])
        some.append(data[at + 8:at + 8 + n // 34 * 34].reshape(-1, 34))
        at += 8 + n
    his = np.concatenate(some)
    his = his[(his[:, 32].astype(int) << 8 | his[:, 33]) == 0][:20000]
    word = his[:, 26].astype(int) << 8 | his[:, 27]
    value = torch.from_numpy(np.where(word & 1, -(word >> 1) - 1, word >> 1).astype(np.float64)).cuda()
    q, _, _ = judge(torch.from_numpy(his.copy()).cuda())
    curve = lambda x: torch.sigmoid(x / 400)
    mine, theirs = curve(leela.centipawns(q)), curve(value)
    r = float(torch.corrcoef(torch.stack([mine, theirs]))[0, 1])
    check(r > .97, f"{len(his):,} rows of xushawn's: the two networks agree with {r:.4f}, {float((mine - theirs).abs().mean()):.4f} of expected score apart in the mean, ours higher by {float((mine - theirs).mean()):+.4f}")
    print("LEELA PASSES" if not bad else f"LEELA FAILS: {bad}", flush=True)
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
