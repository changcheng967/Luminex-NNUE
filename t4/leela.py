"""What Leela's network says of a position at one look, for millions of positions on one card.

    judge = Judge(fetch("/tmp"))
    q, d, best = judge(rows, moves, levels)

rows: (n, 34) bytes on the card, positions as a binpack writes them. moves: (n, m) of 16 bits, each position's legal moves as from + 64 * to, with -1 behind the last one. q is won less lost
and d drawn, for the side to move. best is the place in `moves` of the move that the network likes most. Without moves it is None. levels, when it is given, takes a byte for each move, how much
she likes it: the square root of its share less that of the least liked one, in fifteenths, as luxpack keeps it. search.cpp makes the input itself and asks with look().

The network is BT4-1024x15x32h-swa-6147500 of the Leela Chess Zero project, which gives it to everybody under the Open Database License. How a position becomes its input and how its layers
follow each other is written after lc0 v0.32.1 (src/neural/encoder.cc, src/neural/onnx/converter.cc). leela_test.py compares what comes out with lc0's own values.

A position comes alone, without the moves before it, as lc0 takes one from a FEN: the seven boards that the input wants besides are the same one again. search.cpp writes them as they were."""
import gzip
import hashlib
import math
import os
import shutil
import struct
import time
import types
import urllib.request

import numpy as np
import torch
import torch.nn.functional as F

NAME = "BT4-1024x15x32h-swa-6147500.pb.gz"
URL = "https://storage.lczero.org/files/networks-contrib/big-transformers/" + NAME
SIZE, SHA256 = 335897546, "66e6c1b5"
EPS = 1e-3   # of all norms
# what a man's four bits stand for: twice the type and 1 for Black, but 12 is a pawn after its double step, 13 and 14 are rooks of White and Black that may castle and 15 is Black's king with
# Black to move. Here 0 to 5 are White's pawn, knight, bishop, rook, queen and king, 6 to 11 Black's, 12 nobody
START = "ffff00000000ffff2d844ad200000000111111113e955be3"   # the usual start of a game as a row has it
MAN = [0, 6, 1, 7, 2, 8, 3, 9, 4, 10, 5, 11, 0, 3, 9, 11, 12]


def fetch(folder):
    """The network's file, from the project's own store"""
    path = os.path.join(folder, NAME)
    for k in range(5):
        try:
            if not os.path.exists(path):
                q = urllib.request.Request(URL, headers={"User-Agent": "binpack-feed/1"})   # the store turns Python's own name away
                with urllib.request.urlopen(q, timeout=120) as r, open(path + ".part", "wb") as f:
                    shutil.copyfileobj(r, f, 1 << 22)
                os.replace(path + ".part", path)
            with open(path, "rb") as f:
                got = hashlib.file_digest(f, "sha256").hexdigest()
            if os.path.getsize(path) == SIZE and got.startswith(SHA256):
                return path
            os.remove(path)
            print(f"[leela] a file with the sum {got[:16]} came, not the known one", flush=True)
        except OSError as e:
            print(f"[leela] {type(e).__name__} {str(e)[:80]}, again in {5 * 2 ** k} s", flush=True)
        time.sleep(5 * 2 ** k)
    raise RuntimeError(f"{NAME} did not come")


def varint(b, at):
    value = shift = 0
    while True:
        c = b[at]
        at += 1
        value |= (c & 127) << shift
        if c < 128:
            return value, at
        shift += 7


def message(b, at, end):
    """A message of Protocol Buffers: {a field's number: its values}. What has a length comes as its place (from, to)"""
    out = {}
    while at < end:
        key, at = varint(b, at)
        if key & 7 == 2:
            n, at = varint(b, at)
            v, at = (at, at + n), at + n
        elif key & 7 == 5:
            v, at = struct.unpack_from("<f", b, at)[0], at + 4
        elif key & 7 == 0:
            v, at = varint(b, at)
        else:
            raise ValueError(f"a field of kind {key & 7} at byte {at}")
        out.setdefault(key >> 3, []).append(v)
    return out


def planes(rows, kind):
    """The network's input: (n, 64, 112), by squares as the side to move sees the board"""
    n, dev = len(rows), rows.device
    here = torch.arange(64, device=dev)
    there = (rows[:, 7 - (here >> 3)].long() >> (here & 7) & 1).bool()
    half = torch.stack([rows[:, 8:24] & 15, rows[:, 8:24] >> 4], 2).view(n, 32).long()
    code = torch.where(there, half.gather(1, (there.cumsum(1) - 1).clamp(min=0)), 16)
    dark = (code == 15).any(1, keepdim=True)
    man = torch.tensor(MAN, device=dev)[code]
    step = code == 12
    man = torch.where(step & (here >= 32), 6, man)
    turn = torch.where(dark, here ^ 56, here)
    man, step = man.gather(1, turn), step.gather(1, turn)
    man = torch.where(dark & (man < 12), (man + 6) % 12, man)
    before = torch.where(step, 12, man)   # on the older boards their pawn has not made its double step yet
    before[:, 48:56] = torch.where(step[:, 32:40], 6, before[:, 48:56])
    white, black = (torch.stack([code[:, a] == r, code[:, a + 7] == r], 1) for a, r in ((0, 13), (56, 14)))   # to the queen's side and to the king's
    x = torch.zeros(n, 64, 112, dtype=kind, device=dev)
    x[:, :, :12] = F.one_hot(man, 13)[:, :, :12].to(kind)
    old = F.one_hot(before, 13)[:, :, :12].to(kind)
    old[(rows[:, :24] == torch.tensor(list(bytes.fromhex(START)), dtype=torch.uint8, device=dev)).all(1)] = 0   # nothing comes before the usual start
    for k in range(1, 8):
        x[:, :, 13 * k:13 * k + 12] = old
    x[:, :, 104:106] = torch.where(dark, black, white)[:, None].to(kind)
    x[:, :, 106:108] = torch.where(dark, white, black)[:, None].to(kind)
    x[:, :, 108] = dark.to(kind)
    x[:, :, 109] = (rows[:, 30:31].to(kind) * 256 + rows[:, 31:32].to(kind))   # moves since a capture or a pawn's move
    x[:, :, 111] = 1
    return x, dark


def unpacked(mask, clock, kind):
    """The input from 112 bitboards, as the side to move sees them. The moves since a capture or a pawn's move stand apart"""
    x = (mask[:, None] >> torch.arange(64, device=mask.device)[:, None] & 1).to(kind)
    x[:, :, 109] = clock[:, None].to(kind)
    return x


def norm(x, by):
    return F.layer_norm(x, x.shape[-1:], *by, EPS)


def wide(x, by):
    return F.linear(F.mish(F.linear(x, *by[0])), *by[1])


class Judge:
    def __init__(self, path, dev="cuda", kind=torch.float16, batch=512, fuse=True):
        self.dev, self.kind, self.batch = torch.device(dev), kind, batch
        with gzip.open(path) as f:
            b = f.read()

        def inside(m, *way):
            for n in way:
                m = message(b, *m[n][0])
            return m

        def get(m, n):   # a table: 16 bits a number, between its smallest and its largest
            x = inside(m, n)
            low, high, (at, end) = x[1][0], x[2][0], x[3][0]
            return torch.from_numpy(np.frombuffer(b, "<u2", (end - at) // 2, at).astype(np.float32) * ((high - low) / 65535) + low)

        def pair(m, n):   # a matrix (out, in) and its bias, or a norm's two rows
            bias = get(m, n + 1)
            return self.put(get(m, n).view(len(bias), -1).squeeze(1)), self.put(bias)

        w = inside(message(b, 0, len(b)), 10)
        if 37 not in w or 44 not in w or 45 not in w:
            raise ValueError(f"not a network of BT4's form, it has the fields {sorted(w)}")
        self.place, self.embed, self.embed_norm, self.embed_norm2 = pair(w, 37), pair(w, 25), pair(w, 39), pair(w, 42)
        size = len(self.embed[1])
        self.times, self.plus = (self.put(get(w, n).view(size, 64).T) for n in (33, 34))
        ffn = inside(w, 41)
        self.embed_wide = pair(ffn, 1), pair(ffn, 3)
        self.heads = w[28][0]
        self.squares = self.put(get(w, 35).view(4096, -1))
        self.layers = []
        for place in w[27]:
            e = message(b, *place)
            a, s, ffn = inside(e, 1), inside(e, 1, 9), inside(e, 4)
            q, k, v = pair(a, 1), pair(a, 3), pair(a, 5)
            self.layers.append(types.SimpleNamespace(
                qkv=(torch.cat([q[0], k[0], v[0]]), torch.cat([q[1], k[1], v[1]])), out=pair(a, 7), norm1=pair(e, 2), wide=(pair(ffn, 1), pair(ffn, 3)), norm2=pair(e, 5),
                small=self.put(get(s, 1).view(-1, size)), s1=pair(s, 2), s1_norm=pair(s, 4), s2=pair(s, 6), s2_norm=pair(s, 8)))
        self.alpha = (2 * len(self.layers)) ** -0.25
        v = inside(w, 44, 1)   # the head that learned who wins
        self.value = pair(v, 1), pair(v, 3), pair(v, 5)
        heads = inside(w, 45)
        p = inside(heads, 3)
        self.policy, self.promote = (pair(heads if 1 in heads else p, 1), pair(p, 3), pair(p, 5)), self.put(get(p, 7).view(4, -1))
        self.run = torch.compile(self.body) if fuse else self.body

    def put(self, x):
        return x.to(self.dev, self.kind)

    def body(self, x):
        """The state of the 64 squares behind the last layer"""
        n = len(x)
        place = F.linear(x[:, :, :12].reshape(n, 768), *self.place).view(n, 64, -1)
        x = norm(F.mish(F.linear(torch.cat([x, place], 2), *self.embed)), self.embed_norm) * self.times + self.plus
        x = norm(x + self.alpha * wide(x, self.embed_wide), self.embed_norm2)
        for a in self.layers:
            s = F.linear(x, a.small).reshape(n, -1)   # from the whole board: which squares each head looks at, whatever stands there
            s = norm(F.silu(F.linear(s, *a.s1)), a.s1_norm)
            s = norm(F.silu(F.linear(s, *a.s2)), a.s2_norm).view(n, self.heads, -1)
            s = F.linear(s, self.squares).view(n, self.heads, 64, 64)
            q, k, v = F.linear(x, *a.qkv).view(n, 64, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=s).transpose(1, 2).reshape(n, 64, -1)
            x = norm(x + self.alpha * F.linear(y, *a.out), a.norm1)
            x = norm(x + self.alpha * wide(x, a.wide), a.norm2)
        return x

    def said(self, x, moves=True):
        """Won, drawn and lost for the side to move. With moves also how much the network likes each way from square to square, 64 for each square, and behind them 192 promotions: from
        file, to file, then queen, rook or bishop. A knight is the plain way"""
        n = len(x)
        v = F.mish(F.linear(x, *self.value[0])).reshape(n, -1)
        v = F.linear(F.mish(F.linear(v, *self.value[1])), *self.value[2]).float().softmax(1)
        if not moves:
            return v, None
        e = F.mish(F.linear(x, *self.policy[0]))
        q, k = F.linear(e, *self.policy[1]), F.linear(e, *self.policy[2])
        way = (q @ k.transpose(1, 2)).float() / math.sqrt(q.shape[-1])
        last = F.linear(k[:, 56:], self.promote).float()
        last = way[:, 48:56, 56:, None] + (last[:, :, :3] + last[:, :, 3:])[:, None]
        return v, torch.cat([way.reshape(n, 4096), last.reshape(n, 192)], 1)

    @staticmethod
    def places(moves, dark):
        """Where moves stand in what said() gives. moves: from + 64 * to + 4096 * kind, kinds 4 to 7 promote to a knight, bishop, rook or queen. dark: (n, 1), Black is to move"""
        m, turn = moves.long(), 56 * dark.long()
        a, b, kind = (m & 63) ^ turn, (m >> 6 & 63) ^ turn, m >> 12
        return torch.where(kind > 4, 4096 + 24 * (a & 7) + 3 * (b & 7) + 7 - kind, 64 * a + b)

    def whole(self, x):   # always the same shape for the compiler
        n = len(x)
        return self.run(F.pad(x, (0, 0, 0, 0, 0, self.batch - n)) if n < self.batch else x)[:n]

    @torch.inference_mode()
    def look(self, mask, clock):
        """said() for at most a batch of positions, see unpacked()"""
        return self.said(self.whole(unpacked(mask, clock, self.kind)))

    @torch.inference_mode()
    def __call__(self, rows, moves=None, levels=None, among=None, first=None):
        qs, ds, bests = [], [], []
        for at in range(0, len(rows), self.batch):
            x, dark = planes(rows[at:at + self.batch], self.kind)
            v, way = self.said(self.whole(x), moves is not None)
            qs.append(v[:, 0] - v[:, 2])
            ds.append(v[:, 1])
            if moves is not None:
                m = moves[at:at + self.batch]
                there = m >= 0
                like = way.gather(1, self.places(m, dark)).masked_fill(~there, -torch.inf)
                bests.append(like.argmax(1))
                if first is not None:   # the places of the moves that the network likes most among some of them, -1 where there are no more
                    top = like.masked_fill(~among[at:at + self.batch], -torch.inf).topk(first.shape[1], 1)
                    first[at:at + self.batch] = torch.where(top.values > -torch.inf, top.indices, -1)
                if levels is not None:
                    root = like.softmax(1).sqrt()
                    least = root.masked_fill(~there, 2).amin(1, keepdim=True)
                    levels[at:at + self.batch] = ((root - least) * 15 + 0.5).clamp(0, 15).byte() * there
        return torch.cat(qs), torch.cat(ds), torch.cat(bests) if bests else None


def centipawns(q):
    """The scale that the relabelled sets use for their scores"""
    q = q.double()
    return 660.6 * q / (1 - 0.9751875 * q ** 10)
