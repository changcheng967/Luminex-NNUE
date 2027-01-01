"""The first and second layer around the board table: how views are put in order, the arrays of a step and the calls of board.h."""
import math
import os

import torch

from cuda import Module
from parts import Parts

HERE = os.path.dirname(os.path.abspath(__file__))
LANES, TILES, BLOCKS, ROWS, OUTS = 1024, 32, 96, 768, 9   # nine outputs: eight neurons and the draw head
CELLS = BLOCKS * 16                                      # a cell: block * 16 + half * 8 + bucket
KINDS_USED = 32 * (4 + 8 + 6)                            # cells that can hold a view: the men of a phase leave 2, 4 or 3 buckets


CHUNK, DENSE = 64, 64      # groups that a block of forward() takes, rows of a block that go over the tensor cores at most
LIMIT = 255.0 ** 2         # a root's byte at the activation's limit, squared


def slots_for(positions):
    """Places for the views of so many positions, 16 a group, each cell's last group filled up."""
    return (2 * positions + KINDS_USED * 15 + 15) // 16 * 16


class Order:
    """Views in groups of 16 of one cell, sorted by men inside a cell. key [R] int16: cell * 4 + (men - 1) % 4. Nothing waits for the card."""

    def __init__(self, key, slots):
        dev, R = key.device, key.shape[0]
        k, order = torch.sort(key, stable=True)
        edges = torch.searchsorted(k, torch.arange(CELLS + 1, device=dev, dtype=torch.int16) * 4)
        many = edges[1:] - edges[:-1]
        groups = (many + 15) >> 4
        first = torch.cumsum(groups, 0) - groups
        cell = (k >> 2).long()
        slot = first[cell] * 16 + torch.arange(R, device=dev) - edges[cell]
        self.view_slot = torch.empty(R, dtype=torch.int32, device=dev)
        self.view_slot[order] = slot.int()
        self.slot_view = torch.full((slots,), -1, dtype=torch.int32, device=dev)
        self.slot_view[slot] = order.int()
        g = slot >> 4
        self.gkind = torch.zeros(slots // 16, dtype=torch.int32, device=dev)
        self.gkind[g] = (cell & 15).int()
        end = first[-1:] + groups[-1:]
        self.bg = torch.cat((first[::16], end)).int().contiguous()
        units = (self.bg[1:] - self.bg[:-1] + CHUNK - 1) // CHUNK
        self.ustart = torch.cat((torch.zeros(1, dtype=torch.int64, device=dev), torch.cumsum(units, 0))).int().contiguous()
        self.slots = slots


GATES = {None: 0, "pairs": 1, "pawns": 1, "fours": 2}   # a network's `gates`, what its second layer reads, and GATED in board.h. "pawns" are pairs whose values know the pieces and whose gates the pawns


SAYS = {None: 0, "turn": 1, "signed": 2}   # what a lane in a byte says to the second layer, see SAYS in board.h
COMMON = {None: 0, "all": 1, "men": 3, "both": 4, "near": 12, "ways": 21, "kings": 32, "tree": 36}   # which parts the blocks of the board table share while they learn, see COMMON there


def levels(one, says=None):
    """How many steps the second layer's inputs have when the engine keeps its lanes in bytes with so many steps to 1.0, LEVELS in board.h"""
    return 128.0 if says == "turn" else one * one / (128 if says or one > 90 else 64 if one > 63 else 32 if one > 45 else 16 if one > 32 else 8)


def shut(dev):
    """[768 rows, 1024 lanes] the weights of a block that stay nought with "pawns": the pawns' in the values and the pieces' in the gates. The kings' are all in use"""
    kind, gate = torch.arange(ROWS, device=dev) >> 6, (torch.arange(LANES, device=dev) & 31) >= 16
    return ((kind < 2).view(-1, 1) & ~gate) | (((kind >= 2) & (kind < 10)).view(-1, 1) & gate)


def firsts(lanes, tiles, dev):
    """The first so many lanes of each of so many tiles"""
    return (torch.arange(tiles, device=dev).view(-1, 1) * 32 + torch.arange(lanes, device=dev)).view(-1)


def relation_lanes(gates, dev="cuda"):
    """The 256 lanes to which the relation table's rows go. With gates all of them are values"""
    return firsts(8, 32, dev) if gates == "fours" else firsts(16, 16, dev) if gates else torch.arange(256, device=dev)


def _tensor_core_index(dev, pairs):
    """Where the tensor cores want the second layer's weights: places in [lanes, 16 outputs] of the two halves of a word, for forward() and for backward()"""
    grid = lambda *n: torch.meshgrid(*[torch.arange(k, device=dev) for k in n], indexing="ij")   # noqa: E731
    t, q, s, j, z, h = grid(TILES, 8, 4, 2, 2 if pairs else 4, 2)   # tile, the thread's q and s, eight outputs of sixteen, two lanes of eight, half word: products of views by lanes and lanes by outputs
    lane = 8 * (s % 2) + 4 * (s // 2) + 2 * z + h if pairs else s * 8 + 2 * z + h
    f = (t * 32 + lane) * 16 + j * 8 + q
    t, q, s, k, j, m, h = grid(TILES, 8, 4, 2, 2, 2, 2)   # half of the tile, eight outputs of sixteen, which one of two lanes: products of lanes by outputs and outputs by views
    b = (t * 32 + 2 * (8 * k + q) + m) * 16 + j * 8 + 2 * s + h
    return f.reshape(-1), b.reshape(-1)


class Board:
    """The board table in 16-bit parts and the kernels of board.h. hi and lo hold a weight as board.h says, mo, ve and mx the optimizer's moments.
    out: tiles whose gradients backward() leaves in gx, 8 for the relation table's lanes. gates: what the second layer reads, see GATED in board.h, and plain, joined, mixed, counts and bytes, see PLAIN, JOINED, MIXED, COUNTS and BYTES there. says: a name in SAYS. common: a name in COMMON. nest: (from, to), the
    lanes that give a quick look."""

    def __init__(self, positions, dev="cuda", fw=16, bw=12, win=1024, out=8, options=(), gates=None, nest=None, plain=False, joined=False, bytes=0, inward=False, counts=False, mixed=False, says=None, common=None, looks=0):
        self.windows, self.margin, self.push, self.leak, self.inward = ((2.0, 4.0), (2.0, 4.0)), 0.25, 0.0, 0, (0.0, 0.0)   # with bytes: the windows of the board's sums and of the relation table's, see BYTES in board.h
        win = 128 if bytes and looks else 256 if bytes else win   # groups of 16 views between two moves of the sums out of 16 bits. The pushes of a lane that lies beyond its edge in most views go one way, 4 units each, and twice that where positions are picked
        self.N, self.dev, self.fw, self.bw, self.gates, self.nest = positions, dev, fw, bw, gates, nest
        self.read = firsts(16, TILES, dev) if GATES[gates] == 1 else torch.arange(LANES, device=dev)   # the lanes at whose places the second layer's inputs stand
        self.shared = relation_lanes(gates, dev)
        self.slots = slots_for(positions)
        self.chunks = self.slots // 16 // CHUNK + BLOCKS
        self.mod = Module(open(os.path.join(HERE, "board.h"), encoding="utf-8").read(), dict(SLOTS=self.slots, FW=fw, BW=bw, WIN=win, GT=out, GATED=GATES[gates], PLAIN=int(plain), JOINED=int(joined), MIXED=int(mixed), COUNTS=int(counts), **({"LOOKS": looks} if looks else {}), BYTES=int(bytes), INWARD=int(inward), SAYS=SAYS[says], COMMON=COMMON[common], SPLIT=int(gates == "pawns"), **(dict(NEST0=nest[0] // 32, NEST=nest[1] // 32) if nest else {})), "board.h", options)
        self.k_sort, self.k_catch = self.mod.kernel("sort_out"), self.mod.kernel("catch_up")
        self.looks = torch.empty((looks, TILES, self.slots, 32), dtype=torch.uint8, device=dev) if looks else None   # what forward() leaves in cc of each of the batches that pick() in step.py looks at
        self.k_gather = self.mod.kernel("gather") if looks else None
        self.kf = self.mod.kernel("forward", (ROWS * 16 + DENSE * 16) * 4, "shared")
        self.kb = self.mod.kernel("backward", (ROWS * 16 + 8 * 32 * OUTS) * 4, "shared")
        part = lambda: torch.zeros((BLOCKS * TILES, ROWS, 16), dtype=torch.int32, device=dev)   # noqa: E731
        i32 = lambda *s: torch.empty(s, dtype=torch.int32, device=dev)   # noqa: E731
        self.hi, self.lo, self.mo, self.ve, self.mx = (part() for _ in range(5))
        self.big = i32(BLOCKS * TILES, ROWS * 32)
        zero = lambda t, *s: torch.zeros(s, dtype=t, device=dev)   # noqa: E731
        self.used, self.last = zero(torch.int32, BLOCKS, 24), zero(torch.int32, BLOCKS * ROWS)
        self.dense, self.sets, self.dplace = zero(torch.int32, BLOCKS, DENSE), zero(torch.int32, BLOCKS), zero(torch.uint8, BLOCKS, ROWS)
        self.mask, self.most = zero(torch.int32, self.slots, 4), zero(torch.int32, self.slots // 16)
        self.bias = torch.zeros((TILES, 16), dtype=torch.int32, device=dev)
        self.cc = torch.empty((TILES, self.slots, 32), dtype=torch.uint8, device=dev)
        self.zs = torch.empty((self.slots, 16), dtype=torch.float32, device=dev)
        self.early = torch.empty((self.slots if nest else 1, 16), dtype=torch.float32, device=dev)   # the shares of the lanes of `nest` alone
        self.xr, self.gx = i32(8, self.slots, 16), i32(out, self.slots, 16)
        self.tiles = torch.arange(TILES, dtype=torch.int32, device=dev)
        self.common = {k: zero(torch.float32, COMMON[common], TILES, ROWS, 32) for k in ("w", "m", "v", "x")} if common else None   # the shared parts, their two moments and the second one's largest value
        self.common_words, self.dcommon = (zero(torch.int32, COMMON[common], TILES, ROWS, 16), zero(torch.float32, COMMON[common], TILES, ROWS, 32)) if common else (None, None)
        self.parts = Parts() if common else None
        self.xf, self.xb = _tensor_core_index(dev, GATES[gates] == 1)

    # weights: fp32 [blocks * rows, lanes] and back
    @staticmethod
    def pack(w32):
        """int32 [..., lanes] weights in 1 / 2^27 to hi and lo words [..., lanes / 2]. A long table in pieces, since the sums need 64 bits: a whole one takes 2.3 GB for a moment, and beside four teachers the card has less"""
        if len(w32) > 8192:
            return tuple(torch.cat(words) for words in zip(*map(Board.pack, w32.split(8192))))
        hi = (w32.long() + 32768) >> 16
        lo = w32.long() - (hi << 16)
        V = ((hi[..., 1::2] << 16) + hi[..., 0::2]) & 0xFFFFFFFF
        L = ((lo[..., 1::2] & 0xFFFF) << 16) | (lo[..., 0::2] & 0xFFFF)
        s = lambda x: torch.where(x > 0x7FFFFFFF, x - 0x100000000, x).int()   # noqa: E731
        return s(V), s(L)

    @staticmethod
    def unpack(hi, lo):
        a = ((hi & 0xFFFF) ^ 0x8000) - 0x8000
        b = (hi - a) >> 16
        c = ((lo & 0xFFFF) ^ 0x8000) - 0x8000
        d = lo >> 16
        return torch.stack((a * 65536 + c, b * 65536 + d), -1).flatten(-2)

    def renew_common(self):
        """What forward() reads of the shared parts, whole steps of 1/2048 in summable words"""
        w = (self.common["w"] * 2048).round().int()
        self.common_words.copy_((w[..., 1::2] << 16) + w[..., 0::2])

    def step_common(self, rate, b1, b2, eps, root):
        """The shared parts' own step from what backward() has added up, by the rule of the other rows"""
        self.parts.step(self.common, self.dcommon, self.common_words, rate, b1, b2, eps, root)

    @staticmethod
    def folded(w, common):
        """The board table [96 * 768, 1024] in steps of 1 / 2^27 with the shared parts [., 32, 768, 32] added as forward() adds them"""
        c = Board.to_blocks((common * 2048).round().int()).to(w.device)
        return (((w + 32768 >> 16).view(BLOCKS, ROWS, LANES) + c) << 16).view(BLOCKS * ROWS, LANES)

    @staticmethod
    def shared_rows(blocks, dev="cpu"):
        """Which rows of the so many shared blocks a row of the table has as its parts, [parts, 96, 768], numbered through"""
        men, place, row = (x.to(dev) for x in torch.meshgrid(torch.arange(3), torch.arange(32), torch.arange(ROWS), indexing="ij"))
        rank, file = (31 - place) // 4, 4 + (31 - place) % 4   # the king's square, as KING_ROW in board.h has it
        kind, up, side = row // 64, row % 64 // 8 - rank, row % 8 - file   # what stands how many ranks above it and how many files to its right, -7 to 3
        parts = [place] if blocks == 32 else [men, 0 * men + 3, 4 + place] if blocks == 36 else [0 * men if blocks == 1 else men, 0 * men + 3, 4 + rank // 2 * 2 + (file >= 6), 12 + 3 * men][:{1: 1, 3: 1, 4: 2, 12: 3, 21: 4}[blocks]]
        rows = [row, row, row, kind * 165 + (up + 7) * 11 + side + 7]
        return torch.stack([p * ROWS + r for p, r in zip(parts, rows)]).view(-1, BLOCKS, ROWS)

    @staticmethod
    def to_blocks(common):
        """What the shared parts [1, 3, 4, 12, 21, 32 or 36, 32, 768, 32] come to for each block: [96, 768, 1024]"""
        c, out = common.transpose(1, 2).reshape(-1, LANES), None
        for rows in Board.shared_rows(len(common), common.device):
            out = c[rows.view(-1)] if out is None else out.add_(c[rows.view(-1)])
        return out.view(BLOCKS, ROWS, LANES)

    def second_layer(self, W2, draw):
        """W2 [8, 8, 2048] and the draw head [8, 2048], half as many inputs with pairs, as forward()'s tensor cores want them, in half precision"""
        w, n = torch.zeros((16, LANES, 16), dtype=torch.float32, device=self.dev), len(self.read)
        for half in (0, 1):
            w[half * 8:half * 8 + 8, self.read, :8] = W2[:, :, half * n:(half + 1) * n].transpose(1, 2)
            w[half * 8:half * 8 + 8, self.read, 8] = draw[:, half * n:(half + 1) * n]
        self.w2 = w
        self.w2f = w.view(16, -1)[:, self.xf].half().contiguous()

    def choose(self, many, views):
        """The rows of each block that go over the tensor cores, from how many views used each row in a batch, int [BLOCKS, ROWS], and how many views the blocks had [BLOCKS]: its most used ones,
        eight at a time as long as eight have more uses than 0.7 a view. Half precision rounds their weights of 1.0 and more to 11 bits, else the results do not depend on it"""
        top = torch.sort(many, dim=1, descending=True)
        self.sets = (top.values[:, :DENSE].reshape(BLOCKS, -1, 8).sum(2) > 0.7 * views.view(-1, 1)).int().cumprod(1).sum(1).int()
        self.dense = top.indices[:, :DENSE].int().contiguous()
        number = torch.arange(1, DENSE + 1, device=self.dev).expand(BLOCKS, -1)
        self.dplace.zero_().scatter_(1, top.indices[:, :DENSE], torch.where(number <= self.sets.view(-1, 1) * 8, number, 0).to(torch.uint8))

    def sort_out(self, o, lists):
        """After the lists of a batch, int16 [slots, 32] as lists.h makes them: which rows it uses, and the dense ones out of the lists"""
        self.used.zero_()
        self.most.zero_()
        self.k_sort(o.bg, o.slot_view, self.dplace, lists, self.mask, self.used, self.most, grid=80, block=1024)

    def catch_up(self, done, lr, steps, b1, b2, eps, all_rows=False):
        """Brings the rows that this batch uses to the state after `done` steps, before a forward pass reads them, or all rows"""
        self.k_catch(self.hi, self.lo, self.mo, self.ve, self.mx, self.last, self.used, int(done), int(all_rows), float(lr), math.pi / steps, float(b1), float(b2), float(eps), int(done), grid=160, block=512)
        if all_rows:
            self.last.fill_(done)

    def forward(self, o, lists):
        """Fills zs, a view's share of the nine sums, and cc. xr has the sums of the relation rows"""
        self.kf(self.hi, self.xr, self.bias, o.ustart, o.bg, self.most, o.gkind, lists, self.dense, self.sets, self.mask, self.w2f, self.cc, self.zs, self.early, *(float(x) for w in self.windows for x in w), float(self.margin), int(self.leak), *((self.common_words,) if self.common else ()), grid=self.chunks, block=32 * self.fw)

    def gather(self, slot_of, places):
        """cc for a new order of views that the looks have seen. slot_of: their slots now, places: their look times SLOTS plus their slot there"""
        source = torch.full((self.slots,), -1, dtype=torch.int32, device=self.dev)
        source[slot_of.long()] = places.int()
        self.k_gather(self.looks, source, self.cc, grid=TILES * (self.slots // 16) // 16 + 1, block=512)

    def roots(self):
        """What forward() left for backward(): the activations' roots in steps of 1/255, uint8 [slots, lanes]"""
        c = self.cc.view(TILES, self.slots // 16, 8, 16, 2, 2)   # a word has two lanes of view q and the same two of view q + 8
        return c.permute(1, 4, 2, 0, 3, 5).reshape(self.slots, LANES)

    def scales(self, gz, bucket, first=None):
        """Every lane's unit for its gradient, from dL/dz [n, 9]: an eighth of its typical size before the activation's slope. Any numbers of about that size will do, so old ones serve too. first: as
        backward() has it"""
        def typical(gz, lanes):
            C = torch.zeros((8, OUTS * OUTS), dtype=torch.float32, device=self.dev)
            C.index_add_(0, bucket.long(), (gz.unsqueeze(2) * gz.unsqueeze(1)).view(-1, OUTS * OUTS))
            C, w = C.view(8, OUTS, OUTS), self.w2[:, lanes, :OUTS]
            return (torch.einsum("kla,kab,klb->l", w, C.repeat(2, 1, 1), w) / (2 * gz.shape[0])).clamp(min=0).sqrt(), C
        rms, C = typical(gz, slice(None))
        if self.nest:
            rms[slice(*self.nest)] = typical(first, slice(*self.nest))[0]
        rms = torch.maximum(rms, rms.mean() * 1e-3)
        if GATES[self.gates] == 1:   # a gate has its value's unit
            rms = rms.view(TILES, 2, 16)[:, :1].expand(-1, 2, -1).reshape(-1)
        elif self.gates:             # it has four times that of its three values, which fours() in board.h takes for granted
            mean = rms.view(TILES, 4, 8).square().mean(1, keepdim=True).sqrt()
            rms = torch.cat((mean, mean, mean, 4 * mean), 1).view(-1) / 4
        self.gain = (rms * 0.12).clamp(min=1e-30).contiguous()
        self.S = 2.0 ** -11 / (C.diagonal(dim1=1, dim2=2).sum() / (OUTS * gz.shape[0])).sqrt().clamp(min=1e-30)   # brings gz where half precision has room on both sides
        self.inv = (1.0 if self.gates else 2.0) / 255.0 / 1024.0 / (self.gain * self.S)   # a square's slope is twice its root, a product's is the other factor

    def backward(self, o, lists, gz, slots_of, rate, b1, b2, eps, root, seed, done=0, lazy=False, first=None, stands=None):
        """One step of the board table from gz = dL/dz [n, 9], after forward() and once scales() has run. slots_of int [2, n]: where a position's two views lie. Gives the
        gradients of the second layer [16, its inputs from a view, 9] and of the bias [lanes], and leaves the relation table's lanes in gx, in summable words. done: the steps before this one. lazy: only
        rows that catch_up() has found in this batch are stepped, the others wait for the next catch_up() that meets them. first: the gradient for the lanes of `nest`. stands, with looks: how many times each
        position counts where its sums are pushed back into their windows, see two_lanes() in board.h"""
        gzh = torch.zeros((self.slots * (2 if self.nest else 1), 16), dtype=torch.float16, device=self.dev)
        for k, x in enumerate((gz, first) if self.nest else (gz,)):
            for v in (0, 1):
                gzh[k * self.slots + slots_of[v].long(), :OUTS] = (x * self.S).half()
                if self.looks is not None:
                    gzh[slots_of[v].long(), 15] = 1.0 if stands is None else stands.half()
        w2b = (self.w2 * self.inv.view(1, -1, 1)).view(16, -1)[:, self.xb].clamp(-6e4, 6e4).half().contiguous()
        dw2 = torch.zeros((16, LANES, OUTS), dtype=torch.float32, device=self.dev)
        dbias = torch.zeros(LANES, dtype=torch.int32, device=self.dev)
        large = torch.argsort(o.bg[1:] - o.bg[:-1], descending=True).int()   # blocks with many views first, so that no multiprocessor ends late with one of them
        order = (large.view(-1, 1) * TILES + self.tiles).view(-1).contiguous()
        self.gzh = gzh
        self.kb(self.hi, self.lo, self.mo, self.ve, self.mx, self.big, order, o.bg, self.most, o.gkind, lists, self.dense, self.sets, self.mask, self.cc, gzh, w2b, self.gain, self.gx, dw2, dbias,
                self.used, self.last, int(lazy), int(done), float(rate), float(b1), float(b2), float(eps), float(root), int(seed), float(self.push) / 1024.0, *(float(x) for x in self.inward), *((self.dcommon,) if self.common else ()), grid=BLOCKS * TILES, block=self.bw * 32)
        return dw2[:, self.read] / (LIMIT * self.S), dbias.float() * self.gain
