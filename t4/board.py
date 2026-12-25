"""The first and second layer around the board table: how views are put in order, the arrays of a step and the calls of board.h."""
import os

import torch

from cuda import Module

HERE = os.path.dirname(os.path.abspath(__file__))
LANES, TILES, BLOCKS, ROWS, OUTS = 1024, 32, 96, 768, 9   # nine outputs: eight neurons and the draw head
CELLS = BLOCKS * 16                                      # a cell: block * 16 + half * 8 + bucket
KINDS_USED = 32 * (4 + 8 + 6)                            # cells that can hold a view: the men of a phase leave 2, 4 or 3 buckets


CHUNK, WORKERS, HOT = 64, 512, 768   # groups that the kernels take at a time, equal shares of a chunk's rows, places for the most used relation rows (0 is for none)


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
        men = ((cell & 7) * 4 + (k & 3) + 1).int()
        g = slot >> 4
        self.gmen = torch.zeros(slots // 16, dtype=torch.int32, device=dev).scatter_reduce_(0, g, men, "amax")
        self.gkind = torch.zeros(slots // 16, dtype=torch.int32, device=dev)
        self.gkind[g] = (cell & 15).int()
        end = first[-1:] + groups[-1:]
        self.bg = torch.cat((first[::16], end)).int().contiguous()
        units = (self.bg[1:] - self.bg[:-1] + CHUNK - 1) // CHUNK
        self.ustart = torch.cat((torch.zeros(1, dtype=torch.int64, device=dev), torch.cumsum(units, 0))).int().contiguous()
        self.slots = slots


def _tensor_core_index(dev):
    """Where the tensor cores want the second layer's weights: places in [lanes, 16] of the two halves of a word, for forward() and for backward()."""
    t, q, s, j, z, h = torch.meshgrid(*[torch.arange(n, device=dev) for n in (TILES, 8, 4, 2, 4, 2)], indexing="ij")   # tile, thread's q and s, set of outputs, chunk, half word
    f = (t * 32 + s * 8 + 2 * z + h) * 16 + j * 8 + q
    b = (t * 32 + z * 8 + q) * 16 + j * 8 + 2 * s + h
    return f.reshape(-1), b.reshape(-1)


class Board:
    """The board table in 16-bit parts and the kernels of board.h. hi and lo hold a weight as board.h says, mo, ve and mx the optimizer's moments.
    out: tiles whose gradients backward() leaves in gx, 8 for the relation table's lanes."""

    def __init__(self, positions, dev="cuda", bw=32, win=4, out=8, source=None, options=()):
        self.N, self.dev, self.bw = positions, dev, bw
        self.slots = slots_for(positions)
        self.chunks = self.slots // 16 // CHUNK + BLOCKS
        self.mod = Module(source or open(os.path.join(HERE, "board.h")).read(), dict(SLOTS=self.slots, BW=bw, WIN=win, GT=out), "board.h", options)
        self.kf = self.mod.kernel("forward", 49152, "shared")
        self.kr = self.mod.kernel("relations", 49152, "shared")
        self.ks = self.mod.kernel("by_row", (3 * ROWS + 1) * 4)
        self.kb = self.mod.kernel("backward", 62016, "shared")
        part = lambda: torch.zeros((BLOCKS * TILES, ROWS, 16), dtype=torch.int32, device=dev)   # noqa: E731
        i32 = lambda *s: torch.empty(s, dtype=torch.int32, device=dev)   # noqa: E731
        self.hi, self.lo, self.mo, self.ve, self.mx = (part() for _ in range(5))
        self.big = i32(BLOCKS * TILES * 2, ROWS * 16)
        self.bias = torch.zeros((TILES, 16), dtype=torch.int32, device=dev)
        self.cc = torch.empty((TILES, self.slots, 32), dtype=torch.uint8, device=dev)
        self.zs = torch.empty((self.slots, 16), dtype=torch.float32, device=dev)
        self.xr, self.gx = i32(8, self.slots, 16), i32(out, self.slots, 16)
        self.ent = torch.empty((self.chunks, CHUNK * 16 * 32), dtype=torch.int16, device=dev)
        self.frow = torch.empty((self.chunks, WORKERS), dtype=torch.int16, device=dev)
        self.used, self.share = i32(self.chunks, 24), i32(self.chunks, 2)
        self.order = torch.arange(BLOCKS * TILES * 2, dtype=torch.int32, device=dev)
        self.xf, self.xb = _tensor_core_index(dev)
        self.hot_rows = torch.zeros(HOT, dtype=torch.int32, device=dev)

    # weights: fp32 [blocks * rows, lanes] and back
    @staticmethod
    def pack(w32):
        """int32 [..., lanes] weights in 1 / 2^27 to hi and lo words [..., lanes / 2]"""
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

    def second_layer(self, W2, draw):
        """W2 [8, 8, 2048] and the draw head [8, 2048] to the tensor cores' two arrays, half precision."""
        w = torch.zeros((16, LANES, 16), dtype=torch.float32, device=self.dev)
        for half in (0, 1):
            w[half * 8:half * 8 + 8, :, :8] = W2[:, :, half * LANES:(half + 1) * LANES].transpose(1, 2)
            w[half * 8:half * 8 + 8, :, 8] = draw[:, half * LANES:(half + 1) * LANES]
        self.w2 = w
        h = w.half().view(16, -1)
        self.w2f = h[:, self.xf].contiguous()
        self.w2b = h[:, self.xb].contiguous()

    def most_used(self, many):
        """The relation rows that lie in shared memory, by how often each was used [rows]. Gives each row's place among them, int16, 0 for the others"""
        self.hot_rows[1:] = torch.topk(many, HOT - 1).indices.int()
        place = torch.zeros(many.shape[0], dtype=torch.int16, device=self.dev)
        place[self.hot_rows[1:].long()] = torch.arange(1, HOT, dtype=torch.int16, device=self.dev)
        return place

    def relations(self, o, rhi, hot, hcnt, cold, ccnt):
        """Fills xr, the sums of a view's relation rows. rhi int32 [relation rows + 1, 128], the lists as prep.h's fill_lists() makes them"""
        self.kr(rhi, self.hot_rows, o.bg, hot, hcnt, cold, ccnt, self.xr, grid=(self.slots // 16 // 256 + 1, 8), block=1024)

    def forward(self, o, lists):
        """Fills zs, a view's share of the nine sums, and cc, after relations(). o: Order, lists int16 [slots, 32]"""
        self.kf(self.hi, self.xr, self.bias, o.ustart, o.bg, o.gmen, o.gkind, lists, self.w2f, self.cc, self.zs, grid=self.chunks, block=1024)

    def scales(self, gz, bucket):
        """From dL/dz [n, 9]: S that brings it into half precision, and every lane's unit for its gradient, about an eighth of its typical size."""
        S = 8192.0 / gz.abs().max().clamp(min=1e-30)
        C = torch.zeros((8, OUTS * OUTS), dtype=torch.float32, device=self.dev)
        g = gz * S
        C.index_add_(0, bucket.long(), (g.unsqueeze(2) * g.unsqueeze(1)).view(-1, OUTS * OUTS))
        w = self.w2[:, :, :OUTS]
        e2 = torch.einsum("kla,kab,klb->l", w, C.view(8, OUTS, OUTS).repeat(2, 1, 1), w) / (2 * gz.shape[0])
        rms = e2.clamp(min=0).sqrt()
        unit = torch.maximum(rms, rms.mean() * 1e-3).clamp(min=1e-20) * 0.12   # of the scaled gradient
        self.S = S
        self.inv = (2.0 / 255.0 / unit).contiguous()
        self.gain = (unit / S).contiguous()

    def by_row(self, o, lists):
        """Sorts each chunk's rows for backward()"""
        self.ks(o.ustart, o.bg, lists, self.ent, self.frow, self.used, self.share, grid=self.chunks, block=1024)

    def backward(self, o, gz, slots_of, rate, b1, b2, eps, root, seed):
        """One step of the board table from gz = dL/dz [n, 9], after scales() and by_row(). slots_of int [2, n]: where a position's two views lie. Gives the
        gradients of the second layer [16, lanes, 9] and of the bias [lanes], and leaves the relation table's lanes in gx."""
        gzh = torch.zeros((self.slots, 16), dtype=torch.float16, device=self.dev)
        half = (gz * self.S).half()
        for v in (0, 1):
            gzh[slots_of[v].long(), :OUTS] = half
        dw2 = torch.zeros((16, TILES * 2, OUTS, 16), dtype=torch.float32, device=self.dev)
        dbias = torch.zeros(LANES, dtype=torch.int32, device=self.dev)
        self.gzh = gzh
        self.kb(self.hi, self.lo, self.mo, self.ve, self.mx, self.big, self.order, o.ustart, o.bg, o.gkind, self.ent, self.frow, self.used, self.share, self.cc, gzh, self.w2b,
                self.inv, self.gain, self.gx, dw2, dbias, float(rate), float(b1), float(b2), float(eps), float(root), int(seed), grid=BLOCKS * TILES * 2, block=self.bw * 32)
        d = dw2.permute(0, 1, 3, 2).reshape(16, LANES, OUTS) / (127.0 * self.S)
        return d, dbias.float() * self.gain
