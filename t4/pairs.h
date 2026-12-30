// The relation table (attacks, pairs of pawns, pawn shapes, balance, passed pawns: 121,724 rows of 256 lanes, 26 of them in a view), for one card of
// compute capability 7.5: its rows' sums for the forward pass, the gradient of its rows, and its optimizer's step.
//
// Use is very uneven. The 1,015 most used rows have half of the uses, the 32,000 most used ones 93 of a hundred. So the table lies in the card's memory in the
// order of use, one tile of 32 lanes behind the other: [8][NREL + 1][16 words], place 0 the row of zeros, place 1 the most used row. The first HOT places of
// a tile fill the shared memory of a multiprocessor, and those below MID fit into the second level cache as long as everybody works on one tile.
// sums() reads that way and add_uses() adds that way, by atomic adds into shared memory and into the cache. A view's gradient is read once a tile for them. The rows from MID
// on have a few views each, and step_rows() adds those up itself.
//
// Words and numbers are board.h's: two lanes a word, V = b * 65536 + a with a signed, gradients in whole numbers. A row outside shared memory has a few hundred
// uses in a batch at most, so its sums stay far inside 16 bits. The hot rows' sums are 32 bits wide in the end.
//
// The forward pass reads the engine's own numbers: a weight rounded to steps of 1/128, a byte with 128 added, [8][NREL + 1][8 words] in the same order. Four lanes share a word, the
// bytes of lanes 0, 2, 1 and 3, so that its even bytes and its odd ones are two pairs of lanes, which add up in 16 bits each. And the sum is cut off where the engine cuts it. So nothing is lost
// when the table goes into the engine's file, and half the bytes travel.
typedef unsigned long long u64;
typedef unsigned int u32;
typedef unsigned short u16;
#define DEV static __device__ __forceinline__

#ifndef SLOTS
#error "SLOTS: places for views, 16 a group"
#endif
#ifndef NREL
#define NREL 121724
#endif
#ifndef HOT
#define HOT 1016     // places in shared memory, 0 among them
#endif
#ifndef MID
#define MID 32768    // the first place whose uses are listed by row
#endif
#ifndef SW
#define SW 32        // warps in a block of sums()
#endif
#ifndef AW
#define AW 32        // warps in a block of add_uses()
#endif
#ifndef BYTES
#define BYTES 0      // the engine keeps lanes in bytes with so many steps to 1.0, see board.h. Then a weight has such steps, sums() gives each as 32 units, and nothing cuts a sum off
#endif
#define MOST (BYTES ? 1023 : 511)     // the engine cuts a lane's sum of relation rows off this many steps of 1/128 away from zero
#define USES 96      // places for a view's rows
// With KIN a row is its own weights plus up to so many parts that it shares with other rows while it learns, see kin() in rows.py. Each part learns from all of its rows, so that a rare one knows from
// the start what is usual for its kind. The training alone knows of it, as with COMMON in board.h
#ifndef KIN
#define KIN 0
#endif
#ifndef SMS
#define SMS 40       // blocks a tile, one for each multiprocessor, so that all of them work on the same tile
#endif
#define TILES 8
#define PLACES (NREL + 1)

DEV int imin(int a, int b) { return a < b ? a : b; }
DEV int imax(int a, int b) { return a > b ? a : b; }
DEV int low(u32 v) { return (int)(short)(u16)v; }                       // the two sums in a word
DEV int high(u32 v) { return (int)(v - (u32)low(v)) >> 16; }
DEV u32 word(int a, int b) { return ((u32)b << 16) + (u32)a; }
DEV u32 cut(u32 v, int rows) {   // the sums of so many rows' bytes as a word in steps of 1/2048
    v -= (u32)rows * 0x00800080u;
    const int unit = BYTES ? 32 : 16;
    return word(imin(imax(low(v), -MOST), MOST) * unit, imin(imax(high(v), -MOST), MOST) * unit);
}
DEV uint4 cut4(const uint4& a, int rows) { return make_uint4(cut(a.x, rows), cut(a.y, rows), cut(a.z, rows), cut(a.w, rows)); }
DEV u32 joined(u32 low, u32 high, u32 by) { return __funnelshift_rc(low, high, by); }   // the 64 bits high:low moved down

// A view's list has four parts: hot rows as byte offsets in the tile (place << 6), then places below MID, then places below 65,536, then the others less 65,536. The first
// three are filled up to a multiple of four with entries 0. counts holds the parts' ends, eight bits each.
struct Ends { int hot, mid, far, all; };
DEV Ends ends_of(u32 c) { Ends e = {(int)(c & 255u), (int)(c >> 8 & 255u), (int)(c >> 16 & 255u), (int)(c >> 24)}; return e; }

extern __shared__ uint4 shared4[];

DEV void add_row(uint4& a, const uint2& x) {   // eight lanes of a row
    a.x += x.x & 0x00FF00FFu;
    a.y += __byte_perm(x.x, 0u, 0x4341u);   // the odd bytes
    a.z += x.y & 0x00FF00FFu;
    a.w += __byte_perm(x.y, 0u, 0x4341u);
}
DEV void add_near(uint4& a, const char* tile, u32 o) {   // two hot rows, half their offsets in the lists in one word
    const uint2 x = *(const uint2*)(tile + (o & 0xFFFFu)), y = *(const uint2*)(tile + (o >> 16));
    add_row(a, x);
    add_row(a, y);
}
DEV void add_far(uint4& a, const uint2* tab, u32 o) {   // two others by their places
    const uint2 x = tab[(size_t)(o & 0xFFFFu) * 4], y = tab[(size_t)(o >> 16) * 4];
    add_row(a, x);
    add_row(a, y);
}

DEV uint4 one_view(const char* tile, const uint2* tab, const u16* l, const Ends& e) {   // the sum of a view's rows, four words of it
    uint4 a = make_uint4(0u, 0u, 0u, 0u);
    for (int j = 0; j < e.hot; j += 4) {
        const uint2 o = *(const uint2*)(l + j);
        add_near(a, tile, o.x >> 1);   // the offsets are multiples of 64
        add_near(a, tile, o.y >> 1);
    }
    for (int j = e.hot; j < e.far; j += 4) {
        const uint2 o = *(const uint2*)(l + j);
        add_far(a, tab, o.x);
        add_far(a, tab, o.y);
    }
    for (int j = e.far; j < e.all; ++j) add_row(a, tab[(size_t)(l[j] + 65536u) * 4]);
    return cut4(a, e.all);
}

// All views' sums. eight [8][PLACES][8] words, groups: how many groups there are, uses [SLOTS][96] of 16 bits, counts [SLOTS]. Out: xr [8][SLOTS][16] words in steps of 1/2048. Blocks go tile by tile.
extern "C" __global__ __launch_bounds__(SW * 32) void sums(const uint2* eight, const int* groups, const u16* uses, const u32* counts, uint4* xr) {
    const int t = blockIdx.y, tid = threadIdx.x, lane = tid & 31, q = lane >> 2, s = lane & 3, n = groups[96];
    const uint2* tab = eight + (size_t)t * (PLACES * 4);
    uint2* const near = (uint2*)shared4;
    for (int i = tid; i < HOT * 4; i += SW * 32) near[i] = tab[i];
    __syncthreads();
    const char* tile = (const char*)(near + s);
    tab += s;
    for (int g = (int)blockIdx.x * n / SMS + (tid >> 5), to = ((int)blockIdx.x + 1) * n / SMS; g < to; g += SW) {
        const size_t v0 = (size_t)g * 16 + q, v1 = v0 + 8;
        xr[((size_t)t * SLOTS + v0) * 4 + s] = one_view(tile, tab, uses + v0 * USES, ends_of(counts[v0]));
        xr[((size_t)t * SLOTS + v1) * 4 + s] = one_view(tile, tab, uses + v1 * USES, ends_of(counts[v1]));
    }
}

DEV void add_one(u32* r, u32 place, u32 x) {
    if (place) atomicAdd(r + (size_t)place * 16, x);   // an entry that only fills up the list is nobody's
}

// The gradients of the rows below MID. gx [8][SLOTS][16]: the views' ones in words. far [8][MID][16] words: added to, for the places from HOT on, zero before. near [8][HOT][32]: 32-bit sums of the hot rows,
// added to, zero before. Sixteen threads have a view, a word each, so an add takes two whole rows at a time. The cache likes whole rows, and in shared memory two neighbours'
// rows lie on different banks, since their lists begin with different parities.
extern "C" __global__ __launch_bounds__(AW * 32) void add_uses(const u32* gx, const int* groups, const u16* uses, const u32* counts, u32* far, int* near) {
    const int t = blockIdx.y, tid = threadIdx.x, w = tid & 15, n = groups[96];
    for (int i = tid; i < HOT * 4; i += AW * 32) shared4[i] = make_uint4(0u, 0u, 0u, 0u);
    __syncthreads();
    char* const sum = (char*)((u32*)shared4 + w);
    u32* const tab = far + (size_t)t * (MID * 16) + w;
    const u32* const mine = gx + (size_t)t * (SLOTS * 16) + w;
    // pairs of slots, 8 a group
    for (int k = (int)((long long)blockIdx.x * n / SMS) * 8 + (tid >> 5), to = (int)(((long long)blockIdx.x + 1) * n / SMS) * 8; k < to; k += AW) {
        const size_t v = (size_t)k * 2 + (tid >> 4 & 1);
        const u32 x = mine[v * 16];
        const Ends e = ends_of(counts[v]);
        const u16* l = uses + v * USES;
        for (int j = 0; j < e.hot; j += 4) {
            const uint2 o = *(const uint2*)(l + j);
            atomicAdd((u32*)(sum + (o.x & 0xFFFFu)), x);
            atomicAdd((u32*)(sum + (o.x >> 16)), x);
            atomicAdd((u32*)(sum + (o.y & 0xFFFFu)), x);
            atomicAdd((u32*)(sum + (o.y >> 16)), x);
        }
        for (int j = e.hot; j < e.mid; j += 4) {
            const uint2 o = *(const uint2*)(l + j);
            add_one(tab, o.x & 0xFFFFu, x);
            add_one(tab, o.x >> 16, x);
            add_one(tab, o.y & 0xFFFFu, x);
            add_one(tab, o.y >> 16, x);
        }
    }
    __syncthreads();
    near += (size_t)t * (HOT * 32);
    for (int i = 16 + tid; i < HOT * 16; i += AW * 32) {   // place 0 is nobody's
        const u32 v = ((const u32*)shared4)[i];
        const int a = low(v), b = high(v);
        if (a) atomicAdd(near + 2 * i, a);
        if (b) atomicAdd(near + 2 * i + 1, b);
    }
}

// ---- the optimizer: AdamW with amsgrad, no decay, as in board.h
DEV u32 dice(u32 x) { x *= 0x1E3779B1u; return (x ^ (x >> 15)) * 0x05EBCA77u; }
DEV float wide(u32 c) { return c ? __uint_as_float((c + 65536u) << 13) : 0.f; }
struct Adam { float rate, b1, b2, eps, root; };   // rate over the first moment's bias correction, root: 1 over the second one's square root
#define LIMIT (127 << 20)   // 127 / 128 in steps of 2^-27, the engine's int8 range

DEV int step(int w, u32& m16, u32& v16, u32& x16, float g, const Adam& A, u32 r) {   // one weight, its three codes in the low bits
    float m = __uint_as_float(m16 << 16), v = wide(v16);
    const float gg = g * g;
    m = fmaf(A.b1, m, fmaf(-A.b1, g, g));
    v = fmaf(A.b2, v, fmaf(-A.b2, gg, gg));
    const int c = ((int)(__float_as_uint(v) + (r >> 19)) >> 13) - 65536;
    v16 = (u32)imin(imax(c, 0), 65535);
    if (v16 > x16) x16 = v16;
    const float d = m * A.rate / (sqrtf(wide(x16)) * A.root + A.eps);
    m16 = (__float_as_uint(m) + ((r >> 3) & 0xFFFFu)) >> 16;
    return imin(imax(w - (__float_as_int(fmaf(d, 134217728.f, 12582912.f)) - 0x4B400000), -LIMIT), LIMIT);
}

// The uses of the rows from MID on, by row. A first pass counts them: users, zero before, holds the number of place MID + r at r + 1. The second one writes the slots of each row behind each
// other, those of place MID + r to ent [start[r] to start[r + 1]), where start has the sums of users, and leaves users zero again.
extern "C" __global__ void rare_uses(const int* groups, const u16* uses, const u32* counts, int* users, const int* start, int* ent) {
    const int all = blockDim.x * gridDim.x, slots = groups[96] * 16;
    for (int v = blockIdx.x * blockDim.x + threadIdx.x; v < slots; v += all) {
        const Ends e = ends_of(counts[v]);
        for (int j = e.mid; j < e.all; ++j) {
            const int r = (int)uses[(size_t)v * USES + j] + (j < e.far ? 0 : 65536) - MID;
            if (r < 0) continue;   // an entry that only fills up the list
            const int left = atomicAdd(users + r + 1, ent ? -1 : 1);
            if (ent) ent[start[r] + left - 1] = v;
        }
    }
}

DEV u32 step_of(int w) { return (u32)(imin(imax((int)(((long long)w * BYTES + (1 << 26)) >> 27), -127), 127) + 128); }
DEV u32 bytes(int a, int b, int c, int d) {   // four weights as the forward pass reads them
    if (BYTES) return step_of(a) | step_of(c) << 8 | step_of(b) << 16 | step_of(d) << 24;
    const int half = (1 << 19) + (128 << 20);
    return (u32)((a + half) >> 20) | (u32)((c + half) >> 20) << 8 | (u32)((b + half) >> 20) << 16 | (u32)((d + half) >> 20) << 24;
}

// Every row's step. All parts of the table lie like hi [8][PLACES][16], eight as sums() has it. A warp has a row, a thread eight lanes of it. near and far are zero again afterwards.
// gain [256]: a lane's unit. kin [PLACES][KIN]: the parts of the row at each place, -1 behind its last one, dkin [.][256]: the parts' gradients are added to it
extern "C" __global__ void step_rows(uint4* hi, uint4* lo, uint4* mo, uint4* ve, uint4* mx, uint2* eight, uint4* far, int4* near, const int* start, const int* ent, const uint4* gx, const float* gain,
                                     float rate, float b1, float b2, float eps, float root, int seed
#if KIN
                                     , const int* kin, float* dkin
#endif
                                     ) {
    const Adam A = {rate, b1, b2, eps, root};
    const int lane = threadIdx.x & 31, t = lane >> 2, s = lane & 3, all = gridDim.x * (blockDim.x >> 5);
    const float* gn = gain + lane * 8;
    for (int place = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); place < PLACES; place += all) {
        if (place == 0) continue;
        const size_t i = ((size_t)t * PLACES + place) * 4 + s;
        float g[8];
        if (place < HOT) {
            int4* p = near + ((size_t)t * HOT + place) * 8 + s * 2;
            const int4 x = p[0], y = p[1];
            g[0] = (float)x.x; g[1] = (float)x.y; g[2] = (float)x.z; g[3] = (float)x.w; g[4] = (float)y.x; g[5] = (float)y.y; g[6] = (float)y.z; g[7] = (float)y.w;
            p[0] = p[1] = make_int4(0, 0, 0, 0);
        } else {
            uint4 x = make_uint4(0u, 0u, 0u, 0u);
            if (place < MID) {
                uint4* p = far + ((size_t)t * MID + place) * 4 + s;
                x = *p;
                if (x.x | x.y | x.z | x.w) *p = make_uint4(0u, 0u, 0u, 0u);
            } else {
                const uint4* const mine = gx + (size_t)t * (SLOTS * 4) + s;
                const int from = start[place - MID], many = start[place - MID + 1] - from;
                for (int k = 0; k < many; k += 4) {   // four views at a time, so that their loads wait together
                    int v[4];
                    uint4 y[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) v[j] = ent[from + (k + j < many ? k + j : k)];
#pragma unroll
                    for (int j = 0; j < 4; ++j) y[j] = mine[(size_t)v[j] * 4];
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        if (k + j < many) { x.x += y[j].x; x.y += y[j].y; x.z += y[j].z; x.w += y[j].w; }
                }
            }
            const u32 u[4] = {x.x + 0x80008000u, x.y + 0x80008000u, x.z + 0x80008000u, x.w + 0x80008000u};   // both sums counted from -32768, as the low bits of a float
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                g[2 * j] = __uint_as_float((u[j] & 0xFFFFu) | 0x4B000000u) - 8421376.f;
                g[2 * j + 1] = __uint_as_float(joined(u[j], 0x4B00u, 16)) - 8421376.f;
            }
        }
        bool alone = true;
#if KIN
        const int* const parts = kin + (size_t)place * KIN;
        alone = parts[0] < 0;
#pragma unroll
        for (int k = 0; k < KIN; ++k) {
            if (parts[k] < 0) break;
            float* const sum = dkin + (size_t)parts[k] * 256 + lane * 8;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                if (g[j] != 0.f) atomicAdd(sum + j, g[j] * gn[j]);
        }
#endif
        const uint4 H = hi[i], L = lo[i], M = mo[i], V = ve[i], X = mx[i];
        u32 h[4] = {H.x, H.y, H.z, H.w}, l[4] = {L.x, L.y, L.z, L.w}, m[4] = {M.x, M.y, M.z, M.w}, v[4] = {V.x, V.y, V.z, V.w}, x[4] = {X.x, X.y, X.z, X.w};
        u32 other = 0u, grown = 0u;
        int before[8], after[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const u32 h0 = h[j], x0 = x[j], r = (u32)i * 8u + (u32)(2 * j) + (u32)seed;
            before[2 * j] = (low(h[j]) << 16) + low(l[j]);
            before[2 * j + 1] = (high(h[j]) << 16) + ((int)l[j] >> 16);
            u32 ma = m[j] & 0xFFFFu, mb = m[j] >> 16, va = v[j] & 0xFFFFu, vb = v[j] >> 16, xa = x[j] & 0xFFFFu, xb = x[j] >> 16;
            const int wa = step(before[2 * j], ma, va, xa, g[2 * j] * gn[2 * j], A, dice(r));
            const int wb = step(before[2 * j + 1], mb, vb, xb, g[2 * j + 1] * gn[2 * j + 1], A, dice(r + 1u));
            const int ha = (wa + 32768) >> 16, hb = (wb + 32768) >> 16;
            after[2 * j] = wa;
            after[2 * j + 1] = wb;
            h[j] = word(ha, hb);
            l[j] = ((u32)(wa - (ha << 16)) & 0xFFFFu) | (u32)(wb - (hb << 16)) << 16;
            m[j] = (ma & 0xFFFFu) | mb << 16;
            v[j] = va | vb << 16;
            x[j] = xa | xb << 16;
            other |= h[j] ^ h0;
            grown |= x[j] ^ x0;
        }
        const uint2 was = make_uint2(bytes(before[0], before[1], before[2], before[3]), bytes(before[4], before[5], before[6], before[7]));
        const uint2 is = make_uint2(bytes(after[0], after[1], after[2], after[3]), bytes(after[4], after[5], after[6], after[7]));
        if (alone && ((was.x ^ is.x) | (was.y ^ is.y))) eight[i] = is;
        if (other) hi[i] = make_uint4(h[0], h[1], h[2], h[3]);
        lo[i] = make_uint4(l[0], l[1], l[2], l[3]);
        mo[i] = make_uint4(m[0], m[1], m[2], m[3]);
        ve[i] = make_uint4(v[0], v[1], v[2], v[3]);
        if (grown) mx[i] = make_uint4(x[0], x[1], x[2], x[3]);
    }
}

#if KIN
// What the forward pass reads of the rows that share parts, a row's own weights and its parts' together, after a step of both. common [.][256]: the parts, 1.0 as one. Threads and rows as in step_rows()
extern "C" __global__ void whole_rows(const uint4* hi, const uint4* lo, uint2* eight, const int* kin, const float4* common) {
    const int lane = threadIdx.x & 31, t = lane >> 2, s = lane & 3, all = gridDim.x * (blockDim.x >> 5);
    for (int place = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); place < PLACES; place += all) {
        const int* const parts = kin + (size_t)place * KIN;
        if (parts[0] < 0) continue;
        const size_t i = ((size_t)t * PLACES + place) * 4 + s;
        const uint4 H = hi[i], L = lo[i];
        const u32 h[4] = {H.x, H.y, H.z, H.w}, l[4] = {L.x, L.y, L.z, L.w};
        int w[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            w[2 * j] = (low(h[j]) << 16) + low(l[j]);
            w[2 * j + 1] = (high(h[j]) << 16) + ((int)l[j] >> 16);
        }
#pragma unroll
        for (int k = 0; k < KIN; ++k) {
            if (parts[k] < 0) break;
            const float4 a = common[(size_t)parts[k] * 64 + lane * 2], b = common[(size_t)parts[k] * 64 + lane * 2 + 1];
            const float f[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
            for (int j = 0; j < 8; ++j) w[j] += (int)rintf(f[j] * 134217728.f);
        }
#pragma unroll
        for (int j = 0; j < 8 && !BYTES; ++j) w[j] = imin(imax(w[j], -LIMIT), LIMIT);   // with BYTES step_of() cuts them off
        eight[i] = make_uint2(bytes(w[0], w[1], w[2], w[3]), bytes(w[4], w[5], w[6], w[7]));
    }
}
#endif
