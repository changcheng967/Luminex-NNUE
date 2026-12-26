// The relation table (attacks, pairs of pawns, pawn shapes, balance, passed pawns: 121,724 rows of 256 lanes, 26 of them in a view), for one card of
// compute capability 7.5: its rows' sums for the forward pass, the gradient of its rows, and its optimizer's step.
//
// Use is very uneven. The 1,015 most used rows have three uses of five, the 30,000 most used ones nineteen of twenty. So the table lies in the card's memory in the
// order of use, one tile of 32 lanes behind the other: [8][NREL + 1][16 words], place 0 the row of zeros, place 1 the most used row. The first HOT places of
// a tile fill the shared memory of a multiprocessor, and of the others all that matter fit into the second level cache as long as everybody works on one tile.
// sums() reads that way and add_uses() adds that way, by atomic adds into shared memory and into the cache. Nothing is sorted, and a view's gradient is read once a tile.
//
// Words and numbers are board.h's: two lanes a word, V = b * 65536 + a with a signed, gradients in whole numbers. A row outside shared memory has a few hundred
// uses in a batch at most, so its sums stay far inside 16 bits. The hot rows' sums are 32 bits wide in the end.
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
#ifndef SW
#define SW 32        // warps in a block of sums()
#endif
#ifndef AW
#define AW 32        // warps in a block of add_uses()
#endif
#define USES 96      // places for a view's rows
#define EACH 256     // groups that a block of sums() or add_uses() takes, 4,096 views
#define TILES 8
#define PLACES (NREL + 1)

DEV int imin(int a, int b) { return a < b ? a : b; }
DEV int imax(int a, int b) { return a > b ? a : b; }
DEV int low(u32 v) { return (int)(short)(u16)v; }                       // the two sums in a word
DEV int high(u32 v) { return (int)(v - (u32)low(v)) >> 16; }
DEV u32 word(int a, int b) { return ((u32)b << 16) + (u32)a; }
DEV u32 joined(u32 low, u32 high, u32 by) { return __funnelshift_rc(low, high, by); }   // the 64 bits high:low moved down

// A view's list has three parts: hot rows as byte offsets in the tile (place << 6), then places below 65,536, then places less 65,536. The first two are filled up to an
// even number with an entry 0. counts holds the parts' ends, eight bits each.
struct Ends { int hot, middle, all; };
DEV Ends ends_of(u32 c) { Ends e = {(int)(c & 255u), (int)(c >> 8 & 255u), (int)(c >> 16 & 255u)}; return e; }

extern __shared__ uint4 shared4[];

DEV void add_near(uint4& a, const char* tile, u32 o) {   // two hot rows, the offsets of both in one word
    const uint4 x = *(const uint4*)(tile + (o & 0xFFFFu)), y = *(const uint4*)(tile + (o >> 16));
    a.x += x.x + y.x; a.y += x.y + y.y; a.z += x.z + y.z; a.w += x.w + y.w;
}
DEV void add_far(uint4& a, const uint4* tab, u32 o) {   // two others by their places
    const uint4 x = tab[(size_t)(o & 0xFFFFu) * 4], y = tab[(size_t)(o >> 16) * 4];
    a.x += x.x + y.x; a.y += x.y + y.y; a.z += x.z + y.z; a.w += x.w + y.w;
}

DEV void one_view(uint4& a, const char* tile, const uint4* tab, const u32* l, const Ends& e) {   // the sum of a view's rows, four words of it
    const uint4* l4 = (const uint4*)l;
    int j = 0;
    const int h = e.hot >> 1, m = e.middle >> 1;   // words
    uint4 o = l4[0];
    for (; j < m; j += 4) {
        if (j) o = l4[j >> 2];
        const u32 w[4] = {o.x, o.y, o.z, o.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (j + k < h) add_near(a, tile, w[k]);
            else if (j + k < m) add_far(a, tab, w[k]);
        }
    }
    const u16* rest = (const u16*)l;
    for (int k = e.middle; k < e.all; ++k) {
        const uint4 x = tab[(size_t)(rest[k] + 65536u) * 4];
        a.x += x.x; a.y += x.y; a.z += x.z; a.w += x.w;
    }
}

// All views' sums. hi [8][PLACES][16] words, groups: how many groups there are, uses [SLOTS][48] words, counts [SLOTS]. Out: xr [8][SLOTS][16] words. Blocks go tile by tile.
extern "C" __global__ __launch_bounds__(SW * 32) void sums(const uint4* hi, const int* groups, const u32* uses, const u32* counts, uint4* xr) {
    const int t = blockIdx.y, tid = threadIdx.x, lane = tid & 31, q = lane >> 2, s = lane & 3, n = groups[96];
    if ((int)blockIdx.x * EACH >= n) return;
    const uint4* tab = hi + (size_t)t * (PLACES * 4);
    for (int i = tid; i < HOT * 4; i += SW * 32) shared4[i] = tab[i];
    __syncthreads();
    const char* tile = (const char*)(shared4 + s);
    tab += s;
    for (int k = tid >> 5; k < EACH; k += SW) {
        const int g = blockIdx.x * EACH + k;
        if (g >= n) break;
        const size_t v0 = (size_t)g * 16 + q, v1 = v0 + 8;
        uint4 a0 = make_uint4(0u, 0u, 0u, 0u), a1 = a0;
        one_view(a0, tile, tab, uses + v0 * (USES / 2), ends_of(counts[v0]));
        one_view(a1, tile, tab, uses + v1 * (USES / 2), ends_of(counts[v1]));
        xr[((size_t)t * SLOTS + v0) * 4 + s] = a0;
        xr[((size_t)t * SLOTS + v1) * 4 + s] = a1;
    }
}

// The rows' gradients. gx [8][SLOTS][16]: the views' ones in words. far [8][PLACES][16] words: added to, for the places from HOT on, zero before. near [8][HOT][32]: 32-bit sums of the hot rows,
// added to, zero before. A thread has eight views of its warp's 32, two at a time, and adds a word to each half of a row. Neighbours begin with different halves, and
// their lists with rows of different parity, so the 32 adds of a warp fall on 32 banks of shared memory.
extern "C" __global__ __launch_bounds__(AW * 32) void add_uses(const u32* gx, const int* groups, const u32* uses, const u32* counts, u32* far, int* near) {
    const int t = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, q = lane >> 2, s = lane & 3, n = groups[96];
    if ((int)blockIdx.x * EACH >= n) return;
    for (int i = tid; i < HOT * 4; i += AW * 32) shared4[i] = make_uint4(0u, 0u, 0u, 0u);
    __syncthreads();
    char* const sum = (char*)shared4;
    const u32 p = (u32)((s & 1) * 8 + q) * 4u;
    u32* const ftile = far + (size_t)t * (PLACES * 16) + q;
    for (int k = warp; k < EACH; k += AW) {
        const int g = blockIdx.x * EACH + k;
        if (g >= n) break;
        const u32* w = gx + ((size_t)t * SLOTS + (size_t)g * 16 + s) * 16 + q;
#pragma unroll
        for (int h = 0; h < 4; ++h) {   // four neighbouring views at a time
            const size_t v = (size_t)g * 16 + h * 4 + s;
            const u32 a = w[h * 64], b = w[h * 64 + 8];
            const Ends e = ends_of(counts[v]);
            const u32 first = s & 1 ? b : a, second = s & 1 ? a : b;
            const uint4* l = (const uint4*)(uses + v * (USES / 2));
            for (int j = 0; j < e.middle; j += 8) {
                const uint4 o4 = l[j >> 3];
                const u32 o[4] = {o4.x, o4.y, o4.z, o4.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const u32 x = o[i] & 0xFFFFu, y = o[i] >> 16;
                    if (j + 2 * i < e.hot) {
                        atomicAdd((u32*)(sum + (x | p)), first);
                        atomicAdd((u32*)(sum + ((x | p) ^ 32u)), second);
                        atomicAdd((u32*)(sum + (y | p)), first);
                        atomicAdd((u32*)(sum + ((y | p) ^ 32u)), second);
                    } else if (j + 2 * i < e.middle) {
                        atomicAdd(ftile + (size_t)x * 16, a);
                        atomicAdd(ftile + (size_t)x * 16 + 8, b);
                        atomicAdd(ftile + (size_t)y * 16, a);
                        atomicAdd(ftile + (size_t)y * 16 + 8, b);
                    }
                }
            }
            const u16* rest = (const u16*)l;
            for (int i = e.middle; i < e.all; ++i) {
                u32* const r = ftile + (size_t)(rest[i] + 65536u) * 16;
                atomicAdd(r, a);
                atomicAdd(r + 8, b);
            }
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

// Every row's step. All parts of the table lie like hi: eight weights of a tile's row at each place of a uint4. near and far are zero again afterwards. gain [256]: a lane's unit
extern "C" __global__ void step_rows(uint4* hi, uint4* lo, uint4* mo, uint4* ve, uint4* mx, uint4* far, int4* near, const float* gain, float rate, float b1, float b2, float eps, float root, int seed) {
    const Adam A = {rate, b1, b2, eps, root};
    const int all = blockDim.x * gridDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < TILES * PLACES * 4; i += all) {
        const int t = i / (PLACES * 4), k = i - t * (PLACES * 4), place = k >> 2;
        if (place == 0) continue;
        const float* gn = gain + t * 32 + (k & 3) * 8;
        float g[8];
        if (place < HOT) {
            int4* p = near + (size_t)(t * HOT * 4 + k) * 2;
            const int4 x = p[0], y = p[1];
            g[0] = (float)x.x; g[1] = (float)x.y; g[2] = (float)x.z; g[3] = (float)x.w; g[4] = (float)y.x; g[5] = (float)y.y; g[6] = (float)y.z; g[7] = (float)y.w;
            p[0] = p[1] = make_int4(0, 0, 0, 0);
        } else {
            const uint4 x = far[i];
            const u32 u[4] = {x.x + 0x80008000u, x.y + 0x80008000u, x.z + 0x80008000u, x.w + 0x80008000u};   // both sums counted from -32768, as the low bits of a float
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                g[2 * j] = __uint_as_float((u[j] & 0xFFFFu) | 0x4B000000u) - 8421376.f;
                g[2 * j + 1] = __uint_as_float(joined(u[j], 0x4B00u, 16)) - 8421376.f;
            }
            if (x.x | x.y | x.z | x.w) far[i] = make_uint4(0u, 0u, 0u, 0u);
        }
        const uint4 H = hi[i], L = lo[i], M = mo[i], V = ve[i], X = mx[i];
        u32 h[4] = {H.x, H.y, H.z, H.w}, l[4] = {L.x, L.y, L.z, L.w}, m[4] = {M.x, M.y, M.z, M.w}, v[4] = {V.x, V.y, V.z, V.w}, x[4] = {X.x, X.y, X.z, X.w};
        u32 other = 0u, grown = 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const u32 h0 = h[j], x0 = x[j], r = (u32)i * 8u + (u32)(2 * j) + (u32)seed;
            u32 ma = m[j] & 0xFFFFu, mb = m[j] >> 16, va = v[j] & 0xFFFFu, vb = v[j] >> 16, xa = x[j] & 0xFFFFu, xb = x[j] >> 16;
            const int wa = step((low(h[j]) << 16) + low(l[j]), ma, va, xa, g[2 * j] * gn[2 * j], A, dice(r));
            const int wb = step((high(h[j]) << 16) + ((int)l[j] >> 16), mb, vb, xb, g[2 * j + 1] * gn[2 * j + 1], A, dice(r + 1u));
            const int ha = (wa + 32768) >> 16, hb = (wb + 32768) >> 16;
            h[j] = word(ha, hb);
            l[j] = ((u32)(wa - (ha << 16)) & 0xFFFFu) | (u32)(wb - (hb << 16)) << 16;
            m[j] = (ma & 0xFFFFu) | mb << 16;
            v[j] = va | vb << 16;
            x[j] = xa | xb << 16;
            other |= h[j] ^ h0;
            grown |= x[j] ^ x0;
        }
        if (other) hi[i] = make_uint4(h[0], h[1], h[2], h[3]);
        lo[i] = make_uint4(l[0], l[1], l[2], l[3]);
        mo[i] = make_uint4(m[0], m[1], m[2], m[3]);
        ve[i] = make_uint4(v[0], v[1], v[2], v[3]);
        if (grown) mx[i] = make_uint4(x[0], x[1], x[2], x[3]);
    }
}
