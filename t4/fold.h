// The parts that rows share while they learn, without any work of their own in a step. COMMON in board.h and kin() in rows.py say which parts there are.
//
// A part learns from all of its rows, so its gradient is the sum of theirs. A first moment is a sum of all gradients so far, whose weights are the same for every row, so a part's first moment is the
// sum of its rows' first moments, and the tables hold those anyway. Every K-th step one pass adds them up, gives each part a step as long as K single ones and adds that to all of its rows. The tables
// hold the whole weights at any time, a step's kernels know of no parts, and nobody needs to keep the parts' own values.
//
// The second moment comes from the same numbers. Between two passes the first one has gained w = m - b1^K m', which is the sum of the last K gradients with the weights (1 - b1) b1^j. A gradient is nearly
// all noise, so w w over the sum of the squares of these weights is in the mean as large as one gradient's square. The rest is the rows' own rule, AdamW with amsgrad and no decay.
typedef unsigned int u32;
#define DEV static __device__ __forceinline__
#define TILES 32
#define ROWS 768
#ifndef BYTES
#define BYTES 0      // see board.h
#endif
#define FINE 134217728.f   // a weight counts steps of 2^-27

DEV int imin(int a, int b) { return a < b ? a : b; }
DEV int imax(int a, int b) { return a > b ? a : b; }
DEV int low(u32 v) { return (int)(short)(unsigned short)v; }            // two lanes in a word, as in board.h
DEV int high(u32 v) { return (int)(v - (u32)low(v)) >> 16; }
DEV float lower(u32 w) { return __uint_as_float(w << 16); }              // two first moments in a word, each the upper half of a number in single precision
DEV float upper(u32 w) { return __uint_as_float(w & 0xFFFF0000u); }

DEV void whole(u32 hi, u32 lo, int& a, int& b) {   // the two weights of a word and its finer digits
    a = (low(hi) << 16) + low(lo);
    b = (high(hi) << 16) + ((int)lo >> 16);
}
DEV void split(int a, int b, u32& hi, u32& lo) {
    const int ha = (a + 32768) >> 16, hb = (b + 32768) >> 16;
    hi = ((u32)hb << 16) + (u32)ha;
    lo = ((u32)(a - (ha << 16)) & 0xFFFFu) | (u32)(b - (hb << 16)) << 16;
}

struct How { float b1k, b2k, a2k, rate, root, eps; };   // b1^K, b2^K, 1 - b2^K over the sum of squares above, K times the rate, and as in board.h 1 over the root of the second moment's bias, and epsilon
#define HOW float b1k, float b2k, float a2k, float rate, float root, float eps

DEV float way(float m, float x, const How& h) { return m * h.rate / (sqrtf(x) * h.root + h.eps); }
DEV float turned(float m, float& was, float& v, float& x, const How& h) {   // a part's step from its first moment. was: the one of the last pass
    const float w = m - was * h.b1k;
    was = m;
    v = v * h.b2k + w * w * h.a2k;
    x = fmaxf(x, v);
    return way(m, x, h);
}
DEV void turned4(const float* m, float4& was, float4& v, float4& x, const How& h, float* d) {
    d[0] = turned(m[0], was.x, v.x, x.x, h);
    d[1] = turned(m[1], was.y, v.y, x.y, h);
    d[2] = turned(m[2], was.z, v.z, x.z, h);
    d[3] = turned(m[3], was.w, v.w, x.w, h);
}

#ifdef PHASES
// The board table. PHASES: how many numbers of men have 32 blocks of their own, 3 or 1. MEN: PHASES or 0 parts for one of these each, ALL: 1 or 0 for all blocks, KINGS: 1 or 0, 32 parts for a place of the
// king each, whatever the number of men. was, v, x [parts][32][768][32]: the parts in this order, the first moment at the last pass, the second one, and the largest of those.
// hi, lo, mo [32 PHASES][32][768][16] words and last [32 PHASES][768] as board.h has them. A row that no view has used since step `last` is waiting there with its moment of that step. done: the steps so far
#define MOST (int)(127LL * (1 << 27) / (BYTES ? BYTES : 1))   // the largest weight that a byte holds
#define EIGHT(part) (((size_t)((part) * TILES + t) * ROWS + row) * 8 + s * 2)

DEV void turned8(const float* m, float4* was, float4* v, float4* x, size_t at, const How& h, float* d) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        float4 W = was[at + j], V = v[at + j], X = x[at + j];
        turned4(m + 4 * j, W, V, X, h, d + 4 * j);
        was[at + j] = W;
        v[at + j] = V;
        x[at + j] = X;
    }
}

DEV int moved(int w, float by) {
    w -= (int)rintf(by * FINE);
    return BYTES ? imin(imax(w, -MOST), MOST) : w;
}

extern "C" __global__ void fold_board(uint4* hi, uint4* lo, const uint4* mo, const int* last, float4* was, float4* v, float4* x, int done, float b1, HOW) {
    const How h = {b1k, b2k, a2k, rate, root, eps};
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < TILES * ROWS * 4; i += gridDim.x * blockDim.x) {   // eight lanes of a row, in all blocks
        const int t = i / (ROWS * 4), row = i / 4 % ROWS, s = i & 3;
        if (!COUNTS && row < 128 && ((row & 63) < 8 || (row & 63) >= 56)) continue;   // no pawn ever stands there
        float men[PHASES][8], all[8], d[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            all[j] = d[j] = 0.f;
#pragma unroll
            for (int k = 0; k < PHASES; ++k) men[k][j] = 0.f;
        }
        for (int p = 0; p < 32; ++p) {
            float here[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int k = 0; k < PHASES; ++k) {
                const int b = 32 * k + p, waits = done - last[b * ROWS + row];
                const uint4 M = mo[((size_t)(b * TILES + t) * ROWS + row) * 4 + s];
                const u32 w[4] = {M.x, M.y, M.z, M.w};
                const float f = waits > 0 ? powf(b1, (float)waits) : 1.f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float y = lower(w[j]) * f, z = upper(w[j]) * f;
                    men[k][2 * j] += y;
                    men[k][2 * j + 1] += z;
                    here[2 * j] += y;
                    here[2 * j + 1] += z;
                }
            }
            if (KINGS) turned8(here, was, v, x, EIGHT(MEN + ALL + p), h, d);
        }
        if (ALL) {
#pragma unroll
            for (int k = 0; k < PHASES; ++k)
#pragma unroll
                for (int j = 0; j < 8; ++j) all[j] += men[k][j];
            turned8(all, was, v, x, EIGHT(MEN), h, all);
        }
#pragma unroll
        for (int k = 0; k < PHASES; ++k) {
            if (MEN) turned8(men[k], was, v, x, EIGHT(k), h, men[k]);
#pragma unroll
            for (int j = 0; j < 8; ++j) men[k][j] = (MEN ? men[k][j] : 0.f) + all[j];
        }
        for (int p = 0; p < 32; ++p) {
            if (KINGS) {
                const size_t at = EIGHT(MEN + ALL + p);
                const float4 a = was[at], b = was[at + 1], y = x[at], z = x[at + 1];
                const float m[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w}, q[8] = {y.x, y.y, y.z, y.w, z.x, z.y, z.z, z.w};
#pragma unroll
                for (int j = 0; j < 8; ++j) d[j] = way(m[j], q[j], h);   // what turned8() has given above
            }
#pragma unroll
            for (int k = 0; k < PHASES; ++k) {
                const size_t at = ((size_t)((32 * k + p) * TILES + t) * ROWS + row) * 4 + s;
                uint4 H = hi[at], L = lo[at];
                u32 *hw = &H.x, *lw = &L.x;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int a, b;
                    whole(hw[j], lw[j], a, b);
                    split(moved(a, men[k][2 * j] + d[2 * j]), moved(b, men[k][2 * j + 1] + d[2 * j + 1]), hw[j], lw[j]);
                }
                hi[at] = H;
                lo[at] = L;
            }
        }
    }
}
#endif

#ifdef KIN
// The relation table, whose rows have up to KIN parts each: at [PLACES][KIN], the parts of the row at each place, -1 behind its last one. sum [.][256]: the parts' first moments, and then their steps.
// hi, lo, mo [8][PLACES][16] words and eight [8][PLACES][8] as pairs.h has them. A warp has a row, a thread eight lanes of it
#define PLACES (NREL + 1)
#define LIMIT (127 << 20)   // as in pairs.h

extern "C" __global__ void gather(const uint4* mo, const int* at, float* sum) {
    const int lane = threadIdx.x & 31, t = lane >> 2, s = lane & 3, every = gridDim.x * (blockDim.x >> 5);
    for (int place = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); place < PLACES; place += every) {
        const int* const parts = at + (size_t)place * KIN;
        if (parts[0] < 0) continue;
        const uint4 M = mo[((size_t)t * PLACES + place) * 4 + s];
        if (!(M.x | M.y | M.z | M.w)) continue;
        const u32 w[4] = {M.x, M.y, M.z, M.w};
        for (int k = 0; k < KIN && parts[k] >= 0; ++k) {
            float* const to = sum + (size_t)parts[k] * 256 + lane * 8;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                atomicAdd(to + 2 * j, lower(w[j]));
                atomicAdd(to + 2 * j + 1, upper(w[j]));
            }
        }
    }
}

extern "C" __global__ void turn_parts(float4* sum, float4* was, float4* v, float4* x, int n, HOW) {
    const How h = {b1k, b2k, a2k, rate, root, eps};
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const float4 M = sum[i];
        float4 W = was[i], V = v[i], X = x[i];
        const float m[4] = {M.x, M.y, M.z, M.w};
        float d[4];
        turned4(m, W, V, X, h, d);
        sum[i] = make_float4(d[0], d[1], d[2], d[3]);
        was[i] = W;
        v[i] = V;
        x[i] = X;
    }
}

DEV u32 step_of(int w) { return (u32)(imin(imax((int)(((long long)w * BYTES + (1 << 26)) >> 27), -127), 127) + 128); }
DEV u32 bytes(int a, int b, int c, int d) {   // as in pairs.h: four weights as the forward pass reads them
    if (BYTES) return step_of(a) | step_of(c) << 8 | step_of(b) << 16 | step_of(d) << 24;
    const int half = (1 << 19) + (128 << 20);
    return (u32)((a + half) >> 20) | (u32)((c + half) >> 20) << 8 | (u32)((b + half) >> 20) << 16 | (u32)((d + half) >> 20) << 24;
}

extern "C" __global__ void fold_rows(uint4* hi, uint4* lo, uint2* eight, const int* at, const float4* sum) {
    const int lane = threadIdx.x & 31, t = lane >> 2, s = lane & 3, every = gridDim.x * (blockDim.x >> 5);
    for (int place = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); place < PLACES; place += every) {
        const int* const parts = at + (size_t)place * KIN;
        if (parts[0] < 0) continue;
        const size_t i = ((size_t)t * PLACES + place) * 4 + s;
        uint4 H = hi[i], L = lo[i];
        u32 *hw = &H.x, *lw = &L.x;
        float d[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int k = 0; k < KIN && parts[k] >= 0; ++k) {
            const float4 a = sum[(size_t)parts[k] * 64 + lane * 2], b = sum[(size_t)parts[k] * 64 + lane * 2 + 1];
            d[0] += a.x; d[1] += a.y; d[2] += a.z; d[3] += a.w; d[4] += b.x; d[5] += b.y; d[6] += b.z; d[7] += b.w;
        }
        int w[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            whole(hw[j], lw[j], w[2 * j], w[2 * j + 1]);
#pragma unroll
            for (int n = 2 * j; n < 2 * j + 2; ++n) w[n] = imin(imax(w[n] - (int)rintf(d[n] * FINE), -LIMIT), LIMIT);
            split(w[2 * j], w[2 * j + 1], hw[j], lw[j]);
        }
        hi[i] = H;
        lo[i] = L;
        eight[i] = make_uint2(bytes(w[0], w[1], w[2], w[3]), bytes(w[4], w[5], w[6], w[7]));
    }
}
#endif
