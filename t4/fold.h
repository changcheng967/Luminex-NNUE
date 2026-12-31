// The parts that rows share while they learn, without any work of their own in a step. COMMON in board.h and kin() in rows.py say which parts there are.
//
// A part learns from all of its rows, so its gradient is the sum of theirs. A first moment is a sum of all gradients so far, whose weights are the same for every row, so a part's first moment is the
// sum of its rows' first moments, and the tables hold those anyway. Every K-th step one pass adds them up, gives each part a step as long as K single ones and adds that to all of its rows. The tables
// hold the whole weights at any time, a step's kernels know of no parts, and nobody needs to keep the parts' own values.
//
// The second moment comes from the tables as well. A gradient is noise and signal. The rows of a part learn from different views, so their noise is their own, its squares add up, and those are in the rows'
// second moments. The signal does not add up so: all rows of a part may pull one way, most of all early in a run from nothing. Its square is that of the part's first moment, whose mean over the steps
// `signal` keeps, and (1 - b1) / (1 + b1) of the noise that a first moment still has is taken off the other sum. The rest is the rows' own rule, AdamW with amsgrad and no decay.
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
DEV float wide(u32 c) { return c ? __uint_as_float((c + 65536u) << 13) : 0.f; }   // a second moment, as in board.h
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

struct How { float b1, b2, b2k, noise, rate, root, eps; };   // b2k: b2^K, noise: what the rows' sum counts, rate: K times that of a step, and as in board.h 1 over the root of the second moment's bias, and epsilon
#define HOW float b1, float b2, float b2k, float noise, float rate, float root, float eps

DEV float way(float m, float x, const How& h) { return m * h.rate / (sqrtf(x) * h.root + h.eps); }
DEV float turned(float m, float v, float& signal, float& x, const How& h) {   // a part's step from the sums of its rows' first and second moments. x: the largest second moment of its own so far
    signal = signal * h.b2k + m * m * (1.f - h.b2k);
    x = fmaxf(x, v * h.noise + signal);
    return way(m, x, h);
}
DEV void turned4(const float* m, const float* v, float4& signal, float4& x, const How& h, float* d) {
    d[0] = turned(m[0], v[0], signal.x, x.x, h);
    d[1] = turned(m[1], v[1], signal.y, x.y, h);
    d[2] = turned(m[2], v[2], signal.z, x.z, h);
    d[3] = turned(m[3], v[3], signal.w, x.w, h);
}

#ifdef PHASES
// The board table. PHASES: how many numbers of men have 32 blocks of their own, 3 or 1. MEN: PHASES or 0 parts for one of these each, ALL: 1 or 0 for all blocks, KINGS: 1 or 0, 32 parts for a place of the
// king each, whatever the number of men. signal, x [parts][32][768][32]: the parts in this order, see turned(). hi, lo, mo, ve [32 PHASES][32][768][16] words and last [32 PHASES][768] as board.h has them.
// A row that no view has used since step `last` is waiting there with its moments of that step. done: the steps so far
#define MOST (int)(127LL * (1 << 27) / (BYTES ? BYTES : 1))   // the largest weight that a byte holds
#define EIGHT(part) (((size_t)((part) * TILES + t) * ROWS + row) * 8 + s * 2)

DEV void turned8(const float* m, const float* v, float4* signal, float4* x, size_t at, const How& h, float* d) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        float4 S = signal[at + j], X = x[at + j];
        turned4(m + 4 * j, v + 4 * j, S, X, h, d + 4 * j);
        signal[at + j] = S;
        x[at + j] = X;
    }
}

DEV int moved(int w, float by) {
    w -= (int)rintf(by * FINE);
    return BYTES ? imin(imax(w, -MOST), MOST) : w;
}

struct Sums { float m[8], v[8]; };   // of eight lanes of some rows, their first and second moments
DEV void clear(Sums& s) {
#pragma unroll
    for (int j = 0; j < 8; ++j) s.m[j] = s.v[j] = 0.f;
}
DEV void add(Sums& s, const uint4& M, const uint4& V, float f, float g) {
    const u32 w[4] = {M.x, M.y, M.z, M.w}, c[4] = {V.x, V.y, V.z, V.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        s.m[2 * j] += lower(w[j]) * f;
        s.m[2 * j + 1] += upper(w[j]) * f;
        s.v[2 * j] += wide(c[j] & 0xFFFFu) * g;
        s.v[2 * j + 1] += wide(c[j] >> 16) * g;
    }
}
DEV void add(Sums& s, const Sums& t) {
#pragma unroll
    for (int j = 0; j < 8; ++j) { s.m[j] += t.m[j]; s.v[j] += t.v[j]; }
}

extern "C" __global__ void fold_board(uint4* hi, uint4* lo, const uint4* mo, const uint4* ve, const int* last, float4* signal, float4* x, int done, HOW) {
    const How h = {b1, b2, b2k, noise, rate, root, eps};
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < TILES * ROWS * 4; i += gridDim.x * blockDim.x) {   // eight lanes of a row, in all blocks
        const int t = i / (ROWS * 4), row = i / 4 % ROWS, s = i & 3;
        if (!COUNTS && row < 128 && ((row & 63) < 8 || (row & 63) >= 56)) continue;   // no pawn ever stands there
        Sums men[PHASES];
#pragma unroll
        for (int k = 0; k < PHASES; ++k) clear(men[k]);
        float to[PHASES][8], d[8];   // how far the parts for a number of men and for all blocks go together, and those for a place of the king
        for (int p = 0; p < 32; ++p) {
            Sums here;
            clear(here);
#pragma unroll
            for (int k = 0; k < PHASES; ++k) {
                const int b = 32 * k + p, waits = done - last[b * ROWS + row];
                const size_t at = ((size_t)(b * TILES + t) * ROWS + row) * 4 + s;
                Sums one;
                clear(one);
                add(one, mo[at], ve[at], waits > 0 ? powf(h.b1, (float)waits) : 1.f, waits > 0 ? powf(h.b2, (float)waits) : 1.f);
                add(men[k], one);
                add(here, one);
            }
            if (KINGS) turned8(here.m, here.v, signal, x, EIGHT(MEN + ALL + p), h, d);
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) d[j] = 0.f;
        if (ALL) {
            Sums all;
            clear(all);
#pragma unroll
            for (int k = 0; k < PHASES; ++k) add(all, men[k]);
            turned8(all.m, all.v, signal, x, EIGHT(MEN), h, d);
        }
#pragma unroll
        for (int k = 0; k < PHASES; ++k) {
#pragma unroll
            for (int j = 0; j < 8; ++j) to[k][j] = 0.f;
            if (MEN) turned8(men[k].m, men[k].v, signal, x, EIGHT(k), h, to[k]);
#pragma unroll
            for (int j = 0; j < 8; ++j) to[k][j] += d[j];
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) d[j] = 0.f;
        for (int p = 0; p < 32; ++p) {
            if (KINGS) {   // the first moment stands nowhere, so it is added up once more
                float m[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) m[j] = 0.f;
#pragma unroll
                for (int k = 0; k < PHASES; ++k) {
                    const int b = 32 * k + p, waits = done - last[b * ROWS + row];
                    const uint4 M = mo[((size_t)(b * TILES + t) * ROWS + row) * 4 + s];
                    const u32 w[4] = {M.x, M.y, M.z, M.w};
                    const float f = waits > 0 ? powf(h.b1, (float)waits) : 1.f;
#pragma unroll
                    for (int j = 0; j < 4; ++j) { m[2 * j] += lower(w[j]) * f; m[2 * j + 1] += upper(w[j]) * f; }
                }
                const size_t at = EIGHT(MEN + ALL + p);
                const float4 y = x[at], z = x[at + 1];
                const float q[8] = {y.x, y.y, y.z, y.w, z.x, z.y, z.z, z.w};
#pragma unroll
                for (int j = 0; j < 8; ++j) d[j] = way(m[j], q[j], h);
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
                    split(moved(a, to[k][2 * j] + d[2 * j]), moved(b, to[k][2 * j + 1] + d[2 * j + 1]), hw[j], lw[j]);
                }
                hi[at] = H;
                lo[at] = L;
            }
        }
    }
}
#endif

#ifdef KIN
// The relation table, whose rows have up to KIN parts each: at [PLACES][KIN], the parts of the row at each place, -1 behind its last one. sum, square [.][256]: the sums of their rows' first and second
// moments, and then in sum the parts' steps. hi, lo, mo, ve [8][PLACES][16] words and eight [8][PLACES][8] as pairs.h has them. A warp has a row, a thread eight lanes of it
#define PLACES (NREL + 1)
#define LIMIT (127 << 20)   // as in pairs.h

extern "C" __global__ void gather(const uint4* mo, const uint4* ve, const int* at, float* sum, float* square) {
    const int lane = threadIdx.x & 31, t = lane >> 2, s = lane & 3, every = gridDim.x * (blockDim.x >> 5);
    for (int place = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); place < PLACES; place += every) {
        const int* const parts = at + (size_t)place * KIN;
        if (parts[0] < 0) continue;
        const size_t i = ((size_t)t * PLACES + place) * 4 + s;
        const uint4 V = ve[i], M = mo[i];
        if (!(V.x | V.y | V.z | V.w | M.x | M.y | M.z | M.w)) continue;   // nothing has ever taught these lanes. The square of a small gradient rounds to nought long before the gradient does
        const u32 w[4] = {M.x, M.y, M.z, M.w}, c[4] = {V.x, V.y, V.z, V.w};
        for (int k = 0; k < KIN && parts[k] >= 0; ++k) {
            const size_t to = (size_t)parts[k] * 256 + lane * 8;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                atomicAdd(sum + to + 2 * j, lower(w[j]));
                atomicAdd(sum + to + 2 * j + 1, upper(w[j]));
                atomicAdd(square + to + 2 * j, wide(c[j] & 0xFFFFu));
                atomicAdd(square + to + 2 * j + 1, wide(c[j] >> 16));
            }
        }
    }
}

extern "C" __global__ void turn_parts(float4* sum, const float4* square, float4* signal, float4* x, int n, HOW) {
    const How h = {b1, b2, b2k, noise, rate, root, eps};
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const float4 M = sum[i], V = square[i];
        float4 S = signal[i], X = x[i];
        const float m[4] = {M.x, M.y, M.z, M.w}, v[4] = {V.x, V.y, V.z, V.w};
        float d[4];
        turned4(m, v, S, X, h, d);
        sum[i] = make_float4(d[0], d[1], d[2], d[3]);
        signal[i] = S;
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
