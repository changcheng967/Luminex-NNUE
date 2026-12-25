// The board table (96 blocks of 768 rows, 1,024 lanes) with the first and second layer around it, for one card of compute capability 7.5.
//
// A view has one row a man, about 20 of the 768 rows of its block, so the sums are taken row by row and never as a matrix product.
// What makes that fast is where the numbers lie. A block's rows for 32 lanes in 16 bits are 48 KB, the shared memory of one
// multiprocessor, and forward() adds up every view's rows from there, one tile of 32 lanes after the other. relations() does the same for
// the most used rows of the relation table. backward() turns the work round: 1,024 views' gradients for 16 lanes lie in shared memory, by_row() has
// sorted the views' rows so that each pair of threads sums an equal share of them in registers, and the multiprocessor that holds a tile's
// whole gradient updates the tile's weights at once, so the gradient never travels to the card's memory.
//
// Numbers. A weight is a 32-bit whole number, 2048 * 65536 steps to 1.0. Its upper half, rounded, is the engine's own int16 weight and all
// the forward pass reads. Two lanes share a word V = b * 65536 + a with a signed, so that sums of words are the two sums, exact as long
// as each fits in 16 bits, which is how the engine adds them. Gradients are whole numbers as well, in a unit of each lane's own,
// rounded up or down at random so that nothing is lost on average. Whole numbers give the same sum in any order.
// The second layer runs on the tensor cores in half precision with sums in full precision.
typedef unsigned long long u64;
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned char u8;
#define DEV static __device__ __forceinline__

#ifndef SLOTS
#error "SLOTS: places for views, 16 a group"
#endif
#ifndef FW
#define FW 32    // warps in a block of forward(), each of them takes two groups
#endif
#ifndef BW
#define BW 32    // warps in a block of backward()
#endif
#ifndef WIN
#define WIN 4    // chunks of 1,024 views before the 16-bit sums are moved into 32 bits
#endif
#define RT 8     // tiles whose lanes the relation table shares, 32 lanes each
#ifndef GT
#define GT RT    // tiles whose gradients backward() writes out, all 32 for a test
#endif
#define TILES 32
#define ROWS 768
#define BLOCKS 96
#define TWORDS (ROWS * 16)   // words of a tile
#define CHUNK 64             // groups that forward() and backward() take at a time, 1,024 views
#define WORKERS 512          // equal shares of a chunk's sorted rows
#define ENTRIES (CHUNK * 16 * 32)
#define KING_ROW(b) (640 + ((31 - ((b) & 31)) >> 2) * 8 + 4 + ((31 - ((b) & 31)) & 3))   // the view's own king stands on this one square of its block, in every view
#ifndef RS
#define RS 64    // places for a view's relation rows that are not among the most used
#endif
#ifndef RH
#define RH 64    // places for those that are
#endif

DEV int imin(int a, int b) { return a < b ? a : b; }
DEV int imax(int a, int b) { return a > b ? a : b; }

// d += a * b on the tensor cores: a has 16 rows (views) and 8 columns, b 8 rows and 8 columns. With q = lane / 4 and s = lane % 4 a thread holds
// of a the places (q, 2s), (q, 2s + 1) in a0 and (q + 8, the same) in a1, of b (2s, q), (2s + 1, q), of d (q, 2s), (q, 2s + 1), (q + 8, 2s), (q + 8, 2s + 1).
DEV void mma8(float& d0, float& d1, float& d2, float& d3, u32 a0, u32 a1, u32 b0) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3) : "r"(a0), "r"(a1), "r"(b0));
}

DEV u32 halves_of(u32 two) {   // two whole numbers of 0 to 1023 in 16 bits each as half floats: 1024 + n has n for its low bits
    u32 r;
    asm("add.f16x2 %0, %1, %2;" : "=r"(r) : "r"(two | 0x64006400u), "r"(0xE400E400u));
    return r;
}

DEV int low(u32 v) { return (int)(short)(u16)v; }                       // the two sums in a word
DEV int high(u32 v) { return (int)(v - (u32)low(v)) >> 16; }
DEV u32 word(int a, int b) { return ((u32)b << 16) + (u32)a; }

DEV u32 code(int x) {   // the activation's root in steps of 1/255: 0 for a lane that is off, 255 for one at its limit, both without a gradient
    int c = (x * 255 + 1024) >> 11;
    return (u32)imax(imin(c, 254 + (x >> 11)), imin(x, 1));
}

DEV u32 activate(u32 v, u32& c) {   // two lanes: the activations as whole numbers of 1/127, and their two bytes
    int a = imin(imax(low(v), 0), 2048), b = imin(imax(high(v), 0), 2048);
    c = code(a) | code(b) << 8;
    return (u32)((a * a * 127 + (1 << 21)) >> 22) | (u32)((b * b * 127 + (1 << 21)) >> 22) << 16;
}

DEV void add4(uint4& a, const uint4& x) { a.x += x.x; a.y += x.y; a.z += x.z; a.w += x.w; }

DEV int block_of(const int* ustart, int unit) {   // the table block that a chunk belongs to
    int b = 0;
    for (int d = 64; d; d >>= 1)
        if (b + d < BLOCKS && ustart[b + d] <= unit) b += d;
    return b;
}

DEV void add_rows(uint4& a, const char* tile, u32 o) {   // two rows, the places of both in one word
    uint4 x = *(const uint4*)(tile + (o & 0xFFFFu)), y = *(const uint4*)(tile + (o >> 16));
    a.x += x.x + y.x; a.y += x.y + y.y; a.z += x.z + y.z; a.w += x.w + y.w;
}

DEV void add_relations(uint4& a, const uint4* tab, const int4& r) {   // four rows of the relation table
    uint4 x = tab[(size_t)r.x * 32], y = tab[(size_t)r.y * 32], z = tab[(size_t)r.z * 32], w = tab[(size_t)r.w * 32];
    a.x += x.x + y.x; a.y += x.y + y.y; a.z += x.z + y.z; a.w += x.w + y.w;
    a.x += z.x + w.x; a.y += z.y + w.y; a.z += z.z + w.z; a.w += z.w + w.w;
}

extern __shared__ uint4 shared4[];

// The relation rows' sums of all views, a tile of 32 lanes after the other, so that the second level cache holds the tile's more used rows. The HOT most
// used ones come from shared memory. hot [768]: their numbers, place 0 is for "none". lists2 [SLOTS][RH / 2]: a view's hot rows as places in the tile, two a word, hcnt how
// many words, rows [SLOTS][RS] the others, filled up to whole fours with the row of zeros, rcnt how many. Out: xr [8][SLOTS][16] summable words.
extern "C" __global__ __launch_bounds__(FW * 32) void relations(const uint4* rhi, const int* hot, const int* groups, const uint4* lists2, const u8* hcnt, const int4* rows, const u8* rcnt, uint4* xr) {
    const int each = 256;   // groups a block takes
    int t = blockIdx.y, tid = threadIdx.x, lane = tid & 31, q = lane >> 2, s = lane & 3, n = groups[BLOCKS];
    if ((int)blockIdx.x * each >= n) return;
    for (int i = tid; i < ROWS * 4; i += FW * 32) shared4[i] = i < 4 ? make_uint4(0u, 0u, 0u, 0u) : rhi[(size_t)hot[i >> 2] * 32 + t * 4 + (i & 3)];
    __syncthreads();
    const char* tile = (const char*)(shared4 + s);
    const uint4* tab = rhi + t * 4 + s;
    for (int k = tid >> 5; k < each; k += FW) {
        int g = blockIdx.x * each + k;
        if (g >= n) break;
        size_t v0 = (size_t)g * 16 + q, v1 = v0 + 8;
        uint4 a0 = make_uint4(0u, 0u, 0u, 0u), a1 = a0;
        const uint4 *l0 = lists2 + v0 * (RH / 8), *l1 = lists2 + v1 * (RH / 8);
        const int4 *r0 = rows + v0 * (RS / 4), *r1 = rows + v1 * (RS / 4);
        int h0 = hcnt[v0], h1 = hcnt[v1], c0 = rcnt[v0], c1 = rcnt[v1];
        for (int j = 0, m = imax(h0, h1); j < m; j += 4) {
            if (j < h0) { uint4 o = l0[j >> 2]; add_rows(a0, tile, o.x); if (j + 1 < h0) add_rows(a0, tile, o.y); if (j + 2 < h0) add_rows(a0, tile, o.z); if (j + 3 < h0) add_rows(a0, tile, o.w); }
            if (j < h1) { uint4 o = l1[j >> 2]; add_rows(a1, tile, o.x); if (j + 1 < h1) add_rows(a1, tile, o.y); if (j + 2 < h1) add_rows(a1, tile, o.z); if (j + 3 < h1) add_rows(a1, tile, o.w); }
        }
        for (int j = 0, m = imax(c0, c1); j < m; j += 4) {
            if (j < c0) add_relations(a0, tab, r0[j >> 2]);
            if (j < c1) add_relations(a1, tab, r1[j >> 2]);
        }
        xr[((size_t)t * SLOTS + v0) * 4 + s] = a0;
        xr[((size_t)t * SLOTS + v1) * 4 + s] = a1;
    }
}

// One block of threads takes up to 2 FW groups of one table block through all lanes. A thread keeps 8 lanes of two views.
//   hi [96][32][768][16] words, bias [32][16] words, ustart [97] units and bg [97] groups before each table block,
//   gmen, gkind: a group's most men and its kind (half * 8 + bucket), lists [SLOTS][16]: a view's rows as places in the tile, two a word, without its king,
//   xr [8][SLOTS][16]: its relation rows' sums, w2f [16][32][32][8]: the second layer's weights as the tensor cores want them,
//   cc [32][SLOTS][32] bytes out, zs [SLOTS][16] out: a view's share of the second layer's sums, times 127 already taken out.
extern "C" __global__ __launch_bounds__(FW * 32) void forward(const uint4* hi, const uint4* xr, const uint4* bias, const int* ustart, const int* bg, const int* gmen,
                                                              const int* gkind, const uint4* lists, const uint4* w2f, uint2* cc, float2* zs) {
    int unit = blockIdx.x;
    if (unit >= ustart[BLOCKS]) return;
    int b = block_of(ustart, unit), king = KING_ROW(b) * 4;
    int tid = threadIdx.x, lane = tid & 31, q = lane >> 2, s = lane & 3;
    int first = bg[b] + (unit - ustart[b]) * (2 * FW) + (tid >> 5), end = bg[b + 1];
    float z[2][8];
#pragma unroll
    for (int k = 0; k < 2; ++k)
#pragma unroll
        for (int i = 0; i < 8; ++i) z[k][i] = 0.f;
    const char* tile = (const char*)(shared4 + s);
    for (int t = 0; t < TILES; ++t) {
        const uint4* src = hi + (size_t)(b * TILES + t) * (ROWS * 4);
        for (int i = tid; i < ROWS * 4; i += FW * 32) shared4[i] = src[i];
        if (tid < 4) shared4[tid] = make_uint4(0u, 0u, 0u, 0u);   // row 0, a pawn on the first rank, stands for "no man"
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            int g = first + k * FW;
            if (g >= end) continue;
            size_t v0 = (size_t)g * 16 + q, v1 = v0 + 8;
            uint4 a0 = bias[t * 4 + s];
            add4(a0, shared4[king + s]);
            uint4 a1 = a0;
            const uint4 *l0 = lists + v0 * 4, *l1 = lists + v1 * 4;
            for (int j = 0, n = gmen[g] >> 1; j < n; j += 4) {
                uint4 o0 = l0[j >> 2], o1 = l1[j >> 2];
                add_rows(a0, tile, o0.x);
                add_rows(a1, tile, o1.x);
                if (j + 1 < n) { add_rows(a0, tile, o0.y); add_rows(a1, tile, o1.y); }
                if (j + 2 < n) { add_rows(a0, tile, o0.z); add_rows(a1, tile, o1.z); }
                if (j + 3 < n) { add_rows(a0, tile, o0.w); add_rows(a1, tile, o1.w); }
            }
            if (t < RT) {
                add4(a0, xr[((size_t)t * SLOTS + v0) * 4 + s]);
                add4(a1, xr[((size_t)t * SLOTS + v1) * 4 + s]);
            }
            u32 h0[4], h1[4], c0[4], c1[4];
            h0[0] = activate(a0.x, c0[0]); h0[1] = activate(a0.y, c0[1]); h0[2] = activate(a0.z, c0[2]); h0[3] = activate(a0.w, c0[3]);
            h1[0] = activate(a1.x, c1[0]); h1[1] = activate(a1.y, c1[1]); h1[2] = activate(a1.z, c1[2]); h1[3] = activate(a1.w, c1[3]);
            uint2* out = cc + (size_t)t * SLOTS * 4 + s;
            out[v0 * 4] = make_uint2(c0[0] | c0[1] << 16, c0[2] | c0[3] << 16);
            out[v1 * 4] = make_uint2(c1[0] | c1[1] << 16, c1[2] | c1[3] << 16);
            const uint4* f = w2f + ((size_t)(gkind[g] * TILES + t) * 32 + lane) * 2;
            uint4 f0 = f[0], f1 = f[1];
            u32 w0[4] = {f0.x, f0.y, f0.z, f0.w}, w1[4] = {f1.x, f1.y, f1.z, f1.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                u32 x0 = halves_of(h0[j]), x1 = halves_of(h1[j]);
                mma8(z[k][0], z[k][1], z[k][2], z[k][3], x0, x1, w0[j]);
                mma8(z[k][4], z[k][5], z[k][6], z[k][7], x0, x1, w1[j]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        int g = first + k * FW;
        if (g >= end) continue;
        size_t v0 = (size_t)g * 16 + q, v1 = v0 + 8;
        const float u = 1.f / 127.f;
        zs[v0 * 8 + s] = make_float2(z[k][0] * u, z[k][1] * u);
        zs[v1 * 8 + s] = make_float2(z[k][2] * u, z[k][3] * u);
        zs[v0 * 8 + 4 + s] = make_float2(z[k][4] * u, z[k][5] * u);
        zs[v1 * 8 + 4 + s] = make_float2(z[k][6] * u, z[k][7] * u);
    }
}

DEV u32 next(u32& r) { r ^= r << 13; r ^= r >> 17; r ^= r << 5; return r; }   // Marsaglia's xorshift
DEV u32 mixed(u32 x) { x ^= x >> 16; x *= 0x7FEB352Du; x ^= x >> 15; x *= 0x846CA68Bu; return x ^ (x >> 16); }

DEV int whole(float v, u32 r16) {   // v rounded up or down at random (16 random bits), so that the mean is v
    float d = __uint_as_float(0x3F800000u | r16 << 7) - 1.5f;
    return __float_as_int(fminf(fmaxf(v, -2047.f), 2047.f) + d + 12582912.f) - 0x4B400000;   // the sum's low bits are the whole number
}

DEV float slope_of(u32 c) { return c == 255u ? 0.f : (float)(int)c; }   // the activation's derivative, in units that the lane's factor holds
DEV u32 steps_of(u32 c) { return (c * c * 127u + 32512u) / 65025u; }     // the activation in steps of 1/127 from its root's byte

// The moments in 16 bits, as in this trainer's older kernels: m is a float's upper half, v and its largest value are ten bits of mantissa and six of
// exponent (2^-63 to 2, 0 below), so the larger code is the larger value. All are rounded at random.
DEV float wide(u32 c) { return c ? __uint_as_float((c + 65536u) << 13) : 0.f; }

struct Adam { float rate, b1, b2, eps, root; };   // rate over the first moment's bias correction, root: 1 over the second one's square root

DEV int step(int w, u32& m16, u32& v16, u32& x16, float g, const Adam& A, u32 r) {   // one weight, its three codes in the low bits
    float m = __uint_as_float(m16 << 16), v = wide(v16), gg = g * g;
    m = fmaf(A.b1, m, fmaf(-A.b1, g, g));
    v = fmaf(A.b2, v, fmaf(-A.b2, gg, gg));
    int c = ((int)(__float_as_uint(v) + (r & 0x1FFFu)) >> 13) - 65536;
    v16 = (u32)imin(imax(c, 0), 65535);
    if (v16 > x16) x16 = v16;
    float d = m * A.rate / (sqrtf(wide(x16)) * A.root + A.eps);
    m16 = (__float_as_uint(m) + ((r >> 13) & 0xFFFFu)) >> 16;
    return w - (int)rintf(fminf(fmaxf(d * 134217728.f, -1.0e8f), 1.0e8f));
}

DEV void split(int wa, int wb, u32& hi, u32& lo) {   // two weights into the summable word of their upper halves and the plain pair of the rest
    int ha = (wa + 32768) >> 16, hb = (wb + 32768) >> 16;
    hi = word(ha, hb);
    lo = ((u32)(wa - (ha << 16)) & 0xFFFFu) | (u32)(wb - (hb << 16)) << 16;
}


extern __shared__ int counts[];

// Sorts the rows of a chunk of views (up to 1,024 of one table block) for backward(): which views use row 0, row 1 and so on. WORKERS pairs of threads take equal
// shares of that list, always a multiple of eight entries, whatever a row's length is. ent [chunks][ENTRIES]: a view's place in the chunk, with bit 14 where the
// worker has to put its sum away (a row or its share ends there) and bit 15 where other workers have parts of the same row. frow [chunks][WORKERS]: the row
// that a worker begins with, used [chunks][24]: the rows that have views, as bits, share [chunks][2]: a worker's entries, all entries.
extern "C" __global__ __launch_bounds__(1024) void by_row(const int* ustart, const int* bg, const u16* lists, u16* ent, u16* frow, u32* used, int* share) {
    int unit = blockIdx.x, tid = threadIdx.x;
    if (unit >= ustart[BLOCKS]) return;
    int b = block_of(ustart, unit), g0 = bg[b] + (unit - ustart[b]) * CHUNK, views = imin(bg[b + 1] - g0, CHUNK) * 16;
    int *many = counts, *from = counts + ROWS, *next = from + ROWS + 1;   // how often a row occurs, where its stretch begins, where its next entry goes
    if (tid < ROWS) many[tid] = 0;
    __syncthreads();
    const u16* l = lists + (size_t)(g0 * 16 + tid) * 32;
    if (tid < views)
        for (int j = 0; j < 32 && l[j]; ++j) atomicAdd(many + (l[j] >> 6), 1);
    __syncthreads();
    if (tid == 0) {
        int sum = 0;
        for (int r = 0; r < ROWS; ++r) { from[r] = next[r] = sum; sum += many[r]; }
        from[ROWS] = sum;
        int q = (sum + WORKERS - 1) / WORKERS;
        share[2 * unit] = (q + 7) & ~7;
        share[2 * unit + 1] = sum;
        many[0] = (q + 7) & ~7;   // row 0 is nobody's, its place serves to tell everybody
    }
    __syncthreads();
    int q = many[0], all = from[ROWS];
    u16* e = ent + (size_t)unit * ENTRIES;
    if (tid < views && all)
        for (int j = 0; j < 32 && l[j]; ++j) {
            int r = l[j] >> 6, at = atomicAdd(next + r, 1), first = from[r], last = from[r + 1] - 1;
            int ends = at == last || (at + 1) % q == 0, split = first / q != last / q;
            e[at] = (u16)(tid | (ends ? 0x4000 : 0) | (split ? 0x8000 : 0));
        }
    if (tid < WORKERS) {
        int at = tid * q, r = 0;
        for (int d = 512; d; d >>= 1)
            if (r + d < ROWS && from[r + d] <= at) r += d;   // the last row that begins at or before it, so one that is not empty
        frow[unit * WORKERS + tid] = (u16)r;
    }
    if (tid < 24) {
        u32 x = 0;
        for (int i = 0; i < 32; ++i) x |= (u32)(from[tid * 32 + i + 1] > from[tid * 32 + i]) << i;
        used[unit * 24 + tid] = x;
    }
}

// backward()'s shared memory: the chunk's gradients [1024][8] words, the tile's sums [768][8] words, the second layer's gradient [8 kinds][9][16], the king's row [16]
struct Room { u32 g[8192], sum[ROWS * 8]; float w2[8 * 144]; int king[16]; };
extern __shared__ Room room[];

DEV void put_w2(float* o, float* d, int q, int s) {   // one warp's share of a kind's gradient, 9 outputs by 16 lanes
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        atomicAdd(o + q * 16 + j * 8 + 2 * s, d[4 * j]);
        atomicAdd(o + q * 16 + j * 8 + 2 * s + 1, d[4 * j + 1]);
        if (q == 0) {
            atomicAdd(o + 128 + j * 8 + 2 * s, d[4 * j + 2]);
            atomicAdd(o + 128 + j * 8 + 2 * s + 1, d[4 * j + 3]);
        }
        d[4 * j] = d[4 * j + 1] = d[4 * j + 2] = d[4 * j + 3] = 0.f;
    }
}

DEV void put_sum(uint4* sum, uint4& a, int others) {   // a worker's part of a row, four words of it
    if (others) {
        atomicAdd(&sum->x, a.x); atomicAdd(&sum->y, a.y); atomicAdd(&sum->z, a.z); atomicAdd(&sum->w, a.w);
    } else {
        add4(*sum, a);
    }
    a = make_uint4(0u, 0u, 0u, 0u);
}

// One block of threads takes one table block's 16 lanes (unit = block * 64 + half tile): the views' gradients a chunk at a time, their sums over by_row()'s lists, and
// at the end the tile's step.
//   lo, mo, ve, mx: the other parts of the table, laid out like hi. big [96 * 64][768 * 16]: 32-bit sums for blocks with many views. gzh [SLOTS][16] half floats: the
//   gradient of the second layer's sums times a factor S, w2b [16][32][32][8]: its weights turned round, inv [1024]: 2 / (255 S unit), a lane's gradient in its units,
//   gain [1024]: a lane's unit. gx [GT][SLOTS][16] out: gradients for the relation table, plain pairs. dw2 [16][64][9][16] out, dbias [1024] out in units.
extern "C" __global__ __launch_bounds__(BW * 32) void backward(uint4* hi, uint4* lo, uint4* mo, uint4* ve, uint4* mx, int* big, const int* order, const int* ustart, const int* bg,
                                                               const int* gkind, const u16* ent, const u16* frow, const u32* used, const int* share, const u8* cc, const u32* gzh, const uint4* w2b,
                                                               const float* inv, const float* gain, u32* gx, float* dw2, int* dbias, float rate, float b1, float b2, float eps, float root, int seed) {
    int unit = order[blockIdx.x], b = unit >> 6, t = (unit >> 1) & 31, part = unit & 1;
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, q = lane >> 2, s = lane & 3;
    int first_lane = t * 32 + part * 16;
    for (int i = tid; i < (int)(sizeof(Room) / 16); i += BW * 32) ((uint4*)room)[i] = make_uint4(0u, 0u, 0u, 0u);
    __syncthreads();
    int low_bucket = b < 32 ? 6 : b < 64 ? 3 : 0;   // the buckets that a phase can have: 6 and 7, 3 to 6, 0 to 2
    int kind = -1, moved = 0, kings[4] = {0, 0, 0, 0};
    u32 r = mixed((u32)seed * 0x9E3779B1u + (u32)(unit * (BW * 32) + tid)) | 1u, f0[2] = {0u, 0u}, f1[2] = {0u, 0u};
    float iv[4], d[8];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        iv[2 * j] = inv[first_lane + j * 8 + 2 * s];
        iv[2 * j + 1] = inv[first_lane + j * 8 + 2 * s + 1];
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) d[j] = 0.f;
    const u8* cb = cc + (size_t)t * SLOTS * 32 + part * 16;
    const u16* gz2 = (const u16*)gzh;
    int* bigt = big + (size_t)unit * (ROWS * 16);
    for (int c = ustart[b], c1 = ustart[b + 1], c0 = c; c < c1; ++c) {
        if (c > c0 && (c - c0) % WIN == 0) {   // sums on their way into 32 bits, since more views follow
            for (int k = tid; k < ROWS * 8; k += BW * 32) {
                u32 v = room->sum[k];
                int x = low(v), y = high(v);
                if (moved) { x += bigt[2 * k]; y += bigt[2 * k + 1]; }
                bigt[2 * k] = x;
                bigt[2 * k + 1] = y;
                room->sum[k] = 0u;
            }
            moved = 1;
            __syncthreads();
        }
        int g0 = bg[b] + (c - c0) * CHUNK, n = imin(bg[b + 1] - g0, CHUNK);
        for (int i = warp; i < n; i += BW) {   // the views' gradients: 16 views and 16 lanes a warp, a thread has four lanes of two views
            int g = g0 + i, k1 = gkind[g];
            if (k1 != kind) {
                if (kind >= 0) put_w2(room->w2 + ((kind >> 3) * 4 + (kind & 7) - low_bucket) * 144, d, q, s);
                kind = k1;
                const uint4* f = w2b + ((size_t)(kind * TILES + t) * 32 + lane) * 2;
                uint4 x = f[0], y = f[1];
                f0[0] = part ? x.z : x.x; f0[1] = part ? x.w : x.y;
                f1[0] = part ? y.z : y.x; f1[1] = part ? y.w : y.y;
            }
            size_t v0 = (size_t)g * 16 + q, v1 = v0 + 8;
            u32 a0 = gzh[v0 * 8 + s], a1 = gzh[v1 * 8 + s], a2 = gzh[v0 * 8 + 4 + s], a3 = gzh[v1 * 8 + 4 + s];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                float e0 = 0.f, e1 = 0.f, e2 = 0.f, e3 = 0.f;
                mma8(e0, e1, e2, e3, a0, a1, f0[j]);
                mma8(e0, e1, e2, e3, a2, a3, f1[j]);
                int at = 2 * (4 * j + s);
                u32 c0 = *(const u16*)(cb + v0 * 32 + at), c1 = *(const u16*)(cb + v1 * 32 + at), r0 = next(r), r1 = next(r);
                int x0 = whole(e0 * slope_of(c0 & 255u) * iv[2 * j], r0 & 0xFFFFu), y0 = whole(e1 * slope_of(c0 >> 8) * iv[2 * j + 1], r0 >> 16);
                int x1 = whole(e2 * slope_of(c1 & 255u) * iv[2 * j], r1 & 0xFFFFu), y1 = whole(e3 * slope_of(c1 >> 8) * iv[2 * j + 1], r1 >> 16);
                kings[2 * j] += x0 + x1;
                kings[2 * j + 1] += y0 + y1;
                u32* o = room->g + (i * 16 + q) * 8 + 4 * j + s;
                o[0] = word(x0, y0);
                o[64] = word(x1, y1);
                if (t < GT) {
                    u32* w = gx + (size_t)t * SLOTS * 16 + part * 8 + 4 * j + s;
                    w[v0 * 16] = ((u32)x0 & 0xFFFFu) | (u32)y0 << 16;
                    w[v1 * 16] = ((u32)x1 & 0xFFFFu) | (u32)y1 << 16;
                }
            }
#pragma unroll
            for (int v = 0; v < 2; ++v) {   // the second layer's weights: outputs times lanes over eight views at a time
                size_t x = (size_t)g * 16 + v * 8 + 2 * s, y = x + 1;
                u32 z0 = gz2[x * 16 + q] | (u32)gz2[y * 16 + q] << 16, z1 = q ? 0u : gz2[x * 16 + 8] | (u32)gz2[y * 16 + 8] << 16;
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    u32 h = steps_of(cb[x * 32 + j * 8 + q]) | steps_of(cb[y * 32 + j * 8 + q]) << 16;
                    mma8(d[4 * j], d[4 * j + 1], d[4 * j + 2], d[4 * j + 3], z0, z1, halves_of(h));
                }
            }
        }
        __syncthreads();
        int each = share[2 * c], all = share[2 * c + 1];
        if (tid < 2 * WORKERS) {   // the rows' sums: a worker is two threads of eight lanes
            int at = (tid >> 1) * each, end = imin(at + each, all), row = frow[c * WORKERS + (tid >> 1)];
            const u32* bits = used + c * 24;
            const uint4* gs = (const uint4*)room->g + (tid & 1);
            uint4* sum = (uint4*)room->sum + (tid & 1);
            const uint2* e = (const uint2*)(ent + (size_t)c * ENTRIES);
            uint4 a = make_uint4(0u, 0u, 0u, 0u);
            for (; at < end; at += 4) {
                uint2 x = e[at >> 2];
                u32 v[4] = {x.x & 0xFFFFu, x.x >> 16, x.y & 0xFFFFu, x.y >> 16};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (at + j >= end) break;
                    add4(a, gs[(v[j] & 1023u) * 2]);
                    if (v[j] & 0x4000u) {
                        put_sum(sum + row * 2, a, v[j] & 0x8000u);
                        if (at + j + 1 < end) {   // the next row that has views
                            int w = (row + 1) >> 5;
                            u32 m = bits[w] & (0xFFFFFFFFu << ((row + 1) & 31));
                            while (!m) m = bits[++w];
                            row = w * 32 + __ffs((int)m) - 1;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    if (kind >= 0) put_w2(room->w2 + ((kind >> 3) * 4 + (kind & 7) - low_bucket) * 144, d, q, s);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        atomicAdd(room->king + j * 8 + 2 * s, kings[2 * j]);
        atomicAdd(room->king + j * 8 + 2 * s + 1, kings[2 * j + 1]);
    }
    __syncthreads();
    for (int i = tid; i < 8 * 144; i += BW * 32) {
        float x = room->w2[i];
        int k = i / 144;
        if (x != 0.f) atomicAdd(dw2 + (size_t)(((k >> 2) * 8 + (k & 3) + low_bucket) * 64 + 2 * t + part) * 144 + i - k * 144, x);
    }
    if (tid < 16) atomicAdd(dbias + first_lane + tid, room->king[tid]);   // the king's row is in every view, so its sum is the bias's as well
    Adam A = {rate, b1, b2, eps, root};
    size_t base = (size_t)(unit >> 1) * (TWORDS / 4) + part * 2;
    int king = KING_ROW(b);
    for (int i = tid; i < ROWS * 2; i += BW * 32) {   // eight weights: row i / 2, the first or second eight lanes
        int row = i >> 1, h = i & 1;
        if (row == 0) continue;   // nobody's
        size_t at = base + row * 4 + h;
        uint4 G = ((uint4*)room->sum)[i], H = hi[at], L = lo[at], M = mo[at], V = ve[at], X = mx[at], X0 = X;
        u32 *gw = &G.x, *hw = &H.x, *lw = &L.x, *mw = &M.x, *vw = &V.x, *xw = &X.x;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int x = low(gw[j]), y = high(gw[j]), at2 = 2 * (4 * i + j);
            if (moved) { x += bigt[at2]; y += bigt[at2 + 1]; }
            if (row == king) { x = room->king[h * 8 + 2 * j]; y = room->king[h * 8 + 2 * j + 1]; }
            int wa = (low(hw[j]) << 16) + low(lw[j]), wb = (high(hw[j]) << 16) + ((int)lw[j] >> 16);
            u32 ma = mw[j] & 0xFFFFu, mb = mw[j] >> 16, va = vw[j] & 0xFFFFu, vb = vw[j] >> 16, xa = xw[j] & 0xFFFFu, xb = xw[j] >> 16;
            const float* gn = gain + first_lane + h * 8 + 2 * j;
            wa = step(wa, ma, va, xa, (float)x * gn[0], A, next(r));
            wb = step(wb, mb, vb, xb, (float)y * gn[1], A, next(r));
            split(wa, wb, hw[j], lw[j]);
            mw[j] = (ma & 0xFFFFu) | mb << 16;
            vw[j] = va | vb << 16;
            xw[j] = xa | xb << 16;
        }
        hi[at] = H;
        lo[at] = L;
        mo[at] = M;
        ve[at] = V;
        if ((X.x ^ X0.x) | (X.y ^ X0.y) | (X.z ^ X0.z) | (X.w ^ X0.w)) mx[at] = X;
    }
}
