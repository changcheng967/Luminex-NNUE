// The board table (96 blocks of 768 rows, 1,024 lanes) with the first and second layer around it, for one card of compute capability 7.5.
//
// A view has one row a man, about 20 of the 768 rows of its block, so the sums are taken row by row and never as a matrix product.
// What makes that fast is where the rows lie: a block's rows for 32 lanes in 16 bits are 48 KB, the shared memory of one
// multiprocessor. forward() goes through the 32 tiles of lanes and adds up every view's rows from there. backward() adds a view's
// gradient into its rows there too, and the multiprocessor that holds a tile's whole gradient updates the tile's weights at once,
// so the gradient never travels to the card's memory.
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
#define BW 16    // warps in a block of backward()
#endif
#ifndef WIN
#define WIN 16   // turns of BW groups before the 16-bit sums are moved into 32 bits: 4,096 views
#endif
#ifndef RT
#define RT 8     // tiles whose lanes the relation table shares, 32 lanes each
#endif
#define TILES 32
#define ROWS 768
#define BLOCKS 96
#define TWORDS (ROWS * 16)   // words of a tile
#ifndef RS
#define RS 96    // places for a view's relation rows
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

// One block of threads takes up to 2 FW groups of one table block through all lanes. A thread keeps 8 lanes of two views.
//   hi [96][32][768][16] words, rhi [rows][128] words, bias [32][16] words, ustart [97] units and bg [97] groups before each table block,
//   gmen, gkind: a group's most men and its kind (half * 8 + bucket), lists [SLOTS][16]: a view's rows as places in the tile, two a word,
//   rows, rcnt: its relation rows, w2f [16][32][32][8]: the second layer's weights as the tensor cores want them,
//   cc [32][SLOTS][32] bytes out, zs [SLOTS][16] out: a view's share of the second layer's sums, times 127 already taken out.
extern "C" __global__ __launch_bounds__(FW * 32) void forward(const uint4* hi, const uint4* rhi, const uint4* bias, const int* ustart, const int* bg, const int* gmen,
                                                              const int* gkind, const uint4* lists, const int4* rows, const int* rcnt, const uint4* w2f, uint2* cc, float2* zs) {
    int unit = blockIdx.x;
    if (unit >= ustart[BLOCKS]) return;
    int b = 0;
    for (int d = 64; d; d >>= 1)
        if (b + d < BLOCKS && ustart[b + d] <= unit) b += d;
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
            uint4 a0 = bias[t * 4 + s], a1 = a0;
            const uint4 *l0 = lists + v0 * 4, *l1 = lists + v1 * 4;
            for (int j = 0, n = (gmen[g] + 1) >> 1; j < n; j += 4) {
                uint4 o0 = l0[j >> 2], o1 = l1[j >> 2];
                add_rows(a0, tile, o0.x);
                add_rows(a1, tile, o1.x);
                if (j + 1 < n) { add_rows(a0, tile, o0.y); add_rows(a1, tile, o1.y); }
                if (j + 2 < n) { add_rows(a0, tile, o0.z); add_rows(a1, tile, o1.z); }
                if (j + 3 < n) { add_rows(a0, tile, o0.w); add_rows(a1, tile, o1.w); }
            }
            if (t < RT) {
                int c0 = rcnt[v0], c1 = rcnt[v1], c = imax(c0, c1);
                const uint4* tab = rhi + t * 4 + s;
                const int4 *r0 = rows + v0 * (RS / 4), *r1 = rows + v1 * (RS / 4);
                for (int j = 0; j < c; j += 4) {   // lists are filled up to whole fours with a row of zeros
                    if (j < c0) add_relations(a0, tab, r0[j >> 2]);
                    if (j < c1) add_relations(a1, tab, r1[j >> 2]);
                }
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

extern __shared__ u32 shared1[];

// One block of threads takes one table block's 32 lanes (unit = block * 32 + tile): all its views' gradients into the tile, then the tile's step.
//   lo, mo, ve, mx: the other parts of the table, laid out like hi. big: 32-bit sums for blocks with many views. gzh [SLOTS][16] half floats: the gradient
//   of the second layer's sums times a factor S, w2b [16][32][32][8]: its weights turned round, inv [1024]: 2 / (255 S unit), a lane's gradient in its units,
//   gain [1024]: a lane's unit. gx [RT][SLOTS][16] out: gradients for the relation table, plain pairs. dw2 [16][32][16][32] out, dbias [1024] out in units.
extern "C" __global__ __launch_bounds__(BW * 32) void backward(uint4* hi, uint4* lo, uint4* mo, uint4* ve, uint4* mx, int* big, const int* order, const int* bg, const int* gmen,
                                                               const int* gkind, const uint4* lists, const u8* cc, const u32* gzh, const uint4* w2b, const float* inv, const float* gain,
                                                               u32* gx, float* dw2, int* dbias, float rate, float b1, float b2, float eps, float root, int seed) {
    int unit = order[blockIdx.x], b = unit >> 5, t = unit & 31;
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, q = lane >> 2, s = lane & 3;
    uint4* sh4 = (uint4*)shared1;
    float* w2sum = (float*)(shared1 + TWORDS);
    for (int i = tid; i < (TWORDS + 4096) / 4; i += BW * 32) sh4[i] = make_uint4(0u, 0u, 0u, 0u);
    __syncthreads();
    int g0 = bg[b], g1 = bg[b + 1], turns = (g1 - g0 + BW - 1) / BW, kind = -1, moved = 0;
    int low_bucket = b < 32 ? 6 : b < 64 ? 3 : 0;   // the buckets that a phase can have: 6 and 7, 3 to 6, 0 to 2
    u32 r = mixed((u32)seed * 0x9E3779B1u + (u32)(unit * (BW * 32) + tid)) | 1u;
    float iv[8], d[16];
    u32 f0[4], f1[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        iv[2 * j] = inv[t * 32 + j * 8 + 2 * s];
        iv[2 * j + 1] = inv[t * 32 + j * 8 + 2 * s + 1];
        f0[j] = f1[j] = 0u;
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) d[j] = 0.f;
    const u8* cb = cc + (size_t)t * SLOTS * 32;
    const u16* gz2 = (const u16*)gzh;
    int* bigt = big + (size_t)unit * (TWORDS * 2);
    for (int i = 0; i <= turns; ++i) {
        if (i == turns || (i && i % WIN == 0)) {   // everybody meets here: sums on their way into 32 bits where more views follow
            __syncthreads();
            if (i < turns || moved) {
                for (int k = tid; k < TWORDS; k += BW * 32) {
                    u32 v = shared1[k];
                    int x = low(v), y = high(v);
                    if (moved) { x += bigt[2 * k]; y += bigt[2 * k + 1]; }
                    bigt[2 * k] = x;
                    bigt[2 * k + 1] = y;
                    shared1[k] = 0u;
                }
                moved = 1;
                __syncthreads();
            }
            if (i == turns) break;
        }
        int g = g0 + warp + i * BW;
        if (g >= g1) continue;
        int k1 = gkind[g];
        if (k1 != kind) {
            if (kind >= 0) {   // the second layer's gradient of the kind that ends here
                float* o = w2sum + ((kind >> 3) * 4 + (kind & 7) - low_bucket) * 512;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    atomicAdd(o + q * 32 + j * 8 + 2 * s, d[4 * j]);
                    atomicAdd(o + q * 32 + j * 8 + 2 * s + 1, d[4 * j + 1]);
                    if (q == 0) {
                        atomicAdd(o + 256 + j * 8 + 2 * s, d[4 * j + 2]);
                        atomicAdd(o + 256 + j * 8 + 2 * s + 1, d[4 * j + 3]);
                    }
                    d[4 * j] = d[4 * j + 1] = d[4 * j + 2] = d[4 * j + 3] = 0.f;
                }
            }
            kind = k1;
            const uint4* f = w2b + ((size_t)(kind * TILES + t) * 32 + lane) * 2;
            uint4 x = f[0], y = f[1];
            f0[0] = x.x; f0[1] = x.y; f0[2] = x.z; f0[3] = x.w;
            f1[0] = y.x; f1[1] = y.y; f1[2] = y.z; f1[3] = y.w;
        }
        size_t v0 = (size_t)g * 16 + q, v1 = v0 + 8;
        u32 a0 = gzh[v0 * 8 + s], a1 = gzh[v1 * 8 + s], a2 = gzh[v0 * 8 + 4 + s], a3 = gzh[v1 * 8 + 4 + s];
        u32 p0[4], p1[4];   // two views' gradients for four pairs of lanes
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float e0 = 0.f, e1 = 0.f, e2 = 0.f, e3 = 0.f;
            mma8(e0, e1, e2, e3, a0, a1, f0[j]);
            mma8(e0, e1, e2, e3, a2, a3, f1[j]);
            int at = 2 * (4 * j + s);
            u32 c0 = *(const u16*)(cb + v0 * 32 + at), c1 = *(const u16*)(cb + v1 * 32 + at);
            u32 r0 = next(r), r1 = next(r);
            int x0 = whole(e0 * slope_of(c0 & 255u) * iv[2 * j], r0 & 0xFFFFu), y0 = whole(e1 * slope_of(c0 >> 8) * iv[2 * j + 1], r0 >> 16);
            int x1 = whole(e2 * slope_of(c1 & 255u) * iv[2 * j], r1 & 0xFFFFu), y1 = whole(e3 * slope_of(c1 >> 8) * iv[2 * j + 1], r1 >> 16);
            p0[j] = word(x0, y0);
            p1[j] = word(x1, y1);
            if (t < RT) {
                u32* o = gx + (size_t)t * SLOTS * 16 + 4 * j + s;
                o[v0 * 16] = ((u32)x0 & 0xFFFFu) | (u32)y0 << 16;
                o[v1 * 16] = ((u32)x1 & 0xFFFFu) | (u32)y1 << 16;
            }
        }
        const uint4 *l0 = lists + v0 * 4, *l1 = lists + v1 * 4;
        for (int j = 0, n = (gmen[g] + 1) >> 1; j < n; j += 4) {
            uint4 o0 = l0[j >> 2], o1 = l1[j >> 2];
            u32 u0[4] = {o0.x, o0.y, o0.z, o0.w}, u1[4] = {o1.x, o1.y, o1.z, o1.w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (j + k >= n) break;
                u32 *x0 = shared1 + ((u0[k] & 0xFFFFu) >> 2) + s, *y0 = shared1 + (u0[k] >> 18) + s;
                u32 *x1 = shared1 + ((u1[k] & 0xFFFFu) >> 2) + s, *y1 = shared1 + (u1[k] >> 18) + s;
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    atomicAdd(x0 + 4 * l, p0[l]);
                    atomicAdd(y0 + 4 * l, p0[l]);
                    atomicAdd(x1 + 4 * l, p1[l]);
                    atomicAdd(y1 + 4 * l, p1[l]);
                }
            }
        }
#pragma unroll
        for (int v = 0; v < 2; ++v) {   // the second layer's weights: outputs times lanes over eight views at a time
            size_t x = (size_t)g * 16 + v * 8 + 2 * s, y = x + 1;
            u32 z0 = gz2[x * 16 + q] | (u32)gz2[y * 16 + q] << 16, z1 = q ? 0u : gz2[x * 16 + 8] | (u32)gz2[y * 16 + 8] << 16;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                u32 h = steps_of(cb[x * 32 + j * 8 + q]) | steps_of(cb[y * 32 + j * 8 + q]) << 16;
                mma8(d[4 * j], d[4 * j + 1], d[4 * j + 2], d[4 * j + 3], z0, z1, halves_of(h));
            }
        }
    }
    if (kind >= 0) {
        float* o = w2sum + ((kind >> 3) * 4 + (kind & 7) - low_bucket) * 512;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            atomicAdd(o + q * 32 + j * 8 + 2 * s, d[4 * j]);
            atomicAdd(o + q * 32 + j * 8 + 2 * s + 1, d[4 * j + 1]);
            if (q == 0) {
                atomicAdd(o + 256 + j * 8 + 2 * s, d[4 * j + 2]);
                atomicAdd(o + 256 + j * 8 + 2 * s + 1, d[4 * j + 3]);
            }
        }
    }
    __syncthreads();
    for (int k = 0; k < 8; ++k) {   // 512 sums a kind, lanes within outputs
        int ki = (k >> 2) * 8 + (k & 3) + low_bucket;
        for (int i = tid; i < 512; i += BW * 32) {
            float x = w2sum[k * 512 + i];
            if (x != 0.f) atomicAdd(dw2 + (size_t)(ki * TILES + t) * 512 + i, x);
        }
    }
    int kp = 31 - (b & 31), king = 640 + (kp >> 2) * 8 + 4 + (kp & 3);   // the view's own king stands on this one square of its block, so its row holds the sum over all views
    if (tid < 16) {
        int at = king * 16 + tid;
        u32 v = shared1[at];
        int x = moved ? bigt[2 * at] : low(v), y = moved ? bigt[2 * at + 1] : high(v);
        atomicAdd(dbias + t * 32 + 2 * tid, x);
        atomicAdd(dbias + t * 32 + 2 * tid + 1, y);
    }
    Adam A = {rate, b1, b2, eps, root};
    float ga[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) ga[j] = gain[t * 32 + s * 8 + j];
    size_t base = (size_t)unit * (TWORDS / 4);
    for (int i = tid; i < TWORDS / 4; i += BW * 32) {
        if (i < 4) continue;   // row 0 is nobody's
        uint4 G = sh4[i], H = hi[base + i], L = lo[base + i], M = mo[base + i], V = ve[base + i], X = mx[base + i], X0 = X;
        u32 *gw = &G.x, *hw = &H.x, *lw = &L.x, *mw = &M.x, *vw = &V.x, *xw = &X.x;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int x = low(gw[j]), y = high(gw[j]);
            if (moved) { x = bigt[2 * (4 * i + j)]; y = bigt[2 * (4 * i + j) + 1]; }
            int wa = (low(hw[j]) << 16) + low(lw[j]), wb = (high(hw[j]) << 16) + ((int)lw[j] >> 16);
            u32 ma = mw[j] & 0xFFFFu, mb = mw[j] >> 16, va = vw[j] & 0xFFFFu, vb = vw[j] >> 16, xa = xw[j] & 0xFFFFu, xb = xw[j] >> 16;
            wa = step(wa, ma, va, xa, (float)x * ga[2 * j], A, next(r));
            wb = step(wb, mb, vb, xb, (float)y * ga[2 * j + 1], A, next(r));
            split(wa, wb, hw[j], lw[j]);
            mw[j] = (ma & 0xFFFFu) | mb << 16;
            vw[j] = va | vb << 16;
            xw[j] = xa | xb << 16;
        }
        hi[base + i] = H;
        lo[base + i] = L;
        mo[base + i] = M;
        ve[base + i] = V;
        if ((X.x ^ X0.x) | (X.y ^ X0.y) | (X.z ^ X0.z) | (X.w ^ X0.w)) mx[base + i] = X;
    }
}
