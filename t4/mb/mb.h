// Micro measurements for one Tesla T4: they decide the shape of the trainer's own kernels. mb.py compiles this file once for every test (TEST is the test's number, 0 means all) and
// prints the table. Every kernel repeats its work reps times and writes its results out, so no compiler can leave the work away, and mb.py compares the results with a PyTorch reference.
// The first thread of a block reads the card's own cycle counter before and after the work and notes the multiprocessor it ran on.
// The way of measuring follows Jia, Maggioni, Smith and Scarpazza, "Dissecting the NVidia Turing T4 GPU via Microbenchmarking" (2019).
#ifndef TEST
#define TEST 0
#endif
#define ON(n) (TEST == 0 || TEST == n)
#define FN static __device__ __forceinline__
#define KERNEL(threads) extern "C" __global__ __launch_bounds__(threads) void
typedef unsigned long long u64;

FN void barrier() { asm volatile("bar.sync 0;" ::: "memory"); }
FN u64 cycles() { u64 c; asm volatile("mov.u64 %0, %%clock64;" : "=l"(c)::"memory"); return c; }
FN u64 start() { barrier(); return cycles(); }

FN void stop(u64 from, u64* clock)   // clock: three numbers a block
{
    barrier();
    const u64 to = cycles();
    if (threadIdx.x != 0) return;
    unsigned sm;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    clock += (u64)blockIdx.x * 3;
    clock[0] = from;
    clock[1] = to;
    clock[2] = sm;
}

enum { WORDS = 12288, ROWS = 20 };             // a tile is 768 rows of 16 words, a word two lanes of 16 bits. A view has 20 rows
extern __shared__ __align__(16) unsigned s[];  // the tile

#if ON(1)
// ---- 1. Rows read from shared memory and added up, the forward pass. A view's row is read by MANY threads with W words each.
template <int W> FN void add(unsigned (&a)[W], const char* p)
{
    if constexpr (W == 4) { const uint4 v = *(const uint4*)p; a[0] += v.x; a[1] += v.y; a[2] += v.z; a[3] += v.w; }
    else if constexpr (W == 2) { const uint2 v = *(const uint2*)p; a[0] += v.x; a[1] += v.y; }
    else a[0] += *(const unsigned*)p;
}

FN void fill(const unsigned* tile, int threads)
{
    for (int i = threadIdx.x; i < WORDS; i += threads) s[i] = tile[i];
}

template <int W> FN void give(const unsigned (&a)[W], unsigned* out, int threads)
{
#pragma unroll
    for (int i = 0; i < W; ++i) out[((u64)blockIdx.x * threads + threadIdx.x) * 4 + i] = a[i];
}

// The rows stand in registers: 20 of them in the first quarter of the tile, and each load is repeated in the other three quarters, which costs no instruction. After a round every row
// changes places with its mirror image in the quarter, so no compiler may keep the values of the round before. rows: [blocks][views][20].
template <int W, int MANY, int THREADS> FN void read_rows(const unsigned* tile, const int* rows, unsigned* out, u64* clock, int reps)
{
    enum { BYTES = W * MANY * 4, QUARTER = WORDS * 4 / 4, LAST = QUARTER / BYTES - 1 };   // bytes of a row and of a quarter of the tile, and the quarter's last row
    const int t = threadIdx.x, lane = t % MANY * W * 4;
    const int* mine = rows + ((u64)blockIdx.x * (THREADS / MANY) + t / MANY) * ROWS;
    fill(tile, THREADS);
    int at[ROWS];
#pragma unroll
    for (int j = 0; j < ROWS; ++j) at[j] = mine[j] * BYTES + lane;
    const int turned = LAST * BYTES + 2 * lane;
    unsigned a[W] = {};
    const u64 from = start();
    for (int r = 0; r < reps; ++r) {
#pragma unroll
        for (int j = 0; j < ROWS; ++j) {
#pragma unroll
            for (int k = 0; k < 4; ++k) add<W>(a, (const char*)s + at[j] + k * QUARTER);
            at[j] = turned - at[j];
        }
    }
    stop(from, clock);
    give<W>(a, out, THREADS);
}

// Rows of 64 bytes from a list in the first level cache: two byte offsets of 16 bits in a word, 12 words a view (the last two are empty). Every round a thread takes the list of the next view.
// lists: [blocks][views][12].
template <int W, int THREADS> FN void read_listed(const unsigned* tile, const unsigned* lists, unsigned* out, u64* clock, int reps)
{
    const int t = threadIdx.x, many = 16 / W, views = THREADS / many, view = t / many;
    const unsigned lane = t % many * W * 4;
    lists += (u64)blockIdx.x * views * 12;
    fill(tile, THREADS);
    unsigned a[W] = {};
    const u64 from = start();
    for (int r = 0; r < reps; ++r) {
        const unsigned* l = lists + ((view + r) & (views - 1)) * 12;
        const uint4 p = *(const uint4*)l, q = *(const uint4*)(l + 4);
        const uint2 e = *(const uint2*)(l + 8);
        const unsigned w[ROWS / 2] = {p.x, p.y, p.z, p.w, q.x, q.y, q.z, q.w, e.x, e.y};
#pragma unroll
        for (int j = 0; j < ROWS / 2; ++j) {
            add<W>(a, (const char*)s + ((w[j] & 0xffffu) | lane));
            add<W>(a, (const char*)s + ((w[j] >> 16) + lane));
        }
    }
    stop(from, clock);
    give<W>(a, out, THREADS);
}

#define READ(W, MANY, THREADS) \
    KERNEL(THREADS) read_##W##x##MANY##_##THREADS(const unsigned* tile, const int* rows, unsigned* out, u64* clock, int reps) { read_rows<W, MANY, THREADS>(tile, rows, out, clock, reps); }
#define LIST(W, THREADS) \
    KERNEL(THREADS) list_##W##_##THREADS(const unsigned* tile, const unsigned* lists, unsigned* out, u64* clock, int reps) { read_listed<W, THREADS>(tile, lists, out, clock, reps); }
#define READS(THREADS) READ(4, 4, THREADS) READ(2, 8, THREADS) READ(1, 16, THREADS) READ(4, 2, THREADS) LIST(4, THREADS) LIST(2, THREADS) LIST(1, THREADS)
READS(1024) READS(512)
#endif

#if ON(2)
// ---- 2. Rows of 16 words added into the tile, the backward pass. A word of a view is 1, 2, 3 or 4, so all sums are exact in every kind and nothing runs over.
// rows: [blocks][views][20], out: the tiles at the end.
enum { U32, U32_OLD, U64, F32, PLAIN, PLAIN128 };

template <int KIND, int W, int THREADS> FN void add_rows(const int* rows, unsigned* out, u64* clock, int reps)
{
    const int t = threadIdx.x, many = 16 / W, view = t / many, word = t % many * W;
    const int* mine = rows + ((u64)blockIdx.x * (THREADS / many) + view) * ROWS;
    for (int i = t; i < WORDS; i += THREADS) s[i] = 0;
    int at[ROWS];
#pragma unroll
    for (int j = 0; j < ROWS; ++j) at[j] = (mine[j] * 16 + word) * 4;
    unsigned g[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) g[i] = 1 + ((view + word + i) & 3);
    unsigned old = 0;
    const u64 from = start();
    for (int r = 0; r < reps; ++r) {
#pragma unroll
        for (int j = 0; j < ROWS; ++j) {
            char* p = (char*)s + at[j];
            if constexpr (KIND == U32) atomicAdd((unsigned*)p, g[0]);
            else if constexpr (KIND == U32_OLD) old |= atomicAdd((unsigned*)p, g[0]);
            else if constexpr (KIND == U64) atomicAdd((u64*)p, (u64)g[1] << 32 | g[0]);
            else if constexpr (KIND == F32) atomicAdd((float*)p, (float)g[0]);
            else if constexpr (KIND == PLAIN) *(unsigned*)p += g[0];
            else { uint4 v = *(uint4*)p; v.x += g[0]; v.y += g[1]; v.z += g[2]; v.w += g[3]; *(uint4*)p = v; }
        }
    }
    stop(from, clock);
    if (old >> 31) s[t] = 0;   // never, the sums stay far below. The compiler does not know that
    for (int i = t; i < WORDS; i += THREADS) out[(u64)blockIdx.x * WORDS + i] = s[i];
}

#define ADD(NAME, KIND, W, THREADS) KERNEL(THREADS) NAME##_##THREADS(const int* rows, unsigned* out, u64* clock, int reps) { add_rows<KIND, W, THREADS>(rows, out, clock, reps); }
#define ADDS(THREADS) \
    ADD(add_u32, U32, 1, THREADS) ADD(add_old, U32_OLD, 1, THREADS) ADD(add_u64, U64, 2, THREADS) ADD(add_f32, F32, 1, THREADS) ADD(add_plain, PLAIN, 1, THREADS) \
    ADD(add_plain128, PLAIN128, 4, THREADS)
ADDS(1024) ADDS(512)
#endif

#if ON(3) || ON(4)
// Random rows, the same for the threads that share a row: the seed's bits mixed as in the last step of MurmurHash3 (Austin Appleby), then a linear congruential generator with the constants
// of Numerical Recipes. Its factor (1664525) comes as an argument, else the compiler spells the product out in shifts. The upper bits choose the row.
FN unsigned seeded(unsigned x) { x ^= x >> 16; x *= 0x85ebca6bu; x ^= x >> 13; x *= 0xc2b2ae35u; return x ^ x >> 16; }
FN unsigned next(unsigned x, unsigned factor) { return x * factor + 1013904223u; }
FN unsigned below(unsigned x, unsigned n) { unsigned h; asm("mul.hi.u32 %0, %1, %2;" : "=r"(h) : "r"(x), "r"(n)); return h; }
#endif

#if ON(3)
// ---- 3. Random rows read from global memory by T threads with 16 bytes each: 4 threads for a row of 64 bytes, 32 for one of 512. count: rows of the working set, at most 1 GB in all.
template <int T> FN void read_global(const uint4* table, unsigned* out, u64* clock, int reps, unsigned count, unsigned factor)
{
    const unsigned t = threadIdx.x, group = blockIdx.x * (1024 / T) + t / T;
    const char* mine = (const char*)(table + t % T);
    unsigned x = seeded(group + 1), a[4] = {};
    const u64 from = start();
    for (int r = 0; r < reps; ++r) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            x = next(x, factor);
            const uint4 v = *(const uint4*)(mine + below(x, count) * (T * 16u));
            a[0] += v.x; a[1] += v.y; a[2] += v.z; a[3] += v.w;
        }
    }
    stop(from, clock);
#pragma unroll
    for (int i = 0; i < 4; ++i) out[((u64)blockIdx.x * 1024 + t) * 4 + i] = a[i];
}

KERNEL(1024) global_64(const uint4* table, unsigned* out, u64* clock, int reps, unsigned count, unsigned factor) { read_global<4>(table, out, clock, reps, count, factor); }
KERNEL(1024) global_512(const uint4* table, unsigned* out, u64* clock, int reps, unsigned count, unsigned factor) { read_global<32>(table, out, clock, reps, count, factor); }
#endif

#if ON(4)
// ---- 4. Random rows of 64 bytes added into global memory by T threads with one atomic add each.
template <class V, int T> FN void add_global(V* table, u64* clock, int reps, unsigned count, unsigned factor, V one)
{
    const unsigned t = threadIdx.x, group = blockIdx.x * (1024 / T) + t / T;
    char* mine = (char*)(table + t % T);
    unsigned x = seeded(group + 1);
    const u64 from = start();
    for (int r = 0; r < reps; ++r) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            x = next(x, factor);
            atomicAdd((V*)(mine + below(x, count) * 64u), one);
        }
    }
    stop(from, clock);
}

KERNEL(1024) global_add_u32(unsigned* table, u64* clock, int reps, unsigned count, unsigned factor) { add_global<unsigned, 16>(table, clock, reps, count, factor, 1u); }
KERNEL(1024) global_add_u64(u64* table, u64* clock, int reps, unsigned count, unsigned factor) { add_global<u64, 8>(table, clock, reps, count, factor, 0x100000001ull); }
KERNEL(1024) global_add_f32(float* table, u64* clock, int reps, unsigned count, unsigned factor) { add_global<float, 16>(table, clock, reps, count, factor, 1.0f); }
#endif

#if ON(5)
// ---- 5. The optimizer's traffic: a block takes one tile of 48 KB, reads its five arrays of int16 and writes four of them back. one is 1, so a value of the first array ends as itself plus x
// plus ROUNDS steps and one of the other three as itself plus ROUNDS steps. All of that is exact, and no compiler knows it.
FN float low(unsigned w) { return (float)(short)w; }
FN float high(unsigned w) { return (float)((int)w >> 16); }
FN unsigned both(float a, float b) { return ((unsigned)(int)a & 0xffffu) | (unsigned)(int)b << 16; }

template <int ROUNDS> FN void work(float& a, float& b, float& c, float& d, float x, float one, float step)
{
    a = fmaf(x, one, a);
#pragma unroll
    for (int i = 0; i < ROUNDS; ++i) { a = fmaf(a, one, step); b = fmaf(b, one, step); c = fmaf(c, one, step); d = fmaf(d, one, step); }
}

template <int ROUNDS> FN void two(unsigned& a, unsigned& b, unsigned& c, unsigned& d, unsigned x, float one, float step)   // the two weights of a word
{
    float a0 = low(a), b0 = low(b), c0 = low(c), d0 = low(d), a1 = high(a), b1 = high(b), c1 = high(c), d1 = high(d);
    work<ROUNDS>(a0, b0, c0, d0, low(x), one, step);
    work<ROUNDS>(a1, b1, c1, d1, high(x), one, step);
    a = both(a0, a1); b = both(b0, b1); c = both(c0, c1); d = both(d0, d1);
}

template <int ROUNDS, int THREADS> FN void update(uint4* a, uint4* b, uint4* c, uint4* d, const uint4* x, u64* clock, int tiles, float one, float step)
{
    const u64 tile = (u64)(blockIdx.x % (unsigned)tiles) * (WORDS / 4), from = start();
    for (int i = threadIdx.x; i < WORDS / 4; i += THREADS) {
        const u64 at = tile + i;
        uint4 A = a[at], B = b[at], C = c[at], D = d[at];
        const uint4 X = x[at];
        two<ROUNDS>(A.x, B.x, C.x, D.x, X.x, one, step);
        two<ROUNDS>(A.y, B.y, C.y, D.y, X.y, one, step);
        two<ROUNDS>(A.z, B.z, C.z, D.z, X.z, one, step);
        two<ROUNDS>(A.w, B.w, C.w, D.w, X.w, one, step);
        a[at] = A; b[at] = B; c[at] = C; d[at] = D;
    }
    stop(from, clock);
}

#define UPDATE(ROUNDS, THREADS)                                                                                                                                                \
    KERNEL(THREADS) update_##ROUNDS##_##THREADS(uint4* a, uint4* b, uint4* c, uint4* d, const uint4* x, u64* clock, int tiles, float one, float step)                          \
    {                                                                                                                                                                          \
        update<ROUNDS, THREADS>(a, b, c, d, x, clock, tiles, one, step);                                                                                                       \
    }
UPDATE(10, 512) UPDATE(10, 1024) UPDATE(0, 512)
#endif

#if ON(6)
// ---- 6. The tensor cores: 16 by 8 times 8 by 8 in half precision, added to fp32, all operands in registers. a holds two words a lane and b one, laid out as the PTX manual's section on the
// fragments of mma.m16n8k8 has it. Two products run side by side, each onto its own sum. out: [blocks][threads][2][4].
FN void product(float (&c)[4], unsigned a0, unsigned a1, unsigned b)
{
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(b));
}

template <int THREADS> FN void products(const unsigned* a, const unsigned* b, float* out, u64* clock, int reps)
{
    const int t = threadIdx.x, lane = t & 31;
    const unsigned a0 = a[2 * lane], a1 = a[2 * lane + 1], b0 = b[lane];
    float c[4] = {}, d[4] = {};
    const u64 from = start();
    for (int r = 0; r < reps; ++r) {
#pragma unroll
        for (int k = 0; k < 8; ++k) { product(c, a0, a1, b0); product(d, a0, a1, b0); }
    }
    stop(from, clock);
    out += ((u64)blockIdx.x * THREADS + t) * 8;
#pragma unroll
    for (int i = 0; i < 4; ++i) { out[i] = c[i]; out[4 + i] = d[i]; }
}

KERNEL(1024) mma_1024(const unsigned* a, const unsigned* b, float* out, u64* clock, int reps) { products<1024>(a, b, out, clock, reps); }
KERNEL(512) mma_512(const unsigned* a, const unsigned* b, float* out, u64* clock, int reps) { products<512>(a, b, out, clock, reps); }
#endif

#if ON(7)
// ---- 7. Conversions. After each one a single integer instruction makes the next input out of its result, and mb.py's reference does the same. The input keeps the form that its kind needs
// (a float between 1 and 2 for instance), because only lower bits of its mantissa change.
enum { FMA, INT_FLOAT, SHORT_FLOAT, FLOAT_INT, RINT, HALF_FLOAT, FLOAT_HALF, HAND_INT_FLOAT, HAND_FLOAT_INT, HAND_RINT };
FN unsigned bits(float f) { return __float_as_uint(f); }
FN float real(unsigned x) { return __uint_as_float(x); }

template <int KIND> FN unsigned after(unsigned x)
{
    const float big = 12582912.0f;   // 1.5 times 2 to the 23rd: adding it leaves the nearest whole number in the lower bits, a known trick
    float f = 0;
    if constexpr (KIND == FMA) { asm volatile("fma.rn.f32 %0, %1, %1, %1;" : "=f"(f) : "f"(real(x))); return x ^ (bits(f) & 0x7fffffu); }
    else if constexpr (KIND == INT_FLOAT) { asm volatile("cvt.rn.f32.s32 %0, %1;" : "=f"(f) : "r"(x)); return x + bits(f); }
    else if constexpr (KIND == SHORT_FLOAT) { asm volatile("cvt.rn.f32.s16 %0, %1;" : "=f"(f) : "h"((short)x)); return x + bits(f); }
    else if constexpr (KIND == FLOAT_INT) { int i; asm volatile("cvt.rni.s32.f32 %0, %1;" : "=r"(i) : "f"(real(x))); return x ^ ((unsigned)i & 0x3fffffu); }
    else if constexpr (KIND == RINT) { asm volatile("cvt.rni.f32.f32 %0, %1;" : "=f"(f) : "f"(real(x))); return x ^ (bits(f) & 0x3fffffu); }
    else if constexpr (KIND == HALF_FLOAT) { asm volatile("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"((unsigned short)(x >> 16))); return x ^ (bits(f) & 0x7f0000u); }
    else if constexpr (KIND == FLOAT_HALF) { unsigned short h; asm volatile("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(real(x))); return x ^ (h & 0x1fffu); }
    else if constexpr (KIND == HAND_INT_FLOAT) { asm volatile("sub.rn.f32 %0, %1, %2;" : "=f"(f) : "f"(real(x + 0x4b400000u)), "f"(big)); return x ^ (bits(f) & 0x3fffffu); }
    else if constexpr (KIND == HAND_FLOAT_INT) { asm volatile("add.rn.f32 %0, %1, %2;" : "=f"(f) : "f"(real(x)), "f"(big)); return x ^ ((bits(f) - 0x4b400000u) & 0x3fffffu); }
    else {
        asm volatile("add.rn.f32 %0, %1, %2;" : "=f"(f) : "f"(real(x)), "f"(big));
        asm volatile("sub.rn.f32 %0, %1, %2;" : "=f"(f) : "f"(f), "f"(big));
        return x ^ (bits(f) & 0x3fffffu);
    }
}

template <int KIND> FN void convert(const unsigned* in, unsigned* out, u64* clock, int reps)   // in and out: eight words a thread
{
    const u64 mine = ((u64)blockIdx.x * 1024 + threadIdx.x) * 8;
    unsigned x[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) x[i] = in[mine + i];
    const u64 from = start();
    for (int r = 0; r < reps; ++r) {
#pragma unroll
        for (int k = 0; k < 16; ++k) x[k & 7] = after<KIND>(x[k & 7]);
    }
    stop(from, clock);
#pragma unroll
    for (int i = 0; i < 8; ++i) out[mine + i] = x[i];
}

#define CONVERT(NAME, KIND) KERNEL(1024) cvt_##NAME(const unsigned* in, unsigned* out, u64* clock, int reps) { convert<KIND>(in, out, clock, reps); }
CONVERT(fma, FMA) CONVERT(int_float, INT_FLOAT) CONVERT(short_float, SHORT_FLOAT) CONVERT(float_int, FLOAT_INT) CONVERT(rint, RINT) CONVERT(half_float, HALF_FLOAT)
CONVERT(float_half, FLOAT_HALF) CONVERT(hand_int_float, HAND_INT_FLOAT) CONVERT(hand_float_int, HAND_FLOAT_INT) CONVERT(hand_rint, HAND_RINT)
#endif
