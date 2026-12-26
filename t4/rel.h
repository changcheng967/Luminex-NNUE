// The relation table's way back (121,724 rows of 256 lanes, 26 or 27 of them in a view), for one card of compute capability 7.5: from the
// gradients of the views' lane sums to the table after one step of AdamW with amsgrad.
//
// A step adds a view's 512 bytes to a row about 7 million times. Read use by use from the card's memory that would be 3.5 GB, so most sums are
// taken where the bytes are close at hand.
//
// Rows in frequent use are added up in shared memory by add_uses(). A block of threads has 32 lanes, a tile, of about a thousand rows there: the COMMON
// most used rows of all, which every block holds and to which it adds its share of the views, and OWN rows that no other block of the tile
// has, to which it adds all views. LISTS such sets of own rows are worked on side by side, all of them on one tile. So the
// tile's gradients come from the card's memory once and from the second level cache for everybody else, and the next tile follows.
// Rows in rare use, a few views in a batch, are added up by the optimizer itself in step_rows(), straight from the card's memory.
//
// Before anything is added the uses are sorted by row inside a window of views: 4,096 views for own rows and 256, whose tile fits into the first
// level cache, for common ones. One row and up to four of the window's views make a unit of 64 bits. A thread adds the four views' lanes in
// registers and touches shared memory once for all four. split_uses() and sort_uses() write the units once for all eight tiles.
//
// Shared memory has 32 banks of 4 bytes. The eight units that a warp works on at a time come from eight classes of rows, and where a word lies inside its
// row depends on the class, so that the 32 adds of a warp always meet 32 different banks.
//
// Numbers. Two lanes share a word. A plain pair has two int16, the lower lane in the lower half. A summable word is V = b * 65536 + a with a signed, so
// that a sum of words holds both sums as long as each fits in 16 bits. An add into shared memory gives back what stood there before. By that a
// thread sees when a sum leaves the middle half of what 16 bits can hold, empties the word and writes the sums down in its block's list
// of spills, which is added at the end. It also sees when a word has run over before somebody emptied it, and puts that right in the same
// list. So the sums are exact for all gradients up to 4,095 either way.
typedef unsigned long long u64;
typedef unsigned int u32;
typedef unsigned short u16;
#define DEV static __device__ __forceinline__

#ifndef SLOTS
#error "SLOTS: places for views, 16 a group"
#endif
#ifndef NREL
#define NREL 121724      // rows of the table. The row after them is all zeros in hi, fills up the lists and is never touched
#endif
#ifndef RS
#define RS 96            // places for a view's rows
#endif
#ifndef LISTS
#define LISTS 40         // sets of own rows, at most 60, one for each multiprocessor
#endif
#ifndef COMMON
#define COMMON 256       // rows that every set has
#endif
#ifndef OWN
#define OWN 760          // rows of one set alone
#endif
#ifndef AW
#define AW 32            // warps in a block of add_uses()
#endif
#ifndef GXWORDS
#define GXWORDS 0        // 1: the views' gradients come as summable words and not as plain pairs
#endif
#ifndef MASKED
#define MASKED 0         // 1: views that a unit does not have are loaded all the same and taken out by a mask, see piece()
#endif
#ifndef OWN_CAP
#define OWN_CAP 32768    // places for the uses of one set's own rows in one window
#endif
#ifndef UNIT_CAP
#define UNIT_CAP 32768   // places for the units of one set and class
#endif
#ifndef RARE_CAP
#define RARE_CAP 4194304 // places for the uses of rare rows
#endif
#ifndef SPILL_CAP
#define SPILL_CAP 4096   // places in a block's list of spills
#endif

#define LOCAL (COMMON + OWN)              // rows in a block's shared memory
#define WINDOWS ((SLOTS + 4095) / 4096)
#define PARTS ((SLOTS + 255) / 256)       // windows of the common rows
// the counters of a step, one after the other: uses of rare rows, units by set and class, uses by window and set, uses of common rows by their window
#define C_RARE 0
#define C_UNITS 1
#define C_OWN (C_UNITS + LISTS * 8)
#define C_COMMON (C_OWN + WINDOWS * LISTS)
// a row's code: its set * 1024 + its class * 128 + its number in the class, or one of these in place of a set
#define NOBODY 61                         // the row of zeros
#define EVERYBODY 62                      // a common row
#define RARE 63

static_assert(COMMON % 8 == 0 && OWN % 8 == 0 && LOCAL <= 1016 && LISTS <= 60, "sets of rows that do not fit");
static_assert(SLOTS <= 128 * 4096, "a unit has seven bits for its window");

DEV int imin(int a, int b) { return a < b ? a : b; }
DEV int imax(int a, int b) { return a > b ? a : b; }
DEV int low(u32 v) { return (int)(short)(u16)v; }                       // the two sums in a summable word
DEV int high(u32 v) { return (int)(v - (u32)low(v)) >> 16; }
DEV u32 word(int a, int b) { return ((u32)b << 16) + (u32)a; }

DEV u32 four(u32 a, u32 b, u32 c, u32 d) {   // four pairs of lanes added up as a summable word
#if GXWORDS
    return a + b + c + d;
#else
    return (a ^ 0x8000u) + (b ^ 0x8000u) + (c ^ 0x8000u) + (d ^ 0x8000u) - 0x20000u;   // turning the lower half's sign bit adds 32768 to a signed lane
#endif
}

// 16 bytes of a view if s is negative, else zeros. The load has its condition in the instruction. An if would end in branches that wait for one view's bytes before
// they ask for the next view's.
DEV uint4 piece(const uint4* p, int s) {
#if MASKED
    uint4 x = *p;
    const u32 m = (u32)(s >> 31);
    x.x &= m; x.y &= m; x.z &= m; x.w &= m;
#else
    uint4 x = make_uint4(0u, 0u, 0u, 0u);
    asm("{\n.reg .pred on;\nsetp.lt.s32 on, %5, 0;\n@on ld.global.v4.b32 {%0, %1, %2, %3}, [%4];\n}" : "+r"(x.x), "+r"(x.y), "+r"(x.z), "+r"(x.w) : "l"(p), "r"(s));
#endif
    return x;
}

DEV void codes_of(u32 (&k)[4], const int4& r, int left, const u16* code) {   // the codes of a list's next four rows, of which only the first `left` count
    k[0] = code[r.x];
    k[1] = code[left > 1 ? r.y : NREL];
    k[2] = code[left > 2 ? r.z : NREL];
    k[3] = code[left > 3 ? r.w : NREL];
}

// ---- the lists

// Every use of a row goes to one of three places. rel [SLOTS][RS] and cnt [SLOTS]: the slots' rows. code [NREL + 1]: see above.
//   own [WINDOWS][LISTS][OWN_CAP]: the uses of own rows, a word each: the view's place in its window and the row's class and number, shifted up by 12.
//   common [PARTS][256 * RS]: those of common rows. rare: pairs of row and slot. users [NREL + 1]: at row + 1 how many uses a rare row has.
//   count: the counters, all zero before. trouble [5]: how often a list was too short, here own and rare, and at last the number of spills. A thread takes a slot.
extern "C" __global__ __launch_bounds__(256, 4) void split_uses(const int4* rel, const int* cnt, const u16* code, u32* own, u32* common, uint2* rare, int* users, int* count,
                                                                int* trouble) {
    __shared__ int at[LISTS + 2];   // uses by set, of common rows, of rare rows, and later the next free places
    const int tid = threadIdx.x, slot = blockIdx.x * 256 + tid, window = slot >> 12;
    const int many = slot < SLOTS ? imin(cnt[slot], RS) : 0;
    const int4* r = rel + (size_t)slot * (RS / 4);
    if (tid < LISTS + 2) at[tid] = 0;
    __syncthreads();
    int c = 0, d = 0;
    for (int j = 0; j < many; j += 4) {
        u32 k[4];
        codes_of(k, r[j >> 2], many - j, code);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const u32 s = k[i] >> 10;
            if (s < LISTS) atomicAdd(&at[s], 1);
            c += s == EVERYBODY;
            d += s == RARE;
        }
    }
    c = atomicAdd(&at[LISTS], c);
    d = atomicAdd(&at[LISTS + 1], d);
    __syncthreads();
    if (tid < LISTS + 2) {
        const int n = at[tid];
        if (tid == LISTS) {
            count[C_COMMON + blockIdx.x] = n;
        } else if (n) {
            const int cap = tid < LISTS ? OWN_CAP : RARE_CAP, a = atomicAdd(&count[tid < LISTS ? C_OWN + window * LISTS + tid : C_RARE], n);
            if (a + n > cap) atomicAdd(&trouble[tid < LISTS ? 0 : 1], 1);
            at[tid] = a;
        }
    }
    __syncthreads();
    d += at[LISTS + 1];
    const u32 place = slot & 4095;
    u32* mine = common + (size_t)blockIdx.x * (256 * RS);
    for (int j = 0; j < many; j += 4) {
        const int4 x = r[j >> 2];
        const int rows[4] = {x.x, x.y, x.z, x.w};
        u32 k[4];
        codes_of(k, x, many - j, code);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const u32 s = k[i] >> 10, e = (k[i] & 1023u) << 12 | place;
            if (s < LISTS) {
                const int a = atomicAdd(&at[s], 1);
                if (a < OWN_CAP) own[(size_t)(window * LISTS + (int)s) * OWN_CAP + a] = e;
            } else if (s == EVERYBODY) {
                mine[c++] = e;
            } else if (s == RARE) {
                if (d < RARE_CAP) {
                    rare[d] = make_uint2((u32)rows[i], (u32)slot);
                    atomicAdd(&users[rows[i] + 1], 1);
                }
                ++d;
            }
        }
    }
}

// A unit: in its first word two places in the window (12 bits each), the row's number in its class (7) and a flag, in the second two more places, the window (7)
// and a flag. The first flag counts one and the second two of the uses after the first.
#define PIECE_UNITS 1408
#define PIECE_OWN (PIECE_UNITS * 4 - OWN * 3)         // so many uses never need more units: a row leaves three places empty at most
#define PIECE_COMMON (PIECE_UNITS * 4 - COMMON * 3)
static_assert(PIECE_OWN > 0 && PIECE_COMMON > 0, "a piece without uses");

// A block takes the uses of one window that go to one set, a piece of them at a time, sorts them by row and writes them out as units, each class of rows to its own list:
// units [LISTS][8][UNIT_CAP + AW]. Blocks go by window, LISTS of them with own rows and then 16 with common ones, so the lists run through the views about in order.
extern "C" __global__ __launch_bounds__(256, 4) void sort_uses(const u32* own, const u32* common, uint2* units, int* count, int* trouble) {
    __shared__ uint2 unit[PIECE_UNITS];
    __shared__ int at[1024], total[8];   // by row, class after class, and by class. A warp looks after a class
    const int tid = threadIdx.x, lane = tid & 31, cls = tid >> 5, window = blockIdx.x / (LISTS + 16), k = blockIdx.x % (LISTS + 16);
    int list = k, n, piece = PIECE_OWN;
    const u32* from;
    if (k < LISTS) {
        n = imin(count[C_OWN + window * LISTS + k], OWN_CAP);
        from = own + (size_t)(window * LISTS + k) * OWN_CAP;
    } else {
        const int part = window * 16 + k - LISTS;
        if (part >= PARTS) return;
        n = count[C_COMMON + part];
        list = part % LISTS;   // the sets take turns with the common rows' windows
        from = common + (size_t)part * (256 * RS);
        piece = PIECE_COMMON;
    }
    for (int done = 0; done < n; done += piece) {
        const int m = imin(n - done, piece);
        const uint4* e = (const uint4*)(from + done);   // four uses at a time, a piece is a multiple of eight
        for (int i = tid; i < PIECE_UNITS; i += 256) unit[i] = make_uint2(0u, 0u);
        for (int i = tid; i < 1024; i += 256) at[i] = 0;
        __syncthreads();
        for (int i = tid; i * 4 < m; i += 256) {
            const uint4 x = e[i];
            const u32 v[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
            for (int j = 0; j < 4; ++j)
                if (i * 4 + j < m) atomicAdd(&at[v[j] >> 12], 1);
        }
        __syncthreads();
        // where each row's units begin: a sum over the rows before it, first in the warp, then over the classes
        int c[4], s = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            c[j] = at[tid * 4 + j];
            s += (c[j] + 3) >> 2;
        }
        int u = s;
#pragma unroll
        for (int d = 1; d < 32; d *= 2) {
            const int x = __shfl_sync(0xFFFFFFFFu, u, (lane - d) & 31);
            if (lane >= d) u += x;
        }
        if (lane == 31) total[cls] = u;
        __syncthreads();
        const int here = total[cls];
        int base = 0;
        for (int j = 0; j < cls; ++j) base += total[j];
        u += base - s;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (!c[j]) continue;
            const int last = u + ((c[j] + 3) >> 2) - 1, more = (c[j] - 1) & 3;
            if (!(more & 1)) unit[last].x = 1u << 31;   // units are full unless told: the first use adds both flags, and a flag added twice is gone
            if (!(more & 2)) unit[last].y = 1u << 31;
            at[tid * 4 + j] = u * 4;
            u = last + 1;
        }
        __syncthreads();
        for (int i = tid; i * 4 < m; i += 256) {
            const uint4 x = e[i];
            const u32 v[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (i * 4 + j >= m) break;
                const u32 row = v[j] >> 12, place = v[j] & 4095u;
                const int a = atomicAdd(&at[row], 1), p = a & 3;
                uint2* t = &unit[a >> 2];
                if (p < 2) atomicAdd(&t->x, p ? place << 12 : place | (row & 127u) << 24 | 1u << 31);
                else atomicAdd(&t->y, p == 3 ? place << 12 : place);
                if (p == 0) atomicAdd(&t->y, (u32)window << 24 | 1u << 31);
            }
        }
        __syncthreads();
        int a = 0;
        if (lane == 0) a = atomicAdd(&count[C_UNITS + list * 8 + cls], here);
        a = __shfl_sync(0xFFFFFFFFu, a, 0);
        if (a + here <= UNIT_CAP) {
            uint2* out = units + (size_t)(list * 8 + cls) * (UNIT_CAP + AW) + a;
            for (int i = lane; i < here; i += 32) out[i] = unit[base + i];
        } else if (lane == 0) {
            atomicAdd(&trouble[2], 1);
        }
        __syncthreads();
    }
}

// The slots of the rare rows, row after row: row r's stand in ent from start[r] up to start[r + 1]. users is zero again afterwards.
extern "C" __global__ __launch_bounds__(256, 4) void place_uses(const uint2* rare, int* users, const int* start, int* ent, const int* count) {
    const int n = imin(count[C_RARE], RARE_CAP), step = gridDim.x * 256;
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += step) {
        const uint2 e = rare[i];
        const int left = atomicAdd(&users[e.x + 1], -1);
        ent[start[e.x] + left - 1] = (int)e.y;
    }
}

// ---- the sums of the rows in frequent use

extern __shared__ u32 room[];   // LOCAL rows of 16 words, then the length of the block's list of spills

DEV u32 emptied(u32* p) {
#ifdef __clang__
    return __atomic_exchange_n(p, 0u, __ATOMIC_RELAXED);   // for check.sh alone
#else
    return atomicExch(p, 0u);
#endif
}

// A word whose sums have grown large after v was added to `before`: what it should hold less what it does (it may have run over) and what is in it when it is emptied go to the list
DEV void take_out(int place, u32 before, u32 v, int4* spill, int* trouble) {
    const u32 now = before + v;
    int a = low(before) + low(v) - low(now), b = high(before) + high(v) - high(now);
    const u32 out = emptied(&room[place]);
    a += low(out);
    b += high(out);
    const u32 k = atomicAdd(&room[LOCAL * 16], 1u);
    if (k < SPILL_CAP) spill[k] = make_int4(place, a, b, 0);
    else if (k == SPILL_CAP) atomicAdd(&trouble[3], 1);
}

// One block takes one tile (32 lanes) of one set of rows, blocks go tile by tile. gx [8][SLOTS][16]: the views' gradients. sums [COMMON + LISTS * OWN][256] out:
// the common rows first, zero before, then set after set. spill [8 * LISTS][SPILL_CAP]. Four threads work on a unit, 8 lanes each.
extern "C" __global__ __launch_bounds__(AW * 32) void add_uses(const uint4* gx, const uint2* units, const int* count, int* sums, int4* spill, int* trouble) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, cls = lane >> 2, s = lane & 3, turn = cls >> 1;
    const int list = blockIdx.x % LISTS, tile = blockIdx.x / LISTS;
    uint4* clear = (uint4*)room;
    for (int i = tid; i < LOCAL * 4 + 1; i += AW * 32) clear[i] = make_uint4(0u, 0u, 0u, 0u);
    __syncthreads();
    spill += (size_t)blockIdx.x * SPILL_CAP;
    const uint4* g = gx + (size_t)tile * (SLOTS * 4) + s;
    const uint2* u = units + (size_t)(list * 8 + cls) * (UNIT_CAP + AW);
    const int n = imin(count[C_UNITS + list * 8 + cls], UNIT_CAP);
    // the thread's four words of the class's first row, in the class's own order. The next row of the class is 128 words further
    const int w0 = cls * 16 + s * 4 + turn, w1 = cls * 16 + s * 4 + (turn ^ 1), w2 = cls * 16 + s * 4 + (turn ^ 2), w3 = cls * 16 + s * 4 + (turn ^ 3);
    uint2 next = u[warp];
    for (int i = warp; i < n; i += AW) {
        const uint2 e = next;
        next = u[i + AW];   // on its way while this unit is worked on. The list has spare places at its end
        const u32 w = (e.y >> 10) & (127u << 14);   // the window's first slot, four pieces of 16 bytes a slot
        const uint4 a = g[w | (e.x << 2 & 0x3FFCu)], b = piece(g + (w | (e.x >> 10 & 0x3FFCu)), (int)(e.x | e.y)), c = piece(g + (w | (e.y << 2 & 0x3FFCu)), (int)e.y),
                    d = piece(g + (w | (e.y >> 10 & 0x3FFCu)), (int)(e.x & e.y));
        const u32 v0 = four(a.x, b.x, c.x, d.x), v1 = four(a.y, b.y, c.y, d.y), v2 = four(a.z, b.z, c.z, d.z), v3 = four(a.w, b.w, c.w, d.w);
        const int q = (int)(e.x >> 17 & (127u << 7));
        const u32 o0 = atomicAdd(&room[q + w0], v0), o1 = atomicAdd(&room[q + w1], v1), o2 = atomicAdd(&room[q + w2], v2), o3 = atomicAdd(&room[q + w3], v3);
        // a sum of 16384 and more either way sets one of the two bits
        const u32 f0 = o0 + v0 + 0x40004000u, f1 = o1 + v1 + 0x40004000u, f2 = o2 + v2 + 0x40004000u, f3 = o3 + v3 + 0x40004000u, far = 0x80008000u;
        if ((f0 | f1 | f2 | f3) & far) {
            if (f0 & far) take_out(q + w0, o0, v0, spill, trouble);
            if (f1 & far) take_out(q + w1, o1, v1, spill, trouble);
            if (f2 & far) take_out(q + w2, o2, v2, spill, trouble);
            if (f3 & far) take_out(q + w3, o3, v3, spill, trouble);
        }
    }
    __syncthreads();
    const int kept = imin((int)room[LOCAL * 16], SPILL_CAP), half = lane >> 1;
    if (kept && tid == 0) atomicAdd(&trouble[4], kept);
    for (int r = warp; r < LOCAL; r += AW) {   // a warp writes a row's 32 lanes
        const u32 v = room[r * 16 + (half ^ ((r & 7) >> 1))];
        const int x = lane & 1 ? high(v) : low(v);
        int* out = sums + (size_t)(r < COMMON ? r : r + list * OWN) * 256 + tile * 32 + lane;
        if (r >= COMMON) *out = x;
        else if (x) atomicAdd(out, x);
    }
    if (kept) {
        __syncthreads();
        for (int i = tid; i < kept; i += AW * 32) {
            const int4 e = spill[i];
            const int r = e.x >> 4;
            int* out = sums + (size_t)(r < COMMON ? r : r + list * OWN) * 256 + tile * 32 + ((e.x & 15) ^ ((r & 7) >> 1)) * 2;
            atomicAdd(out, e.y);
            atomicAdd(out + 1, e.z);
        }
    }
}

// ---- the optimizer

// The moments in 16 bits, as in this trainer's older kernels: m is a float's upper half, v and its largest value are ten bits of mantissa and six of
// exponent (2^-63 to 2, 0 below), so the larger code is the larger value. Both are rounded at random by what the cut off bits are worth, with a hash
// of the weight's place and the step, so that the averages stay true.
DEV float wide(u32 c) { return c ? __uint_as_float((c + 65536u) << 13) : 0.f; }
DEV u32 dice(u32 x) { x *= 0x1E3779B1u; return (x ^ (x >> 15)) * 0x05EBCA77u; }
DEV u32 packed_m(float m, u32 h) { return (__float_as_uint(m) + (h >> 14 & 0xFFFFu)) >> 16; }
DEV u32 packed_v(float v, u32 h) { return (u32)imin(imax(((int)(__float_as_uint(v) + (h >> 3 & 0x1FFFu)) >> 13) - 65536, 0), 65535); }

DEV int nearest(float x) { int i; asm("cvt.rni.s32.f32 %0, %1;" : "=r"(i) : "f"(x)); return i; }

#define LIMIT (127 << 20)   // 127 / 128 in steps of 2^-27, the engine's int8 range
DEV int moved(int w, float d) {   // the weight less d, inside its limits
    return imin(imax(w - nearest(fminf(fmaxf(d * 134217728.f, -2.6e8f), 2.6e8f)), -LIMIT), LIMIT);
}

struct Adam { float rate, b1, b2, eps, root; };   // rate over the first moment's bias correction, root: 1 over the second one's square root

DEV int step(int w, u32& mc, u32& vc, u32& xc, float g, const Adam& A, u32 h) {   // one weight and its three codes
    const float gg = g * g, m = fmaf(A.b1, __uint_as_float(mc << 16), fmaf(-A.b1, g, g)), v = fmaf(A.b2, wide(vc), fmaf(-A.b2, gg, gg));
    vc = packed_v(v, h);
    if (vc > xc) xc = vc;
    mc = packed_m(m, h);
    return moved(w, m * A.rate / (sqrtf(wide(xc)) * A.root + A.eps));
}

struct Pair {   // two lanes: the weights and the codes of their moments
    int wa, wb;
    u32 ma, mb, va, vb, xa, xb;
};

DEV Pair pair_of(u32 hi, u32 lo, u32 m, u32 v, u32 x) {
    Pair p = {low(hi) * 65536 + low(lo), high(hi) * 65536 + ((int)lo >> 16), m & 0xFFFFu, m >> 16, v & 0xFFFFu, v >> 16, x & 0xFFFFu, x >> 16};
    return p;
}

DEV void parts_of(int wa, int wb, u32& hi, u32& lo) {   // the summable word of the weights' rounded upper halves and the plain pair of the rest
    const int a = (wa + 32768) >> 16, b = (wb + 32768) >> 16;
    hi = word(a, b);
    lo = ((u32)(wa - a * 65536) & 0xFFFFu) | (u32)(wb - b * 65536) << 16;
}

// Every row's step. hi [NREL + 1][128] summable words, lo, mo, ve and mx [NREL][128] plain pairs. A warp takes a row, a thread 8 lanes of it. The row's gradient is in sums or, for a
// rare row, still to be added up from its views in gx. gain [256]: what one step of a lane's gradient is worth. lazy: rows without a user are left as they
// are, last [NREL] says since when, and catch_up() makes up for the steps they missed before they are used again. now: this step's number.
extern "C" __global__ __launch_bounds__(256, 4) void step_rows(uint4* hi, uint4* lo, uint4* mo, uint4* ve, uint4* mx, int* last, const int4* sums, const u16* code,
                                                               const int* start, const int* ent, const uint4* gx, const float4* gain, float rate, float b1, float b2,
                                                               float eps, float root, int seed, int now, int lazy) {
    const int lane = threadIdx.x & 31, warps = gridDim.x * 8;
    const uint4* g = gx + (size_t)(lane >> 2) * (SLOTS * 4) + (lane & 3);
    const float4 ga = gain[lane * 2], gb = gain[lane * 2 + 1];
    const Adam A = {rate, b1, b2, eps, root};
    for (int row = blockIdx.x * 8 + (threadIdx.x >> 5); row < NREL; row += warps) {
        const u32 k = code[row], set = k >> 10;
        int from = 0, to = 0;
        if (set == RARE) {
            from = start[row];
            to = start[row + 1];
            if (lazy && from == to) continue;
        }
        if (lazy && lane == 0) last[row] = now;
        const size_t at = (size_t)row * 32 + lane;
        uint4 H = hi[at], L = lo[at], M = mo[at], V = ve[at], X = mx[at];
        int4 s = make_int4(0, 0, 0, 0), t = s;   // the row's gradient in the thread's lanes 0 to 3 and 4 to 7
        if (set != RARE) {
            const int r = (int)(k & 127u) * 8 + (int)(k >> 7 & 7u) + (set == EVERYBODY ? 0 : (int)set * OWN);
            const int4* p = sums + (size_t)r * 64 + lane * 2;
            s = p[0];
            t = p[1];
        }
        for (; from < to; from += 4) {
            const int i0 = ent[from], i1 = ent[from + 1 < to ? from + 1 : from], i2 = ent[from + 2 < to ? from + 2 : from], i3 = ent[from + 3 < to ? from + 3 : from];
            const uint4 a = g[(size_t)i0 * 4], b = piece(g + (size_t)i1 * 4, from + 1 - to), c = piece(g + (size_t)i2 * 4, from + 2 - to), d = piece(g + (size_t)i3 * 4, from + 3 - to);
            const u32 v0 = four(a.x, b.x, c.x, d.x), v1 = four(a.y, b.y, c.y, d.y), v2 = four(a.z, b.z, c.z, d.z), v3 = four(a.w, b.w, c.w, d.w);
            s.x += low(v0); s.y += high(v0); s.z += low(v1); s.w += high(v1);
            t.x += low(v2); t.y += high(v2); t.z += low(v3); t.w += high(v3);
        }
        const float e[8] = {(float)s.x * ga.x, (float)s.y * ga.y, (float)s.z * ga.z, (float)s.w * ga.w, (float)t.x * gb.x, (float)t.y * gb.y, (float)t.z * gb.z, (float)t.w * gb.w};
        u32 h[4] = {H.x, H.y, H.z, H.w}, l[4] = {L.x, L.y, L.z, L.w}, m[4] = {M.x, M.y, M.z, M.w}, v[4] = {V.x, V.y, V.z, V.w}, x[4] = {X.x, X.y, X.z, X.w};
        const u32 place = (u32)row * 256u + (u32)lane * 8u + (u32)seed;
        u32 other = 0u, grown = 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            Pair p = pair_of(h[j], l[j], m[j], v[j], x[j]);
            const u32 h0 = h[j], x0 = x[j];
            p.wa = step(p.wa, p.ma, p.va, p.xa, e[2 * j], A, dice(place + 2 * j));
            p.wb = step(p.wb, p.mb, p.vb, p.xb, e[2 * j + 1], A, dice(place + 2 * j + 1));
            parts_of(p.wa, p.wb, h[j], l[j]);
            m[j] = p.ma | p.mb << 16;
            v[j] = p.va | p.vb << 16;
            x[j] = p.xa | p.xb << 16;
            other |= h[j] ^ h0;
            grown |= x[j] ^ x0;
        }
        if (other) hi[at] = make_uint4(h[0], h[1], h[2], h[3]);
        lo[at] = make_uint4(l[0], l[1], l[2], l[3]);
        mo[at] = make_uint4(m[0], m[1], m[2], m[3]);
        ve[at] = make_uint4(v[0], v[1], v[2], v[3]);
        if (grown) mx[at] = make_uint4(x[0], x[1], x[2], x[3]);
    }
}

// What k steps without a gradient do to a weight, k up to 128. The first moment falls by b1 a step and the largest second one stays, so the weight moves by m times
// move[k] over (the root of the largest second moment + ground[k]). move[k] is the sum over these steps of rate / root times b1 to the power of 1, 2 up to k,
// ground[k] the mean of eps / root with the same weights. m, v: what is left of the moments.
struct Missed { float move[129], ground[129], m[129], v[129]; };

// The rows that this batch uses and that missed steps are brought to the state after step now, before the forward pass reads them, and so is one row in 128 by turns, or all.
extern "C" __global__ __launch_bounds__(256, 4) void catch_up(uint4* hi, uint4* lo, uint4* mo, uint4* ve, const uint4* mx, int* last, const u16* code, const int* start,
                                                              Missed past, int seed, int now, int all) {
    const int lane = threadIdx.x & 31, warps = gridDim.x * 8;
    for (int row = blockIdx.x * 8 + (threadIdx.x >> 5); row < NREL; row += warps) {
        const int k = imin(now - __shfl_sync(0xFFFFFFFFu, lane ? 0 : last[row], 0), 128);
        if (k <= 0) continue;
        if (!all && (row & 127) != (now & 127) && code[row] >> 10 == RARE && start[row] == start[row + 1]) continue;
        if (lane == 0) last[row] = now;
        const size_t at = (size_t)row * 32 + lane;
        const uint4 H = hi[at], L = lo[at], M = mo[at], V = ve[at], X = mx[at];
        u32 h[4] = {H.x, H.y, H.z, H.w}, l[4] = {L.x, L.y, L.z, L.w}, m[4] = {M.x, M.y, M.z, M.w}, v[4] = {V.x, V.y, V.z, V.w}, x[4] = {X.x, X.y, X.z, X.w};
        if (!(m[0] | m[1] | m[2] | m[3] | v[0] | v[1] | v[2] | v[3])) continue;   // lanes that nothing has taught yet
        const float move = past.move[k], ground = past.ground[k], fm = past.m[k], fv = past.v[k];
        const u32 place = (u32)row * 256u + (u32)lane * 8u + (u32)seed;
        u32 other = 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const Pair p = pair_of(h[j], l[j], m[j], v[j], x[j]);
            const u32 da = dice(place + 2 * j), db = dice(place + 2 * j + 1), h0 = h[j];
            const float a = __uint_as_float(p.ma << 16), b = __uint_as_float(p.mb << 16);
            parts_of(moved(p.wa, a * move / (sqrtf(wide(p.xa)) + ground)), moved(p.wb, b * move / (sqrtf(wide(p.xb)) + ground)), h[j], l[j]);
            m[j] = packed_m(a * fm, da) | packed_m(b * fm, db) << 16;
            v[j] = packed_v(wide(p.va) * fv, da) | packed_v(wide(p.vb) * fv, db) << 16;
            other |= h[j] ^ h0;
        }
        if (other) hi[at] = make_uint4(h[0], h[1], h[2], h[3]);
        lo[at] = make_uint4(l[0], l[1], l[2], l[3]);
        mo[at] = make_uint4(m[0], m[1], m[2], m[3]);
        ve[at] = make_uint4(v[0], v[1], v[2], v[3]);
    }
}
