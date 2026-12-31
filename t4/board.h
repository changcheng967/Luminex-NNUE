// The board table (96 blocks of 768 rows, 1,024 lanes) with the first and second layer around it, for one card of compute capability 7.5.
//
// A view has one row a man, about 20 of the 768 rows of its block, so the sums are taken row by row and never as a matrix product.
// What makes that fast is where the numbers lie. A block's rows for 32 lanes in 16 bits are 48 KB, the shared memory of one
// multiprocessor. forward() adds up every view's rows from there, one tile of 32 lanes after the other. backward() turns the work round: a tile's gradient is added up in shared memory by atomic adds, and the
// multiprocessor that holds it updates the tile's weights at once, so the gradient never travels to the card's memory.
//
// Shared memory has 32 banks of 4 bytes, and words that a warp asks for at once are only fast if they lie in different ones. A row fills half of them. So one half of the
// slots, those with (slot ^ (slot >> 1)) & 1 zero, have their rows with even numbers first in their lists and the others the odd ones. Then two neighbours differ, whose rows
// a wide load of forward() takes together, and so do a slot and the one two places on, whose words backward() adds together.
//
// Numbers. A weight is a 32-bit whole number, 2048 * 65536 steps to 1.0. Its upper half, rounded, is the engine's own int16 weight and all
// the forward pass reads. Two lanes share a word V = b * 65536 + a with a signed, so that sums of words are the two sums, exact as long
// as each fits in 16 bits, which is how the engine adds them. Gradients are whole numbers as well, in a unit of each lane's own,
// rounded up or down at random so that nothing is lost on average. Whole numbers give the same sum in any order.
// All products with the second layer run on the tensor cores in half precision with sums in full precision. So do the rows that many views of a block have, up to 64 of them, as the product
// of a table of zeros and ones with the rows: eight rows cost there what half a row a view costs one by one. The others stay in the views' lists.
typedef unsigned long long u64;
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned char u8;
#define DEV static __device__ __forceinline__

#ifndef SLOTS
#error "SLOTS: places for views, 16 a group"
#endif
#ifndef FW
#define FW 16    // warps in a block of forward(), each of them takes four groups
#endif
#ifndef BW
#define BW 12    // warps in a block of backward()
#endif
#ifndef WIN
#define WIN 1024 // groups before the 16-bit sums are moved into 32 bits. A gradient has about 2.5 units, so 16,384 of them stay far below the limit
#endif
#ifndef RT
#define RT 8     // tiles whose lanes the relation table shares, 32 lanes each
#endif
#ifndef GT
#define GT RT    // tiles whose gradients backward() writes out, all 32 for a test
#endif
#ifndef TABLES
#define TABLES 1 // 0: the table stands still, and backward() gives the gradients of the second layer and of the bias alone
#endif
// What the second layer reads. 0: the square of each lane, cut off at 0 and 1.
// 1: products of two lanes, half as many numbers. Lane i of a tile's first half, a value, is cut off at -1 and 1, and lane 16 + i, its gate, at 0 and 1. The relation table's lanes are all values
// then: those of its tile r go to the first halves of the tiles 2r and 2r + 1. A gated linear unit (Dauphin and others 2016), here with cut-offs in place of a sigmoid, so that a processor has
// it with one multiplication for sixteen.
// 2: a gate for four numbers. Lanes i, 8 + i and 16 + i of a tile are values, cut off at -1 and 1, and lane 24 + i is the gate g of all three, cut off at 0 and 1. The numbers are g (1 + v) / 2 for each
// of them and g itself, all from 0 to 1. Four neighbouring bytes are what a processor multiplies at once for a neuron, so a closed gate spares it that work. The relation table's lanes are the first
// values: those of its tile r go to the first quarters of the tiles 4r to 4r + 3
#ifndef GATED
#define GATED 0
#endif
// 1, with GATED 1: the pawns' rows have no part in the values and those of the knights, bishops, rooks and queens none in the gates. Both kings have a part in both. So a piece's move changes half of
// the lanes, and the gates can be kept by the pawns' key. Kept pawn networks: Ethereal (Andrew Grant, 2020), whose output is added. Pawns as gates of a whole first layer: Thrawn (feftywacky, 2026)
#ifndef SPLIT
#define SPLIT 0
#endif
// The tiles from NEST0 to NEST - 1 answer alone as well, for a network some of whose lanes give a quick look of their own: forward() writes their share of the second layer's sums apart, and
// backward() has a gradient of its own for them. NEST 0: none do
#ifndef NEST
#define NEST0 0
#define NEST 0
#endif
DEV bool has_relations(int t, int s) { return GATED == 2 ? s == 0 : GATED ? t < 2 * RT && s < 2 : t < RT; }   // whether the quarter s of a tile has lanes of the relation table
DEV int relation_tile(int t) { return GATED == 2 ? t >> 2 : GATED ? t >> 1 : t; }                                // which tile of it that is,
DEV int relation_quarter(int t, int s) { return GATED == 2 ? t & 3 : GATED ? (t & 1) * 2 + s : s; }             // and which quarter
// With PLAIN the second layer reads c * c in whole steps of 1/128, halves upward and at most 127 of them: the engine gets that by one rounding multiplication of a lane with itself. Else it
// reads steps of 1/127, halves to the even one
#ifndef PLAIN
#define PLAIN 0
#endif
#define TILES 32
#define ROWS 768
#define BLOCKS 96
#define TWORDS (ROWS * 16)   // words of a tile
#define OUTS 9
#define DENSE 64             // rows of a block that go over the tensor cores at most, eight at a time
// With JOINED a block serves a region of the king's places, and his row stands in the lists. Then forward() takes the row of zeros for him, and the sum over all views, which the bias needs,
// goes to the row of the other side's pawn on a1, which nobody uses. MIXED: such a block serves all numbers of men, so it can have all eight readouts
#ifndef JOINED
#define JOINED 0
#endif
#ifndef MIXED
#define MIXED 0
#endif
#ifndef COUNTS
#define COUNTS 0   // 1: the rows of pawns on the first and last rank tell how many men are left, see rows.h
#endif
// With BYTES the engine keeps a lane in a byte, BYTES steps to 1.0, so a sum of rows has a window of 256 steps and comes round again beyond it. Where the window lies is free, since the engine takes
// off what lies below 0 anyway. The lanes of the relation table have two sums, one of the board's rows and the bias and one of that table's, and the two are added at the end, where nothing comes
// round any more. forward() reads the rows in such steps, takes a window for each of the two sums as (its upper end, its width), and marks in the roots' bytes a lane one of whose sums lies less
// than `margin` inside its window or outside: 1 to 4 where the activation reads less than a half and 251 to 254 elsewhere, each in the order board's sum below, above, table's sum below, above.
// backward() pushes the rows of this sum back by push, in units of a lane over 1024, whatever the second layer wants. No sum gets lost, so rows can come and go in any order as long as the last one
// is inside. A lane that is off hears nothing at all. With `leak` its root's byte is that number in place of 0, so on the way back it counts as a lane that is on by leak / 255, and forward it stays
// off. With INWARD a lane at one of its limits hears those wishes of the second layer that lead back inside, and no others: one that is off counts as on by rise / 255 for a wish upward, one at its
// upper limit by fall / 255 for a wish downward. Activations that live with sums that come round: Ni and others 2021 (WrapNet). Weights that never let a sum out: Colbert and others 2023 (A2Q)
#ifndef BYTES
#define BYTES 0
#endif
#ifndef INWARD
#define INWARD 0
#endif
// With HEARD, for lanes in bytes, the second layer hears four neighbouring lanes of a view only where one of them says at least so many steps (of LEVELS), and then all four in full. Else they count as
// silent there and learn nothing. So an engine need not read them: most lanes are silent in most positions, and most of the others whisper. The lanes stand in an order that brings those together which
// are silent in the same positions, see ordered() in net.py. Skipping inputs that are nought: Stockfish (AndrovT, 2023), and before it circuits for neural networks (Albericio and others 2016)
#ifndef HEARD
#define HEARD 0
#endif
// With HEARD and LESS each lane says HEARD - 1 steps less, down to nothing, so that it falls silent by itself, and a group of four that nears its limit has nothing left to say at once
#ifndef LESS
#define LESS 0
#endif
// With BYTES, what a lane says to the second layer. 0: its square, cut off at 0 and 1. 1: the square of the place that its whole sum has in a turn of 256 steps, counted from -1 to 1. A turn ends as the
// next one begins, so a sum that comes round is no error, there are no windows, and every lane speaks and learns in every position. 2: its square with its own sign, cut off at -1 and 1. With both the
// roots' bytes are 128 and about 127 times that number. Activations with a period: Ni and others 2021 again, Sitzmann and others 2020 (SIREN)
#ifndef SAYS
#define SAYS 0
#endif
// With COMMON a block's rows are its own plus one or two parts that it shares with others and that learn from the views of all of these, so that a rare place of the king learns from the usual ones. 1: a part
// that all 96 blocks share. 3: one for each number of men, that its 32 places of the king share. 4: both, the one for all behind the three. 12: a third part behind them for each neighbourhood of the king,
// two by two squares. 21: and a fourth one, for each number of men, whose rows are the men by their way from the king and not by their squares, 165 ways for each kind of man in the room of three blocks.
// 32: a part for each place of the king that the three numbers of men share, so that a row which is rare with one of them learns from the others. 36: those behind the four of 4.
// The training alone knows of it: a network's file has the sums. The trainers of shogi networks have done so from the start (Nasu 2018), men by their way from the king there too (HalfRelativeKP), sums of
// offsets along a tree are Ahmed and others 2013
#ifndef COMMON
#define COMMON 0
#endif
#define SHARED_PARTS (COMMON == 21 ? 4 : COMMON == 12 || COMMON == 36 ? 3 : COMMON == 4 ? 2 : 1)
// What the second layer reads then is a lane times itself, shifted down by three bits, from 33 steps on by four, from 46 on by five, from 64 on by six and from 91 on by seven, halves upward: from 0
// to LEVELS, at most 127 (128 with 32 steps). With SAYS always by seven, since a turn has 128 steps on either side of its middle and a sign needs half of the room
#define LEVELS (SAYS == 1 ? 128.f : (float)(BYTES * BYTES) / (SAYS || BYTES > 90 ? 128.f : BYTES > 63 ? 64.f : BYTES > 45 ? 32.f : BYTES > 32 ? 16.f : 8.f))
#define MOST_BYTE (int)(127LL * (1 << 27) / (BYTES ? BYTES : 1))   // the largest weight that a byte holds, in steps of 2^-27
#define KING_ROW(b) (640 + ((31 - ((b) & 31)) >> 2) * 8 + 4 + ((31 - ((b) & 31)) & 3))   // the view's own king stands on this one square of its block, in every view
DEV int imin(int a, int b) { return a < b ? a : b; }
DEV int imax(int a, int b) { return a > b ? a : b; }

// Where row `row` of block b has its k-th shared part: a shared block, and by `row` the row in it
DEV int shared_by(int b, int k, int& row) {
    if (COMMON == 1) return 0;
    if (COMMON == 32) return b & 31;
    if (k < 2) return k ? 3 : b >> 5;
    if (COMMON == 36) return 4 + (b & 31);
    const int place = 31 - (b & 31), up = place >> 2, file = place & 3;   // the king's rank and its file, 0 for the e file
    if (k == 2) return 4 + (up >> 1) * 2 + (file >> 1);
    row = (row >> 6) * 165 + ((row >> 3 & 7) - up + 7) * 11 + (row & 7) - file + 3;
    const int more = row >= 2 * ROWS ? 2 : row >= ROWS;
    row -= more * ROWS;
    return 12 + 3 * (b >> 5) + more;
}

// d += a * b on the tensor cores: a has 16 rows (views) and 8 columns, b 8 rows and 8 columns. With q = lane / 4 and s = lane % 4 a thread holds
// of a the places (q, 2s), (q, 2s + 1) in a0 and (q + 8, the same) in a1, of b (2s, q), (2s + 1, q), of d (q, 2s), (q, 2s + 1), (q + 8, 2s), (q + 8, 2s + 1).
DEV void mma8(float& d0, float& d1, float& d2, float& d3, u32 a0, u32 a1, u32 b0) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3) : "r"(a0), "r"(a1), "r"(b0));
}

DEV float lower(u32 a);
DEV float upper(u32 a);
DEV u32 halves(float a, float b);
// With HEARD: a view's four lanes, whose steps are the half floats of a and b, in the bytes at `at` and at + 8 of x and y. Marks of sums that stray stay, since those are pushed back all the same
DEV void listen(u32& a, u32& b, u32& x, u32& y, int at) {
    float s[4] = {lower(a), upper(a), lower(b), upper(b)};
    const float most = fmaxf(fmaxf(s[0], s[1]), fmaxf(s[2], s[3]));
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        u32& marks = j < 2 ? x : y;
        const int k = at + 8 * (j & 1);
        const bool quiet = (LESS ? s[j] : most) < (float)HEARD;
        s[j] = quiet ? 0.f : LESS ? s[j] - (float)(HEARD - 1) : s[j];
        if (quiet && (marks >> k & 255u) > 4u) marks &= ~(255u << k);
    }
    a = halves(s[0], s[1]);
    b = halves(s[2], s[3]);
}

// Two half floats in a word
DEV u32 add2(u32 a, u32 b) { u32 r; asm("add.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
DEV u32 mul2(u32 a, u32 b) { u32 r; asm("mul.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
DEV u32 halves(float a, float b) { u32 r; asm("{\n.reg .b16 l, h;\ncvt.rn.f16.f32 l, %1;\ncvt.rn.f16.f32 h, %2;\nmov.b32 %0, {l, h};\n}" : "=r"(r) : "f"(a), "f"(b)); return r; }
DEV u32 sub2_unit(u32 a, u32 b) { u32 r; asm("sub.sat.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }   // cut off at 0 and 1
DEV float lower(u32 a) { float f; asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %1;\ncvt.f32.f16 %0, l;\n}" : "=f"(f) : "r"(a)); return f; }
DEV float upper(u32 a) { float f; asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %1;\ncvt.f32.f16 %0, h;\n}" : "=f"(f) : "r"(a)); return f; }
// Instructions that cut a result off at 0 and 1, or round it down, at no cost
DEV float add_unit(float a, float b) { float r; asm("add.sat.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
DEV float fma_unit(float a, float b, float c) { float r; asm("fma.rn.sat.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c)); return r; }
DEV float add_down(float a, float b) { float r; asm("add.rm.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
DEV u32 joined(u32 low, u32 high, u32 by) { return __funnelshift_rc(low, high, by); }   // the 64 bits high:low moved down

DEV int low(u32 v) { return (int)(short)(u16)v; }                       // the two sums in a word
DEV int high(u32 v) { return (int)(v - (u32)low(v)) >> 16; }
DEV u32 word(int a, int b) { return ((u32)b << 16) + (u32)a; }

// The activation c = clamp(x / 2048, 0, 1). u is a word plus 0x80008000, so its halves are two sums counted from -32768. As the low bits of a float of 6144 they are steps of 1/2048,
// so an addition gives them as floats without an error.
// The two weights of a word in steps of 1 / BYTES, halves upward, each step as 32 of the sums' units: with BYTES 64 of these make 1.0 as ever, and turned() knows of the others
DEV int whole_steps(int v) { const int n = v * BYTES + 1024 >> 11; return COMMON ? imin(imax(n, -127), 127) : n; }   // no weight is larger than a byte, and a sum of two could be
DEV u32 coarse(u32 v) { return word(whole_steps(low(v)) * 32, whole_steps(high(v)) * 32); }

DEV u32 squares(float a, float b) {   // c * c in whole steps, two half floats. The sums leave 1024 + n in 16 bits, which is a half float's own pattern
    const float k = BYTES ? LEVELS * 1.0000002f : PLAIN ? 128.000015f : 127.f;   // the float after 128, so that a half goes upward and nothing else changes
    if (PLAIN) { a = fminf(a, 2043.f / 2048.f); b = fminf(b, 2043.f / 2048.f); }   // 127 steps
    const float more = SAYS == 2 ? 512.f : 0.f;   // 1536 + n is right for numbers below 0 too
    const u32 x = __float_as_uint(fmaf(SAYS == 2 ? a * fabsf(a) : a * a, k, 8388608.f + 25600.f + more)), y = __float_as_uint(fmaf(SAYS == 2 ? b * fabsf(b) : b * b, k, 8388608.f + 6400.f + more));
    return add2((y << 16) + x, SAYS == 2 ? 0xE600E600u : 0xE400E400u);
}

DEV u32 codes(float a, float b, float c, float d) {   // four roots in steps of 1/255, a byte each. 0 for a lane that is off, 255 for one at its limit
    const float k = 8388608.f;
    const u32 x = __float_as_uint(fmaf(a, 255.f, k)), y = __float_as_uint(fmaf(b, 255.f, k)), z = __float_as_uint(fmaf(c, 255.f, k)), w = __float_as_uint(fmaf(d, 255.f, k + 181.f));
    return (((w << 8) + z) << 16) + ((y << 8) + x);   // 181 = 256 - 0x4B takes away what the exponent of x leaves in the upper byte
}

DEV u32 two_of(u32 mask, int k) { return (mask << (14 - k)) & 0x40004000u; }   // bit k of both halves as half floats, 2.0 or 0.0

DEV u32 activate(u32 u, u32 v, const float* d, u32& hu, u32& hv) {   // two lanes of two views: the activations of each, and the four roots' bytes. d: a part of the four sums, 1.0 at the activation's limit
    const float a = add_unit(__uint_as_float((u & 0xFFFFu) | 0x45C00000u) - 6160.f, d[0]), b = add_unit(__uint_as_float(joined(u, 0x45C0u, 16)) - 6160.f, d[1]);
    const float c = add_unit(__uint_as_float((v & 0xFFFFu) | 0x45C00000u) - 6160.f, d[2]), e = add_unit(__uint_as_float(joined(v, 0x45C0u, 16)) - 6160.f, d[3]);
    hu = squares(a, b);
    hv = squares(c, e);
    return codes(a, b, c, e);
}

// With BYTES. The same as activate() for sums that come round, with marks for those beyond edge
struct Window { float top, wide, turn, half; };   // turn: 1 / wide, half: wide / 2
DEV Window window(float top, float wide) { Window w = {top, wide, 1.f / wide, 0.5f * wide}; return w; }
DEV float inside_of(float s, const Window& w) { return s - w.wide * (floorf((s - w.top) * w.turn) + 1.f); }
DEV u32 turned(u32 u, u32 v, u32 ru, u32 rv, const float* d, const Window& w, const Window& wr, float margin, int leak, u32 m0, u32 m1, u32& hu, u32& hv) {   // ru, rv: the relation table's sums, wr their window
    const float one = BYTES ? 64.f / (float)(BYTES ? BYTES : 1) : 1.f;
    const float s[4] = {__uint_as_float((u & 0xFFFFu) | 0x45C00000u) - 6160.f + d[0], __uint_as_float(joined(u, 0x45C0u, 16)) - 6160.f + d[1],
                        __uint_as_float((v & 0xFFFFu) | 0x45C00000u) - 6160.f + d[2], __uint_as_float(joined(v, 0x45C0u, 16)) - 6160.f + d[3]};
    const float o[4] = {(float)low(ru) * (1.f / 2048.f), (float)high(ru) * (1.f / 2048.f), (float)low(rv) * (1.f / 2048.f), (float)high(rv) * (1.f / 2048.f)};   // both in units of 1 / one
    float c[4];
    u32 all = 0u;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (SAYS == 1) {
            const float t = (s[j] + o[j]) * 0.25f;   // in turns, since 64 steps are 1.0 here
            c[j] = 2.f * (t - rintf(t));
            all |= (u32)(int)(c[j] * 127.f + 128.5f) << (8 * j);
            continue;
        }
        const float x = s[j] * one, y = o[j] * one, in = inside_of(x, w) + inside_of(y, wr);
        c[j] = SAYS ? fminf(fmaxf(in, -1.f), 1.f) : __saturatef(in);
        int k = SAYS ? (int)(c[j] * 127.5f + 128.f) : (int)(c[j] * 255.f + 0.5f);
        k = k < (SAYS ? 1 : 3) ? leak : k < 5 ? 5 : k > 250 && k < 255 ? 250 : k;   // what lies between is for marks
        const float dx = x - w.top + w.half, dy = y - wr.top + wr.half;                  // how far each sum lies from the middle of its window,
        const float ex = fabsf(dx) - w.half, ey = fabsf(dy) - wr.half;                   // and how far outside. The one that is farther out counts
        const bool other = ey > ex;
        if (fmaxf(ex, ey) > -margin && !((j < 2 ? m0 : m1) & 0x8000u)) k = (c[j] > (SAYS ? 0.f : 0.5f) ? 251 : 1) + (other ? 2 : 0) + ((other ? dy : dx) > 0.f);
        all |= (u32)k << (8 * j);
    }
    hu = squares(c[0], c[1]);
    hv = squares(c[2], c[3]);
    return all;
}

// With GATED. Two lanes of two views, values or gates, as whole numbers from 0 to 4096 that count their way from the lower limit to the upper one, two in a word, and their bytes for the way back
DEV u32 placed(u32 u, u32 v, const float* d, bool gate, u32& mu, u32& mv) {
    const float half = gate ? 1.f : 0.5f, more = gate ? 0.f : 0.5f;
    const float a = fma_unit(__uint_as_float((u & 0xFFFFu) | 0x45C00000u) - 6160.f + d[0], half, more), b = fma_unit(__uint_as_float(joined(u, 0x45C0u, 16)) - 6160.f + d[1], half, more);
    const float c = fma_unit(__uint_as_float((v & 0xFFFFu) | 0x45C00000u) - 6160.f + d[2], half, more), e = fma_unit(__uint_as_float(joined(v, 0x45C0u, 16)) - 6160.f + d[3], half, more);
    const float k = 8388608.f;
    mu = (__float_as_uint(fmaf(b, 4096.f, k)) << 16) + (__float_as_uint(fmaf(a, 4096.f, k)) & 0xFFFFu);
    mv = (__float_as_uint(fmaf(e, 4096.f, k)) << 16) + (__float_as_uint(fmaf(c, 4096.f, k)) & 0xFFFFu);
    return codes(a, b, c, e);
}

DEV u32 products(u32 v, u32 g) {   // two values times their gates in whole steps of 1/64, halves upward, as vpmulhrsw gives them, as half floats
    const int a = (((int)(v & 0xFFFFu) - 2048) * (int)(g & 0xFFFFu) + 65536) >> 17, b = (((int)(v >> 16) - 2048) * (int)(g >> 16) + 65536) >> 17;   // a gate's number counts steps of 1/4096
    return add2(((u32)b << 16) + (u32)a + 0x66006600u, 0xE600E600u);
}

DEV u32 parts(u32 v, u32 g) {   // with GATED 2: two numbers (1 + v) / 2 times their gates in whole steps of 1/128, halves upward, as half floats
    const u32 a = ((v & 0xFFFFu) * (g & 0xFFFFu) + 65536u) >> 17, b = ((v >> 16) * (g >> 16) + 65536u) >> 17;
    return add2((b << 16) + a + 0x64006400u, 0xE400E400u);
}

DEV u32 of_partner(u32 x, int apart) {   // the register of the lane that many places away in the warp
    u32 r;
    asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;" : "=r"(r) : "r"(x), "r"(apart));
    return r;
}
DEV float of_partner(float x, int apart) { return __uint_as_float(of_partner(__float_as_uint(x), apart)); }
DEV u32 of_lane(u32 x, int lane) {
    u32 r;
    asm volatile("shfl.sync.idx.b32 %0, %1, %2, 31, 0xffffffff;" : "=r"(r) : "r"(x), "r"(lane));
    return r;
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

extern __shared__ uint4 shared4[];

DEV void put_two(float2& to, float a, float b, bool less) {
    const float u = BYTES ? 1.f / LEVELS : GATED == 2 || PLAIN ? 1.f / 128.f : GATED ? 1.f / 64.f : 1.f / 127.f;
    to = less ? make_float2(a * u - to.x, b * u - to.y) : make_float2(a * u, b * u);
}

DEV void put_shares(float2* zs, const float (&z)[4][8], int first, int end, int q, int s, bool less) {   // a thread's part of its views' nine sums so far. less: without those that stand there
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        int g = first + k * FW;
        if (g >= end) continue;
        size_t v0 = (size_t)g * 16 + q, v1 = v0 + 8;
        put_two(zs[v0 * 8 + s], z[k][0], z[k][1], less);
        put_two(zs[v1 * 8 + s], z[k][2], z[k][3], less);
        put_two(zs[v0 * 8 + 4 + s], z[k][4], z[k][5], less);
        put_two(zs[v1 * 8 + 4 + s], z[k][6], z[k][7], less);
    }
}

// One block of threads takes up to 4 FW groups of one table block through all lanes. A thread keeps 8 lanes of two views.
//   hi [96][32][768][16] words, bias [32][16] words, ustart [97] units and bg [97] groups before each table block,
//   most, gkind: how many rows the longest list of a group has and the group's kind (half * 8 + bucket), lists [SLOTS][16]: a view's rows as places in the tile, two a word, without its king
//   and without the dense ones, dense [96][DENSE] and sets [96]: a block's dense rows and how many times eight they are, mask [SLOTS][4]: which of them a view has, see sort_out(),
//   xr [8][SLOTS][16]: its relation rows' sums, w2f [16][32][32][8]: the second layer's weights as the tensor cores want them,
//   cc [32][SLOTS / 16][8][16] words out: the roots' bytes, a word holds two lanes of view q in its lower half and those of view q + 8 in the upper one,
//   zs [SLOTS][16] out: a view's share of the second layer's sums, the steps of its numbers already taken out. early, with NEST: the part that its tiles have in it.
extern "C" __global__ __launch_bounds__(FW * 32, 1) void forward(const uint4* hi, const uint4* xr, const uint4* bias, const int* ustart, const int* bg, const int* most,
                                                              const int* gkind, const uint4* lists, const int* dense, const int* sets, const u32* mask, const uint4* w2f, uint4* cc, float2* zs, float2* early, float top, float wide, float rel_top, float rel_wide, float margin, int leak
#if COMMON
                                                              , const uint4* common
#endif
                                                              ) {
    const Window win = window(top, wide), rel_win = window(rel_top, rel_wide);
    int unit = blockIdx.x;
    if (unit >= ustart[BLOCKS]) return;
    int b = block_of(ustart, unit), king = JOINED ? 0 : KING_ROW(b) * 4;
    int tid = threadIdx.x, lane = tid & 31, q = lane >> 2, s = lane & 3;
    int first = bg[b] + (unit - ustart[b]) * (4 * FW) + (tid >> 5), end = bg[b + 1];
    const int many = sets[b];
    u32* const w16 = (u32*)(shared4 + ROWS * 4);   // the dense rows' weights as the tensor cores want them, four words a thread for each set
    float z[4][8];
#pragma unroll
    for (int k = 0; k < 4; ++k)
#pragma unroll
        for (int i = 0; i < 8; ++i) z[k][i] = 0.f;
    const char* tile = (const char*)(shared4 + s);
    for (int t = 0; t < TILES; ++t) {
        const uint4* src = hi + (size_t)(b * TILES + t) * (ROWS * 4);
        for (int i = tid; i < ROWS * 4; i += FW * 32) {
#if COMMON
            uint4 x = src[i];
#pragma unroll
            for (int k = 0; k < SHARED_PARTS; ++k) {
                int row = i >> 2;
                const int from = shared_by(b, k, row);
                add4(x, common[(size_t)(from * TILES + t) * (ROWS * 4) + row * 4 + (i & 3)]);
            }
#else
            const uint4 x = src[i];
#endif
            shared4[i] = BYTES ? make_uint4(coarse(x.x), coarse(x.y), coarse(x.z), coarse(x.w)) : x;
        }
        if (tid < 4) shared4[tid] = make_uint4(0u, 0u, 0u, 0u);   // row 0, a pawn on the first rank, stands for "no man"
        __syncthreads();
        for (int i = tid; i < many * 128; i += FW * 32) {   // set i / 128, thread i / 4 % 32, word j: lane 8 * (q / 2) + 2 * j + q % 2 of the rows 2s and 2s + 1 of the set
            const int l = i >> 2, q1 = l >> 2 & 7, at = (q1 >> 1) * 4 + (i & 3), r = b * DENSE + (i >> 7) * 8 + (l & 3) * 2;
            const u32 x = ((const u32*)shared4)[dense[r] * 16 + at], y = ((const u32*)shared4)[dense[r + 1] * 16 + at];
            w16[i] = halves((float)(q1 & 1 ? high(x) : low(x)) * (1.f / 4096.f), (float)(q1 & 1 ? high(y) : low(y)) * (1.f / 4096.f));   // half of the weight, since a one is 2.0
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            int g = first + k * FW;
            if (g >= end) continue;
            size_t v0 = (size_t)g * 16 + q, v1 = v0 + 8;
            uint4 a0 = shared4[king + s], bw = bias[t * 4 + s];
            a0.x += bw.x + 0x80008000u; a0.y += bw.y + 0x80008000u; a0.z += bw.z + 0x80008000u; a0.w += bw.w + 0x80008000u;
            uint4 a1 = a0;
            const uint4 *l0 = lists + v0 * 4, *l1 = lists + v1 * 4;
            for (int j = 0, n = (most[g] + 1) >> 1; j < n; j += 4) {
                uint4 o0 = l0[j >> 2], o1 = l1[j >> 2];
                add_rows(a0, tile, o0.x);
                add_rows(a1, tile, o1.x);
                if (j + 1 < n) { add_rows(a0, tile, o0.y); add_rows(a1, tile, o1.y); }
                if (j + 2 < n) { add_rows(a0, tile, o0.z); add_rows(a1, tile, o1.z); }
                if (j + 3 < n) { add_rows(a0, tile, o0.w); add_rows(a1, tile, o1.w); }
            }
            uint4 r0 = make_uint4(0u, 0u, 0u, 0u), r1 = r0;   // with BYTES the relation table's sums stay apart
            if (has_relations(t, s)) {
                const int r = relation_tile(t), at = relation_quarter(t, s);
                r0 = xr[((size_t)r * SLOTS + v0) * 4 + at];
                r1 = xr[((size_t)r * SLOTS + v1) * 4 + at];
                if (!BYTES) { add4(a0, r0); add4(a1, r1); }
            }
            float d[4][4];   // the dense rows' part: words 4s + j of view q, then of view q + 8
#pragma unroll
            for (int j = 0; j < 4; ++j) d[j][0] = d[j][1] = d[j][2] = d[j][3] = 0.f;
            const u32 m0 = mask[v0 * 4 + s], m1 = mask[v1 * 4 + s];
#pragma unroll
            for (int i = 0; i < DENSE / 8; ++i) {
                if (i >= many) break;
                const uint4 w = ((const uint4*)w16)[i * 32 + lane];
                const u32 x0 = two_of(m0, i), x1 = two_of(m1, i);
                mma8(d[0][0], d[0][1], d[0][2], d[0][3], x0, x1, w.x);
                mma8(d[1][0], d[1][1], d[1][2], d[1][3], x0, x1, w.y);
                mma8(d[2][0], d[2][1], d[2][2], d[2][3], x0, x1, w.z);
                mma8(d[3][0], d[3][1], d[3][2], d[3][3], x0, x1, w.w);
            }
            u32 h0[4], h1[4], w0[4], w1[4];
            uint4 c;
            if (GATED) {
                const bool gate = GATED == 1 ? s & 2 : s == 3;   // 1: these threads hold the gates of the values that the thread two places before holds
                u32 m0[4], m1[4];
                c.x = placed(a0.x, a1.x, d[0], gate, m0[0], m1[0]);
                c.y = placed(a0.y, a1.y, d[1], gate, m0[1], m1[1]);
                c.z = placed(a0.z, a1.z, d[2], gate, m0[2], m1[2]);
                c.w = placed(a0.w, a1.w, d[3], gate, m0[3], m1[3]);
#pragma unroll
                for (int j = 0; GATED == 1 && j < 2; ++j) {   // the one keeps the first two of four words and gets their partners, the other the last two
                    const u32 k0 = m0[gate ? j + 2 : j], k1 = m1[gate ? j + 2 : j], g0 = of_partner(m0[gate ? j : j + 2], 2), g1 = of_partner(m1[gate ? j : j + 2], 2);
                    h0[j] = products(gate ? g0 : k0, gate ? k0 : g0);
                    h1[j] = products(gate ? g1 : k1, gate ? k1 : g1);
                }
#pragma unroll
                for (int j = 0; GATED == 2 && j < 4; ++j) {   // the last of four threads has the gates of the other three, and its own numbers are the gates themselves
                    h0[j] = parts(gate ? 0x10001000u : m0[j], of_lane(m0[j], lane | 3));
                    h1[j] = parts(gate ? 0x10001000u : m1[j], of_lane(m1[j], lane | 3));
                }
            } else if (BYTES) {
                c.x = turned(a0.x, a1.x, r0.x, r1.x, d[0], win, rel_win, margin, leak, m0, m1, h0[0], h1[0]);
                c.y = turned(a0.y, a1.y, r0.y, r1.y, d[1], win, rel_win, margin, leak, m0, m1, h0[1], h1[1]);
                c.z = turned(a0.z, a1.z, r0.z, r1.z, d[2], win, rel_win, margin, leak, m0, m1, h0[2], h1[2]);
                c.w = turned(a0.w, a1.w, r0.w, r1.w, d[3], win, rel_win, margin, leak, m0, m1, h0[3], h1[3]);
#if HEARD
                listen(h0[0], h0[1], c.x, c.y, 0);
                listen(h1[0], h1[1], c.x, c.y, 16);
                listen(h0[2], h0[3], c.z, c.w, 0);
                listen(h1[2], h1[3], c.z, c.w, 16);
#endif
            } else {
                c.x = activate(a0.x, a1.x, d[0], h0[0], h1[0]);
                c.y = activate(a0.y, a1.y, d[1], h0[1], h1[1]);
                c.z = activate(a0.z, a1.z, d[2], h0[2], h1[2]);
                c.w = activate(a0.w, a1.w, d[3], h0[3], h1[3]);
            }
            if (GATED == 1) {
                const uint4 f = w2f[(size_t)(gkind[g] * TILES + t) * 32 + lane];
                w0[0] = f.x; w0[1] = f.y; w1[0] = f.z; w1[1] = f.w;
            } else {
                const uint4* f = w2f + ((size_t)(gkind[g] * TILES + t) * 32 + lane) * 2;
                const uint4 f0 = f[0], f1 = f[1];
                w0[0] = f0.x; w0[1] = f0.y; w0[2] = f0.z; w0[3] = f0.w;
                w1[0] = f1.x; w1[1] = f1.y; w1[2] = f1.z; w1[3] = f1.w;
            }
            cc[(((size_t)t * (SLOTS / 16) + g) * 8 + q) * 4 + s] = c;
#pragma unroll
            for (int j = 0; j < (GATED == 1 ? 2 : 4); ++j) {
                mma8(z[k][0], z[k][1], z[k][2], z[k][3], h0[j], h1[j], w0[j]);
                mma8(z[k][4], z[k][5], z[k][6], z[k][7], h0[j], h1[j], w1[j]);
            }
        }
        if (NEST && t == NEST0 - 1) put_shares(early, z, first, end, q, s, false);
        if (NEST && t == NEST - 1) put_shares(early, z, first, end, q, s, NEST0 > 0);
        __syncthreads();
    }
    put_shares(zs, z, first, end, q, s, false);
}

DEV u32 next(u32& r) { r = r * 1664525u + 1013904223u; return r; }   // the upper bits are the good ones
DEV u32 mixed(u32 x) { x ^= x >> 16; x *= 0x7FEB352Du; x ^= x >> 15; x *= 0x846CA68Bu; return x ^ (x >> 16); }

// The moments in 16 bits, as in this trainer's older kernels: m is a float's upper half, v and its largest value are ten bits of mantissa and six of
// exponent (2^-63 to 2, 0 below), so the larger code is the larger value. All are rounded at random.
DEV float wide(u32 c) { return c ? __uint_as_float((c + 65536u) << 13) : 0.f; }

struct Adam { float rate, b1, b2, eps, root; };   // rate over the first moment's bias correction, root: 1 over the second one's square root

DEV int step(int w, u32& m16, u32& v16, u32& x16, float g, const Adam& A, u32 r) {   // one weight, its three codes in the low bits
    float m = __uint_as_float(m16 << 16), v = wide(v16);
    const float gg = g * g;
    m = fmaf(A.b1, m, fmaf(-A.b1, g, g));
    v = fmaf(A.b2, v, fmaf(-A.b2, gg, gg));
    const int c = ((int)(__float_as_uint(v) + (r >> 19)) >> 13) - 65536;
    v16 = (u32)imin(imax(c, 0), 65535);
    if (v16 > x16) x16 = v16;
    const float d = m * A.rate / (sqrtf(wide(x16)) * A.root + A.eps);
    m16 = (__float_as_uint(m) + ((r >> 8) & 0xFFFFu)) >> 16;
    // amsgrad's largest v keeps a step below 32 times the rate, far inside the 2^22 that the low bits of this sum can hold
    w -= __float_as_int(fmaf(d, 134217728.f, 12582912.f)) - 0x4B400000;
    return BYTES ? imin(imax(w, -MOST_BYTE), MOST_BYTE) : w;
}

DEV void split(int wa, int wb, u32& hi, u32& lo) {   // two weights into the summable word of their upper halves and the plain pair of the rest
    int ha = (wa + 32768) >> 16, hb = (wb + 32768) >> 16;
    hi = word(ha, hb);
    lo = ((u32)(wa - (ha << 16)) & 0xFFFFu) | (u32)(wb - (hb << 16)) << 16;
}

// What the kernels need beside the lists. Half of the rows have no view in a batch, and backward() leaves those alone, although their momentum would still move them: used [96][24], zero
// before, gets a bit for each row that a batch uses. The view's own king is in no list, so a block that has views gets its row here.
// And the dense rows leave the lists, in place: dplace [96][768] is a row's number among its block's dense ones plus 1, or 0. mask [SLOTS][4]: dense row 8k + 2s + h is bit k + 16h of word s,
// and with BYTES bit 15 of every word says that nobody has the slot.
// most, zero before: how many rows the longest list of a group still has. slot_view: -1 for a slot without a view, whose list is an old one.
extern "C" __global__ __launch_bounds__(1024) void sort_out(const int* bg, const int* slot_view, const u8* dplace, u16* lists, u32* mask, u32* used, int* most) {
    __shared__ u32 bits[BLOCKS * 24];
    const int tid = threadIdx.x, slots = bg[BLOCKS] * 16;
    for (int i = tid; i < BLOCKS * 24; i += 1024) bits[i] = 0u;
    __syncthreads();
    for (int v = blockIdx.x * 1024 + tid; v < slots; v += gridDim.x * 1024) {
        const int b = block_of(bg, v >> 4);
        u16* l = lists + (size_t)v * 32;
        u32 m[4] = {0u, 0u, 0u, 0u};
        int j = 0, n = 0;
        for (; j < 32 && l[j]; ++j) {
            const u32 o = l[j], row = o >> 6, d = dplace[b * ROWS + row];
            atomicOr(bits + b * 24 + (row >> 5), 1u << (row & 31));
            if (d) {
                const u32 r = d - 1u, x = 1u << ((r >> 3) + (r & 1u) * 16u);
#pragma unroll
                for (u32 s = 0; s < 4; ++s) m[s] |= s == ((r >> 1) & 3u) ? x : 0u;
            } else {
                l[n++] = (u16)o;
            }
        }
        for (int i = n; i < j; ++i) l[i] = 0;
        const u32 nobody = BYTES && slot_view[v] < 0 ? 0x8000u : 0u;   // nothing pushes the lanes of a slot without a view
        ((uint4*)mask)[v] = make_uint4(m[0] | nobody, m[1] | nobody, m[2] | nobody, m[3] | nobody);
        if (slot_view[v] >= 0) atomicMax(most + (v >> 4), n);
    }
    __syncthreads();
    for (int i = tid; i < BLOCKS * 24; i += 1024)
        if (bits[i]) atomicOr(used + i, bits[i]);
    if (!JOINED && tid < BLOCKS && bg[tid + 1] > bg[tid]) atomicOr(used + tid * 24 + (KING_ROW(tid) >> 5), 1u << (KING_ROW(tid) & 31));
}

// The steps that a row was left out of, all at once, before a forward pass reads it. last [96 * 768]: the step after which backward() left it. In k steps without a gradient m falls by b1^k,
// the largest v stays, and the weight goes rate * m * (b1 + b1^2 up to b1^k) / (that v's root + eps). The rate is the one of the first step missed, turn is pi over the
// run's steps. all: every row and not just the used ones.
extern "C" __global__ __launch_bounds__(512) void catch_up(uint4* hi, uint4* lo, uint4* mo, uint4* ve, const uint4* mx, const int* last, const u32* used, int done, int all,
                                                           float lr, float turn, float b1, float b2, float eps, int seed) {
    const int tid = threadIdx.x, part = tid & 127;   // 128 threads have a row, eight weights each
    for (int i = blockIdx.x * 4 + (tid >> 7); i < BLOCKS * ROWS; i += gridDim.x * 4) {
        const int b = i / ROWS, row = i - b * ROWS, from = last[i], k = done - from;
        if (k <= 0 || !(all || used[b * 24 + (row >> 5)] >> (row & 31) & 1u)) continue;
        const size_t at = (size_t)(b * TILES + (part >> 2)) * (ROWS * 4) + row * 4 + (part & 3);
        const uint4 M = mo[at];
        if (!(M.x | M.y | M.z | M.w)) continue;   // nothing has ever taught these lanes, or it is long forgotten
        uint4 H = hi[at], L = lo[at], V = ve[at];
        const uint4 X = mx[at];
        const float f1 = powf(b1, (float)k), f2 = powf(b2, (float)k), root = rsqrtf(1.f - powf(b2, (float)(from + 1)));
        const float way = lr * 0.5f * (1.f + cosf(turn * (float)from)) * b1 * (1.f - f1) / (1.f - b1) * 134217728.f;
        const u32 mw[4] = {M.x, M.y, M.z, M.w}, vw[4] = {V.x, V.y, V.z, V.w}, xw[4] = {X.x, X.y, X.z, X.w};
        u32 *hw = &H.x, *lw = &L.x, mn[4], vn[4], r = mixed((u32)seed * 0x9E3779B1u + (u32)i * 128u + (u32)part);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int w[2] = {(low(hw[j]) << 16) + low(lw[j]), (high(hw[j]) << 16) + ((int)lw[j] >> 16)};
            u32 mk[2], vk[2];
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                const float m = __uint_as_float(n ? mw[j] & 0xFFFF0000u : mw[j] << 16), v = wide(n ? vw[j] >> 16 : vw[j] & 0xFFFFu) * f2, x = wide(n ? xw[j] >> 16 : xw[j] & 0xFFFFu);
                w[n] -= (int)rintf(m * way / (sqrtf(x) * root + eps));
                next(r);
                mk[n] = (__float_as_uint(m * f1) + ((r >> 8) & 0xFFFFu)) >> 16;
                vk[n] = (u32)imin(imax(((int)(__float_as_uint(v) + (r >> 19)) >> 13) - 65536, 0), 65535);
            }
            if (BYTES) { w[0] = imin(imax(w[0], -MOST_BYTE), MOST_BYTE); w[1] = imin(imax(w[1], -MOST_BYTE), MOST_BYTE); }
            split(w[0], w[1], hw[j], lw[j]);
            mn[j] = (mk[0] & 0xFFFFu) | mk[1] << 16;
            vn[j] = vk[0] | vk[1] << 16;
        }
        hi[at] = H;
        lo[at] = L;
        mo[at] = make_uint4(mn[0], mn[1], mn[2], mn[3]);
        ve[at] = make_uint4(vn[0], vn[1], vn[2], vn[3]);
    }
}

// backward()'s shared memory: the tile's sums [768][16] words, the second layer's gradient for the eight kinds that a phase can have [8][32 lanes][9 outputs]
struct Room { u32 sum[ROWS * 16]; float w2[8 * 32 * OUTS]; };
extern __shared__ Room room[];

DEV void put_w2(float* o, float* d, int q, int s) {   // one warp's share of a kind's gradient. d: eight sums for each half of the tile, two lanes by the outputs 2s and 2s + 1 and then by 8 + 2s
#pragma unroll
    for (int j = 0; j < (GATED == 1 ? 1 : 2); ++j)
#pragma unroll
        for (int m = 0; m < 2; ++m) {
            float *p = o + ((j * 8 + q) * 2 + m) * OUTS, *e = d + j * 8 + m * 2;
            atomicAdd(p + 2 * s, e[0]);
            atomicAdd(p + 2 * s + 1, e[1]);
            if (s == 0) atomicAdd(p + 8, e[4]);
            e[0] = e[1] = e[4] = e[5] = 0.f;
        }
}

DEV u32 inside(u32 byte) { return mul2(sub2_unit(byte, 0u), sub2_unit(0x5BF85BF8u, byte)); }   // half floats: 1.0 between the limits, 0.0 at 0 and at 255

#if HEARD && LESS
// Two squares of roots, 65025 at 1.0, as the second layer has heard them: in whole steps, HEARD - 1 less
DEV u32 heard(u32 h) {
    const float step = 65025.f / LEVELS;
    return halves(fmaxf(rintf(lower(h) / step) - (HEARD - 1), 0.f) * step, fmaxf(rintf(upper(h) / step) - (HEARD - 1), 0.f) * step);
}
#else
DEV u32 heard(u32 h) { return h; }
#endif

// Two lanes (2w and 2w + 1) of two views on their way back. x: the four roots' bytes as forward() left them. f: the second layer's weights of these lanes, z0 and z1: the
// gradient at its outputs 0 to 7 and 8, all as the tensor cores want them, so that f * z times a root is the gradient in the lane's units over 1024. t0 and t1: the
// same gradient turned round for the second layer's own weights, whose sums are d. a and b: the two views' words. n0, n1: the same numbers as half floats, a lane's for both views.
DEV void two_lanes(u32 x, const uint4& f, u32 z0, u32 z1, u32 t0, u32 t1, float* d, u32& r, u32& a, u32& b, u32& n0, u32& n1, float push, float rise, float fall, bool shared, u32& ra, u32& rb) {
    const u32 y0 = (x & 0x00FF00FFu) | 0x64006400u, y1 = ((x >> 8) & 0x00FF00FFu) | 0x64006400u;   // 1024 + root, lane 2w of both views and lane 2w + 1
    u32 k0 = add2(y0, 0xE400E400u), k1 = add2(y1, 0xE400E400u);
    u32 s0 = mul2(k0, sub2_unit(0x64FF64FFu, y0)), s1 = mul2(k1, sub2_unit(0x64FF64FFu, y1));   // a lane at its limit, root 255, has no slope
    if (SAYS) {   // the bytes less 128, times 2.0078 or 1.9922, are roots from -255 to 255
        const u32 i0 = inside(k0), i1 = inside(k1), all = SAYS == 1 ? 0x40044004u : 0x3FF83FF8u;
        k0 = mul2(add2(k0, 0xD800D800u), all);
        k1 = mul2(add2(k1, 0xD800D800u), all);
        s0 = SAYS == 1 ? k0 : mul2(k0 & 0x7FFF7FFFu, i0);
        s1 = SAYS == 1 ? k1 : mul2(k1 & 0x7FFF7FFFu, i1);
    }
    float e0 = 0.f, e1 = 0.f, e2 = 0.f, e3 = 0.f;
    mma8(e0, e1, e2, e3, f.x, f.y, z0);
    mma8(e0, e1, e2, e3, f.z, f.w, z1);
    // rounded up or down at random: v + 512 + u with u from 0 to 1 in steps of 2^-14, in units of 1/1024, is cut off at 0 and 1024 and rounded down
    r = r * 1664525u + 1013904223u;
    const float u0 = __uint_as_float(joined(r, 0xFC00u, 18)), u1 = __uint_as_float(((r >> 4) & 16383u) | 0x3F000000u);
    float g0 = 0.f, g1 = 0.f, g2 = 0.f, g3 = 0.f;
    if (BYTES) {   // a marked lane has the push alone, for the rows of one of its two sums. folded: 251 to 254 become 4 to 1. shared: a lane of the relation table, whose words are ra and rb
        const u32 folded = x ^ ((x >> 7 & 0x01010101u) * 255u), marked = (folded + 0x7F7F7F7Fu) & ~(folded + 0x7B7B7B7Bu) & 0x80808080u;
        const float per = SAYS == 1 ? BYTES / 128.f : 1.f;   // half a turn has 128 steps
        float g[4] = {e0 * lower(s0) * per, e2 * lower(s1) * per, e1 * upper(s0) * per, e3 * upper(s1) * per};   // in the order of the bytes
        if (INWARD) {
            const float e[4] = {e0, e2, e1, e3};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const u32 k = x >> (8 * j) & 255u;
                g[j] = k == 0u ? fminf(e[j], 0.f) * rise : k == 255u ? fmaxf(e[j], 0.f) * fall : g[j];   // a gradient above 0 takes a lane down
            }
        }
        float o[4] = {g[0], g[1], g[2], g[3]};
        if (SAYS != 1 && marked)
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (!(marked >> (8 * j) & 0x80u)) continue;
                const u32 k = x >> (8 * j) & 255u, way = k + (k >> 7 ? 5u : 3u) & 3u;
                const float p = way & 1u ? push : -push;
                g[j] = way & 2u ? 0.f : p;
                o[j] = way & 2u ? p : 0.f;
            }
        g0 = g[0]; g2 = g[1]; g1 = g[2]; g3 = g[3];
        if (shared) {
            const u32 q0 = __float_as_uint(add_down(add_unit(o[0], u0), 8192.f)), q1 = __float_as_uint(add_down(add_unit(o[2], u1), 8192.f));
            const u32 q2 = __float_as_uint(add_down(add_unit(o[1], u0), 8192.f)), q3 = __float_as_uint(add_down(add_unit(o[3], u1), 8192.f));
            ra = (q2 << 16) + q0 - 0x48000200u;
            rb = (q3 << 16) + q1 - 0x48000200u;
        }
    }
    const u32 v0 = __float_as_uint(add_down(BYTES ? add_unit(g0, u0) : fma_unit(e0, lower(s0), u0), 8192.f)), v1 = __float_as_uint(add_down(BYTES ? add_unit(g1, u1) : fma_unit(e1, upper(s0), u1), 8192.f));
    const u32 v2 = __float_as_uint(add_down(BYTES ? add_unit(g2, u0) : fma_unit(e2, lower(s1), u0), 8192.f)), v3 = __float_as_uint(add_down(BYTES ? add_unit(g3, u1) : fma_unit(e3, upper(s1), u1), 8192.f));
    a = (v2 << 16) + v0 - 0x48000200u;   // both halves have 512 too much, and the lower one a float's exponent
    b = (v3 << 16) + v1 - 0x48000200u;
    n0 = add2((v1 << 16) + v0 + 0x1E006400u, 0xE600E600u);   // 1536 + n as the pattern of a half float, less 1536
    n1 = add2((v3 << 16) + v2 + 0x1E006400u, 0xE600E600u);
    const u32 h0 = heard(mul2(k0, SAYS == 2 ? k0 & 0x7FFF7FFFu : k0)), h1 = heard(mul2(k1, SAYS == 2 ? k1 & 0x7FFF7FFFu : k1));
    mma8(d[0], d[1], d[2], d[3], h0, h1, t0);
    mma8(d[4], d[5], d[6], d[7], h0, h1, t1);
}

// Four gradients in lane units over 1024, each cut off at -512 and 511 and rounded up or down at random, as two views' words and as half floats, a lane's for both views
DEV void rounded(float a, float b, float c, float e, u32& r, u32& one, u32& other, u32& n0, u32& n1) {
    r = r * 1664525u + 1013904223u;
    const float u0 = __uint_as_float(joined(r, 0xFC00u, 18)), u1 = __uint_as_float(((r >> 4) & 16383u) | 0x3F000000u);
    const u32 v0 = __float_as_uint(add_down(add_unit(a, u0), 8192.f)), v1 = __float_as_uint(add_down(add_unit(b, u1), 8192.f));
    const u32 v2 = __float_as_uint(add_down(add_unit(c, u0), 8192.f)), v3 = __float_as_uint(add_down(add_unit(e, u1), 8192.f));
    one = (v2 << 16) + v0 - 0x48000200u;
    other = (v3 << 16) + v1 - 0x48000200u;
    n0 = add2((v1 << 16) + v0 + 0x1E006400u, 0xE600E600u);
    n1 = add2((v3 << 16) + v2 + 0x1E006400u, 0xE600E600u);
}

DEV u32 plain(u32 x) { return add2((x & 0x00FF00FFu) | 0x64006400u, 0xE400E400u); }              // bytes 0 and 2 as half floats: one lane of both views

// The same as two_lanes() with GATED 1: two values and their two gates of two views. x, y: their bytes. A product's gradient times the gate is the value's, and times the value the gate's, as long
// as they are not at a limit. a and b are the views' words of the values, ga and gb those of the gates
DEV void two_pairs(u32 x, u32 y, const uint4& f, u32 z0, u32 z1, u32 t0, u32 t1, float* d, u32& r, u32& a, u32& b, u32& n0, u32& n1, u32& ga, u32& gb, u32& m0, u32& m1) {
    const u32 x0 = plain(x), x1 = plain(x >> 8), g0 = plain(y), g1 = plain(y >> 8);   // lane 2w of both views and lane 2w + 1
    const u32 v0 = add2(add2(x0, x0), 0xDBF8DBF8u), v1 = add2(add2(x1, x1), 0xDBF8DBF8u);   // the values from -255 to 255
    const u32 s0 = mul2(g0, inside(x0)), s1 = mul2(g1, inside(x1)), q0 = mul2(v0, inside(g0)), q1 = mul2(v1, inside(g1));
    float e0 = 0.f, e1 = 0.f, e2 = 0.f, e3 = 0.f;
    mma8(e0, e1, e2, e3, f.x, f.y, z0);
    mma8(e0, e1, e2, e3, f.z, f.w, z1);
    rounded(e0 * lower(s0), e1 * upper(s0), e2 * lower(s1), e3 * upper(s1), r, a, b, n0, n1);
    rounded(e0 * lower(q0), e1 * upper(q0), e2 * lower(q1), e3 * upper(q1), r, ga, gb, m0, m1);
    const u32 h0 = mul2(v0, g0), h1 = mul2(v1, g1);
    mma8(d[0], d[1], d[2], d[3], h0, h1, t0);
    mma8(d[4], d[5], d[6], d[7], h0, h1, t1);
}

// The same with GATED 2, for both halves of a tile. x: a thread's two values out of the first half. y: its two lanes out of the second one, values as well for the first 16 threads of a warp and for the
// others the gates of these three times two. f, m: the second layer's weights of the first and of the second half. With p the gradient at a number, a value learns p g / 2, and a gate the sum of
// p (1 + v) / 2 over its values and of its own p. That is more, so a gate's unit is four times its values', see Board.scales()
DEV void fours(bool gates, u32 x, u32 y, const uint4& f, const uint4& m, u32 z0, u32 z1, u32 t0, u32 t1, float* d, u32& r, u32& a0, u32& b0, u32& n0, u32& n1, u32& a1, u32& b1, u32& n2, u32& n3) {
    const u32 its = of_partner(y, 16), g = gates ? y : its;
    const u32 x0 = plain(x), x1 = plain(x >> 8), g0 = plain(g), g1 = plain(g >> 8);
    const u32 y0 = gates ? 0x5BF85BF8u : plain(y), y1 = gates ? 0x5BF85BF8u : plain(y >> 8);   // a gate's own number is it times 255 / 255
    float p0 = 0.f, p1 = 0.f, p2 = 0.f, p3 = 0.f, o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
    mma8(p0, p1, p2, p3, f.x, f.y, z0);
    mma8(p0, p1, p2, p3, f.z, f.w, z1);
    mma8(o0, o1, o2, o3, m.x, m.y, z0);
    mma8(o0, o1, o2, o3, m.z, m.w, z1);
    const float part = gates ? 1.f : 0.25f;
    float e0 = 0.25f * p0 * lower(x0) + part * o0 * lower(y0), e1 = 0.25f * p1 * upper(x0) + part * o1 * upper(y0);
    float e2 = 0.25f * p2 * lower(x1) + part * o2 * lower(y1), e3 = 0.25f * p3 * upper(x1) + part * o3 * upper(y1);
    e0 += of_partner(e0, 16); e1 += of_partner(e1, 16); e2 += of_partner(e2, 16); e3 += of_partner(e3, 16);
    const u32 s0 = mul2(g0, inside(x0)), s1 = mul2(g1, inside(x1));
    const u32 q0 = gates ? inside(g0) : mul2(g0, inside(y0)), q1 = gates ? inside(g1) : mul2(g1, inside(y1));
    rounded(0.5f * p0 * lower(s0), 0.5f * p1 * upper(s0), 0.5f * p2 * lower(s1), 0.5f * p3 * upper(s1), r, a0, b0, n0, n1);
    rounded((gates ? e0 : 0.5f * o0) * lower(q0), (gates ? e1 : 0.5f * o1) * upper(q0), (gates ? e2 : 0.5f * o2) * lower(q1), (gates ? e3 : 0.5f * o3) * upper(q1), r, a1, b1, n2, n3);
    const u32 h0 = mul2(x0, g0), h1 = mul2(x1, g1), k0 = mul2(y0, g0), k1 = mul2(y1, g1);
    mma8(d[0], d[1], d[2], d[3], h0, h1, t0);
    mma8(d[4], d[5], d[6], d[7], h0, h1, t1);
    mma8(d[8], d[9], d[10], d[11], k0, k1, t0);
    mma8(d[12], d[13], d[14], d[15], k0, k1, t1);
}

DEV void add_two(char* sum, u32 o, u32 p, u32 first, u32 second) {   // a view's two words into two rows, whose places are the halves of o. The words lie in different halves of a row
    const u32 x = (o & 0xFFFFu) | p, y = (o >> 16) | p;
    atomicAdd((u32*)(sum + x), first);
    atomicAdd((u32*)(sum + (x ^ 32u)), second);
    atomicAdd((u32*)(sum + y), first);
    atomicAdd((u32*)(sum + (y ^ 32u)), second);
}

// Where a kind's share of the second layer's gradient is added up: in shared memory, or with MIXED, whose sixteen kinds find no room there, at once in the card's
#define W2_OF(kind) (MIXED ? dw2 + (size_t)((kind) * TILES + t) * (32 * OUTS) : room->w2 + (((kind) >> 3) * 4 + ((kind) & 7) - low_bucket) * (32 * OUTS))

// One block of threads takes one tile of one table block (unit = block * 32 + tile): the views' gradients, their sums by row, and at the end the tile's step.
//   lo, mo, ve, mx: the other parts of the table, laid out like hi. used: the rows to step, as mark_rows() has them, or all if lazy is 0. last: gets this step's number for them, done + 1.
//   big [96 * 32][768 * 32]: 32-bit sums for blocks with more than WIN groups. order: the units, large ones first.
//   gzh [SLOTS][16] half floats: the gradient of the second layer's sums times a factor S. With NEST the same behind it for its tiles, whose lanes both answers teach. w2b [16][32][32][8]: its weights times what turns a lane's gradient into the lane's units,
//   dcommon [COMMON][32][768][32]: the gradient of the shared parts is added to it. gain [1024]: a lane's unit. gx [GT][SLOTS][16] words out: gradients for the relation table. dw2 [16][1024][9] out, dbias [1024] out in units.
// A warp takes a group, eight views at a time. A thread has four lanes of two of them, so a warp has two sets of 16 lanes and every product has lanes for its rows and views for its columns.
extern "C" __global__ __launch_bounds__(BW * 32, 1) void backward(uint4* hi, uint4* lo, uint4* mo, uint4* ve, uint4* mx, int* big, const int* order, const int* bg, const int* most, const int* gkind,
                                                               const uint4* lists, const int* dense, const int* sets, const u32* mask, const u32* cc, const u32* gzh, const uint4* w2b, const float* gain, u32* gx,
                                                               float* dw2, int* dbias, const u32* used, int* last, int lazy, int done, float rate, float b1, float b2, float eps, float root, int seed, float push, float rise, float fall
#if COMMON
                                                               , float* dcommon
#endif
                                                               ) {
    const int unit = order[blockIdx.x], b = unit >> 5, t = unit & 31, king = JOINED ? 64 : KING_ROW(b);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, q = lane >> 2, s = lane & 3;
    for (int i = tid; i < (int)(sizeof(Room) / 16); i += BW * 32) ((uint4*)room)[i] = make_uint4(0u, 0u, 0u, 0u);
    __syncthreads();
    const int g0 = bg[b], g1 = bg[b + 1], low_bucket = MIXED ? 0 : b < 32 ? 6 : b < 64 ? 3 : 0;   // the buckets that a phase can have: 6 and 7, 3 to 6, 0 to 2
    const u32 p = (u32)((s & 1) * 8 + q) * 4u;   // the word of a row that this thread adds to first. Neighbouring views begin with different halves
    char* const sum = (char*)room->sum;
    int* const bigt = big + (size_t)unit * (ROWS * 32);
    int kind = -1, moved = 0;
    u32 r = mixed((u32)seed * 0x9E3779B1u + (u32)(unit * (BW * 32) + tid)) | 1u;
    uint4 f0 = make_uint4(0u, 0u, 0u, 0u), f1 = f0;
    const int many = sets[b];
    const u32* const gzt = gzh + (t >= NEST0 && t < NEST ? SLOTS * 8 : 0);
    const u32 half = q & 1 ? 0x7632u : 0x5410u;
    float e[2][DENSE / 8][4];   // the dense rows' sums: the thread's two lanes of each half of the tile by the rows 2s and 2s + 1 of each set
#pragma unroll
    for (int k = 0; k < DENSE / 8; ++k)
#pragma unroll
        for (int i = 0; i < 4; ++i) e[0][k][i] = e[1][k][i] = 0.f;
    float d[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) d[j] = 0.f;
    for (int from = g0; from < g1; from += WIN) {
        if (from > g0) {   // more views follow, so the sums move into 32 bits
            for (int k = tid; k < ROWS * 16; k += BW * 32) {
                const u32 v = room->sum[k];
                int x = low(v), y = high(v);
                if (moved) { x += bigt[2 * k]; y += bigt[2 * k + 1]; }
                bigt[2 * k] = x;
                bigt[2 * k + 1] = y;
                room->sum[k] = 0u;
            }
            moved = 1;
            __syncthreads();
        }
        u32 kings0 = 0u, kings1 = 0u;   // the view's own king is in every view, so its row's sum is taken in registers
        for (int g = from + warp, to = imin(from + WIN, g1); g < to; g += BW) {
            const int k1 = gkind[g], words = (most[g] + 1) >> 1;
            if (k1 != kind) {
                if (kind >= 0) put_w2(W2_OF(kind), d, q, s);
                kind = k1;
                const uint4* f = w2b + ((size_t)(kind * TILES + t) * 32 + lane) * 2;
                f0 = f[0];
                f1 = f[1];
            }
            const u32 *c = cc + ((size_t)t * (SLOTS / 16) + g) * 128 + s * 16 + q, *z = gzt + ((size_t)g * 16 + (q >> 1) + (q & 1) * 8) * 8 + s;
            const u16* zt = (const u16*)gzt + ((size_t)g * 16 + s) * 16 + q;
            const uint4* l = lists + ((size_t)g * 16 + s) * 4;
            const u32* ms = mask + ((size_t)g * 16 + s) * 4 + (q >> 1);
            u32 first[4], second[4];   // a view's word for the half of a row that this thread adds to first, and its other one
#pragma unroll
            for (int h = 0; h < 2; ++h) {   // the thread's own views are h * 4 + s and the one 8 places behind it
                const u32 x0 = c[h * 64], x1 = c[h * 64 + 8], z0 = z[h * 32], z1 = z[h * 32 + 4];
                const u32 t0 = zt[h * 64] | (u32)zt[h * 64 + 128] << 16, t1 = zt[h * 64 + 8] | (u32)zt[h * 64 + 136] << 16;
                u32 a0, a1, e0, e1, n0, n1, n2, n3, ra0 = 0u, ra1 = 0u, re0 = 0u, re1 = 0u;
                if (GATED == 2) {
                    fours(q >= 4, x0, x1, f0, f1, z0, z1, t0, t1, d, r, a0, e0, n0, n1, a1, e1, n2, n3);
                } else if (GATED) {
                    two_pairs(x0, x1, f0, z0, z1, t0, t1, d, r, a0, e0, n0, n1, a1, e1, n2, n3);
                } else {
                    two_lanes(x0, f0, z0, z1, t0, t1, d, r, a0, e0, n0, n1, push, rise, fall, t < GT, ra0, re0);
                    two_lanes(x1, f1, z0, z1, t0, t1, d + 8, r, a1, e1, n2, n3, push, rise, fall, t < GT, ra1, re1);
                }
                const u32 m = __byte_perm(ms[h * 16], ms[h * 16 + 32], half);   // row 8k + q of both views in the bits k of the two halves
#pragma unroll
                for (int k = 0; k < DENSE / 8; ++k) {
                    if (k >= many) break;
                    const u32 x = two_of(m, k);
                    mma8(e[0][k][0], e[0][k][1], e[0][k][2], e[0][k][3], n0, n1, x);
                    mma8(e[1][k][0], e[1][k][1], e[1][k][2], e[1][k][3], n2, n3, x);
                }
                kings0 += a0 + e0;
                kings1 += a1 + e1;
                if (GATED == 2 ? t < 4 * GT && q < 4 : GATED ? t < 2 * GT : t < GT) {
                    u32* w = gx + ((size_t)relation_tile(t) * SLOTS + (size_t)g * 16 + h * 4 + s) * 16 + q + (GATED ? relation_quarter(t, 0) * 4 : 0);
                    w[0] = BYTES ? ra0 : a0;
                    w[128] = BYTES ? re0 : e0;
                    if (!GATED) {
                        w[8] = BYTES ? ra1 : a1;
                        w[136] = BYTES ? re1 : e1;
                    }
                }
                first[2 * h] = s & 1 ? a1 : a0;
                second[2 * h] = s & 1 ? a0 : a1;
                first[2 * h + 1] = s & 1 ? e1 : e0;
                second[2 * h + 1] = s & 1 ? e0 : e1;
            }
            for (int j = 0; TABLES && j < words; j += 4) {
                const uint4 o[4] = {l[j >> 2], l[(j >> 2) + 32], l[(j >> 2) + 16], l[(j >> 2) + 48]};
#pragma unroll
                for (int k = 0; k < 4; ++k) add_two(sum, o[k].x, p, first[k], second[k]);
                if (j + 1 >= words) break;
#pragma unroll
                for (int k = 0; k < 4; ++k) add_two(sum, o[k].y, p, first[k], second[k]);
                if (j + 2 >= words) break;
#pragma unroll
                for (int k = 0; k < 4; ++k) add_two(sum, o[k].z, p, first[k], second[k]);
                if (j + 3 >= words) break;
#pragma unroll
                for (int k = 0; k < 4; ++k) add_two(sum, o[k].w, p, first[k], second[k]);
            }
        }
        atomicAdd(room->sum + king * 16 + q, kings0);
        atomicAdd(room->sum + king * 16 + 8 + q, kings1);
#pragma unroll
        for (int k = 0; k < DENSE / 8; ++k) {   // a one was 2.0, so the sums are twice what they should be
            if (k >= many) break;
            const int *at = dense + b * DENSE + k * 8 + 2 * s, r0 = at[0] * 16 + q, r1 = at[1] * 16 + q;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                float* x = e[i][k];
                atomicAdd(room->sum + r0 + i * 8, word((int)(x[0] * 0.5f), (int)(x[2] * 0.5f)));
                atomicAdd(room->sum + r1 + i * 8, word((int)(x[1] * 0.5f), (int)(x[3] * 0.5f)));
                x[0] = x[1] = x[2] = x[3] = 0.f;
            }
        }
        __syncthreads();
    }
    if (kind >= 0) put_w2(W2_OF(kind), d, q, s);
    __syncthreads();
    for (int i = tid; !MIXED && i < 8 * 32 * OUTS; i += BW * 32) {
        const float x = room->w2[i];
        const int k = i / (32 * OUTS);
        if (x != 0.f) atomicAdd(dw2 + (size_t)(((k >> 2) * 8 + (k & 3) + low_bucket) * TILES + t) * (32 * OUTS) + i - k * (32 * OUTS), x);
    }
    if (tid < 16) {   // the king's row is in every view, so its sum is the bias's as well
        const int i = king * 16 + tid;
        const u32 v = room->sum[i];
        atomicAdd(dbias + t * 32 + 2 * tid, low(v) + (moved ? bigt[2 * i] : 0));
        atomicAdd(dbias + t * 32 + 2 * tid + 1, high(v) + (moved ? bigt[2 * i + 1] : 0));
    }
    if (!TABLES) return;
    const Adam A = {rate, b1, b2, eps, root};
    const size_t base = (size_t)unit * (TWORDS / 4);
    for (int i = tid; i < ROWS * 4; i += BW * 32) {   // eight weights
        const int row = i >> 2, square = row & 63;
        if (row < 128 ? square == 0 || (!COUNTS && (square < 8 || square >= 56)) : !JOINED && row >> 6 == 10 && row != king) continue;   // no pawn ever stands there, and the view's own king has one square
        if (lazy && !(used[b * 24 + (row >> 5)] >> (row & 31) & 1u)) continue;
        if (SPLIT && (row < 128 ? (i & 3) < 2 : row < 640 && (i & 3) >= 2)) {   // these weights stay nought
            if (t == 0 && (i & 3) == 0) last[b * ROWS + row] = done + 1;
            continue;
        }
        if (t == 0 && (i & 3) == 0) last[b * ROWS + row] = done + 1;
        const size_t at = base + i;
        uint4 G = ((uint4*)room->sum)[i], H = hi[at], L = lo[at], M = mo[at], V = ve[at], X = mx[at], X0 = X;
        u32 *gw = &G.x, *hw = &H.x, *lw = &L.x, *mw = &M.x, *vw = &V.x, *xw = &X.x;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const u32 u = gw[j] + 0x80008000u;   // both sums counted from -32768, as the low bits of a float
            float x = __uint_as_float((u & 0xFFFFu) | 0x4B000000u) - 8421376.f, y = __uint_as_float(joined(u, 0x4B00u, 16)) - 8421376.f;
            if (moved) { x += (float)bigt[2 * (4 * i + j)]; y += (float)bigt[2 * (4 * i + j) + 1]; }
            int wa = (low(hw[j]) << 16) + low(lw[j]), wb = (high(hw[j]) << 16) + ((int)lw[j] >> 16);
            u32 ma = mw[j] & 0xFFFFu, mb = mw[j] >> 16, va = vw[j] & 0xFFFFu, vb = vw[j] >> 16, xa = xw[j] & 0xFFFFu, xb = xw[j] >> 16;
            const float* gn = gain + t * 32 + (i & 3) * 8 + 2 * j;
#if COMMON
#pragma unroll
            for (int k = 0; k < SHARED_PARTS; ++k) {
                int its = row;
                const int to = shared_by(b, k, its);
                float* const all = dcommon + (((size_t)(to * TILES + t) * ROWS + its) * 32 + (i & 3) * 8 + 2 * j);
                if (x != 0.f) atomicAdd(all, x * gn[0]);
                if (y != 0.f) atomicAdd(all + 1, y * gn[1]);
            }
#endif
            wa = step(wa, ma, va, xa, x * gn[0], A, next(r));
            wb = step(wb, mb, vb, xb, y * gn[1], A, next(r));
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
