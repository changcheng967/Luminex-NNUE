// Records to the lists that the kernels of both tables read: every view's rows of the board table and of the relation table, in the order those kernels want.
// rows.h says what the rows mean and is the reference for this file. lists.py makes the tables and the numbers defined below.
//
// A warp works on one position at a time and every lane is one man of it, so that no lane waits for another position's longer way.
// Attacks. A row tells of two men one of which attacks the other, and there is never more than one row for such a pair in a view. So each man looks for the nearest
// man below himself on his file, both diagonals and to the left on his rank, each knight looks at his eight jumps, and every pair found that way is told once. codes
// holds what such a pair stands for, by the two men's rows of the board table, whichever of them comes first.
// Pawn shapes and the balance. Eight lanes a view work out one key each, and all keys are looked up at once in one book, where every key has a place of its own. The other sixteen lanes do the same
// for windows of two files where the vocabulary has them.
typedef unsigned long long u64;
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned char u8;
#define DEV static __device__ __forceinline__

#ifndef BOOK_BITS         // lists.py defines them for the network at hand. These only let the file compile by itself
#define BOOK_BITS 16
#define MOVE_BITS 13
#define BOOK_A 0x9E3779B1u
#define BOOK_B 0x85EBCA77u
#define BOOK_C 0xC2B2AE3Du
#define WARPS 16          // of a block, two blocks fill a multiprocessor
#define SHARE 256         // positions a block takes
#endif
#ifndef JOINED
#define JOINED 0          // 1: the view's own king has a row in the list as everybody has, since his region has several squares, see REGIONS in rows.h
#endif
#ifndef DOUBLE_FILES
#define DOUBLE_FILES 0    // 1: the book has windows of two files, see rows.h
#endif
#ifndef TOUCH
#define TOUCH 0           // 1: two pawns that touch tell the row of their two by two squares in the place of their pair's, see rows.h
#endif
#define FROM_BOOK (DOUBLE_FILES ? 14 : 7)   // a view's rows that come out of the book
#ifndef COUNTS
#define COUNTS 0          // 1: rows for the men that are gone stand in the board's lists, see rows.h
#endif
#ifndef SHELTER
#define SHELTER 0         // 1 to 4: the row of the view's own king says which pawns stand before him, or before both kings, see rows.h
#endif
#ifndef TOLD
#define TOLD 0            // 1 to 3: some men have another row by how they stand to the pawns, see rows.h
#endif
#ifndef CELLS
#define CELLS 0           // 1 or 2: codes has a whole table for each of three answers to a slow question, by which busy attacks choose among several rows, see rows.h
#endif
#define PAIRS (87 - FROM_BOOK)              // pairs of men that are told, about 60 are the most seen. With the rows from the book and nine zeros they fill a list of 96

// The bits of a man's word: his row of the board table in White's view (0 to 9) and in Black's (16 to 25), his square (26 to 31) and what he does
#define FAR_LINE (1u << 10)    // attacks along files and ranks
#define NEAR_LINE (1u << 11)   // the same or only the next square
#define FAR_DIAGONAL (1u << 12)
#define NEAR_DIAGONAL (1u << 13)   // in Work::man upward, in the man's own lane downward, which differs for pawns
#define KNIGHT (1u << 14)
#define NEAR_OTHER_WAY (1u << 15)  // NEAR_DIAGONAL in the other direction

// Where codes holds the rows that do not come from a pair
#define FIRST_PASSED (768 * 1024)
#define PASSED_ONE_SIDE 5184
#define FIRST_COARSE (FIRST_PASSED + 2 * PASSED_ONE_SIDE)
#define LAST_BALANCE (FIRST_COARSE + 1296)
#define FIRST_ON_TWO (LAST_BALANCE + 1)    // coarse shapes on two files
#define FIRST_TOUCH (FIRST_ON_TWO + 252)   // two by two squares by their place and contents
#define ONE_TABLE (FIRST_TOUCH + 35 * 81)  // of codes
// What codes and book hold for a row, 0 for none: its entry in uses (0 to 15), then for the first three parts eight times 0 for a hot row with an even place, 1 for one with an odd
// place, 2 or 3 (16 to 20) and the last bit
#define LAST_PART (1u << 21)
#define COUNTED 22

DEV u32 pawn_of(u32 word) { const u32 kind = word >> 6 & 15u; return word && kind < 2u ? kind + 1u : 0u; }   // 1 White's, 2 Black's, 0 no pawn or nobody
DEV u32 turned_round(u32 pawn) { return pawn ? 3u - pawn : 0u; }
DEV u32 contents(u32 ll, u32 lr, u32 ul, u32 ur, int mirrored) { return mirrored ? lr + 3u * ll + 9u * ur + 27u * ul : ll + 3u * lr + 9u * ul + 27u * ur; }

struct Tables {            // the same for all blocks, copied into shared memory
    uint4 kind[16];        // by a man's code: his word but for the square, as his own lane and as the others see it, then what he adds to the two sums
    uint2 below[3][64];    // the squares below one on its file, on the diagonal to the right and on that to the left
    uint2 ahead[2][64];    // where an enemy's pawn stops one of White's or Black's from being passed
    u8 jump[64][8];        // a knight's jumps as places in Work::man, 0 for none
};

struct __align__(16) Work {   // a warp's
    u32 man[66];           // by square + 1, 0 where nobody stands
    u32 knight[4], unused[2];
    uint2 pair[PAIRS + 5];
    u8 square[64];         // of the men in their order. The second half has the rows for the men that are gone, as White's view has them
};
static_assert(sizeof(Tables) == 3328 && sizeof(Work) % 16 == 0, "lists.py lays the tables out so, and the workspace is cleared in pieces of 16 bytes");

DEV int imin(int a, int b) { return a < b ? a : b; }
DEV int imax(int a, int b) { return a > b ? a : b; }
DEV int iabs(int a) { return a < 0 ? -a : a; }
DEV int bits(u32 x) { return __popc(x); }
DEV int highest(u32 x) { int r; asm("bfind.u32 %0, %1;" : "=r"(r) : "r"(x)); return r; }   // -1 for 0
DEV int king_steps(int a, int b) { return imax(iabs((a & 7) - (b & 7)), iabs((a >> 3) - (b >> 3))); }

DEV u32 those(bool p) {   // the lanes of the warp in which p holds
    u32 r;
    asm volatile("{ .reg .pred p; setp.ne.b32 p, %1, 0; vote.sync.ballot.b32 %0, p, 0xffffffff; }" : "=r"(r) : "r"((u32)p));
    return r;
}

DEV void together() { asm volatile("bar.warp.sync 0xffffffff;" ::: "memory"); }   // what one lane wrote to shared memory the others may read after this

DEV u32 of_lane(u32 x, int lane) {
    u32 r;
    asm volatile("shfl.sync.idx.b32 %0, %1, %2, 31, 0xffffffff;" : "=r"(r) : "r"(x), "r"(lane));
    return r;
}

DEV u32 of_partner(u32 x, int apart) {
    u32 r;
    asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;" : "=r"(r) : "r"(x), "r"(apart));
    return r;
}

DEV u32 up_to_here(u32 x) {   // the sum over the lanes up to this one
#pragma unroll
    for (int k = 1; k < 32; k *= 2) asm volatile("{ .reg .pred p; .reg .u32 y; shfl.sync.up.b32 y|p, %0, %1, 0, 0xffffffff; @p add.u32 %0, %0, y; }" : "+r"(x) : "r"(k));
    return x;
}

#ifdef __clang__
DEV u32 next_number(u32* p) { return __atomic_fetch_add(p, 1u, __ATOMIC_RELAXED); }   // for check.sh alone
#else
DEV u32 next_number(u32* p) { return atomicInc(p, ~0u); }   // atomicAdd of a constant would become a sum over the warp
#endif

DEV u32 over_all(u32 x) {
#pragma unroll
    for (int k = 1; k < 32; k *= 2) x += of_partner(x, k);
    return x;
}

DEV u32 three_files(u32 lo, u32 hi, int shift) {   // the pawns of three neighbouring files as eighteen bits, rank by rank from the second
    u32 x = (u32)((((u64)hi << 32) | lo) >> shift) & 0x07070707u, y = (hi >> shift) & 0x0707u;
    x = (x | (x >> 5)) & 0x003F003Fu;
    x = (x | (x >> 10)) & 0xFFFu;
    y = (y | (y >> 5)) & 0x3Fu;
    return x | (y << 12);
}

DEV u32 two_files(u32 lo, u32 hi, int shift, bool turned) {   // the pawns of two neighbouring files as twelve bits, turned: the files change places
    u32 x = (u32)((((u64)hi << 32) | lo) >> shift) & 0x03030303u, y = (hi >> shift) & 0x0303u;
    x = (x | (x >> 6)) & 0x000F000Fu;
    x = ((x | (x >> 12)) & 0xFFu) | (((y | (y >> 6)) & 0xFu) << 8);
    return turned ? ((x & 0x555u) << 1) | ((x >> 1) & 0x555u) : x;
}

DEV int left_row(int kind, int left) { const int k = kind ? 6 + 2 * kind + left : left; return k < 7 ? k + 1 : k + 49; }   // as in rows.h

DEV int told_of(const u64* pawns, int s, int code) {   // as in rows.h
    const int black = code > 5, kind = code % 6, up = black ? 7 - (s >> 3) : s >> 3;
    const u64 mine = pawns[black], its = pawns[!black], file = 0x0101010101010101ull << (s & 7), beside = (file & 0xFEFEFEFEFEFEFEFEull) >> 1 | (file & 0x7F7F7F7F7F7F7F7Full) << 1;
    const u64 ahead = black ? (1ull << (s & 56)) - 1 : ~0ull << (s & 56) << 8;   // the ranks that lie before him
    if (TOLD == 1) return kind != 3 || up || mine & file ? 0 : its & file ? 1 : 2;
    return kind == (TOLD == 2 ? 0 : 1) && (up == 3 || up == 4) && !(its & ahead & (TOLD == 2 ? file | beside : beside));
}
DEV int told_row(int place, int answer) {   // place: his usual row's in the block, as either side sees him
    const int side = place & 64, last = TOLD == 1 ? answer == 2 : ((place >> 3 & 7) == 3) == (side != 0), row = side + 56 * last + (place & 7);
    return !answer ? place : row ? row : TOLD == 1 ? 56 : place;
}

DEV u32 mirrored(u32 x) { return ((x & 0x9249u) << 2) | ((x >> 2) & 0x9249u) | (x & 0x12492u); }   // the first and third of those files change places

DEV u32 kind_of(u32 o, u32 e, int files) {   // what the pawns do on a file, as file_kind() in rows.h. Its places in a window of so many files
    return !o ? (e ? 2 : 0) : !e ? 1 : (o << files) & e ? 3 : e > (o & (0u - o)) ? 4 : 5;
}
DEV u32 file_kind(u32 own, u32 other, int f) { return kind_of(own & (0x9249u << f), other & (0x9249u << f), 3); }
DEV u32 kind_on_two(u32 own, u32 other, int f) { return kind_of(own & (0x555u << f), other & (0x555u << f), 2); }

// rec: records of 32 bytes. view_slot [2n]: the slots of White's views, then of Black's. small: Tables, then rays [8][64]. codes, moves and book: see lists.py.
// lists [slots][32]: the rows of a view's men in the board table as places in a tile (64 bytes a row) without its own king, first those with an even number or first those
// with an odd one by the slot, so that neighbouring slots differ in it, then with COUNTS those for the men that are gone, then zeros. Each of these has a free place, since its man has none.
// uses [slots][96]: its rows of the relation table in four parts. First those with a place below HOT as places in a tile, ordered by parity as in lists, then those with a
// place below MID and those with one below 65536, by their place, then the others by their place less 65536. Zeros fill up the first three to a multiple of four.
// counts [slots]: where the four parts end, a byte each.
extern "C" __global__ __launch_bounds__(WARPS * 32, 32 / WARPS) void make_lists(const u32* rec, const int* view_slot, const u32* small, const u32* codes, const u16* moves,
                                                                                const uint2* book, u16* lists, u16* uses, u32* counts, int n) {
    __shared__ Tables table;
    __shared__ Work room[WARPS];
    __shared__ u32 taken;
    const int tid = threadIdx.x, lane = tid & 31;
    const u32 me = 1u << lane, before = me - 1u;
    const int part = imin(lane >> 2, 3) * 8;   // lanes 0 to 11 fill up the first three parts, four lanes each
    Work& W = room[tid >> 5];
    for (int i = tid; i < (int)(sizeof(Tables) / 4); i += WARPS * 32) ((u32*)&table)[i] = small[i];
    if (tid == 0) taken = 0;
    __syncthreads();
    const int first = (int)blockIdx.x * SHARE, end = imin(n, first + SHARE);

    for (;;) {
        u32 number = 0;
        if (lane == 0) number = next_number(&taken);
        const int i = first + (int)of_lane(number, 0);
        if (i >= end) break;

        // ---- the men: their squares by their order, then every man's word
        const u32* r = rec + (u64)i * 8;
        const u32 lo = r[0], hi = r[1], eight = r[2 + (lane >> 3)];
        const int slot[2] = {view_slot[i], view_slot[n + i]};
        if (lane < 18) ((uint4*)W.man)[lane] = make_uint4(0u, 0u, 0u, 0u);   // man and knight
        const int low = bits(lo), men = low + bits(hi), k0 = bits(lo & before), k1 = low + bits(hi & before);
        if (lo & me) W.square[k0] = (u8)lane;
        if (hi & me) W.square[k1] = (u8)(lane + 32);
        together();
        const bool on = lane < men;
        const int s = on ? W.square[lane] : 0;
        const u32 code = on ? (eight >> (4 * (lane & 7))) & 15u : 15u;
        const u32 white_king = those(code == 5), black_king = those(code == 11), left = those(!(s & 4));
        const int mw = (left & white_king) != 0, mb = (left & black_king) != 0;   // a king on files a to d: his view is mirrored
        const uint4 kind = table.kind[code];
        const u32 where = (u32)s * 0x04010001u ^ ((mw ? 7u : 0u) | (mb ? 63u : 56u) << 16);
        const u32 own = kind.x ^ where, seen = kind.y ^ where;
        if (on) W.man[s + 1] = seen;

        // ---- the board table's rows
        const u32 even = those(on && !(s & 1)), odd = those(on && (s & 1)), alike = s & 1 ? odd : even;
        const int rank = bits(alike & before), evens = bits(even);
        u32 gone = 0u;   // the lanes that have such a row: 0 to 4 for White's pawns, knights, bishops, rooks and queens, 5 to 9 for Black's
        if (COUNTS) {
            int still = 8;
#pragma unroll
            for (int k = 0; k < 10; ++k) {
                const u32 x = those(code == (u32)(k + k / 5));
                if (lane == k) still = bits(x);
            }
            const int kind = lane % 5;
            gone = those(lane < 10 && still < (kind == 0 ? 8 : kind == 4 ? 1 : 2));
            if (gone & me) W.square[32 + bits(gone & before)] = (u8)(left_row(kind, still) + (lane < 5 ? 0 : 64));
            together();
        }
#if TOLD
        u32 half[4];   // the squares of White's pawns and of Black's, 32 a word
#pragma unroll
        for (int k = 0; k < 4; ++k) half[k] = code == (k > 1 ? 6u : 0u) && (s >> 5) == (k & 1) ? 1u << (s & 31) : 0u;
#pragma unroll
        for (int k = 1; k < 32; k *= 2)
#pragma unroll
            for (int i = 0; i < 4; ++i) half[i] |= of_partner(half[i], k);
        const u64 pawns[2] = {(u64)half[1] << 32 | half[0], (u64)half[3] << 32 | half[2]};
        const int answer = on ? told_of(pawns, s, (int)code) : 0;
#endif
#pragma unroll
        for (int v = 0; v < 2; ++v) {
            const u32 king = v ? black_king : white_king;
            const int begins = (slot[v] ^ (slot[v] >> 1) ^ (v ? mb : mw)) & 1;   // whether men on odd or on even squares come first
            const int ahead = (begins ? men - evens : evens) - (((begins ? odd : even) & king) != 0);
            int j = rank - ((alike & before & king) != 0) + ((s & 1) != begins ? ahead : 0);
            u32 row = v ? (own >> 10) & 0xFFC0u : own << 6;
#if TOLD
            row = (u32)told_row((int)(row >> 6 & 1023u), answer) << 6;
#endif
            if (king & me) { j = men - 1; row = JOINED ? row : 0; }
#if SHELTER
            const int home = (int)of_lane((u32)s, highest(king)), beside = ((s & 7) - (home & 7)) * ((v ? mb : mw) ? -1 : 1), up = ((s >> 3) - (home >> 3)) * (v ? -1 : 1);
#if SHELTER == 4
            const int turned = (v ? mb : mw) ? 7 : 0, file = (home & 7) ^ turned, off = ((s & 7) ^ turned) - (file > 6 ? 6 : file);
            const bool its = code == (v ? 0u : 6u);
            int place = on && code == (v ? 6u : 0u) && off == 0 ? (up == 1 || up == 2 ? 1 : 0) : -1;
            if (on && its && up >= 1 && off >= -3 && off <= 1 && off != 0 && up <= (off < -1 ? 3 : 4)) place = off < 0 ? off + 5 : 5;
#elif SHELTER == 3
            const bool its = code == (v ? 0u : 6u);
            int place = on && (its || code == (v ? 6u : 0u)) && beside >= -1 && beside <= 1 && up >= 1 && up <= (its ? 4 : 2) ? (its ? 4 : 1) + beside : -1;
#else
            int place = on && code == (v ? 6u : 0u) && beside >= -1 && beside <= 1 && (up == 1 || (SHELTER == 1 && up == 2)) ? up * 3 + beside - 2 : -1;
#endif
#if SHELTER == 2
            const int there = (int)of_lane((u32)s, highest(v ? white_king : black_king)), aside = ((s & 7) - (there & 7)) * ((v ? mb : mw) ? -1 : 1);
            if (on && code == (v ? 0u : 6u) && aside >= -1 && aside <= 1 && ((s >> 3) - (there >> 3)) * (v ? -1 : 1) == -1) place = 4 + aside;
#endif
            u32 shelter = 0u;
#pragma unroll
            for (int i = 0; i < 6; ++i) shelter |= those(place == i) ? 1u << i : 0u;
            if (SHELTER == 4) shelter = (shelter & 62u) | ((shelter & 3u) == 0u);   // no own pawn on the file
            if (king & me) row = (640u + shelter) << 6;
#endif
            if (!on) { j = lane; row = 0; }
            const int e = j - (men - 1 + JOINED);   // which of these rows this place has
            if (COUNTS && (!on || (king & me)) && e >= 0 && e < bits(gone)) row = (W.square[32 + e] ^ (v ? 64u : 0u)) << 6;
            lists[(u64)slot[v] * 32 + j] = (u16)row;
        }

        // ---- pairs of men one of which attacks the other: the man before me on my rank, the nearest ones below me, and what four knights jump to
        const bool jumps = own & KNIGHT;
        const int j = bits(those(jumps) & before);
        if (jumps && j < 4) W.knight[j] = own;
        together();
        const u32 left_one = of_lane(seen, (lane + 31) & 31);
        const bool told = on && lane && (s ^ (left_one >> 26)) < 8 && ((own | left_one) & (s - (int)(left_one >> 26) == 1 ? NEAR_LINE : FAR_LINE));
        u32 lower[3];
        bool tells[3];
#if TOUCH
        uint2 pair_of[3];   // the two men, or where codes holds a row
#endif
#pragma unroll
        for (int d = 0; d < 3; ++d) {
            const uint2 ray = table.below[d][s];
            const u32 u = ray.y & hi, l = ray.x & lo;
            const int cell = highest(u ? u : l) + (u ? 33 : 1);
            lower[d] = W.man[cell];
            const bool next = cell == s + (d == 0 ? -7 : d == 1 ? -6 : -8);
            tells[d] = cell && ((own | lower[d]) & (d == 0 ? (next ? NEAR_LINE : FAR_LINE) : (next ? NEAR_DIAGONAL : FAR_DIAGONAL)));
#if TOUCH
            pair_of[d] = make_uint2(own, lower[d]);
            if (d && tells[d] && pawn_of(own) && pawn_of(lower[d])) {
                // the four squares: this pawn above on the left with d = 1 and on the right with d = 2, the other one below on the other side, and two more
                const bool on_left = d == 1;
                const u32 beside = pawn_of(W.man[on_left ? s + 2 : s]), under = pawn_of(W.man[s - 7]), upper = pawn_of(own), low = pawn_of(lower[d]);
                if (!on_left && beside && under && (beside == 2u || under == 1u)) tells[d] = false;   // these two touch as well, and the pair whose upper pawn stands on the left tells of all four
                const u32 ll = on_left ? under : low, lr = on_left ? low : under, ul = on_left ? upper : beside, ur = on_left ? beside : upper;
                const int file = (s & 7) - !on_left, rank = (s >> 3) - 2;
                const u32 x = FIRST_TOUCH - FIRST_PASSED + (rank * 7 + (mw ? 6 - file : file)) * 81 + contents(ll, lr, ul, ur, mw);
                const u32 y = FIRST_TOUCH - FIRST_PASSED + ((4 - rank) * 7 + (mb ? 6 - file : file)) * 81 + contents(turned_round(ul), turned_round(ur), turned_round(ll), turned_round(lr), mb);
                pair_of[d] = make_uint2((768u + (x >> 10)) | (768u + (y >> 10)) << 16, (x & 1023u) | (y & 1023u) << 16);
            }
#endif
        }
        const u32 knight = W.knight[lane >> 3], target = W.man[table.jump[knight >> 26][lane & 7]];
        const bool hits = knight && target && !((target & KNIGHT) && target < knight);   // of two knights the one on the lower square tells
        const u32 mine = (u32)told + tells[0] + tells[1] + tells[2] + hits + kind.z, up_to = up_to_here(mine), total = of_lane(up_to, 31), pieces = total >> 8;
        u32 to = (up_to - mine) & 255u, np = total & 255u;
        if (to < PAIRS) {
            if (told) W.pair[to++] = make_uint2(own, left_one);
#pragma unroll
            for (int d = 0; d < 3; ++d)
#if TOUCH
                if (tells[d]) W.pair[to++] = pair_of[d];
#else
                if (tells[d]) W.pair[to++] = make_uint2(own, lower[d]);
#endif
            if (hits) W.pair[to] = make_uint2(knight, target);
        }
        for (u32 more = those(jumps && j >= 4); more; more &= more - 1) {   // a fifth knight and further ones
            const u32 k = of_lane(own, highest(more & (0u - more))), t = lane < 8 ? W.man[table.jump[k >> 26][lane]] : 0u;
            const u32 found = those(t && !((t & KNIGHT) && t < k));
            to = np + bits(found & before);
            if ((found & me) && to < PAIRS) W.pair[to] = make_uint2(k, t);
            np += bits(found);
        }
        np = np < PAIRS ? np : PAIRS;

        // ---- both sides' pawns as boards, who is passed, and the counts that the balance needs
        const u32 pawns_w = those(code == 0), pawns_b = those(code == 6);
        const u32 wl = those((lo & me) && (pawns_w >> (k0 & 31) & 1u)), wh = those((hi & me) && (pawns_w >> (k1 & 31) & 1u));
        const u32 bl = those((lo & me) && (pawns_b >> (k0 & 31) & 1u)), bh = those((hi & me) && (pawns_b >> (k1 & 31) & 1u));
        const bool black = code == 6, pawn = black || code == 0;
        const uint2 ahead = table.ahead[black][s];
        const bool passed = pawn && !((ahead.x & (black ? wl : bl)) | (ahead.y & (black ? wh : bh)));
        const u32 light = (u32)(s ^ (s >> 3)) & 1u;
        const u32 pawn_sums = over_all(pawn ? (kind.w << (s & 4)) + (passed ? kind.w << 16 : 0u) : light ? kind.w : 0u);
        const u32 queen_w = those(code == 4) != 0, queen_b = those(code == 10) != 0;

        // ---- keys: lanes 0 to 5 have the windows of White's view, 6 its balance and 7 its balance in the coarse form, 8 to 15 the same of Black's view
        const int item = lane & 7;
        const bool v = lane & 8;
        const int m = v ? mb : mw;
        const u32 order = v ? 0x0123u : 0x3210u;   // Black counts the ranks from the other end
        const int shift = 8 + (m ? 5 - item : item);
        u32 a = three_files(__byte_perm(v ? bh : wl, 0u, order), __byte_perm(v ? bl : wh, 0u, order), shift & 31);
        u32 b = three_files(__byte_perm(v ? wh : bl, 0u, order), __byte_perm(v ? wl : bh, 0u, order), shift & 31);
        if (m) { a = mirrored(a); b = mirrored(b); }
        u32 key_lo = (a << 18) | b, key_hi = ((u32)item << 4) | (a >> 14);
        {
            const u32 two = ((pieces >> 1) | (pieces >> 2) | (pieces >> 3)) & 0x111111u;   // knights, bishops and rooks: none, one, or two and more
            const u32 few = (pieces & 0x111111u & ~two) | (two << 1);
            const u32 six = (few & 0x003003u) | ((few >> 2) & 0x00C00Cu) | ((few >> 4) & 0x030030u);
            const u32 sides = v ? (six >> 12) | ((six & 63u) << 6) : (six & 63u) | ((six >> 6) & 0xFC0u);
            const u32 rest = (v ? queen_b | (queen_w << 1) : queen_w | (queen_b << 1)) | (u32)((pieces & 0x0F00F0u) == 0x010010u && ((pawn_sums >> 20) & 15u) == 1u) << 2;
            const u32 four = ((pawn_sums >> 2) | (pawn_sums >> 3)) & 0x1111u;   // pawns by side and half of the board, up to four
            u32 halves = (pawn_sums & 0x3333u & ~(four * 3u)) | (four << 2);
            if (v) halves = (halves >> 8) | ((halves & 255u) << 8);
            if (m) halves = ((halves >> 4) & 0x0F0Fu) | ((halves & 0x0F0Fu) << 4);
            const u32 pw = (u32)imin((int)((pawn_sums >> 16) & 15u), 2), pb = (u32)imin((int)((pawn_sums >> 24) & 15u), 2);
            const u32 many = (pawn_sums & 0x0F0Fu) + ((pawn_sums >> 4) & 0x0F0Fu);
            const u32 both = v ? (many >> 8) | ((many & 15u) << 4) : (many & 15u) | ((many >> 4) & 0xF0u);
            const u32 exact = sides | (halves << 12) | ((v ? pb : pw) << 28) | ((v ? pw : pb) << 30);
            const u32 coarse = sides | (both << 12) | (u32)(!(pawn_sums & 0x0F0Fu) || !(pawn_sums & 0xF0F0u)) << 20;
            if (item == 6) { key_lo = exact; key_hi = 0x60u | rest; }
            if (item == 7) { key_lo = coarse; key_hi = 0x70u | rest; }
        }
        const bool two = DOUBLE_FILES && (lane & 16) && item < 7;   // lanes 16 to 22 have the windows of two files of White's view, 24 to 30 those of Black's
        if (two) {
            const int at = 8 + (m ? 6 - item : item);
            key_lo = (two_files(__byte_perm(v ? bh : wl, 0u, order), __byte_perm(v ? bl : wh, 0u, order), at, m) << 18) | two_files(__byte_perm(v ? wh : bl, 0u, order), __byte_perm(v ? wl : bh, 0u, order), at, m);
            key_hi = 0x80u | ((u32)item << 4);
        }

        // ---- the book. A shape that is not in it has a coarse row by what the pawns do on each file, a balance the coarse one or the last
        const u32 h = key_lo * BOOK_A + key_hi * BOOK_B;
        const uint2 e = book[((h * BOOK_C >> (32 - BOOK_BITS)) + moves[h >> (32 - MOVE_BITS)]) & ((1u << BOOK_BITS) - 1u)];
        u32 found = e.x == key_lo && (e.y & 255u) == key_hi ? e.y >> 8 : 0u;
        const bool must = item < 7 && !two;
        if (those(!found && must)) {
            const u32 second = of_partner(found, 1);
            const u32 file = file_kind(a, b, 0) * 36 + file_kind(a, b, 1) * 6 + file_kind(a, b, 2);
            if (!found && must) found = item == 6 && second ? second : codes[item == 6 ? LAST_BALANCE : FIRST_COARSE + item * 216 + file];
        }
        if (DOUBLE_FILES && two && !found) {
            const u32 o = key_lo >> 18, e = key_lo & 0xFFFu;
            found = codes[FIRST_ON_TWO + item * 36 + kind_on_two(o, e, 0) * 6 + kind_on_two(o, e, 1)];
        }

        // ---- passed pawns from their fifth rank on: two of them at a time, eight lanes for each of the squares before it and at the end of its file
        const u32 far = those(passed && (black ? s < 32 : s >= 32));
        if (far) {
            const u32 king_w = of_lane(own, highest(white_king)) >> 26, king_b = of_lane(own, highest(black_king)) >> 26;
            const int d = lane & 7;
            const int step = (int)((0x07090801u >> (8 * (d & 3))) & 255u) * (d & 4 ? -1 : 1);   // right, up, up right, up left and their opposites
            const u32 slides = d & 2 ? FAR_DIAGONAL : FAR_LINE, reaches = !(d & 2) ? NEAR_LINE : d & 4 ? NEAR_DIAGONAL : NEAR_OTHER_WAY;
            for (u32 rest = far; rest;) {
                const u32 one = rest & (0u - rest), left_over = rest ^ one, two = left_over & (0u - left_over), my = lane & 16 ? two : one;
                rest = left_over ^ two;
                const u32 p = of_lane(own, highest(my ? my : one));
                const int q = (int)(p >> 26), c = (int)(p >> 6) & 1, f = q & 7;   // c: whose pawn it is, 1 for Black's
                const int next = c ? q - 8 : q + 8, last = c ? f : f + 56, at = lane & 8 ? last : next;
                const uint2 ray = ((const uint2*)(small + sizeof(Tables) / 4))[d * 64 + at];
                const u32 l = ray.x & lo, u = ray.y & hi;
                const int cell = d & 4 ? highest(u ? u : l) + (u ? 33 : 1) : highest(l ? l & (0u - l) : u & (0u - u)) + (!l && u ? 33 : 1);
                const u32 x = W.man[cell], y = W.man[table.jump[at][d]];
                const bool hit = (x && (int)(x >> 6 & 1u) != c && (x & (cell == at + 1 + step ? reaches : slides))) || ((y & KNIGHT) && (int)(y >> 6 & 1u) != c);
                const u32 hits = those(hit) >> (lane & 16);
                const u32 man = W.man[next + 1], enemy = c ? pieces & 0xFFFu : pieces >> 12;
                const int state = man ? ((int)(man >> 6 & 1u) != c ? 3 : 2) : (hits & 255u) != 0;
                const int force = (enemy & 0xF00u) || (c ? queen_w : queen_b) ? 2 : enemy & 0x0FFu ? 1 : 0;
                int row = ((((c ? 7 - (q >> 3) : q >> 3) - 4) * 4 + imin(f, 7 - f)) * 4 + state) * 2 + ((hits >> 8 & 255u) != 0);
                row = (row * 6 + imin(imax(king_steps((int)(c ? king_w : king_b), last) - 1, 0), 5)) * 3 + imin(imax(king_steps((int)(c ? king_b : king_w), next) - 1, 0), 2);
                row = row * 3 + force;
                const u32 rw = (u32)(row + c * PASSED_ONE_SIDE), rb = (u32)(row + (1 - c) * PASSED_ONE_SIDE);
                const u32 to = np + (lane >> 4);
                if (!(lane & 15) && my && to < PAIRS) W.pair[to] = make_uint2((768u + (rw >> 10)) | (768u + (rb >> 10)) << 16, (rw & 1023u) | (rb & 1023u) << 16);
                np = (u32)imin((int)(np + 1 + (two != 0)), PAIRS);
            }
        }
        together();

#if CELLS == 1
        const u32 table_w = men >= 26 ? 0u : men >= 13 ? ONE_TABLE : 2u * ONE_TABLE, table_b = table_w;
#elif CELLS == 2
        const u32 kw = of_lane((u32)s, highest(white_king)), kb = of_lane((u32)s, highest(black_king)) ^ 56u;
        const u32 table_w = (kw > 15u ? 2u : (kw + 2u & 7u) < 4u ? 0u : 1u) * ONE_TABLE, table_b = (kb > 15u ? 2u : (kb + 2u & 7u) < 4u ? 0u : 1u) * ONE_TABLE;
#else
        const u32 table_w = 0u, table_b = 0u;
#endif

        // ---- the relation table's rows. Four sums run over the lanes at once, a byte each, and give every row its place in its part
        const int rounds = (int)(np + FROM_BOOK + 31) >> 5;   // of 32 rows, the first one with the rows from the book
        u32 entry[2][3] = {{0, 0, 0}, {0, 0, 0}}, sum[2][3], all[2] = {0, 0};
        const u32 of_black = of_partner(found, 8), two_white = DOUBLE_FILES ? of_lane(found, (lane + 9) & 31) : 0u, two_black = DOUBLE_FILES ? of_lane(found, (lane + 17) & 31) : 0u;
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            if (k >= rounds) break;
            const u32 x = (u32)(k * 32 + lane - FROM_BOOK);
            if (x < np) {
                const uint2 p = W.pair[x];
                entry[0][k] = codes[table_w + (((p.x << 10) & 0xFFC00u) | (p.y & 1023u))];
                entry[1][k] = codes[table_b + (((p.x >> 6) & 0xFFC00u) | ((p.y >> 16) & 1023u))];
            }
            if (k == 0 && lane < FROM_BOOK) { entry[0][0] = lane < 7 ? found : two_white; entry[1][0] = lane < 7 ? of_black : two_black; }
#pragma unroll
            for (int w = 0; w < 2; ++w) {
                const u32 t = up_to_here((entry[w][k] >> COUNTED) << (entry[w][k] >> 16 & 31u));
                sum[w][k] = all[w] + t;
                all[w] += of_lane(t, 31);
            }
        }
#pragma unroll
        for (int w = 0; w < 2; ++w) {
            const u32 n0 = all[w] & 255u, n1 = (all[w] >> 8) & 255u;
            const u32 many = (n0 + n1) | ((all[w] >> 8) & 0xFFFF00u), full = (many + 0x030303u) & 0xFCFCFCu, ends = (full * 0x010101u) & 0xFFFFFFu;
            const u32 start = ((slot[w] ^ (slot[w] >> 1)) & 1 ? n1 : n0 << 8) | (ends << 16);
            u16* out = uses + (u64)slot[w] * 96;
#pragma unroll
            for (int k = 0; k < 3; ++k) {
                if (k >= rounds) break;
                const u32 x = entry[w][k];
                if (x >> COUNTED) out[(((sum[w][k] + start) >> (x >> 16 & 31u)) & 255u) - 1u] = (u16)x;
            }
            if ((u32)(lane & 3) < (((full - many) >> part) & 3u)) out[((ends >> part) & 255u) - 1u - (lane & 3)] = 0;
            u32 end4 = ends >> 16;
            if (those((entry[w][0] | entry[w][1] | entry[w][2]) & LAST_PART)) {
#pragma unroll
                for (int k = 0; k < 3; ++k) {
                    const u32 last = those(entry[w][k] & LAST_PART);
                    if (last & me) out[end4 + bits(last & before)] = (u16)entry[w][k];
                    end4 += bits(last);
                }
            }
            if (lane == 0) counts[slot[w]] = ends | (end4 << 24);
        }
    }
}
