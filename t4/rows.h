// The rows that a position uses in the network's two tables, worked out from its 32-byte record for both of its views.
//
// A view is the board as one side sees it. Ranks are counted from that side's own back rank, and files are mirrored where its king stands on files
// a to d, so that a view's own king is always on files e to h. Every row is named by squares of the view and by own and other side.
// The board table has 96 blocks of 768 rows: a view uses one row for each man on the board (view_key gives the block, view_planes the rest), and with COUNTS rows for the men that are gone (left_row).
// The relation table has 121,724 rows: attacks between men and pairs of pawns (attack_rows), then the pawn shapes, the balance of material and
// the passed pawns (own_rows). A view uses 26 or 27 of them on average. More pawn shapes in the vocabulary are more rows.
//
// Known ideas in it: men by square and king place (HalfKA of shogi, then Stockfish's HalfKAv2_hm), blocks by the number of men (Triumviratus), attacks
// as inputs (Stockfish's threat inputs, which credit Monty, Yukari and PlentyChess), pairs of pawns (Pawnocchio, then Stockfish), one row for a
// whole local pattern (Michael Buro's Othello program Logistello).
//
// The functions compile for the card and for the processor. rows.py makes the tables they look things up in and has the same rows in plain
// numpy and Python to compare them with.
#ifndef T4_ROWS_H
#define T4_ROWS_H
typedef unsigned long long u64;
typedef unsigned int u32;
#ifdef __CUDACC__
#define HD static __device__ __forceinline__
#define HD_MEMBER __device__ __forceinline__
HD int count64(u64 x) { return __popcll(x); }
HD int first64(u64 x) { return __ffsll((long long)x) - 1; }
HD u64 reverse64(u64 x) { return __brevll(x); }
HD u64 swap64(u64 x) { return ((u64)__byte_perm((u32)x, 0u, 0x0123u) << 32) | __byte_perm((u32)(x >> 32), 0u, 0x0123u); }
#else
#define HD static inline
#define HD_MEMBER inline
HD int count64(u64 x) { return __builtin_popcountll(x); }
HD int first64(u64 x) { return __builtin_ctzll(x); }
HD u64 swap64(u64 x) { return __builtin_bswap64(x); }
HD u64 reverse64(u64 x) {
    x = ((x >> 1) & 0x5555555555555555ull) | ((x & 0x5555555555555555ull) << 1);
    x = ((x >> 2) & 0x3333333333333333ull) | ((x & 0x3333333333333333ull) << 2);
    x = ((x >> 4) & 0x0F0F0F0F0F0F0F0Full) | ((x & 0x0F0F0F0F0F0F0F0Full) << 4);
    return __builtin_bswap64(x);
}
#endif

// The hash tables of the network's two vocabularies: the number of keys, the multiplier and the shift that give a key's first slot. rows.py
// defines all six for the network at hand. The multipliers here only let the file compile by itself.
#ifndef SHAPE_KEYS
#define SHAPE_KEYS 37821
#define SHAPE_MUL 0x9E3779B97F4A7C15ull
#define SHAPE_SHIFT 47
#define BALANCE_KEYS 16278
#define BALANCE_MUL 0x9E3779B97F4A7C15ull
#define BALANCE_SHIFT 48
#endif
#ifndef DOUBLE_FILES
#define DOUBLE_FILES 0   // 1: the vocabulary of shapes has keys for windows of two files as well, those from 8 << 36 on, and coarse rows for the other shapes on two files
#endif
#ifndef TOUCH
#define TOUCH 0          // 1: a row for the exact pawns on each two by two squares in which pawns touch stands in the place of the pairs of pawns. TOUCH_LO and TOUCH_HI: which contents have one
#define TOUCH_LO 0ull
#define TOUCH_HI 0ull
#endif
// The relation table's parts: 54,472 attacks and 1,488 pairs of pawns, the pawn shapes (a row for each key, then 1,296 coarse ones, then 252 on two files), the balance
// (a row for each key, then one for every other balance), the passed pawns (the view's own ones, then the other side's)
#define FIRST_SHAPE 55960
#define COARSE_SHAPES 1296
#define COARSE_ON_TWO (DOUBLE_FILES ? 252 : 0)
#define FIRST_BALANCE (FIRST_SHAPE + SHAPE_KEYS + COARSE_SHAPES + COARSE_ON_TWO)
#define FIRST_PASSED (FIRST_BALANCE + BALANCE_KEYS + 1)
#define PASSED_ONE_SIDE 5184
#define FIRST_TOUCH (FIRST_PASSED + 2 * PASSED_ONE_SIDE)   // with TOUCH behind all others, 45 contents for each of 35 places

#define NOT_FILE_A 0xFEFEFEFEFEFEFEFEull
#define NOT_FILE_H 0x7F7F7F7F7F7F7F7Full
#define FILES_A_TO_D 0x0F0F0F0F0F0F0F0Full
#define LIGHT_SQUARES 0x55AA55AA55AA55AAull

HD int imin(int a, int b) { return a < b ? a : b; }
HD int imax(int a, int b) { return a > b ? a : b; }
HD int iabs(int a) { return a < 0 ? -a : a; }
HD u64 mirror(u64 x) { return reverse64(swap64(x)); }                                       // files a to h become h to a
HD u64 north(u64 x) { x |= x << 8; x |= x << 16; return x | (x << 32); }                      // x and all squares above it
HD u64 south(u64 x) { x |= x >> 8; x |= x >> 16; return x | (x >> 32); }                      // x and all squares below it
HD u64 with_neighbours(u64 x) { return x | ((x & NOT_FILE_A) >> 1) | ((x & NOT_FILE_H) << 1); }   // x and the squares left and right of it
HD u32 files_of(u64 x) { u32 y = (u32)(x | (x >> 32)); y |= y >> 16; return (y | (y >> 8)) & 255u; }
HD int king_steps(int a, int b) { return imax(iabs((a & 7) - (b & 7)), iabs((a >> 3) - (b >> 3))); }

struct Board { u64 occ, c0, c1, c2, c3; };   // the occupied squares and the four bits of every man's code (0 to 5 White's P N B R Q K, 6 to 11 Black's)

HD Board board_of(const u64* rec) {   // from a record's first three words: the occupied squares, then a code of four bits for each man in square order
    Board b = {rec[0], 0, 0, 0, 0};
    u64 codes = rec[1];
    int k = 0;
    for (u64 o = b.occ; o; o &= o - 1) {
        u64 x = o & (0 - o);
        u32 c = (u32)codes;
        if (c & 1) b.c0 |= x;
        if (c & 2) b.c1 |= x;
        if (c & 4) b.c2 |= x;
        if (c & 8) b.c3 |= x;
        codes = ++k == 16 ? rec[2] : codes >> 4;
    }
    return b;
}

HD int code_at(const Board& b, int s) {
    return (int)((b.c0 >> s) & 1) | (int)((b.c1 >> s) & 1) << 1 | (int)((b.c2 >> s) & 1) << 2 | (int)((b.c3 >> s) & 1) << 3;
}

HD int king_of(const Board& b, int black) {
    u64 kings = b.c0 & ((~b.c3 & b.c2 & ~b.c1) | (b.c3 & ~b.c2 & b.c1)), blacks = b.c3 | (b.c2 & b.c1);
    return first64(kings & (black ? blacks : ~blacks));
}

struct List {   // the rows of one view: the first cap of them are kept, all are counted
    int* out;
    int cap, n;
    HD_MEMBER void put(int row) { if (n < cap) out[n] = row; ++n; }
};

// ---- the board table

// The readout for a number of men, four of them to each. A run that softens the seams sets a bit in a record's flags, 6 for the readout below its own and 7 for the one above, see step.py
HD int readout_of(int men, int flags) { return ((men - 1) >> 2) + (flags >> 7 & 1) - (flags >> 6 & 1); }

// A network may join places of the king into regions, whose rows serve all of them, and choose its rows by one more fact. REGIONS is its table then, the block for each phase, each answer to
// FACT (its two CLASSES, or one with 0) and each of the 32 places, and the row of the view's own king tells where in his region he stands
#ifdef REGIONS
#ifdef __CUDACC__
static __constant__ const unsigned char BLOCK_OF[] = REGIONS;
#else
static const unsigned char BLOCK_OF[] = REGIONS;
#endif
HD int fact_of(const Board& b, int black) {
    const u64 pawns[2] = {b.occ & ~b.c3 & ~b.c2 & ~b.c1 & ~b.c0, ~b.c3 & b.c2 & b.c1 & ~b.c0};
    const int men = count64(b.occ);
    const u64 q[2] = {b.occ & ~b.c3 & b.c2 & ~b.c1 & ~b.c0, b.c3 & ~b.c2 & b.c1 & ~b.c0}, r[2] = {~b.c3 & ~b.c2 & b.c1 & b.c0, b.c3 & ~b.c2 & ~b.c1 & b.c0};
    const u64 beside = with_neighbours(1ull << king_of(b, black)), before = black ? beside >> 8 | beside >> 16 : beside << 8 | beside << 16;   // two ranks before the own king
    return FACT == 1 ? q[!black] != 0                                                         // the other side has a queen
         : FACT == 2 ? (q[0] | q[1]) != 0                                                     // somebody has one
         : FACT == 3 ? ((king_of(b, 0) ^ king_of(b, 1)) & 4) != 0                             // the kings stand on different halves of the board
         : FACT == 4 ? (q[!black] | r[!black]) != 0                                           // the other side has a queen or a rook
         : FACT == 5 ? count64((pawns[0] << 8) & pawns[1]) >= 3                               // three pairs of pawns and more stand locked head on
         : FACT == 6 ? count64(pawns[0] | pawns[1]) >= (men >= 26 ? 15 : men >= 13 ? 11 : 6)   // many pawns for so many men
         : FACT == 7 ? men >= (men >= 26 ? 30 : men >= 13 ? 19 : 8)                           // the upper half of the phase
         : FACT == 8 ? q[black] != 0                                                          // an own queen
         : FACT == 9 ? count64(before & pawns[black]) >= 2 : 0;                               // two own pawns and more stand before the own king
}
#endif

// A view's kind: its block of the board table (32 places of its king, and 32 more for 13 to 25 men, 64 more for 12 and fewer) times 16, plus 8
// for the side that is not to move, plus the output bucket.
HD int view_key(const Board& b, int men, int white_to_move, int black, int readout) {
    int k = king_of(b, black) ^ (black ? 56 : 0);
    if ((k & 7) < 4) k ^= 7;
    int phase = men >= 26 ? 0 : men >= 13 ? 1 : 2, block = 31 - ((k >> 3) * 4 + (k & 7) - 4);
#ifdef REGIONS
    block = BLOCK_OF[(phase * CLASSES + fact_of(b, black)) * 32 + block];
#else
    block += 32 * phase;
#endif
    return block * 16 + (white_to_move == black) * 8 + readout;
}

// A view's men as twelve boards in the view's orientation: a type's own men, then the other side's. Board t, square s is row t * 64 + s of the block.
HD void view_planes(const Board& b, int black, u64* out) {
    int mirrored = (king_of(b, black) & 7) < 4;
    u64 lo = ~b.c3 & ~b.c2, mid = ~b.c3 & b.c2, hi = b.c3 & ~b.c2;
    u64 men[12] = {b.occ & lo & ~b.c1 & ~b.c0, mid & b.c1 & ~b.c0, lo & ~b.c1 & b.c0, mid & b.c1 & b.c0, lo & b.c1 & ~b.c0, hi & ~b.c1 & ~b.c0,
                   lo & b.c1 & b.c0, hi & ~b.c1 & b.c0, mid & ~b.c1 & ~b.c0, hi & b.c1 & ~b.c0, mid & ~b.c1 & b.c0, hi & b.c1 & b.c0};
    for (int t = 0; t < 12; ++t) {
        u64 x = men[t ^ black];
        if (black) x = swap64(x);
        out[t] = mirrored ? mirror(x) : x;
    }
}

// COUNTS: how many men of a kind (0 to 4, pawn to queen) a side has left, where it has fewer than at the start of a game, is a row of the block too, one for each kind and number. They stand where
// no pawn ever stands, in the plane of the view's own pawns for its own men and in that of the other side's for the others. Square 0 stays free, since row 0 says that a list is over
#ifndef COUNTS
#define COUNTS 0
#endif
HD int left_row(int kind, int left) { const int k = kind ? 6 + 2 * kind + left : left; return k < 7 ? k + 1 : k + 49; }   // pawns 0 to 7, knights, bishops and rooks 0 or 1, no queen
HD int all_of(int kind) { return kind == 0 ? 8 : kind == 4 ? 1 : 2; }

// SHELTER: the view's own king stands on one square of his block, so his row can say something else. 1: which of the six squares before him, on his own file and the two beside it, the nearer rank
// first, hold own pawns. 2: which of the three squares right before him hold own pawns, and which of the three right before the other king hold his. 3: on which of these three files an own pawn stands
// at most two ranks before him, and on which of them one of the other side's at most four. 4: whether his file, or the g-file if he stands on the last one, has no own pawn at all, whether one stands at
// most two ranks before him, and whether the other side has a pawn before him on the third and the second file toward the middle from there, at most three ranks away, and on the files right beside it, at
// most four. Only for blocks that serve one place of the king (JOINED, whose kings have a row in the lists)
#ifndef SHELTER
#define SHELTER 0
#endif
HD int shelter_of(const Board& b, int black) {
    u64 pawns[2] = {b.occ & ~b.c3 & ~b.c2 & ~b.c1 & ~b.c0, ~b.c3 & b.c2 & b.c1 & ~b.c0};
    const int k = king_of(b, black) ^ (black ? 56 : 0), e = king_of(b, !black) ^ (black ? 56 : 0), mirrored = (k & 7) < 4;
    int out = 0;
#if SHELTER == 4
    const int turn = mirrored ? 7 : 0, mid = (k & 7 ^ turn) > 6 ? 6 : k & 7 ^ turn;
    const u64 mine = black ? swap64(pawns[1]) : pawns[0], its = black ? swap64(pawns[0]) : pawns[1];
    for (int rank = 0; rank < 8; ++rank) {
        const int up = rank - (k >> 3);
        if (mine >> (8 * rank + (mid ^ turn)) & 1) out |= up == 1 || up == 2 ? 3 : 1;
        for (int i = 2; i < 6; ++i)
            if (up >= 1 && up <= (i < 4 ? 3 : 4) && its >> (8 * rank + (mid + (i < 4 ? i - 5 : 2 * i - 9) ^ turn)) & 1) out |= 1 << i;
    }
    return out ^ 1;
#endif
    for (int i = 0; i < 6; ++i) {
        const int other = SHELTER == 2 && i > 2, at = other ? e : k, beside = mirrored ? 1 - i % 3 : i % 3 - 1, file = (at & 7) + beside;
        const int rank = (at >> 3) + (other ? -1 : SHELTER == 2 ? 1 : 1 + i / 3);
#if SHELTER == 3
        const u64 men = pawns[black ^ (i > 2)];
        for (int up = 1; up <= (i > 2 ? 4 : 2); ++up)
            if (file >= 0 && file < 8 && (k >> 3) + up < 8 && (black ? swap64(men) : men) >> (8 * ((k >> 3) + up) + file) & 1) out |= 1 << i;
        continue;
#endif
        const u64 p = pawns[black ^ other];
        if (file >= 0 && file < 8 && rank >= 0 && rank < 8 && (black ? swap64(p) : p) >> (8 * rank + file) & 1) out |= 1 << i;
    }
    return out;
}

// TOLD: a man's own row may say how he stands to the pawns, which changes seldom. No pawn stands on a first or last rank, so every block has 32 rows that nobody uses, and in them the same man stands once
// more for another answer. 1: a rook on his own first rank, by whether a pawn of his own side stands on his file (his usual row), or pawns of the other side alone, or none. 2: a pawn on his fourth or fifth
// rank that is passed. 3: a knight on his fourth or fifth rank whom no pawn of the other side can ever attack. The first row of a block fills up the lists of the card and has to stay empty, so a rook
// in that corner has one row for both other answers, and a pawn or knight on that file and his fourth rank keeps his usual one. Not together with COUNTS, which uses the same rows
#ifndef TOLD
#define TOLD 0
#endif
HD int told_of(const u64* pawns, int s, int code) {   // pawns: White's and Black's. The answer of the man on s, 0 for his usual row
    const int black = code > 5, kind = code % 6, up = black ? 7 - (s >> 3) : s >> 3;
    const u64 mine = pawns[black], its = pawns[!black], file = 0x0101010101010101ull << (s & 7), beside = (file & 0xFEFEFEFEFEFEFEFEull) >> 1 | (file & 0x7F7F7F7F7F7F7F7Full) << 1;
    const u64 ahead = black ? (1ull << (s & 56)) - 1 : ~0ull << (s & 56) << 8;   // the ranks that lie before him
    if (TOLD == 1) return kind != 3 || up || mine & file ? 0 : its & file ? 1 : 2;
    return kind == (TOLD == 2 ? 0 : 1) && (up == 3 || up == 4) && !(its & ahead & (TOLD == 2 ? file | beside : beside));
}
HD int told_row(int place, int answer) {   // place: his usual row's in the block, as either side sees him
    const int side = place & 64, last = TOLD == 1 ? answer == 2 : ((place >> 3 & 7) == 3) == (side != 0), row = side + 56 * last + (place & 7);
    return !answer ? place : row ? row : TOLD == 1 ? 56 : place;
}

// ---- lines and attacks. A slider's squares on a line come from hyperbola quintessence, known from the Chess Programming Wiki.

HD u64 line_hits(u64 occ, u64 b, u64 m) {   // the squares that a slider on b sees along the line m, which does not hold b itself
    u64 o = occ & m;
    return ((o - b) ^ reverse64(reverse64(o) - reverse64(b))) & m;
}

HD void line_masks(int q, u64 b, u64* diagonal, u64* antidiagonal, u64* file, u64* rank) {   // the four lines through q, without q
    int f = q & 7, k = q & 56, d = 8 * f - k, a = 56 - 8 * f - k;
    *diagonal = (d >= 0 ? 0x8040201008040201ull >> d : 0x8040201008040201ull << -d) & ~b;
    *antidiagonal = (a >= 0 ? 0x0102040810204080ull >> a : 0x0102040810204080ull << -a) & ~b;
    *file = (0x0101010101010101ull << f) & ~b;
    *rank = (0xFFull << k) & ~b;
}

HD u64 knight_hits(u64 x) {
    u64 h1 = ((x >> 1) & NOT_FILE_H) | ((x << 1) & NOT_FILE_A), h2 = ((x >> 2) & 0x3F3F3F3F3F3F3F3Full) | ((x << 2) & 0xFCFCFCFCFCFCFCFCull);
    return (h1 << 16) | (h1 >> 16) | (h2 << 8) | (h2 >> 8);
}

HD u64 king_hits(u64 x) {
    u64 r = with_neighbours(x);
    return (r | (r << 8) | (r >> 8)) & ~x;
}

HD u64 pawn_hits(u64 x, int black) {   // where a pawn on x captures
    return black ? ((x >> 9) & NOT_FILE_H) | ((x >> 7) & NOT_FILE_A) : ((x << 7) & NOT_FILE_H) | ((x << 9) & NOT_FILE_A);
}

HD int is_attacked(int q, u64 occ, u64 pawns, u64 knights, u64 diagonal, u64 straight, u64 king, int black) {   // by these men of one side, q itself aside
    u64 b = 1ull << q;
    if ((knight_hits(b) & knights) | (king_hits(b) & king) | (pawn_hits(b, !black) & pawns)) return 1;
    u64 dia, ant, fil, ran;
    line_masks(q, b, &dia, &ant, &fil, &ran);
    if ((line_hits(occ, b, dia) | line_hits(occ, b, ant)) & diagonal) return 1;
    return ((line_hits(occ, b, fil) | line_hits(occ, b, ran)) & straight) != 0;
}

// CELLS: a busy attack has more rows than one, and a slow question about the view says which of them it reads, see with_cells() in net.py. 1: the stage of the game, by the borders of the board's
// blocks. 2: where the view's own king stands, 0 on one of the two outer files of either wing and on his first two ranks, 1 between them, 2 further up. attacks has a whole table for each answer then
#ifndef CELLS
#define CELLS 0
#endif
#define ONE_TABLE (2 * 6 * 64 * 2 * 6 * 64)   // of attacks
HD int answer_of(int men, int king, int black) {
    const int rank = black ? 7 - (king >> 3) : king >> 3, file = king & 7;
    return CELLS == 1 ? (men >= 26 ? 0 : men >= 13 ? 1 : 2) : CELLS == 2 ? (rank > 1 ? 2 : file < 2 || file > 5 ? 0 : 1) : 0;
}

// ---- the relation table's first 55,960 rows

// Every man that attacks another man, of either colour, gives a row to each view. attacks holds the rows' numbers by attacker (side, type, square) and
// victim (side, type, square), both in the view's orientation, and -1 where a pair of men is told the other way round or not at all. Two pawns
// that attack each other are one pair, which White's pawn tells.
HD void attack_rows(const Board& b, const int* attacks, List& white, List& black) {
    int kw = king_of(b, 0), kb = king_of(b, 1);
    int fw = (kw & 7) < 4 ? 7 : 0, fb = 56 ^ ((kb & 7) < 4 ? 7 : 0);
    u64 not_white_pawn = b.c3 | b.c2 | b.c1 | b.c0;
    const int men = CELLS ? count64(b.occ) : 0, *of_white = attacks + ONE_TABLE * answer_of(men, kw, 0), *of_black = attacks + ONE_TABLE * answer_of(men, kb, 1);
    for (u64 o = b.occ; o; o &= o - 1) {
        int s = first64(o), c = code_at(b, s), side = c >= 6, t = c - 6 * side;
        u64 x = 1ull << s, hit = 0;
        if (t == 0) {
            hit = pawn_hits(x, side);
            if (side) hit &= not_white_pawn;
        } else if (t == 1) {
            hit = knight_hits(x);
        } else if (t == 5) {
            hit = king_hits(x);
        } else {
            u64 dia, ant, fil, ran;
            line_masks(s, x, &dia, &ant, &fil, &ran);
            if (t != 3) hit |= line_hits(b.occ, x, dia) | line_hits(b.occ, x, ant);
            if (t != 2) hit |= line_hits(b.occ, x, fil) | line_hits(b.occ, x, ran);
        }
        for (hit &= b.occ; hit; hit &= hit - 1) {
            int y = first64(hit), v = code_at(b, y), vs = v >= 6, vt = v - 6 * vs;
            int w = of_white[((((side * 6 + t) * 64 + (s ^ fw)) * 2 + vs) * 6 + vt) * 64 + (y ^ fw)];
            int k = of_black[((((!side * 6 + t) * 64 + (s ^ fb)) * 2 + !vs) * 6 + vt) * 64 + (y ^ fb)];
            if (w >= 0) white.put(w);
            if (k >= 0) black.put(k);
        }
    }
}

// ---- the other rows: pawn shapes, balance, passed pawns

HD int find(const u64* slots, u64 mul, int shift, u64 key) {   // a key's place in its vocabulary, -1 without it. A slot is key << 22 | place, all ones when empty
    for (u32 h = (u32)((key * mul) >> shift);; ++h) {
        u64 e = slots[h];
        if (e == ~0ull) return -1;
        if ((e >> 22) == key) return (int)(e & 0x3FFFFFull);
    }
}

HD u64 window18(u64 x, int w) {   // files w to w + 2 of ranks 2 to 7 as eighteen bits, rank by rank
    x = (x >> (8 + w)) & 0x0000070707070707ull;
    x = (x | (x >> 5)) & 0x0000003F003F003Full;
    return (x & 0x3F) | ((x >> 10) & 0xFC0) | ((x >> 20) & 0x3F000);
}

HD u64 window12(u64 x, int w) {   // files w and w + 1 of the same ranks as twelve bits
    x = (x >> (8 + w)) & 0x0000030303030303ull;
    x = (x | (x >> 6)) & 0x0000000F000F000Full;
    return (x & 0xF) | ((x >> 12) & 0xF0) | ((x >> 24) & 0xF00);
}

HD u64 two_files(u64 own, u64 other, int w) { return (u64)(8 + w) << 36 | window12(own, w) << 18 | window12(other, w); }   // the key of a window of two files

// What pawns do on a file: 0 none, 1 own ones alone, 2 the other side's alone, 3 a pair locked head on, 4 some still to meet, 5 all past each other
HD int file_kind(u32 own, u32 other, u32 locked, u32 facing, int f) {
    int o = (own >> f) & 1, e = (other >> f) & 1;
    return !o ? 2 * e : !e ? 1 : (locked >> f) & 1 ? 3 : (facing >> f) & 1 ? 4 : 5;
}

// Pawns touch where one stands beside the other's file on the next rank and attacks or defends him. The four squares of a tile count from its lower left one, to the right and then up: 0 nobody,
// 1 an own pawn, 2 one of the other side, and 81 contents go by those digits. This is the row of a tile, by the place of its contents among those in which two pawns touch, -1 for any other
HD int touch_row(int place, int contents) {
    const u64 lo = TOUCH_LO, hi = TOUCH_HI;
    const int up = contents >= 64;
    const u64 bit = 1ull << (contents & 63);
    return ((up ? hi : lo) & bit) ? place * 45 + count64((up ? hi : lo) & (bit - 1)) + (up ? count64(lo) : 0) : -1;
}

HD void own_rows(const Board& r, const u64* shapes, const u64* balances, List& white, List& black) {
    u64 occ = r.occ, c0 = r.c0, c1 = r.c1, c2 = r.c2, c3 = r.c3;
    u64 lo = ~c3 & ~c2, mid = ~c3 & c2, hi = c3 & ~c2;
    u64 wp = occ & lo & ~c1 & ~c0, wn = lo & ~c1 & c0, wb = lo & c1 & ~c0, wr = lo & c1 & c0, wq = mid & ~c1 & ~c0, wk = mid & ~c1 & c0;
    u64 bp = mid & c1 & ~c0, bn = mid & c1 & c0, bb = hi & ~c1 & ~c0, br = hi & ~c1 & c0, bq = hi & c1 & ~c0, bk = hi & c1 & c0;
    int kw = first64(wk), kb = first64(bk);

    // each side's knights, bishops and rooks up to two of each and whether it has a queen, and whether two single bishops run on opposite colours
    int nwb = count64(wb), nbb = count64(bb);
    int sw = imin(count64(wn), 2) | imin(nwb, 2) << 2 | imin(count64(wr), 2) << 4 | (wq != 0) << 6;
    int sb = imin(count64(bn), 2) | imin(nbb, 2) << 2 | imin(count64(br), 2) << 4 | (bq != 0) << 6;
    int opposite = nwb == 1 && nbb == 1 && ((wb & LIGHT_SQUARES) != 0) != ((bb & LIGHT_SQUARES) != 0);

    for (int p = 0; p < 2; ++p) {
        List& out = p ? black : white;
        u64 own = p ? swap64(bp) : wp, other = p ? swap64(wp) : bp;
        if (((p ? kb : kw) & 7) < 4) { own = mirror(own); other = mirror(other); }

        // six windows of three neighbouring files: the exact squares of both sides' pawns, else what they do on each file
        u64 up = own << 8, ahead = north(up);
        u32 fo = files_of(own), fe = files_of(other), fl = files_of(up & other), ff = files_of(ahead & other);
        for (int w = 0; w < 6; ++w) {
            int at = find(shapes, SHAPE_MUL, SHAPE_SHIFT, (u64)w << 36 | window18(own, w) << 18 | window18(other, w));
            if (at < 0) at = SHAPE_KEYS + w * 216 + file_kind(fo, fe, fl, ff, w) * 36 + file_kind(fo, fe, fl, ff, w + 1) * 6 + file_kind(fo, fe, fl, ff, w + 2);
            out.put(FIRST_SHAPE + at);
        }
        for (int w = 0; DOUBLE_FILES && w < 7; ++w) {   // seven windows of two files, in the same way
            int at = find(shapes, SHAPE_MUL, SHAPE_SHIFT, two_files(own, other, w));
            if (at < 0) at = SHAPE_KEYS + COARSE_SHAPES + w * 36 + file_kind(fo, fe, fl, ff, w) * 6 + file_kind(fo, fe, fl, ff, w + 1);
            out.put(FIRST_SHAPE + at);
        }

        for (int t = 0; TOUCH && t < 35; ++t) {   // five pairs of ranks by seven of files
            const u32 o = (u32)(own >> (8 + t / 7 * 8 + t % 7)), e = (u32)(other >> (8 + t / 7 * 8 + t % 7));
            const int digit[4] = {(int)((o & 1) + 2 * (e & 1)), (int)((o >> 1 & 1) + 2 * (e >> 1 & 1)), (int)((o >> 8 & 1) + 2 * (e >> 8 & 1)), (int)((o >> 9 & 1) + 2 * (e >> 9 & 1))};
            const int row = touch_row(t, digit[0] + 3 * digit[1] + 9 * digit[2] + 27 * digit[3]);
            if (row >= 0) out.put(FIRST_TOUCH + row);
        }

        // the balance: the pieces, each side's pawns on either half of the board up to four and its passed pawns up to two, else the pieces with the
        // number of pawns and whether one half has none, else the last row
        u64 pieces = (u64)((p ? sb | sw << 7 : sw | sb << 7) | opposite << 14);
        int halves = imin(count64(own & FILES_A_TO_D), 4) | imin(count64(own & ~FILES_A_TO_D), 4) << 3 | imin(count64(other & FILES_A_TO_D), 4) << 6 | imin(count64(other & ~FILES_A_TO_D), 4) << 9;
        int passed = imin(count64(own & ~with_neighbours(south(other >> 8))), 2) | imin(count64(other & ~with_neighbours(ahead)), 2) << 2;
        int at = find(balances, BALANCE_MUL, BALANCE_SHIFT, pieces << 16 | (u64)(halves << 4 | passed));
        if (at < 0) {
            u64 all = own | other;
            int one_half = (all & FILES_A_TO_D) == 0 || (all & ~FILES_A_TO_D) == 0;
            at = find(balances, BALANCE_MUL, BALANCE_SHIFT, 1ull << 40 | pieces << 9 | (u64)(count64(own) << 5 | count64(other) << 1 | one_half));
            if (at < 0) at = BALANCE_KEYS;
        }
        out.put(FIRST_BALANCE + at);
    }

    // a row for every pawn on its fifth rank or further that no enemy pawn stands ahead of, on its file or beside it
    u64 passers = (wp & 0x00FFFFFF00000000ull & ~with_neighbours(south(bp >> 8))) | (bp & 0x00000000FFFFFF00ull & ~with_neighbours(north(wp << 8)));
    u64 whites = wp | wn | wb | wr | wq | wk;
    for (; passers; passers &= passers - 1) {
        int s = first64(passers), c = (bp >> s) & 1, f = s & 7;   // c: whose pawn it is, 1 for Black's
        int rank = c ? 7 - (s >> 3) : s >> 3, next = c ? s - 8 : s + 8, last = c ? f : f + 56;
        u64 pawns = c ? wp : bp, knights = c ? wn : bn, diagonal = c ? wb | wq : bb | bq, straight = c ? wr | wq : br | bq, king = c ? wk : bk;   // the enemy's
        u64 enemy = c ? whites : occ & ~whites;
        // its next square: free, free but attacked, held by an own man, held by an enemy
        int state = (occ >> next) & 1 ? ((enemy >> next) & 1 ? 3 : 2) : is_attacked(next, occ, pawns, knights, diagonal, straight, king, !c);
        int covered = is_attacked(last, occ, pawns, knights, diagonal, straight, king, !c);
        int enemy_king = c ? kw : kb, own_king = c ? kb : kw;
        int row = (((rank - 4) * 4 + imin(f, 7 - f)) * 4 + state) * 2 + covered;
        row = (row * 6 + imin(imax(king_steps(enemy_king, last) - 1, 0), 5)) * 3 + imin(imax(king_steps(own_king, next) - 1, 0), 2);
        row = row * 3 + (straight ? 2 : knights | diagonal ? 1 : 0) + FIRST_PASSED;   // the enemy's force: a rook or queen, minor pieces, neither
        white.put(row + c * PASSED_ONE_SIDE);
        black.put(row + (1 - c) * PASSED_ONE_SIDE);
    }
}

#ifdef __CUDACC__
#define PLACES_A_VIEW (COUNTS ? 42 : 32)
// n records to the rows of their views, White's view of record i at place i and Black's at n + i: board [2n, PLACES_A_VIEW] the rows of the board table with -1 after
// the last one, rel [2n, cap] those of the relation table, of which the first cnt [2n] count (more than cap: the list is cut), key [2n] view_key's.
extern "C" __global__ void position_rows(const u64* rec, const u64* shapes, const u64* balances, const int* attacks, int* board, int* rel, int* cnt, int* key, int n, int cap) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const u64* r = rec + (u64)i * 4;
    Board b = board_of(r);
    int men = count64(b.occ), white_to_move = (int)(r[3] >> 16) & 1;
    List white = {rel + (u64)i * cap, cap, 0}, black = {rel + (u64)(n + i) * cap, cap, 0};
    attack_rows(b, attacks, white, black);
    own_rows(b, shapes, balances, white, black);
    cnt[i] = white.n;
    cnt[n + i] = black.n;
    for (int p = 0; p < 2; ++p) {
        int v = p * n + i, k = view_key(b, men, white_to_move, p, (men - 1) >> 2), m = 0;
        int* out = board + (u64)v * PLACES_A_VIEW;
        u64 planes[12];
        view_planes(b, p, planes);
        for (int t = 0; t < 12; ++t)
            for (u64 x = planes[t]; x; x &= x - 1) out[m++] = (k >> 4) * 768 + t * 64 + (SHELTER && t == 10 ? shelter_of(b, p) : first64(x));
#if TOLD
        const u64 pawns[2] = {b.occ & ~b.c3 & ~b.c2 & ~b.c1 & ~b.c0, ~b.c3 & b.c2 & b.c1 & ~b.c0};
        const int turn = ((king_of(b, p) & 7) < 4 ? 7 : 0) ^ (p ? 56 : 0);
        m = 0;
        for (int t = 0; t < 12; ++t)
            for (u64 x = planes[t]; x; x &= x - 1, ++m) out[m] += told_row(t * 64 + first64(x), told_of(pawns, first64(x) ^ turn, (t >> 1) + 6 * ((t & 1) ^ p))) - (t * 64 + first64(x));
#endif
        for (int t = 0; COUNTS && t < 10; ++t)
            if (count64(planes[t]) < all_of(t >> 1)) out[m++] = (k >> 4) * 768 + (t & 1) * 64 + left_row(t >> 1, count64(planes[t]));
        for (; m < PLACES_A_VIEW; ++m) out[m] = -1;
        key[v] = k;
    }
}
#endif
#endif
