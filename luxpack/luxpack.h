// luxpack, Luminex's format for scored chess positions: a writer and a reader in one header. README.md beside it says what stands in a file, byte by byte.
//
// A file is a row of blocks that stand alone. A block holds families: a position and everything that follows from it by moves, a game with what branches off it, or a search with the positions it has
// met. Every man keeps a place of his own as long as he lives, and a move is one byte, his place and his step. So a reader plays from byte to byte without looking for possible moves, and what a trainer
// asks of every position, whether it is quiet, stands in the file. What the teacher said stands in columns: won, drawn and lost, and how much she likes each legal move. A reader takes the columns that it
// needs. Each is packed by itself with zstd (Yann Collet), so whoever has that and this description can read a file in any language.
//
// Known ideas in it: chains of moves in place of whole positions are Tomasz Sobczyk's binpack and older than that, columns are how databases store tables, and square roots of chances have the same error
// everywhere (Ronald Fisher 1922). Squares under attack and pins are found as the Chess Programming Wiki describes it.
#pragma once
#include <immintrin.h>
#include <zstd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if !defined(__AVX2__) || !defined(__BMI2__) || !defined(__LZCNT__)
#error "luxpack.h needs a processor with AVX2 and BMI2, and -march=native"
#endif

namespace luxpack {

using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using i64 = std::int64_t;

#define LUX_FN static inline __attribute__((always_inline))
#define LUX_FN_IN inline __attribute__((always_inline))

// ---------------------------------------------------------------- the board, always as the side to move sees it

enum : unsigned { PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING };
enum : unsigned { PLAIN = 0, CASTLE = 2, PASSANT = 3, PROMOTE = 3, PASS = 8 };   // a move's kind. PROMOTE and a man's number are a promotion to him, 4 to 7. PASS: the side lets its move go by
constexpr u64 FILE_A = 0x0101010101010101, FILE_H = FILE_A << 7, RANK = 0xFF;

struct Move {
    u8 from, to, kind;   // castling is the king's way onto his own rook
};

struct Board {
    u64 t0 = 0, t1 = 0, t2 = 0;   // the three bits of the men's kinds, by square: a1 0, b1 1 and so on to h8 63, the side to move plays up the board
    u64 all = 0, own = 0;         // squares with a man, and those with one of the side to move
    u64 still = 0;                // rooks that may still castle
    u64 step = 0;                 // the square behind a pawn that has just made a double step, if one of the pawns to move stands beside him
    int clock = 0;                // moves since a man was taken or a pawn moved
    bool black = false;           // it is Black who moves
};

struct Tables {
    u64 ray[64][8] = {};      // from a square to the edge: north, east, north east, north west, south, west, south west, south east
    u64 leap[2][64] = {};     // where a knight and a king go
    u64 between[64][64] = {}; // the squares between two on one line
};

constexpr Tables make_tables()
{
    constexpr int DX[8] = {0, 1, 1, -1, 0, -1, -1, 1}, DY[8] = {1, 0, 1, 1, -1, 0, -1, -1};
    constexpr int NX[8] = {1, 2, 2, 1, -1, -2, -2, -1}, NY[8] = {2, 1, -1, -2, -2, -1, 1, 2};
    Tables t;
    const auto bit = [](int x, int y) { return x < 0 || x > 7 || y < 0 || y > 7 ? 0 : 1ull << (8 * y + x); };
    for (int s = 0; s < 64; ++s) {
        const int x = s & 7, y = s >> 3;
        for (int d = 0; d < 8; ++d) {
            u64 way = 0;
            for (int k = 1; k < 8 && bit(x + k * DX[d], y + k * DY[d]); ++k) {
                const int to = 8 * (y + k * DY[d]) + x + k * DX[d];
                t.between[s][to] = way;
                way |= 1ull << to;
            }
            t.ray[s][d] = way;
            t.leap[0][s] |= bit(x + NX[d], y + NY[d]);
            t.leap[1][s] |= bit(x + DX[d], y + DY[d]);
        }
    }
    return t;
}

inline constexpr Tables TAB = make_tables();

LUX_FN unsigned first(u64 x) { return unsigned(_tzcnt_u64(x)); }
LUX_FN int count(u64 x) { return int(_mm_popcnt_u64(x)); }
LUX_FN unsigned kind_at(const Board& b, unsigned s) { return unsigned(b.t0 >> s & 1) | unsigned(b.t1 >> s & 1) << 1 | unsigned(b.t2 >> s & 1) << 2; }

// Makes a move and turns the board to the other side
LUX_FN void play(Board& b, Move m)
{
    u64 t0 = b.t0, t1 = b.t1, t2 = b.t2, own = b.own, foe = b.all ^ b.own, still = b.still, step = 0;
    int clock = b.clock + 1;
    if (m.kind != PASS) [[likely]] {
        const u64 from = 1ull << m.from, to = 1ull << m.to;
        u64 gone = from | to;
        const u64 k0 = -(t0 >> m.from & 1), k1 = -(t1 >> m.from & 1), k2 = -(t2 >> m.from & 1);   // the man's kind, each bit over a whole board
        u64 n0 = k0 & to, n1 = k1 & to, n2 = k2 & to;
        const bool pawn = !(k0 | k1 | k2);
        if (pawn || (foe & to))
            clock = 0;
        own ^= from | to;
        foe &= ~to;
        if (m.kind) [[unlikely]] {
            if (m.kind == CASTLE) {
                const bool east = to > from;
                const u64 king = east ? from << 2 : from >> 2, rook = east ? from << 1 : from >> 1;
                own |= king | rook;
                n0 = king | rook, n1 = rook, n2 = king;
            } else if (m.kind == PASSANT) {
                gone |= to >> 8;
                foe &= ~(to >> 8);
            } else {
                const unsigned k = m.kind - PROMOTE;
                n0 = k & 1 ? to : 0, n1 = k & 2 ? to : 0, n2 = k & 4 ? to : 0;
            }
        }
        if (pawn && to == from << 16) {
            const u64 beside = ((to & ~FILE_A) >> 1 | (to & ~FILE_H) << 1) & foe & ~(t0 | t1 | t2);
            step = beside ? from << 8 : 0;
        }
        t0 = (t0 & ~gone) | n0;
        t1 = (t1 & ~gone) | n1;
        t2 = (t2 & ~gone) | n2;
        still &= ~gone;
        if (k0 & k2)
            still &= ~RANK;
    }
    b.t0 = __builtin_bswap64(t0);
    b.t1 = __builtin_bswap64(t1);
    b.t2 = __builtin_bswap64(t2);
    b.own = __builtin_bswap64(foe);
    b.all = __builtin_bswap64(foe | own);
    b.still = __builtin_bswap64(still);
    b.step = __builtin_bswap64(step);
    b.clock = clock;
    b.black = !b.black;
}

typedef u64 v4 __attribute__((vector_size(32)));   // four boards at once

LUX_FN v4 four(u64 x) { return v4{x, x, x, x}; }
LUX_FN u64 any(v4 x) { return x[0] | x[1] | x[2] | x[3]; }

// The directions in the order of the lanes: north, east, north east and north west to higher squares, south, west, south west and south east to lower ones, so that a lane holds a direction and its
// opposite. FROM_A and the like leave out what runs over an edge
constexpr v4 WAY = {8, 1, 9, 7}, IN_UP = {~0ull, ~FILE_A, ~FILE_A, ~FILE_H}, IN_DOWN = {~0ull, ~FILE_H, ~FILE_H, ~FILE_A};
constexpr v4 LEAP_UP = {17, 15, 10, 6}, LEAP_DOWN = {15, 17, 6, 10}, IN_LEAP = {~FILE_A, ~FILE_H, ~(FILE_A | FILE_A << 1), ~(FILE_H | FILE_H >> 1)};

// The squares that men see along their direction, the first man on it included. All men of a lane at once, by doubling (Kogge and Stone's way to carry, a known use on chess boards). Open: the squares
// without a man, for one step, two and four in a row
struct Up {
    v4 one, two, four_;
    explicit Up(u64 open) : one(four(open) & IN_UP), two(one & (one << WAY)), four_(two & (two << 2 * WAY)) {}
    LUX_FN v4 run(const Up& o, v4 g) { g |= o.one & (g << WAY); g |= o.two & (g << 2 * WAY); g |= o.four_ & (g << 4 * WAY); return (g << WAY) & IN_UP; }
};

struct Down {
    v4 one, two, four_;
    explicit Down(u64 open) : one(four(open) & IN_DOWN), two(one & (one >> WAY)), four_(two & (two >> 2 * WAY)) {}
    LUX_FN v4 run(const Down& o, v4 g) { g |= o.one & (g >> WAY); g |= o.two & (g >> 2 * WAY); g |= o.four_ & (g >> 4 * WAY); return (g >> WAY) & IN_DOWN; }
};

// The legal moves, each with a number. They stand in 21 groups, in a group by the square of arrival, and such a square belongs to one man alone, so no man is looked at by himself:
//   0 to 3    the pawns' steps, double steps, takes to the north west and to the north east, but for the last rank
//   4 to 11   the knights' eight leaps: 2 north 1 east, 2 north 1 west, 1 north 2 east, 1 north 2 west, 2 south 1 east, 2 south 1 west, 1 south 2 east, 1 south 2 west
//   12 to 19  bishops, rooks and queens by direction: north, east, north east, north west, south, west, south west, south east
//   20        the king
// Behind them come the rare ones: en passant from the west and from the east of the taken pawn, promotions by a step, a take to the north west and to the north east, each by the square of arrival and
// there knight, bishop, rook, queen, and castling with the rook on the a-file and on the h-file
struct Legal {
    static constexpr int GROUPS = 21;
    static constexpr signed char BACK[GROUPS] = {8, 16, 7, 9, 17, 15, 10, 6, -15, -17, -6, -10, 0, 0, 0, 0, 0, 0, 0, 0, 0};   // from the square of arrival to the man's, where it is always the same
    alignas(32) u64 set[24];
    u64 upto[3];                    // a byte for each group: how many moves stand up to its end
    u64 all, hit, stung;            // the men, the squares that the other side attacks when our king is off the board, and those that its pawns do
    u64 last[3];                    // squares of arrival on the last rank
    int n, common;                  // all moves, and those of the groups
    u8 king, passants, castles, mark;   // passants: 1 from the west, 2 from the east. castles: 1 on the a-file, 2 on the h-file. mark: the square of arrival en passant

    LUX_FN void keep(u64* to, v4 x) { _mm256_store_si256(reinterpret_cast<__m256i*>(to), __m256i(x)); }

    explicit Legal(const Board& b)
    {
        const u64 own = b.own, foe = b.all ^ own;
        all = b.all;
        const u64 pawns = all & ~(b.t0 | b.t1 | b.t2), knights = b.t0 & ~(b.t1 | b.t2), lines = b.t0 & b.t1, queens = b.t2 & ~b.t0, rooks = lines | queens, slants = (b.t1 & ~b.t0) | queens, kings = b.t0 & b.t2;
        const u64 at = kings & own, theirs = foe & pawns, mine = own & pawns;
        const unsigned k = first(at) & 63;
        king = u8(k);
        const Up up(~all);
        const Down down(~all);
        const v4 runs = v4{rooks, rooks, slants, slants}, ours = four(own);
        const v4 fu = Up::run(up, runs & ~ours), fd = Down::run(down, runs & ~ours);
        const v4 leaps = ((four(foe & knights) << LEAP_UP) & IN_LEAP) | ((four(foe & knights) >> LEAP_DOWN) & IN_LEAP);
        stung = (theirs & ~FILE_A) >> 9 | (theirs & ~FILE_H) >> 7;
        hit = stung | any(fu | fd | leaps) | TAB.leap[1][first(kings & foe) & 63];
        const u64* r = TAB.ray[k];
        const v4 looked = (v4{r[0], r[1], r[2], r[3]} & fd) | (v4{r[4], r[5], r[6], r[7]} & fu);   // squares on the king's lines that a runner of the other side sees along the same line
        if (!_mm256_testz_si256(__m256i(looked), __m256i(ours)) || (hit & at)) [[unlikely]] {      // one of our men may be bound there, or the king is in check
            guarded(b, up, down, runs, fu, fd, at, pawns, knights);
        } else {
            const v4 goal = ~ours, leapers = four(own & knights), runners = runs & ours;
            const u64 step = mine << 8 & ~all, west = (mine & ~FILE_A) << 7 & foe, east = (mine & ~FILE_H) << 9 & foe;
            pawn(step, (step & RANK << 16) << 8 & ~all, west, east);
            keep(set + 4, (leapers << LEAP_UP) & IN_LEAP & goal);
            keep(set + 8, (leapers >> LEAP_DOWN) & IN_LEAP & goal);
            keep(set + 12, Up::run(up, runners) & goal);
            keep(set + 16, Down::run(down, runners) & goal);
        }
        set[20] = TAB.leap[1][k] & ~own & ~hit;
        u64 c[3] = {};
        for (int g = 0; g < 8; ++g)
            c[0] |= u64(count(set[g])) << 8 * g;
        for (int g = 0; g < 8; ++g)
            c[1] |= u64(count(set[8 + g])) << 8 * g;
        for (int g = 0; g < 5; ++g)
            c[2] |= u64(count(set[16 + g])) << 8 * g;
        upto[0] = c[0] * FILE_A;   // the product holds in each byte the sum of the bytes up to it
        upto[1] = c[1] * FILE_A + (upto[0] >> 56) * FILE_A;
        upto[2] = c[2] * FILE_A + (upto[1] >> 56) * FILE_A;
        n = common = int(upto[2] >> 56);
        passants = castles = 0;
        mark = u8(first(b.step));
        if ((last[0] | last[1] | last[2]) | b.step | (b.still & RANK)) [[unlikely]]
            rare(b, at, theirs, runs & ~ours, foe & knights, mine);
    }

    LUX_FN void pawn_sets(Legal& l, u64 step, u64 twice, u64 west, u64 east)
    {
        constexpr u64 LAST = RANK << 56;
        l.set[0] = step & ~LAST;
        l.set[1] = twice;
        l.set[2] = west & ~LAST;
        l.set[3] = east & ~LAST;
        l.last[0] = step & LAST;
        l.last[1] = west & LAST;
        l.last[2] = east & LAST;
    }
    void pawn(u64 step, u64 twice, u64 west, u64 east) { pawn_sets(*this, step, twice, west, east); }

    // The same where a man may be bound to his king's line or the king is in check
    __attribute__((noinline)) void guarded(const Board& b, const Up& up, const Down& down, v4 runs, v4 fu, v4 fd, u64 at, u64 pawns, u64 knights)
    {
        const u64 own = b.own, foe = all ^ own, theirs = foe & pawns, mine = own & pawns;
        const v4 their_runs = runs & four(foe), ku = Up::run(up, four(at)), kd = Down::run(down, four(at));
        const v4 held = ((ku & fd) | (kd & fu)) & four(own);   // the men between their king and a runner of the other side: they move along that line alone
        const u64 bound = any(held);
        u64 stop = ~0ull;                                      // the squares of arrival that end a check
        if (hit & at) {
            const u64 by = any((ku | kd) & their_runs) | (TAB.leap[0][king] & foe & knights) | (((at & ~FILE_A) << 7 | (at & ~FILE_H) << 9) & theirs);
            stop = by & (by - 1) ? 0 : by | TAB.between[king][first(by) & 63];
            const Up beyond(~(all ^ at));   // the king cannot flee along the line of the one who gives check
            const Down below(~(all ^ at));
            hit |= any(Up::run(beyond, their_runs) | Down::run(below, their_runs));
        }
        const u64 loose = mine & ~bound, step = ((loose | (mine & held[0])) << 8) & ~all;
        const v4 goal = four(~own & stop), leapers = four(own & knights & ~bound), runners = runs & four(own) & (four(~bound) | held);
        pawn(step & stop, (step & RANK << 16) << 8 & ~all & stop, ((loose | (mine & held[3])) & ~FILE_A) << 7 & foe & stop, ((loose | (mine & held[2])) & ~FILE_H) << 9 & foe & stop);
        keep(set + 4, (leapers << LEAP_UP) & IN_LEAP & goal);
        keep(set + 8, (leapers >> LEAP_DOWN) & IN_LEAP & goal);
        keep(set + 12, Up::run(up, runners) & goal);
        keep(set + 16, Down::run(down, runners) & goal);
    }

    __attribute__((noinline)) void rare(const Board& b, u64 at, u64 theirs, v4 their_runs, u64 their_knights, u64 mine)
    {
        if (b.step)
            for (const int side : {1, 2}) {
                const u64 from = side == 1 ? (b.step & ~FILE_A) >> 9 : (b.step & ~FILE_H) >> 7, taken = b.step >> 8, then = ((all ^ from) & ~taken) | b.step;
                if ((from & mine) && !any((Up::run(Up(~then), four(at)) | Down::run(Down(~then), four(at))) & their_runs) && !(TAB.leap[0][king] & their_knights)
                    && !(((at & ~FILE_A) << 7 | (at & ~FILE_H) << 9) & theirs & ~taken))
                    passants |= u8(side);
            }
        if ((b.still & RANK) && !(hit & at))
            castles = u8(((b.still & 1) && !(all & 0x0E) && !(hit & 0x0C)) | int((b.still & 0x80) && !(all & 0x60) && !(hit & 0x60)) << 1);
        n += (passants & 1) + (passants >> 1) + 4 * (count(last[0]) + count(last[1]) + count(last[2])) + (castles & 1) + (castles >> 1);
    }

    // The man who arrives at a square with a move of this group
    LUX_FN unsigned source(const Legal& l, int g, unsigned to)
    {
        if (g < 12)
            return to - unsigned(int(BACK[g]));
        if (g == 20)
            return l.king;
        const int lane = (g - 12) & 3;
        const u64 way = TAB.ray[to][g < 16 ? 4 + lane : lane] & l.all;   // back the way he came: the first man there
        return g < 16 ? 63 - unsigned(_lzcnt_u64(way | 1)) : first(way);
    }

    // Calls take(move) for all of them in their order
    template <class Take> void each(Take&& take) const
    {
        for (int g = 0; g < GROUPS; ++g)
            for (u64 m = set[g]; m; m &= m - 1)
                take(Move{u8(source(*this, g, first(m))), u8(first(m)), PLAIN});
        if (n != common)
            for (int i = common; i < n; ++i)
                take(seldom(i - common));
    }

    Move seldom(int i) const
    {
        for (const int side : {1, 2})
            if ((passants & side) && !i--)
                return {u8(mark - (side == 1 ? 9 : 7)), mark, PASSANT};
        for (int g = 0; g < 3; ++g) {
            const int c = 4 * count(last[g]);
            if (i < c) {
                const unsigned to = first(_pdep_u64(1ull << (i >> 2), last[g]));
                return {u8(to - unsigned(g == 0 ? 8 : g == 1 ? 7 : 9)), u8(to), u8(unsigned(PROMOTE) + unsigned(KNIGHT) + unsigned(i & 3))};
            }
            i -= c;
        }
        return {4, u8(i || !(castles & 1) ? 7 : 0), CASTLE};
    }

    // The move with this number
    LUX_FN Move picked(const Legal& l, int i)
    {
        if (i >= l.common) [[unlikely]]
            return l.seldom(i - l.common);
        // the groups that end at or before the number, byte by byte: the high bit of (upto | 128) - (number + 1) is clear where upto is not larger. No sum goes over 127 in a word that is looked at so,
        // and where it does the plain way below is taken
        int g = 0;
        while ((l.upto[g >> 3] >> 8 * (g & 7) & 255) <= u64(i))
            ++g;
        const int before = g ? int(l.upto[(g - 1) >> 3] >> 8 * ((g - 1) & 7) & 255) : 0;
        const unsigned to = first(_pdep_u64(1ull << (i - before), l.set[g]));
        return {u8(source(l, g, to)), u8(to), PLAIN};
    }
    Move pick(int i) const { return picked(*this, i); }

    // A move's number, or -1 if it is not legal
    int number(Move w) const
    {
        int i = 0, found = -1;
        each([&](Move m) {
            if (m.from == w.from && m.to == w.to && m.kind == w.kind)
                found = i;
            ++i;
        });
        return found;
    }
};

// A position in the usual words. The board is turned to the side that moves
inline Board read_fen(const std::string& fen)
{
    Board b;
    size_t i = 0;
    int s = 56;
    for (; i < fen.size() && fen[i] != ' '; ++i) {
        const char c = fen[i];
        if (c == '/')
            s -= 16;
        else if (c >= '1' && c <= '8')
            s += c - '0';
        else {
            const size_t k = std::string("PNBRQKpnbrqk").find(c);
            if (k == std::string::npos || s < 0 || s > 63)
                throw std::runtime_error("no position: " + fen);
            const u64 at = 1ull << s++;
            b.t0 |= k % 6 & 1 ? at : 0;
            b.t1 |= k % 6 & 2 ? at : 0;
            b.t2 |= k % 6 & 4 ? at : 0;
            b.all |= at;
            b.own |= k < 6 ? at : 0;
        }
    }
    char side = 'w', rights[8] = "-", step[8] = "-";
    std::sscanf(fen.c_str() + std::min(i, fen.size()), " %c %7s %7s %d", &side, rights, step, &b.clock);
    const u64 kings = b.t0 & b.t2, rooks = b.t0 & b.t1;
    if (count(kings & b.own) != 1 || count(kings & ~b.own) != 1 || count(b.all) > 32)
        throw std::runtime_error("no position: " + fen);
    for (const char* r = rights; *r; ++r) {
        const u64 rook = *r == 'K' ? 1ull << 7 : *r == 'Q' ? 1ull : *r == 'k' ? 1ull << 63 : *r == 'q' ? 1ull << 56 : 0;
        const bool white = rook & RANK;
        const u64 mine = white ? b.own : b.all & ~b.own;
        if ((rook & rooks & mine) && (kings & mine & (white ? 1ull << 4 : 1ull << 60)))
            b.still |= rook;
    }
    const u64 pawns = b.all & ~(b.t0 | b.t1 | b.t2);
    if (step[0] >= 'a' && step[0] <= 'h' && (step[1] == '3' || step[1] == '6')) {
        const u64 at = 1ull << (step[0] - 'a' + 8 * (step[1] - '1'));
        const u64 by = side == 'w' ? ((at & ~FILE_A) >> 9 | (at & ~FILE_H) >> 7) & b.own : ((at & ~FILE_A) << 7 | (at & ~FILE_H) << 9) & ~b.own;
        const u64 stepped = side == 'w' ? at >> 8 & ~b.own : at << 8 & b.own;
        if ((by & pawns) && (stepped & pawns))
            b.step = at;
    }
    if (side == 'b') {
        b.own = b.all ^ b.own;
        for (u64* x : {&b.t0, &b.t1, &b.t2, &b.all, &b.own, &b.still, &b.step})
            *x = __builtin_bswap64(*x);
        b.black = true;
    }
    return b;
}

inline std::string fen_of(const Board& turned, int ply = 0)
{
    Board b = turned;
    if (b.black) {
        for (u64* x : {&b.t0, &b.t1, &b.t2, &b.all, &b.own, &b.still, &b.step})
            *x = __builtin_bswap64(*x);
        b.own = b.all ^ b.own;
    }
    std::string s;
    for (int y = 7; y >= 0; --y) {
        int gap = 0;
        for (int x = 0; x < 8; ++x) {
            const unsigned at = unsigned(8 * y + x);
            if (!(b.all >> at & 1)) {
                ++gap;
                continue;
            }
            if (gap)
                s += char('0' + gap);
            gap = 0;
            s += "PNBRQKpnbrqk"[kind_at(b, at) + 6 * !(b.own >> at & 1)];
        }
        if (gap)
            s += char('0' + gap);
        s += y ? "/" : b.black ? " b " : " w ";
    }
    const size_t before = s.size();
    for (const auto& [at, c] : {std::pair{7, 'K'}, {0, 'Q'}, {63, 'k'}, {56, 'q'}})
        if (b.still >> at & 1)
            s += c;
    if (s.size() == before)
        s += '-';
    s += ' ';
    if (b.step)
        s += {char('a' + (first(b.step) & 7)), char('1' + (first(b.step) >> 3))};
    else
        s += '-';
    return s + " " + std::to_string(b.clock) + " " + std::to_string(1 + ply / 2);
}

// ---------------------------------------------------------------- places: what the byte of a move means

// A position as White sees it, whoever is to move
struct Position {
    v4 planes = {};      // the three bits of the men's kinds, then Black
    u64 all = 0;
    u64 still = 0;       // rooks that may still castle
    u64 step = 0;        // the square behind a pawn that has just made a double step, if a pawn of the other side stands beside him
    int clock = 0;       // moves since a man was taken or a pawn moved
    bool black = false;  // it is Black who moves
};

inline Board turned(const Position& p)
{
    Board b;
    const u64 foe = p.planes[3];
    u64* const to[7] = {&b.t0, &b.t1, &b.t2, &b.all, &b.own, &b.still, &b.step};
    const u64 from[7] = {p.planes[0], p.planes[1], p.planes[2], p.all, p.black ? foe : p.all & ~foe, p.still, p.step};
    for (int i = 0; i < 7; ++i)
        *to[i] = p.black ? __builtin_bswap64(from[i]) : from[i];
    b.clock = p.clock;
    b.black = p.black;
    return b;
}

inline Position straight(const Board& b)
{
    const auto way = [&](u64 x) { return b.black ? __builtin_bswap64(x) : x; };
    return {v4{way(b.t0), way(b.t1), way(b.t2), way(b.black ? b.own : b.all & ~b.own)}, way(b.all), way(b.still), way(b.step), b.clock, b.black};
}

// Every man has a place among the 32 of his side as long as he lives. The byte of a move is his place, five bits, and his step, three. A man with more than eight steps has two places in a row, or four:
//   0, 1               the king: a step north, east, north east, north west, south, west, south west, south east, and castling with the rook on the a-file or the h-file
//   4 to 7             the queen: along the file, along the rank, along the diagonal that climbs towards the h-file, along the other one
//   8, 9 and 10, 11    the rooks: along the file, along the rank
//   12, 13 and 14, 15  the bishops: along the two diagonals in the same order
//   16, 17             the knights, their leaps in the order of the legal moves' groups
//   20 to 23           one queen more
//   24 to 31           the pawns: a step, a double step, a take towards the a-file, one towards the h-file, and the first, third and fourth of these with a knight on the last rank, where they give a queen
// A step along a line is the rank or the file on which it ends. North is where the man's side plays to. When a family begins the men of a kind take its places in the order of their squares (a1, b1 to h8),
// and one who comes from a pawn takes the first that is free. If none is free he goes without: his moves are written out, as are en passant and promotions to a rook or a bishop. That is the byte
// WRITTEN, with from + 64 to + 4096 kind in a column of their own. PASSED is a move that a side does not make
enum : unsigned { WRITTEN = 16, PASSED = 17, NOBODY = 64, GONE = 64, ODD = 64, NO_STEP = 255 };

struct Places {
    u8 step[2 * 9 * 8 * 65 + 64] = {};   // where a step ends, ODD when more happens than a man going there: by side, what the place stands for, step and square. The last rows are for what is no place and
                                    // for a man who has never been, so that broken data end in NO_STEP and nowhere else
    u32 byte[512] = {};             // by byte, 256 more for Black: where its row begins in the table above, and 65536 times the man
    u8 what[32] = {}, first[32] = {}, kind[32] = {};
    u64 plane[65][4] = {};          // a man's bits, each spread over a whole board, by his place and 32 more for Black
};

constexpr u8 HOMES[6][9] = {{24, 25, 26, 27, 28, 29, 30, 31, 255}, {16, 17, 255}, {12, 14, 255}, {8, 10, 255}, {4, 20, 255}, {0, 255}};   // the places of each kind
constexpr u8 WITHOUT[6] = {19, 18, 13, 9, 5, 1}, PARTS[6] = {1, 1, 2, 2, 4, 2};                                                          // what stands for a man who has none, and how many places a man takes

constexpr Places make_places()
{
    constexpr int DX[8] = {0, 1, 1, -1, 0, -1, -1, 1}, DY[8] = {1, 0, 1, 1, -1, 0, -1, -1};
    constexpr int NX[8] = {1, -1, 2, -2, 1, -1, 2, -2}, NY[8] = {2, 2, 1, 1, -2, -2, -1, -1};
    Places t;
    const auto row = [](int side, int what, int step) { return ((side * 9 + what) * 8 + step) * 65; };
    for (int side = 0; side < 2; ++side)
        for (int what = 0; what < 9; ++what)
            for (int s = 0; s < 65; ++s)
                for (int k = 0; k < 8; ++k) {
                    if (what == 8 || s == 64) {
                        t.step[row(side, what, k) + s] = NO_STEP;
                        continue;
                    }
                    const int x = s & 7, y = (side ? s ^ 56 : s) >> 3;
                    int u = -1, v = -1, more = 0;
                    switch (what) {
                    case 0: u = x + DX[k], v = y + DY[k]; break;
                    case 1:
                        if (x == 4 && !y && k < 2)
                            u = 7 * k, v = 0, more = ODD;
                        break;
                    case 2: u = x, v = k; break;
                    case 3: u = k, v = y; break;
                    case 4: u = k, v = y + k - x; break;
                    case 5: u = k, v = y - k + x; break;
                    case 6: u = x + NX[k], v = y + NY[k]; break;
                    default: {
                        const bool last = y == 6;
                        const int way = k < 4 ? k : k == 4 ? 0 : k - 3;   // a step, a double step, a take west, a take east
                        if (k == 7 || (k > 3 && !last) || (k == 1 && y != 1) || !y || y == 7)
                            break;
                        u = x + (way == 3) - (way == 2), v = y + 1 + (way == 1);
                        more = last ? int(ODD) : 0;
                    }
                    }
                    const bool good = u >= 0 && u < 8 && v >= 0 && v < 8 && (u != x || v != y);
                    t.step[row(side, what, k) + s] = good ? u8((side ? (8 * v + u) ^ 56 : 8 * v + u) | more) : u8(NO_STEP);
                }
    constexpr u8 MEANS[32] = {0, 1, 8, 8, 2, 3, 4, 5, 2, 3, 2, 3, 4, 5, 4, 5, 6, 6, 8, 8, 2, 3, 4, 5, 7, 7, 7, 7, 7, 7, 7, 7};
    for (int p = 0; p < 32; ++p)
        t.what[p] = MEANS[p], t.first[p] = u8(p);
    for (int k = 0; k < 6; ++k) {
        for (int i = 0; HOMES[k][i] != 255; ++i)
            for (int j = 0; j < PARTS[k]; ++j)
                t.first[HOMES[k][i] + j] = HOMES[k][i], t.kind[HOMES[k][i] + j] = u8(k);
        t.kind[WITHOUT[k]] = u8(k);
    }
    for (int side = 0; side < 2; ++side)
        for (int c = 0; c < 256; ++c)
            t.byte[256 * side + c] = u32(row(side, t.what[c >> 3], c & 7)) | u32(t.first[c >> 3] + 32 * side) << 16;
    for (int p = 0; p < 64; ++p)
        for (int j = 0; j < 4; ++j)
            t.plane[p][j] = (j == 3 ? p >> 5 : t.kind[p & 31] >> j & 1) ? ~0ull : 0;
    return t;
}

inline constexpr Places PLACE = make_places();

struct Ones {   // all bits at one place out of 32
    alignas(32) u8 of[32][32] = {};
};
constexpr Ones make_ones()
{
    Ones t;
    for (int k = 0; k < 32; ++k)
        t.of[k][k] = 255;
    return t;
}
inline constexpr Ones ONE = make_ones();

LUX_FN v4 plane(unsigned man) { return v4(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(PLACE.plane[man]))); }

struct Way {   // a move as White sees the board
    u8 from, to, kind;
};

// A position that moves are played on, with every man's place
struct Line {
    Position p;
    unsigned side = 0;                 // 32 when Black is to move
    alignas(64) u8 at[64], where[96];  // the man on a square, NOBODY where none stands, and the square of the man who has a place, or had it when he was taken. 32 is added to Black's places

    void begin(const Position& root)
    {
        p = root;
        side = root.black ? 32 : 0;
        std::memset(at, NOBODY, sizeof at);
        std::memset(where, GONE, sizeof where);
        u8 many[2][6] = {};
        for (u64 m = p.all; m; m &= m - 1) {
            const unsigned s = first(m), black = unsigned(p.planes[3] >> s & 1), k = (unsigned(p.planes[0] >> s & 1) | unsigned(p.planes[1] >> s & 1) << 1 | unsigned(p.planes[2] >> s & 1) << 2) % 6;
            u8& n = many[black][k];
            const u8 home = HOMES[k][n];
            n += home != 255;
            const unsigned man = (home == 255 ? WITHOUT[k] : home) + 32 * black;
            at[s] = u8(man);
            where[man] = u8(s);
        }
    }

    // The first free place of a kind for a new man of the side to move
    unsigned home(unsigned kind) const
    {
        for (const u8* h = HOMES[kind]; *h != 255; ++h)
            if (const unsigned man = side + *h; where[man] == GONE || at[where[man]] != man)
                return man;
        return side + WITHOUT[kind];
    }

    void lift(unsigned s)
    {
        const unsigned man = at[s];
        p.planes ^= plane(man) & four(1ull << s);
        p.all &= ~(1ull << s);
        at[s] = NOBODY;
    }

    void put(unsigned s, unsigned man)
    {
        p.planes ^= plane(man) & four(1ull << s);
        p.all |= 1ull << s;
        at[s] = u8(man);
        where[man] = u8(s);
    }

    // Makes any move, whatever kind it is
    void make(Way w)
    {
        ++p.clock;
        p.step = 0;
        if (w.kind != PASS) {
            const unsigned man = at[w.from];
            if (man == NOBODY || w.from == w.to || w.kind == 1 || w.kind > unsigned(PROMOTE) + unsigned(QUEEN))
                throw std::runtime_error("luxpack: a move that is none");
            const unsigned kind = PLACE.kind[man & 31];
            if (kind == PAWN || (at[w.to] != NOBODY && w.kind != CASTLE))
                p.clock = 0;
            const u64 both = 1ull << w.from | 1ull << w.to;
            p.still &= ~both;
            if (kind == KING)
                p.still &= side ? ~(RANK << 56) : ~RANK;
            if (w.kind == CASTLE) {
                const unsigned rook = at[w.to], king_to = (w.from & 56) + (w.to > w.from ? 6 : 2), rook_to = (w.from & 56) + (w.to > w.from ? 5 : 3);
                if (rook == NOBODY)
                    throw std::runtime_error("luxpack: castling without a rook");
                lift(w.from);
                lift(w.to);
                if (at[king_to] != NOBODY || at[rook_to] != NOBODY)
                    throw std::runtime_error("luxpack: castling through a man");
                put(king_to, man);
                put(rook_to, rook);
            } else {
                if (w.kind == PASSANT && at[w.to ^ 8] != NOBODY && at[w.to] == NOBODY && (w.to ^ 8) != w.from)
                    lift(w.to ^ 8);
                else if (at[w.to] != NOBODY)
                    lift(w.to);
                lift(w.from);
                put(w.to, w.kind > PROMOTE ? home(w.kind - PROMOTE) : man);
                if (kind == PAWN && (w.from ^ w.to) == 16) {
                    const u64 to = 1ull << w.to, pawns = p.all & ~(p.planes[0] | p.planes[1] | p.planes[2]), theirs = side ? pawns & ~p.planes[3] : pawns & p.planes[3];
                    if (((to & ~FILE_A) >> 1 | (to & ~FILE_H) << 1) & theirs)
                        p.step = 1ull << ((w.from + w.to) / 2);
                }
            }
        }
        side ^= 32;
        p.black = side != 0;
    }

    // What a byte says here. Not for WRITTEN
    Way read(unsigned c) const
    {
        if (c == PASSED)
            return {0, 0, PASS};
        const u32 e = PLACE.byte[8 * side + c];
        const unsigned from = where[e >> 16], t = PLACE.step[(e & 65535) + from], what = PLACE.what[c >> 3];
        if (t == NO_STEP)
            throw std::runtime_error("luxpack: a byte that is no move");
        return {u8(from), u8(t & 63), u8(what == 1 ? unsigned(CASTLE) : t & ODD ? unsigned(PROMOTE) + unsigned((c & 7) < 4 ? QUEEN : KNIGHT) : unsigned(PLAIN))};
    }

    // The byte for a move
    unsigned byte(Way w) const
    {
        if (w.kind == PASS)
            return PASSED;
        const unsigned man = at[w.from] & 31, kind = PLACE.kind[man];
        if (at[w.from] == NOBODY || man == WITHOUT[kind])
            return WRITTEN;
        for (unsigned c = 8 * man; c < 8 * (man + PARTS[kind]); ++c) {
            const unsigned t = PLACE.step[(PLACE.byte[8 * side + c] & 65535) + w.from];
            if (t != NO_STEP && (t & 63) == w.to && read(c).kind == w.kind)
                return c;
        }
        return WRITTEN;
    }
};

// ---------------------------------------------------------------- what the teacher said

// Won less lost, q, stands on a half circle of 1,023 steps: q = -cos(pi a / 1023), so a step means as much near a win as near a draw. The other side sees 1023 - a. Drawn is told as a part of what q leaves,
// 1 - |q|, on a quarter of a circle of (the steps to the nearer end) / 8 steps: drawn = (1 - |q|) sin^2(pi e / 2 M)
constexpr int HALF_TURN = 1023;
inline double value_of(int a) { return -std::cos(a * (3.14159265358979323846 / HALF_TURN)); }
inline int value_step(double q) { return std::clamp(int(std::lround(std::acos(std::clamp(-q, -1.0, 1.0)) * (HALF_TURN / 3.14159265358979323846))), 0, HALF_TURN); }
constexpr int drawn_steps(int a) { return std::min(a, HALF_TURN - a) >> 3; }
inline double drawn_of(int e, int a)
{
    const int m = drawn_steps(a);
    const double s = m ? std::sin(e * (3.14159265358979323846 / 2) / m) : 0;
    return (1 - std::abs(value_of(a))) * s * s;
}
inline int drawn_step(double d, int a)
{
    const int m = drawn_steps(a);
    return m ? std::clamp(int(std::lround(std::asin(std::sqrt(std::clamp(d / (1 - std::abs(value_of(a))), 0.0, 1.0))) * m / (3.14159265358979323846 / 2))), 0, m) : 0;
}

// How much she likes each legal move, in their order: the square root of its share less that of the least one, in fifteenths. The shares add up to one, which gives back the least one
inline void levels_of(const float* share, int n, u8* level)
{
    float least = 1;
    for (int i = 0; i < n; ++i)
        least = std::min(least, share[i]);
    for (int i = 0; i < n; ++i)
        level[i] = u8(std::min(15.f, (std::sqrt(share[i]) - std::sqrt(least)) * 15 + 0.5f));
}
inline void shares_of(const u8* level, int n, float* share)
{
    double one = 0, two = 0, sum = 0;
    for (int i = 0; i < n; ++i)
        one += level[i] / 15.0, two += level[i] * level[i] / 225.0;
    const double least = std::max(0.0, (std::sqrt(std::max(0.0, one * one - n * (two - 1))) - one) / n);
    for (int i = 0; i < n; ++i)
        sum += share[i] = float((least + level[i] / 15.0) * (least + level[i] / 15.0));
    for (int i = 0; i < n; ++i)
        share[i] = float(share[i] / sum);
}

// ---------------------------------------------------------------- families and blocks

enum : u8 { ON_THE_WAY, KEPT, BESIDE };   // a position that only leads on, a row from which the line goes on, and a row whose move is taken back at once
enum : u8 { LOUD = 1, CHECKED = 2 };                  // the teacher's best move takes a man or promotes a pawn, and the side to move is in check

struct Node {
    Way move;
    u8 back = 0;   // moves of the line that are taken back first. Only right behind a row
    u8 type = ON_THE_WAY;
};

struct Said {
    u16 won = 0;       // the step on the half circle, for the side to move
    u8 drawn = 0, flags = 0;
    u8 best = 255;     // the number of her best move, 255 when it is not known
    u8 moves = 0;      // legal ones, for which levels are given. None: no levels
};

struct Family {
    Position root;
    bool row = false;                 // the first position is a row itself
    u8 kept = 1, beside = 2;          // what the rows of both kinds are, numbers below 8 that the file's text explains
    i64 source = 0, number = 0;       // where it comes from: a match and the game in it, for example
    int ply = 0, result = 0;          // plies before the first position. The game's result for White: 1 lost, 2 drawn, 3 won, 0 not known
    u32 nodes = 0;
};

struct Pack {   // families, their nodes one family after the other, and what was said of each row
    std::vector<Family> families;
    std::vector<Node> nodes;
    std::vector<Said> said;
    std::vector<u8> levels;
};

struct Column {
    char name[4];
    u8 packed;      // 0: as it is, 1: by zstd
    u8 how;         // WONH and WOND: 1 when they hold the difference to the row before
    u16 spare;
    u32 bytes, size;   // in the file, and unpacked
};
static_assert(sizeof(Column) == 16);

enum : int { HEAD, ROOT, MEN, STAT, RUNS, MORE, LINE, SIDE, LINW, SIDW, WONH, WOND, FLAG, LIKE, TIES, COLUMNS };
constexpr char NAMES[COLUMNS][5] = {"HEAD", "ROOT", "MEN ", "STAT", "RUNS", "MORE", "LINE", "SIDE", "LINW", "SIDW", "WONH", "WOND", "FLAG", "LIKE", "TIES"};
constexpr int LONG = 63;   // so many moves before a row, or more, are told in the column MORE
constexpr u32 VERSION = 1;
constexpr size_t MOST_ROWS = 65536;   // a writer begins a new block after so many

constexpr std::array<std::array<u32, 256>, 8> make_sums()
{
    std::array<std::array<u32, 256>, 8> t{};
    for (u32 i = 0; i < 256; ++i) {
        u32 c = i;
        for (int k = 0; k < 8; ++k)
            c = c & 1 ? 0xEDB88320 ^ c >> 1 : c >> 1;
        t[0][i] = c;
    }
    for (size_t k = 1; k < 8; ++k)
        for (size_t i = 0; i < 256; ++i)
            t[k][i] = t[0][t[k - 1][i] & 255] ^ t[k - 1][i] >> 8;
    return t;
}
inline constexpr auto SUMS = make_sums();

// The CRC-32 of zip and png, eight bytes at a time
inline u32 crc32(const void* data, size_t n, u32 c = 0)
{
    const u8* p = static_cast<const u8*>(data);
    c = ~c;
    for (; n >= 8; n -= 8, p += 8) {
        u64 x;
        std::memcpy(&x, p, 8);
        x ^= c;
        c = SUMS[7][x & 255] ^ SUMS[6][x >> 8 & 255] ^ SUMS[5][x >> 16 & 255] ^ SUMS[4][x >> 24 & 255] ^ SUMS[3][x >> 32 & 255] ^ SUMS[2][x >> 40 & 255] ^ SUMS[1][x >> 48 & 255] ^ SUMS[0][x >> 56];
    }
    for (; n; --n, ++p)
        c = SUMS[0][(c ^ *p) & 255] ^ c >> 8;
    return ~c;
}

inline void put_number(std::string& to, i64 v)   // seven bits a byte, the lowest first, the sign in the lowest bit
{
    u64 z = u64(v) << 1 ^ u64(v >> 63);
    for (; z > 127; z >>= 7)
        to += char((z & 127) | 128);
    to += char(z);
}

inline i64 get_number(const u8*& p, const u8* end)
{
    u64 z = 0;
    for (int shift = 0;; shift += 7) {
        if (p == end || shift > 63)
            throw std::runtime_error("luxpack: a number without an end");
        const u8 b = *p++;
        z |= u64(b & 127) << shift;
        if (b < 128)
            return i64(z >> 1) ^ -i64(z & 1);
    }
}

// The families from f on, as many as make a block, as its body. f, node, row and level move on. effort: zstd's level, 0 for columns as they are
inline std::string make_block(const Pack& k, size_t& f, size_t& node, size_t& row, size_t& level, int effort = 19)
{
    const size_t f0 = f, row0 = row;
    std::string c[COLUMNS], rooms[8];
    u32 rows = 0;
    i64 source = 0, number = 0;
    std::vector<Line> line(1);
    std::string plain_high, plain_low;
    int last = 512;
    unsigned last_side = 0;
    const auto put_row = [&](unsigned side) {
        const Said& s = k.said.at(row++);
        if (s.won > HALF_TURN || s.drawn > drawn_steps(s.won))
            throw std::runtime_error("luxpack: a value outside of its steps");
        const int seen = (s.won - (side == last_side ? last : HALF_TURN - last)) & 1023;
        c[WONH] += char(seen >> 2);
        c[WOND] += char((seen & 3) | s.drawn << 2);
        plain_high += char(s.won >> 2);
        plain_low += char((s.won & 3) | s.drawn << 2);
        last = s.won;
        last_side = side;
        if (rows % 4 == 0)
            c[FLAG] += char(0);
        c[FLAG].back() = char(u8(c[FLAG].back()) | s.flags << 2 * (rows % 4));
        ++rows;
        if (s.moves) {
            const u8* l = &k.levels.at(level);
            level += s.moves;
            if (level > k.levels.size())
                throw std::runtime_error("luxpack: levels are missing");
            for (int i = 0; i < s.moves; i += 2)
                c[LIKE] += char(l[i] | (i + 1 < s.moves ? l[i + 1] << 4 : 0));
            const u8 top = *std::max_element(l, l + s.moves);
            if (std::count(l, l + s.moves, top) > 1) {
                if (s.best >= s.moves || l[s.best] != top)
                    throw std::runtime_error("luxpack: the best move is not among the most liked");
                c[TIES] += char(std::count(l, l + s.best, top));
            }
        }
    };
    for (; f < k.families.size() && (f == f0 || rows < MOST_ROWS); ++f) {
        const Family& a = k.families[f];
        bool branches = false;
        u32 runs = 0;
        for (size_t i = node; i < node + a.nodes; ++i) {
            branches |= k.nodes.at(i).back != 0;
            runs += k.nodes[i].type != ON_THE_WAY;
        }
        put_number(c[HEAD], runs);
        c[HEAD] += char(a.kept | a.beside << 3 | int(branches) << 6 | int(a.row) << 7);
        put_number(c[HEAD], a.source - source);
        put_number(c[HEAD], a.number - (a.source == source ? number : 0));
        put_number(c[HEAD], a.ply);
        c[HEAD] += char(a.result);
        source = a.source;
        number = a.number;
        const Position& r = a.root;
        for (int i = 0; i < 8; ++i)
            rooms[i] += char(r.all >> 8 * i & 255);
        int n = 0;
        for (u64 m = r.all; m; m &= m - 1, ++n) {
            const unsigned s = first(m);
            const int man = int(r.planes[0] >> s & 1) | int(r.planes[1] >> s & 1) << 1 | int(r.planes[2] >> s & 1) << 2 | int(r.planes[3] >> s & 1) << 3;
            if (n & 1)
                c[MEN].back() = char(u8(c[MEN].back()) | man << 4);
            else
                c[MEN] += char(man);
        }
        c[STAT] += char(int(r.black) | (int(r.still >> 7 & 1) << 1) | (int(r.still & 1) << 2) | (int(r.still >> 63) << 3) | (int(r.still >> 56 & 1) << 4));
        c[STAT] += char(r.step ? 1 + (first(r.step) & 7) : 0);
        c[STAT] += char(std::min(r.clock, 255));
        last = 512;
        last_side = r.black ? 32 : 0;
        if (a.row)
            put_row(last_side);
        size_t at = 0, waits = 0, back = 0;   // moves on the way that no row has told yet, and moves to take back before them
        if (runs)
            line[0].begin(r);
        for (u32 i = 0; i < a.nodes; ++i, ++node) {
            if (!runs)
                continue;   // what follows the last row leads nowhere
            const Node& x = k.nodes[node];
            if (x.back) {
                if (waits || x.back > at)
                    throw std::runtime_error("luxpack: moves are taken back that are not there, or that no row has needed");
                at -= back = x.back;
            }
            const unsigned b = line[at].byte(x.move);
            c[x.type == BESIDE ? SIDE : LINE] += char(b);
            if (b == WRITTEN) {
                const unsigned w = x.move.from | x.move.to << 6 | x.move.kind << 12;
                std::string& column = c[x.type == BESIDE ? SIDW : LINW];
                column += char(w & 255);
                column += char(w >> 8);
            }
            if (line.size() < at + 2)
                line.resize(at + 2);
            line[at + 1] = line[at];
            line[at + 1].make(x.move);
            if (x.type == ON_THE_WAY) {
                ++waits;
            } else {
                c[RUNS] += char(int(x.type == BESIDE) | int(back != 0) << 1 | int(std::min(waits, size_t(LONG))) << 2);
                if (back)
                    put_number(c[MORE], i64(back));
                if (waits >= size_t(LONG))
                    put_number(c[MORE], i64(waits) - LONG);
                waits = back = 0;
                --runs;
                put_row(line[at + 1].side);
            }
            if (x.type != BESIDE)
                ++at;
        }
    }
    for (const std::string& r : rooms)
        c[ROOT] += r;
    if (rows != row - row0)
        throw std::runtime_error("luxpack: rows were lost");
    // each column packed, if that makes it smaller. The values once as they are and once as differences
    const std::unique_ptr<ZSTD_CCtx, size_t (*)(ZSTD_CCtx*)> z(ZSTD_createCCtx(), ZSTD_freeCCtx);
    const auto packed = [&](const std::string& s) {
        if (!effort)
            return std::string();
        std::string out(ZSTD_compressBound(s.size()), 0);
        const size_t n = ZSTD_compressCCtx(z.get(), out.data(), out.size(), s.data(), s.size(), effort);
        if (ZSTD_isError(n))
            throw std::runtime_error(std::string("luxpack: ") + ZSTD_getErrorName(n));
        out.resize(n);
        return n < s.size() ? out : std::string();
    };
    const std::string h[2] = {packed(plain_high), packed(c[WONH])};
    const bool steps = (h[1].empty() ? c[WONH].size() : h[1].size()) < (h[0].empty() ? plain_high.size() : h[0].size());
    if (!steps)
        c[WONH] = plain_high, c[WOND] = plain_low;
    std::string body(4, 0), data;
    const u32 numbers[4] = {VERSION, rows, u32(f - f0), u32(c[LINE].size() + c[SIDE].size())};
    u32 columns = 0;
    std::string list;
    for (int i = 0; i < COLUMNS; ++i) {
        if (c[i].empty())
            continue;
        const std::string p = i == WONH ? h[steps] : packed(c[i]);
        Column col{{NAMES[i][0], NAMES[i][1], NAMES[i][2], NAMES[i][3]}, u8(!p.empty()), u8((i == WONH || i == WOND) && steps), 0, u32(p.empty() ? c[i].size() : p.size()), u32(c[i].size())};
        list.append(reinterpret_cast<const char*>(&col), sizeof col);
        data += p.empty() ? c[i] : p;
        ++columns;
    }
    body.append(reinterpret_cast<const char*>(numbers), 16);
    body.append(reinterpret_cast<const char*>(&columns), 4);
    body += list + data;
    const u32 sum = crc32(body.data() + 4, body.size() - 4);
    std::memcpy(body.data(), &sum, 4);
    return body;
}

// Which columns a reader wants besides the positions and values
enum : unsigned { WANT_FLAGS = 1, WANT_LIKES = 2, WANT_ALL = 3 };

class Block {
public:
    u32 rows = 0, families = 0, moves = 0;

    // Takes a block's body. The columns that are wanted are unpacked. Throws when a byte is wrong
    void open(const u8* body, size_t n, unsigned want = WANT_ALL)
    {
        u32 v[6];
        if (n < 24)
            throw std::runtime_error("luxpack: a block that is no block");
        std::memcpy(v, body, 24);
        if (crc32(body + 4, n - 4) != v[0])
            throw std::runtime_error("luxpack: a block with a wrong byte");
        if (v[1] != VERSION)
            throw std::runtime_error("luxpack: a block of version " + std::to_string(v[1]));
        rows = v[2], families = v[3], moves = v[4];
        std::fill(std::begin(size), std::end(size), 0u);
        for (std::vector<u8>& r : room)   // a column that is not there may be looked at too
            r.resize(std::max(r.size(), size_t(64)));
        steps = false;
        size_t at = 24 + size_t(v[5]) * sizeof(Column);
        for (u32 i = 0; i < v[5]; ++i) {
            Column c;
            if (n < 24 + (size_t(i) + 1) * sizeof c)
                throw std::runtime_error("luxpack: a block that ends too early");
            std::memcpy(&c, body + 24 + i * sizeof c, sizeof c);
            if (c.size > (1u << 28))
                throw std::runtime_error("luxpack: a column of the wrong size");
            int k = 0;
            while (k < COLUMNS && std::memcmp(c.name, NAMES[k], 4))
                ++k;
            if (at + c.bytes > n)
                throw std::runtime_error("luxpack: a block that ends too early");
            const bool take = k < COLUMNS && (k != FLAG || (want & WANT_FLAGS)) && ((k != LIKE && k != TIES) || (want & WANT_LIKES));
            if (take) {   // 64 more bytes may be read behind each
                room[k].resize(std::max(room[k].size(), size_t(c.size) + 64));
                if (c.packed) {
                    const size_t got = ZSTD_decompressDCtx(z.get(), room[k].data(), c.size, body + at, c.bytes);
                    if (ZSTD_isError(got) || got != c.size)
                        throw std::runtime_error("luxpack: a column that does not unpack");
                } else {
                    if (c.bytes != c.size)
                        throw std::runtime_error("luxpack: a column of the wrong size");
                    std::memcpy(room[k].data(), body + at, c.size);
                }
                std::memset(room[k].data() + c.size, 0, 64);
                size[k] = c.size;
                if (k == WONH)
                    steps = c.how;
            }
            at += c.bytes;
        }
        if (size[ROOT] != 8 * size_t(families) || size[STAT] != 3 * size_t(families) || size[RUNS] > rows || size[WONH] != rows || size[WOND] != rows
            || size[LINE] + size[SIDE] != moves || (size[FLAG] && size[FLAG] != (size_t(rows) + 3) / 4))
            throw std::runtime_error("luxpack: columns that do not fit together");
    }

    Position root(u32 f, const u8*& men) const
    {
        Position p;
        const u8* const r = room[ROOT].data() + f;
        for (int i = 0; i < 8; ++i)
            p.all |= u64(r[size_t(i) * families]) << 8 * i;
        const int n = count(p.all);
        if (n > 32 || men + (n + 1) / 2 > room[MEN].data() + size[MEN])
            throw std::runtime_error("luxpack: men are missing");
        constexpr u64 NIBBLES = 0x1111111111111111;
        u64 low, high;
        std::memcpy(&low, men, 8);
        std::memcpy(&high, men + 8, 8);
        men += (n + 1) / 2;
        if (n < 32) {   // what stands behind belongs to the next position
            low = n < 16 ? _bzhi_u64(low, unsigned(4 * n)) : low;
            high = n < 16 ? 0 : _bzhi_u64(high, unsigned(4 * n - 64));
        }
        for (int j = 0; j < 4; ++j)
            p.planes[j] = _pdep_u64(_pext_u64(low, NIBBLES << j) | _pext_u64(high, NIBBLES << j) << 16, p.all);
        const u8* const s = room[STAT].data() + 3 * size_t(f);
        p.black = s[0] & 1;
        p.still = u64(s[0] >> 1 & 1) << 7 | u64(s[0] >> 2 & 1) | u64(s[0] >> 3 & 1) << 63 | u64(s[0] >> 4 & 1) << 56;
        p.step = s[1] ? 1ull << (((s[1] - 1u) & 7) + (p.black ? 16 : 40)) : 0;
        p.clock = s[2];
        return p;
    }

    // Calls take(planes, all, black, a, flags) for every row: the three bits of the men's kinds and Black, by square, the squares with a man, and the value's step on the half circle for the side to move.
    // A processor loses its time where it has to guess, and nobody can guess when a row comes. So a family's line is played in one go, each position kept with the squares of its men, and then the rows are
    // taken from these. Families whose line goes back are played row by row on the same positions
    template <class Take> void quick(Take&& take)
    {
        const u8 *head = room[HEAD].data(), *const heads = head + size[HEAD], *men = room[MEN].data(), *more = room[MORE].data(), *const mores = more + size[MORE], *run = room[RUNS].data(), *const runs = run + size[RUNS];
        Text kept{room[LINE].data(), room[LINE].data() + size[LINE], room[LINW].data(), room[LINW].data() + size[LINW]}, beside{room[SIDE].data(), room[SIDE].data() + size[SIDE], room[SIDW].data(), room[SIDW].data() + size[SIDW]};
        const u8 *const high = room[WONH].data(), *const low = room[WOND].data(), *const flag = room[FLAG].data();
        const unsigned flags = size[FLAG] ? 3 : 0;
        const int differ = steps ? HALF_TURN : 0;
        u32 row = 0;
        int last = 512;
        unsigned last_side = 0;
        const auto give = [&](v4 planes, u64 all, unsigned side) __attribute__((always_inline)) {   // side: 256 when Black is to move
            if (row == rows) [[unlikely]]
                throw std::runtime_error("luxpack: more rows than there are");
            const int turned = int((side ^ last_side) >> 8) * HALF_TURN;   // 1023 - x is x with all ten bits turned
            const int a = ((high[row] << 2 | (low[row] & 3)) + ((last ^ turned) & differ)) & 1023;
            last = a;
            last_side = side;
            take(planes, all, side != 0, a, unsigned(flag[(row >> 2) & (0u - (flags & 1))] >> 2 * (row & 3)) & flags);
            ++row;
        };
        for (u32 f = 0; f < families; ++f) {
            const i64 many = get_number(head, heads);
            const unsigned kinds = head < heads ? *head++ : 0;
            for (int i = 0; i < 3; ++i)
                get_number(head, heads);
            ++head;
            const Position r = root(f, men);
            unsigned side = r.black ? 256 : 0;
            last = 512;
            last_side = side;
            if (kinds >> 7)
                give(r.planes, r.all, side);
            if (!many)
                continue;
            if (many < 0 || many > runs - run)
                throw std::runtime_error("luxpack: more rows than there are");
            const u8* const end = run + many;
            if (kinds & 64) {   // the line goes back somewhere
                size_t deep = 0;
                room_for(1);
                stand[0].begin(r);
                for (; run != end; ++run) {
                    if (*run & 2) {
                        const u64 b = u64(get_number(more, mores));
                        if (b > deep)
                            throw std::runtime_error("luxpack: more moves to take back than there are");
                        deep -= b;
                        side = (r.black ? 256u : 0u) ^ unsigned(deep & 1) << 8;
                    }
                    u64 way = *run >> 2;
                    if (way == LONG)
                        way += u64(get_number(more, mores));
                    way += !(*run & 1);
                    room_for(deep + way + 1);
                    for (; way; --way, ++deep, side ^= 256)
                        go(stand[deep], kept, side, stand[deep + 1]);
                    if (*run & 1) {
                        Stand s;
                        go(stand[deep], beside, side, s);
                        give(s.planes, s.all, side ^ 256);
                    } else {
                        give(stand[deep].planes, stand[deep].all, side);
                    }
                }
                continue;
            }
            u64 stay = 0;   // the moves of the line
            const u8* later = more;
            for (const u8* x = run; x != end; ++x) {
                stay += (*x >> 2) + !(*x & 1);
                if (*x >> 2 == LONG) [[unlikely]]
                    stay += u64(get_number(later, mores));
            }
            if (stay > u64(kept.end - kept.p))
                throw std::runtime_error("luxpack: moves are missing");
            room_for(stay + 1);
            stand[0].begin(r);
            Stand* s = stand.data();
            for (Stand* const over = s + stay; s != over; ++s, side ^= 256)
                go(*s, kept, side, s[1]);
            s = stand.data();
            side = r.black ? 256 : 0;
            for (; run != end; ++run) {
                const unsigned x = *run;
                u64 way = (x >> 2) + !(x & 1);
                if (x >> 2 == LONG) [[unlikely]]
                    way += u64(get_number(more, mores));
                s += way;
                side ^= unsigned(way & 1) << 8;
                if (x & 1) {
                    Stand n;
                    go(*s, beside, side, n);
                    give(n.planes, n.all, side ^ 256);
                } else {
                    give(s->planes, s->all, side);
                }
            }
        }
        if (row != rows)
            throw std::runtime_error("luxpack: fewer rows than there are");
    }

    // Everything as it was packed. The rows' positions with clock, castling and en passant go to `positions` when it is given
    void whole(Pack& out, std::vector<Position>* positions = nullptr)
    {
        struct Cursor {
            const u8 *p, *end;
            unsigned byte()
            {
                if (p == end)
                    throw std::runtime_error("luxpack: a column that ends too early");
                return *p++;
            }
            i64 number() { return get_number(p, end); }
        };
        const auto cursor = [&](int k) { return Cursor{room[k].data(), room[k].data() + size[k]}; };
        Cursor head = cursor(HEAD), run = cursor(RUNS), more = cursor(MORE), kept = cursor(LINE), beside = cursor(SIDE), line_written = cursor(LINW), side_written = cursor(SIDW), high = cursor(WONH), low = cursor(WOND), like = cursor(LIKE), ties = cursor(TIES);
        const u8* men = room[MEN].data();
        u32 row = 0;
        int last = 512;
        unsigned last_side = 0;
        i64 source = 0, number = 0;
        const auto give = [&](const Line& l) {
            Said s;
            const unsigned lower = low.byte();
            int a = int(high.byte() << 2 | (lower & 3));
            if (steps)
                a = (a + (l.side == last_side ? last : HALF_TURN - last)) & 1023;
            last = a;
            last_side = l.side;
            s.won = u16(a);
            s.drawn = u8(lower >> 2);
            s.flags = size[FLAG] ? room[FLAG][row >> 2] >> 2 * (row & 3) & 3 : 0;
            if (size[LIKE]) {
                const Legal moves(turned(l.p));
                if (moves.n > 255)
                    throw std::runtime_error("luxpack: a position with more moves than there can be");
                s.moves = u8(moves.n);
                const size_t begin = out.levels.size();
                for (int i = 0; i < moves.n; i += 2) {
                    const unsigned two = like.byte();
                    out.levels.push_back(two & 15);
                    if (i + 1 < moves.n)
                        out.levels.push_back(u8(two >> 4));
                }
                if (moves.n) {
                    const u8* const l0 = out.levels.data() + begin;
                    const u8 top = *std::max_element(l0, l0 + moves.n);
                    int skip = std::count(l0, l0 + moves.n, top) > 1 ? int(ties.byte()) : 0, i = 0;
                    while (i < moves.n && (l0[i] != top || skip-- > 0))
                        ++i;
                    if (i == moves.n)
                        throw std::runtime_error("luxpack: no such best move");
                    s.best = u8(i);
                }
            }
            out.said.push_back(s);
            if (positions)
                positions->push_back(l.p);
            ++row;
        };
        for (u32 f = 0; f < families; ++f) {
            Family a;
            const i64 many = head.number();
            const unsigned kinds = head.byte();
            a.kept = kinds & 7, a.beside = kinds >> 3 & 7, a.row = kinds >> 7;
            const i64 on = head.number();
            a.source = source += on;
            a.number = number = (on ? 0 : number) + head.number();
            a.ply = int(head.number());
            a.result = int(head.byte());
            a.root = root(f, men);
            before.resize(1);
            before[0].begin(a.root);
            last = 512;
            last_side = before[0].side;
            if (a.row)
                give(before[0]);
            size_t deep = 0;
            for (i64 i = 0; i < many; ++i) {
                const unsigned x = run.byte();
                i64 back = x & 2 ? more.number() : 0, way = x >> 2;
                if (way == LONG)
                    way += more.number();
                if (back < 0 || back > i64(deep) || back > 255)
                    throw std::runtime_error("luxpack: more moves to take back than there are");
                for (; way >= 0; --way) {
                    Node m;
                    m.back = u8(back);
                    m.type = way ? ON_THE_WAY : x & 1 ? BESIDE : KEPT;
                    deep -= size_t(back);
                    back = 0;
                    const unsigned c = m.type == BESIDE ? beside.byte() : kept.byte();
                    if (c == WRITTEN) {
                        Cursor& written = m.type == BESIDE ? side_written : line_written;
                        const unsigned w = written.byte(), v = written.byte() << 8 | w;
                        m.move = {u8(v & 63), u8(v >> 6 & 63), u8(v >> 12)};
                    } else {
                        m.move = before[deep].read(c);
                    }
                    Line next = before[deep];
                    next.make(m.move);
                    if (m.type != ON_THE_WAY)
                        give(next);
                    out.nodes.push_back(m);
                    ++a.nodes;
                    if (m.type != BESIDE) {
                        before.resize(++deep);
                        before.push_back(next);
                    }
                }
            }
            out.families.push_back(a);
        }
        if (row != rows)
            throw std::runtime_error("luxpack: fewer rows than there are");
    }

private:
    struct Text {   // a column of moves, and the one with those that are written out
        const u8 *p, *end, *written, *written_end;
    };

    // A position on a line, with the squares of the men by their places, first of the side to move. 64 and more for one who is not there
    struct alignas(64) Stand {
        v4 planes;
        u64 all, none[3];
        alignas(32) u8 mine[32], theirs[32];

        void begin(const Position& r)
        {
            planes = r.planes;
            all = r.all;
            std::memset(mine, GONE, 64);
            const u64 k0 = planes[0], k1 = planes[1], k2 = planes[2], black = planes[3], own = r.black ? black : all & ~black;
            const u64 kinds[6] = {all & ~(k0 | k1 | k2), k0 & ~(k1 | k2), k1 & ~(k0 | k2), k0 & k1, k2 & ~k0, k0 & k2};
            for (int side = 0; side < 2; ++side)
                for (int k = 0; k < 6; ++k) {
                    const u8* home = HOMES[k];
                    for (u64 m = kinds[k] & (side ? all & ~own : own); m && *home != 255; m &= m - 1)
                        (side ? theirs : mine)[*home++] = u8(first(m));
                }
        }
    };

    void room_for(size_t n)
    {
        if (stand.size() < n)
            stand.resize(n + n / 2 + 64);
    }

    // Plays the next move of a column on s, and n is the position behind it. side: 256 when Black moves
    LUX_FN void go_(Block& b, const Stand& s, Text& text, unsigned side, Stand& n)
    {
        if (text.p == text.end) [[unlikely]]
            throw std::runtime_error("luxpack: moves are missing");
        const unsigned c = *text.p++;
        const u32 e = PLACE.byte[side + c];
        const unsigned man = e >> 16, from = s.mine[man & 31], to = PLACE.step[(e & 65535) + from];
        if (to & ODD) [[unlikely]]
            return b.odd(s, text, side, c, n);
        const u64 a = 1ull << (from & 63), t = 1ull << to;
        n.planes = (s.planes & ~four(a | t)) | (plane(man) & four(t));   // whoever stood there is gone
        n.all = (s.all & ~a) | t;
        const __m256i mine = _mm256_load_si256(reinterpret_cast<const __m256i*>(s.mine)), there = _mm256_set1_epi8(char(to));
        const __m256i left = _mm256_or_si256(mine, _mm256_and_si256(_mm256_cmpeq_epi8(mine, there), _mm256_set1_epi8(GONE)));   // one of ours who was taken on this square long ago
        _mm256_store_si256(reinterpret_cast<__m256i*>(n.theirs), _mm256_blendv_epi8(left, there, _mm256_load_si256(reinterpret_cast<const __m256i*>(ONE.of[man & 31]))));
        _mm256_store_si256(reinterpret_cast<__m256i*>(n.mine), _mm256_load_si256(reinterpret_cast<const __m256i*>(s.theirs)));
    }
    LUX_FN_IN void go(const Stand& s, Text& text, unsigned side, Stand& n) { go_(*this, s, text, side, n); }

    // What is not simply a man who goes from one square to another: castling, a promotion, and all that is written out
    __attribute__((noinline)) void odd(const Stand& s, Text& text, unsigned side, unsigned c, Stand& n)
    {
        const unsigned dark = side >> 3;
        unsigned from, to, kind, man = 0;
        if (c == WRITTEN) {
            if (text.written_end - text.written < 2)
                throw std::runtime_error("luxpack: a move is missing");
            const unsigned x = text.written[0] | text.written[1] << 8;
            text.written += 2;
            from = x & 63, to = x >> 6 & 63, kind = x >> 12;
        } else if (c == PASSED) {
            from = to = 0, kind = PASS;
        } else {
            const u32 e = PLACE.byte[side + c];
            man = e >> 16 & 31;
            from = s.mine[man];
            const unsigned t = PLACE.step[(e & 65535) + from];
            if (t == NO_STEP || from > 63)
                throw std::runtime_error("luxpack: a byte that is no move");
            to = t & 63;
            kind = PLACE.what[c >> 3] == 1 ? unsigned(CASTLE) : unsigned(PROMOTE) + unsigned((c & 7) < 4 ? QUEEN : KNIGHT);
        }
        alignas(32) u8 mine[32];
        std::memcpy(mine, s.mine, 32);
        v4 planes = s.planes;
        u64 all = s.all;
        const auto kind_on = [&](unsigned at) { return unsigned(planes[0] >> at & 1) | unsigned(planes[1] >> at & 1) << 1 | unsigned(planes[2] >> at & 1) << 2; };
        const auto lift = [&](unsigned at) {
            planes &= ~four(1ull << at);
            all &= ~(1ull << at);
        };
        const auto put = [&](unsigned at, unsigned who) {   // a kind's first place stands for the kind. The place that a man has is the caller's to note
            lift(at);
            planes |= plane(who + dark) & four(1ull << at);
            all |= 1ull << at;
            for (u8& x : mine)
                x |= u8(x == at ? GONE : 0);
        };
        const auto place_on = [&](unsigned at) {   // the place of our man on a square, 32 for one who has none
            for (unsigned h = 0; h < 32; ++h)
                if (mine[h] == at)
                    return h;
            return 32u;
        };
        if (kind != PASS) {
            const unsigned what = kind_on(from);
            if (!(all >> from & 1) || from == to || what > KING || kind == 1 || kind > unsigned(PROMOTE) + unsigned(QUEEN))
                throw std::runtime_error("luxpack: a move that is none");
            if (c == WRITTEN)
                man = place_on(from);
            if (kind == CASTLE) {
                const unsigned rook = place_on(to), king_to = (from & 56) + (to > from ? 6 : 2), rook_to = (from & 56) + (to > from ? 5 : 3);
                lift(from);
                lift(to);
                put(king_to, 0);
                put(rook_to, 8);
                if (man < 32)
                    mine[man] = u8(king_to);
                if (rook < 32)
                    mine[rook] = u8(rook_to);
            } else {
                if (kind == PASSANT)
                    lift(to ^ 8);
                lift(to);
                lift(from);
                unsigned who = HOMES[what][0];
                if (kind > PROMOTE) {
                    who = HOMES[kind - PROMOTE][0];
                    if (man < 32)
                        mine[man] = GONE;
                    man = 32;
                    const u64 bits = kind - PROMOTE, ours = dark ? planes[3] : all & ~planes[3];
                    u64 such = ours;   // our men of the new one's kind
                    for (int k = 0; k < 3; ++k)
                        such &= bits >> k & 1 ? planes[k] : ~planes[k];
                    for (const u8* h = HOMES[kind - PROMOTE]; *h != 255 && man == 32; ++h)
                        if (mine[*h] > 63 || !(such >> mine[*h] & 1))
                            man = *h;
                }
                put(to, who);
                if (man < 32)
                    mine[man] = u8(to);
            }
        }
        n.planes = planes;
        n.all = all;
        std::memcpy(n.mine, s.theirs, 32);
        std::memcpy(n.theirs, mine, 32);
    }

    std::array<std::vector<u8>, COLUMNS> room;
    u32 size[COLUMNS] = {};
    bool steps = false;
    std::vector<Stand> stand;
    std::vector<Line> before;
    std::unique_ptr<ZSTD_DCtx, size_t (*)(ZSTD_DCtx*)> z{ZSTD_createDCtx(), ZSTD_freeDCtx};
};

// ---------------------------------------------------------------- files

// A file is a row of parts: four letters, the number of bytes that follow, and these, of which the first four are the CRC-32 of the others. LUXP comes first and says in words what the file holds (JSON),
// LUXB is a block, LUXI the index: the number of blocks, then for each its place in the file (8 bytes), rows and families. LUXE, always the last 20 bytes, holds the index's place
class Writer {
public:
    Writer(const std::string& path, const std::string& text) : f(std::fopen(path.c_str(), "wb"))
    {
        if (!f)
            throw std::runtime_error("luxpack: cannot write " + path);
        put("LUXP", summed(text));
    }
    ~Writer()
    {
        if (f)
            std::fclose(f);
    }
    Writer(const Writer&) = delete;
    Writer& operator=(const Writer&) = delete;

    void add(const Pack& k, int effort = 19)
    {
        for (size_t f0 = 0, node = 0, row = 0, level = 0; f0 < k.families.size();) {
            const std::string body = make_block(k, f0, node, row, level, effort);
            u32 v[4];
            std::memcpy(v, body.data(), 16);
            index.append(reinterpret_cast<const char*>(&at), 8);
            index.append(reinterpret_cast<const char*>(v + 2), 8);
            ++blocks;
            rows += v[2];
            put("LUXB", body);
        }
    }

    // The file is whole once this has returned
    void close()
    {
        const u64 place = at;
        put("LUXI", summed(std::string(reinterpret_cast<const char*>(&blocks), 4) + index));
        put("LUXE", summed(std::string(reinterpret_cast<const char*>(&place), 8)));
        std::FILE* const g = std::exchange(f, nullptr);
        if (std::fclose(g))
            throw std::runtime_error("luxpack: the disk is full");
    }

    u64 rows = 0, at = 0;
    u32 blocks = 0;

private:
    static std::string summed(const std::string& s)
    {
        const u32 sum = crc32(s.data(), s.size());
        return std::string(reinterpret_cast<const char*>(&sum), 4) + s;
    }
    void put(const char* name, const std::string& body)
    {
        const u32 n = u32(body.size());
        if (std::fwrite(name, 1, 4, f) != 4 || std::fwrite(&n, 1, 4, f) != 4 || std::fwrite(body.data(), 1, n, f) != n)
            throw std::runtime_error("luxpack: the disk is full");
        at += 8 + u64(n);
    }
    std::FILE* f;
    std::string index;
};

class File {
public:
    struct Place {
        u64 at;
        u32 rows, families;
    };
    std::string text;
    std::vector<Place> blocks;

    explicit File(const std::string& path) : f(std::fopen(path.c_str(), "rb"))
    {
        if (!f)
            throw std::runtime_error("luxpack: cannot read " + path);
        text = part(0, "LUXP");
        std::fseek(f, -20, SEEK_END);
        const u64 end = u64(std::ftell(f));
        u64 place;
        std::memcpy(&place, part(end, "LUXE").data(), 8);
        const std::string s = part(place, "LUXI");
        u32 n;
        std::memcpy(&n, s.data(), 4);
        if (s.size() != 4 + 16 * size_t(n))
            throw std::runtime_error("luxpack: an index of the wrong size");
        blocks.resize(n);
        std::memcpy(blocks.data(), s.data() + 4, 16 * size_t(n));
    }
    ~File() { std::fclose(f); }
    File(const File&) = delete;
    File& operator=(const File&) = delete;

    void load(size_t i, Block& b, unsigned want = WANT_ALL)
    {
        const std::string s = part(blocks.at(i).at, "LUXB", false);
        b.open(reinterpret_cast<const u8*>(s.data()), s.size(), want);
    }

private:
    std::string part(u64 at, const char* name, bool check = true)   // a block looks after its sum itself
    {
        char head[8];
        u32 n;
        std::string s;
        if (std::fseek(f, long(at), SEEK_SET) || std::fread(head, 1, 8, f) != 8 || std::memcmp(head, name, 4))
            throw std::runtime_error(std::string("luxpack: no ") + name + " where it should be");
        std::memcpy(&n, head + 4, 4);
        s.resize(n);
        if (n < 4 || std::fread(s.data(), 1, n, f) != n)
            throw std::runtime_error("luxpack: a file that ends too early");
        if (!check)
            return s;
        u32 sum;
        std::memcpy(&sum, s.data(), 4);
        if (crc32(s.data() + 4, n - 4) != sum)
            throw std::runtime_error("luxpack: a wrong byte");
        return s.substr(4);
    }
    std::FILE* f;
};

}   // namespace luxpack
