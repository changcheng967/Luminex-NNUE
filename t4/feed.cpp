// The data feeder of the T4's trainer: from the binpacks on Hugging Face to records of 32 bytes in the trainer's memory, on threads of
// its own that know nothing of Python. feed.py builds this file, starts it and says what comes out of it.
//
// The way of a position:
//   fetch    a few connections read stretches of the files, 32 MB each and in random order over all of them, by HTTP range requests.
//            A binpack is a row of independent chunks of about 1 MB. A stretch is cut into its chunks and these go into the window
//            A luxpack file, our own format, is a row of independent blocks as well, and a block is a chunk here
//   window   a file on the local disk that holds some GB of every source at any time. A new chunk takes the place of one that was read
//            most often, so the window goes through all files while the machine is there
//   decode   threads take chunks out of the window at random, follow the games through, keep what the table of chances lets stay and
//            put the records of a chunk into random order. A chunk is read again, with new draws, when nothing new has come meanwhile
//   deal     feed_fill() deals the caller's records from 64 chunks at once
//
// The binpack format is Tomasz Sobczyk's. Its reader in nnue-pytorch (data_loader/cpp/lib) is the reference for what a chunk says, and
// trainer/binpack2lcr.cpp for what a record is. feed_test.py compares this decoder with both. It is written anew for speed: a game is
// followed in bitboards that stay in registers, all men but the pawns share one path without a branch on their type, and the codes of a
// position's men are gathered with PEXT and PDEP instead of one by one. Known ideas in it, all described in the Chess Programming Wiki: reach
// along rays cut at the first man (classical approach) and a board in four bit planes (quad bitboards).
//
// Build: g++ -O3 -march=native -std=c++20 -shared -fPIC -pthread feed.cpp -o libfeed.so -lcurl -lzstd
#include <curl/curl.h>
#include <fcntl.h>
#include <immintrin.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <functional>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "../luxpack/luxpack.h"

#if !defined(__AVX2__) || !defined(__BMI2__) || !defined(__LZCNT__)
#error "feed.cpp needs a processor with AVX2 and BMI2, and -march=native"
#endif

namespace {

using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using i64 = std::int64_t;
typedef u64 v4 __attribute__((vector_size(32), may_alias));                // four bitboards
typedef u64 v4u __attribute__((vector_size(32), aligned(8), may_alias));   // the same at any address

#define FN static inline __attribute__((always_inline))

// ---------------------------------------------------------------- the decoder: bits and tables

constexpr u64 FILE_A = 0x0101010101010101, FILE_H = FILE_A << 7, RANK = 0xFF, NIBBLES = 0x1111111111111111;
constexpr u64 GOLD = 0x9E3779B97F4A7C15;   // the step of the splitmix64 generator (Steele, Lea and Flood 2014)
constexpr int SKIP = 32002;                // the score of a position that its maker marks as one to leave out
constexpr unsigned ALONE = 8000;           // plies from here on mark positions that have no game and no result: 9999 one from inside a search or off a game, 8000 and 8001 one of a group,
                                           // 9998 and 8100 to 8163 those that our own score.py has made
constexpr unsigned SOUGHT = 9999;          // the move of such a row is the best one that a search has found

// xushawn's sf-searchtree-moveidx writes the ply 9000 and more by the move that led to a position: eight times its place among the parent's moves (0 the root, 1 the first move, 2 the second and
// third, 3 the fourth to eighth, 4 later ones, 5 a null move, 6 ProbCut's) and 1 for a capture. Of these only the ones after a move that hardly was the best one are read: from the fourth
// move on, and captures that came second or third. There our networks are furthest from Leela
constexpr unsigned PLACED = 9000;
constexpr bool unwanted(unsigned ply)
{
    const unsigned place = (ply - PLACED) >> 3;
    return ply - PLACED < 64 && !(place == 3 || place == 4 || (place == 2 && (ply & 1)));
}

enum : unsigned { PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING, NOBODY = 7, BLACK = 8 };   // a man is a type, and 8 for Black
enum : unsigned { PLAIN, TWICE, PASSANT, CASTLE };                                    // a move, a pawn's double step, a capture en passant, castling

FN u64 be64(const u8* p) { u64 x; std::memcpy(&x, p, 8); return __builtin_bswap64(x); }
FN u64 le64(const u8* p) { u64 x; std::memcpy(&x, p, 8); return x; }
FN unsigned be16(const u8* p) { return unsigned(p[0]) << 8 | p[1]; }
FN unsigned count(u64 x) { return unsigned(__builtin_popcountll(x)); }
FN unsigned first(u64 x) { return unsigned(_tzcnt_u64(x)); }              // 64 for an empty set
FN unsigned width(unsigned n) { return 32 - _lzcnt_u32(n - 1); }          // the bits that tell n things apart
FN int unzip(unsigned v) { return int(v >> 1) ^ -int(v & 1); }            // 0, 1, 2, 3, 4 stand for 0, -1, 1, -2, 2
FN v4 four(u64 x) { return v4{x, x, x, x}; }

FN u64 mix(u64 z)
{
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EB;
    return z ^ (z >> 31);
}

struct Moves {
    u64 straight, slant, leap;   // which of the three ways a type moves, all bits or none
};

struct Tables {
    alignas(64) u64 ray[65][8] = {};     // the squares from here to the edge: north, east, north east, north west, south, west, south west, south east
    u64 leap[2][65] = {};                // the squares that a knight and a king reach
    u64 pawn[2][65] = {};                // the squares that a black and a white pawn attack
    alignas(32) u64 plane[16][4] = {};   // a man's four bits, each spread over a whole bitboard
    Moves moves[8] = {};
};

constexpr Tables make_tables()
{
    constexpr int DX[8] = {0, 1, 1, -1, 0, -1, -1, 1}, DY[8] = {1, 0, 1, 1, -1, 0, -1, -1};
    constexpr int NX[8] = {1, 2, 2, 1, -1, -2, -2, -1}, NY[8] = {2, 1, -1, -2, -2, -1, 1, 2};
    Tables t;
    const auto bit = [](int x, int y) { return x < 0 || x > 7 || y < 0 || y > 7 ? 0 : 1ull << (8 * y + x); };
    for (int s = 0; s < 64; ++s) {   // row 64 stays empty, it stands for broken data
        const int x = s & 7, y = s >> 3;
        for (int d = 0; d < 8; ++d) {
            for (int k = 1; k < 8; ++k)
                t.ray[s][d] |= bit(x + k * DX[d], y + k * DY[d]);
            t.leap[0][s] |= bit(x + NX[d], y + NY[d]);
            t.leap[1][s] |= bit(x + DX[d], y + DY[d]);
        }
        t.pawn[0][s] = bit(x - 1, y - 1) | bit(x + 1, y - 1);
        t.pawn[1][s] = bit(x - 1, y + 1) | bit(x + 1, y + 1);
    }
    for (int m = 0; m < 16; ++m)
        for (int k = 0; k < 4; ++k)
            t.plane[m][k] = m >> k & 1 ? ~0ull : 0;
    t.moves[KNIGHT].leap = t.moves[KING].leap = ~0ull;
    t.moves[BISHOP].slant = t.moves[QUEEN].slant = ~0ull;
    t.moves[ROOK].straight = t.moves[QUEEN].straight = ~0ull;
    return t;
}

constexpr Tables TAB = make_tables();

FN v4 planes_of(unsigned man) { return *reinterpret_cast<const v4*>(TAB.plane[man]); }

// The squares of a ray up to its first man, him included, for rays to higher squares and to lower ones
FN u64 up(u64 ray, u64 all) { return ray & _blsmsk_u64(ray & all); }
FN u64 down(u64 ray, u64 all) { return ray & u64(i64(1ull << 63) >> _lzcnt_u64((ray & all) | 1)); }

// The first man of a ray alone, or nobody
FN u64 lowest(u64 x) { return x & -x; }
FN u64 highest(u64 x) { return x & (1ull << 63 >> (_lzcnt_u64(x) & 63)); }

// The squares that a man of this type reaches from square s, his own side's men among them
FN u64 reach(unsigned s, unsigned type, u64 all)
{
    const u64* r = TAB.ray[s];
    const Moves& m = TAB.moves[type];
    const u64 straight = up(r[0], all) | up(r[1], all) | down(r[4], all) | down(r[5], all);
    const u64 slant = up(r[2], all) | up(r[3], all) | down(r[6], all) | down(r[7], all);
    return (straight & m.straight) | (slant & m.slant) | (TAB.leap[type >> 2][s] & m.leap);
}

// Those of the men `straight` (rooks, queens) and `slant` (bishops, queens) that look at square s along a free line
FN u64 seen(unsigned s, u64 all, u64 straight, u64 slant)
{
    const u64* r = TAB.ray[s];
    return ((lowest(r[0] & all) | lowest(r[1] & all) | highest(r[4] & all) | highest(r[5] & all)) & straight)
         | ((lowest(r[2] & all) | lowest(r[3] & all) | highest(r[6] & all) | highest(r[7] & all)) & slant);
}

// Whether the side to move is in check. t0, t1 and t2 are the bits of the men's types by square
FN bool in_check(u64 all, u64 t0, u64 t1, u64 t2, u64 black, bool white)
{
    const u64 foe = white ? black : all & ~black, line = foe & t2 & ~t0;
    const unsigned s = first(all & ~foe & t0 & t2);
    return (seen(s, all, line | (foe & t0 & t1), line | (foe & t1 & ~t0)) | (TAB.leap[0][s] & foe & t0 & ~(t1 | t2))
            | (TAB.pawn[white][s] & foe & ~(t0 | t1 | t2))) != 0;
}

// ---------------------------------------------------------------- the decoder: records

struct Rec {
    u64 w[4];   // the men's squares, 32 codes of four bits in the squares' order, then label, flags, number of men and weight
};
static_assert(sizeof(Rec) == 32);

struct Block {   // the records of one chunk
    Rec* rec = nullptr;
    u64 n = 0, room = 0, at = 0;
    Block() = default;
    Block(const Block&) = delete;
    Block& operator=(const Block&) = delete;
    ~Block() { std::free(rec); }
    void grow(u64 need)
    {
        if (need <= room)
            return;
        const u64 r = (std::max(need, room + room / 4 + 4096) + 1) & ~1ull;
        auto* q = static_cast<Rec*>(std::aligned_alloc(64, r * sizeof(Rec)));
        if (!q)
            throw std::bad_alloc();
        if (n)
            std::memcpy(q, rec, n * sizeof(Rec));
        std::free(rec);
        rec = q;
        room = r;
    }
};

struct Chances {   // which positions stay: by the size of the label and the number of men
    u8 label[1501] = {};   // the first cell of the label's band
    u8 men[64] = {};       // added to it
    u32 chance[128] = {};  // of 2 to the 32
    u32 weight[128] = {};  // 1 over the chance, a float's bits
};

struct Snap {   // a position that waits to become a record
    v4u planes;
    u64 all;
    u64 tail;   // the record's bytes 24 to 27, then its cell of the table, then whether the move takes a man, whether it is a position behind an answer and, for the checks, whether the move gives check
};
constexpr int BATCH = 256;

struct Reader {   // what a thread needs to read chunks
    const Chances* odds = nullptr;
    u64 state = 0;           // of the generator that lets positions stay, one step a position as in the former trainer's thin.cpp
    u64 dice = 1;            // of the one that shuffles
    unsigned split = 0;      // positions of fewer men go into the second block
    int answers = 0;         // 1: or the positions behind the best answers to those read, see answer(). 2: or those behind the move that Leela likes most, out of luxpack files alone
    const std::int16_t* label = nullptr;   // centipawns by a luxpack file's value step
    bool ordered = false;    // for the checks: as they come, not shuffled
    int loud = 0;            // 1: only the positions in which the side to move can win something at once, whatever Leela plays there, 2: those of them where her move takes nothing. 0: all in which it does not
    bool calm = false;       // positions whose move gives check stay out as well. They are one in ten and make a quarter of the gradient's noise
    Block* into[2] = {};     // null when they are not wanted
    u64 raw = 0, marked = 0, kept = 0;
    u8 at[72];               // the man on a square, right where one stands
    Snap snap[BATCH + 8];
    std::unique_ptr<luxpack::Block> lux;   // made for the first block of that kind
    Reader() { std::memset(at, NOBODY, sizeof at); }
};

static bool wins_something(v4 planes, u64 all, bool white);   // see pending()

// Turns the waiting positions into records. Those in check stay out, unless every position is asked for
template <bool Every> static __attribute__((noinline)) void settle(Reader& R, const Snap* end)
{
    for (Block* b : R.into)
        if (b)
            b->grow(b->n + u64(end - R.snap));
    for (const Snap* s = R.snap; s != end; ++s) {
        const u64 all = s->all, t0 = s->planes[0], t1 = s->planes[1], t2 = s->planes[2], black = s->planes[3];
        u64 tail = s->tail;
        const bool check = in_check(all, t0, t1, t2, black, tail >> 16 & 1);
        if constexpr (Every)
            tail |= check ? 1ull << 18 : tail >> 40 & 1 ? 1ull << 17 : (tail >> 42 & 1) * (3ull << 17);
        else if (check || (R.loud && !wins_something(s->planes, all, tail >> 16 & 1)))
            continue;
        const bool answered = tail >> 41 & 1;
        R.kept += !answered;
        Block* b = R.into[(tail >> 24 & 255) < R.split || answered];
        if (!b)
            continue;
        // a record's code is the type, and 6 more for Black: the sum in four bit planes, a bit for every man
        const u64 a = _pext_u64(t0, all), p = _pext_u64(t1, all), q = _pext_u64(t2, all), c = _pext_u64(black, all);
        const u64 one = p ^ c, two = q ^ c ^ (p & c), three = c & (p | q);
        Rec r;
        r.w[0] = all;
        r.w[1] = _pdep_u64(a, NIBBLES) | _pdep_u64(one, NIBBLES << 1) | _pdep_u64(two, NIBBLES << 2) | _pdep_u64(three, NIBBLES << 3);
        r.w[2] = _pdep_u64(a >> 16, NIBBLES) | _pdep_u64(one >> 16, NIBBLES << 1) | _pdep_u64(two >> 16, NIBBLES << 2) | _pdep_u64(three >> 16, NIBBLES << 3);
        r.w[3] = u32(tail) | u64(R.odds->weight[tail >> 32 & 127]) << 32;
        const u64 i = b->n++;
        u64 j = i;
        if (!R.ordered) {   // Fisher and Yates' shuffle, going along: the new record changes places with one of those before it, or with none
            R.dice = R.dice * 0x5851F42D4C957F2D + 0x14057B7EF767814F;   // Knuth's generator for MMIX, the upper half is used
            j = (R.dice >> 32) * (i + 1) >> 32;
            b->rec[i] = b->rec[j];
        }
        b->rec[j] = r;
    }
}

struct Game {
    u64 us, them;         // men of the side to move and of the other side
    u64 still;            // squares of kings and rooks that may still castle
    u64 step;             // the square on which a pawn can be taken en passant
    u64 from, to;         // the move, castling written as the king's way onto his own rook
    unsigned man, kind;   // who arrives, and what kind of move it is
    int score;            // for the side to move
    u64 bit;              // how much of the moves' text is read
    v4 planes;            // type bits 0, 1 and 2 and Black, by square
};

// Puts a position down. It counts from the next one on if it stays, else that one is written over it
template <bool Every> FN Snap* enter(const Chances& c, Snap* out, u64& state, u64& marked, const Game& g, unsigned flags, bool loud = false)
{
    const u64 all = g.us | g.them;
    const bool skip = g.score == SKIP, takes = (g.to & g.them) != 0;
    const unsigned men = count(all), cell = c.label[std::min(std::abs(g.score), 1500)] + c.men[men & 63];
    marked += skip;
    state += GOLD & -u64(!skip);
    out->planes = g.planes;
    out->all = all;
    out->tail = (u32(u16(g.score)) | flags << 16 | men << 24) | u64(cell) << 32 | u64(takes) << 40;
    if constexpr (Every)
        return out + !skip;
    return out + (!skip & (!takes | loud) & (u32(mix(state) >> 32) < c.chance[cell]));
}

// The square behind a pawn that has just made a double step, if one of the pawns beside it can take there without opening a line onto
// its own king. The number of a pawn's moves hangs on it, and so does the length of what follows in the text
static __attribute__((noinline)) u64 passant(v4 planes, u64 us, u64 them, u64 behind, u64 pawn, u64 beside)
{
    const u64 t0 = planes[0], t1 = planes[1], t2 = planes[2], line = them & t2 & ~t0;
    const unsigned king = first(us & t0 & t2);
    for (beside &= ~(t0 | t1 | t2); beside; beside &= beside - 1) {
        const u64 all = ((us | them) ^ (beside & -beside) ^ pawn) | behind;
        if (!seen(king, all, line | (them & t0 & t1), line | (them & t1 & ~t0)))
            return behind;
    }
    return 0;
}

// Makes the move of White or Black, after which the other side is to move
template <bool White> FN void make(Game& g, u8* at)
{
    const u64 both = g.from | g.to;
    u64 gone = both, mine = g.us ^ both, theirs = g.them & ~g.to;
    v4 come = four(g.to) & planes_of(g.man);
    at[first(g.to)] = u8(g.man);
    g.still &= ~both;
    if (g.kind >= PASSANT) [[unlikely]] {
        if (g.kind == PASSANT) {
            const u64 pawn = White ? g.to >> 8 : g.to << 8;
            gone |= pawn;
            theirs &= ~pawn;
        } else {
            const bool east = g.to > g.from;
            const u64 king = east ? g.from << 2 : g.from >> 2, rook = east ? g.from << 1 : g.from >> 1;
            constexpr unsigned side = White ? 0 : BLACK;
            mine ^= king | rook;
            come = (four(king) & planes_of(KING | side)) | (four(rook) & planes_of(ROOK | side));
            at[first(king)] = KING | side;
            at[first(rook)] = ROOK | side;
        }
    }
    g.planes = (g.planes & ~four(gone)) | come;
    g.us = theirs;
    g.them = mine;
    g.step = 0;
    if (g.kind == TWICE) [[unlikely]] {
        const u64 beside = ((g.to & ~FILE_A) >> 1 | (g.to & ~FILE_H) << 1) & g.us;
        if (beside)
            g.step = passant(g.planes, g.us, g.them, White ? g.to >> 8 : g.to << 8, g.to, beside);
    }
}

// Reads the next move of the side to move and the score of its position. The text gives the man's number among his side's men, the
// number of his target among those he has, and the difference to the last score, each in as few bits as it takes. False: these are no moves
template <bool White> FN bool next(Game& g, const u8* at, const u8* text)
{
    constexpr u64 CORNER = White ? 1 : 1ull << 56;   // the queen's rook's square, the king and the other rook stand 4 and 7 squares east of it
    const u64 all = g.us | g.them;
    u64 w = be64(text + (g.bit >> 3)) << (g.bit & 7);   // at least 57 bits of the text, 29 are the most that a move and its score take
    const unsigned a = width(count(g.us));
    const u64 from = _pdep_u64(1ull << (w >> 1 >> (63 - a)), g.us);
    const unsigned s = first(from);
    unsigned man = at[s], kind = PLAIN, b;
    u64 to;
    w <<= a;
    if ((man & 7) == PAWN) {
        const u64 push = (White ? from << 8 : from >> 8) & ~all;
        const u64 twice = (White ? (push & RANK << 16) << 8 : (push & RANK << 40) >> 8) & ~all;
        const u64 goal = (TAB.pawn[White][s] & (g.them | g.step)) | push | twice;
        if (from & (White ? RANK << 48 : RANK << 8)) [[unlikely]] {   // each target four times, for knight, bishop, rook and queen
            b = width(4 * count(goal));
            const unsigned id = unsigned(w >> 1 >> (63 - b));
            to = _pdep_u64(1ull << (id >> 2 & 63), goal);
            man = (man & BLACK) | (KNIGHT + (id & 3));
        } else {
            b = width(count(goal));
            to = _pdep_u64(1ull << (w >> 1 >> (63 - b) & 63), goal);
            kind = unsigned(to == twice) * TWICE + unsigned(to == g.step) * PASSANT;
        }
        if (!to) [[unlikely]]
            return false;
    } else {
        const u64 goal = reach(s, man & 7, all) & ~g.us;
        const unsigned n = count(goal);
        unsigned rooks = 0;   // castling comes after the king's other moves, to the queen's side first
        if ((man & 7) == KING && (g.still & CORNER << 4)) [[unlikely]]
            rooks = count(g.still & (CORNER | CORNER << 7));
        b = width(n + rooks);
        const unsigned id = unsigned(w >> 1 >> (63 - b));
        to = _pdep_u64(1ull << (id & 63), goal);
        if (!to) [[unlikely]] {
            if (id < n || id - n >= rooks)
                return false;
            to = id == n && (g.still & CORNER) ? CORNER : CORNER << 7;
            kind = CASTLE;
        }
    }
    w <<= b;
    // the difference comes in parts of five bits, a bit that says whether another one follows and four of the number, the lowest first
    const unsigned more = unsigned(_lzcnt_u64(~w & 0x8421000000000000));   // 5 for every part that has one after it
    unsigned v = unsigned(_pext_u64(w, 0x7BDEF00000000000));
    v = (v >> 8 & 0x00FF) | (v << 8 & 0xFF00);
    v = (v >> 4 & 0x0F0F) | (v << 4 & 0xF0F0);
    v = _bzhi_u32(v, 4 + (more * 13 >> 4));
    g.score = std::int16_t(unzip(v) - g.score);
    g.bit += a + b + more + 5;
    g.from = from;
    g.to = to;
    g.man = man;
    g.kind = kind;
    return true;
}

// Whether White or Black, who is to move, has been put in check
template <bool White> FN bool checked(const Game& g)
{
    return in_check(g.us | g.them, g.planes[0], g.planes[1], g.planes[2], g.planes[3], White);
}

// Whether the move of White or Black, who is to move, gives check
template <bool White> FN bool gives_check(Game g, u8* at)
{
    make<White>(g, at);
    return checked<!White>(g);
}

// The last position's move gives check, so it goes again, or gets a mark where every position is asked for
template <bool Every> FN Snap* noisy(Snap* out)
{
    if constexpr (!Every)
        return out - 1;
    out[-1].tail |= 1ull << 42;
    return out;
}

// Follows a game from its first position, where White or Black is to move and which stays or not. flags are those of this side's positions, reply the other's.
// Gives the end of the moves' text, or null when it holds none
template <bool White, bool Every>
static __attribute__((noinline)) const u8* follow(Reader& R, Snap*& last, bool stays, Game g, const u8* text, const u8* end, unsigned plies, unsigned flags, unsigned reply)
{
    const Chances& odds = *R.odds;
    const bool loud = R.loud == 1, calm = R.calm;
    u8* const at = R.at;
    Snap* out = last;
    u64 state = R.state, marked = 0;
    for (;;) {
        make<White>(g, at);
        if (!next<!White>(g, at, text)) [[unlikely]]
            return nullptr;
        if (calm && stays && checked<!White>(g))
            out = noisy<Every>(out);
        Snap* was = out;
        out = enter<Every>(odds, out, state, marked, g, reply, loud);
        stays = out != was;
        if (!--plies) {
            if (calm && stays && gives_check<!White>(g, at))
                out = noisy<Every>(out);
            break;
        }
        make<!White>(g, at);
        if (!next<White>(g, at, text)) [[unlikely]]
            return nullptr;
        if (calm && stays && checked<White>(g))
            out = noisy<Every>(out);
        was = out;
        out = enter<Every>(odds, out, state, marked, g, flags, loud);
        stays = out != was;
        if (!--plies) {
            if (calm && stays && gives_check<White>(g, at))
                out = noisy<Every>(out);
            break;
        }
        if (text + (g.bit >> 3) > end) [[unlikely]]
            return nullptr;
        if (out - R.snap >= BATCH) [[unlikely]] {
            const bool waits = calm && stays;   // the last one's move has not been made yet
            settle<Every>(R, out - waits);
            if (waits)
                R.snap[0] = out[-1];
            out = R.snap + waits;
        }
    }
    last = out;
    R.state = state;
    R.marked += marked;
    text += (g.bit + 7) >> 3;
    return text > end ? nullptr : text;
}

// Whether the side to move, White or Black, can take a man for nothing or for one that is worth less than he is, or can promote a pawn
template <bool White> static bool pending(const Game& g)
{
    constexpr unsigned WORTH[8] = {1, 3, 3, 5, 9, 100, 0, 0};
    const u64 all = g.us | g.them, t0 = g.planes[0], t1 = g.planes[1], t2 = g.planes[2];
    const u64 pawns = ~(t0 | t1 | t2) & all, knights = t0 & ~(t1 | t2), bishops = t1 & ~(t0 | t2), rooks = t0 & t1, queens = t2 & ~t0, kings = t0 & t2;
    const u64 last = pawns & g.us & (White ? RANK << 48 : RANK << 8);
    const u64 push = White ? last << 8 : last >> 8, take = White ? (last & ~FILE_A) << 7 | (last & ~FILE_H) << 9 : (last & ~FILE_A) >> 9 | (last & ~FILE_H) >> 7;
    if ((push & ~all) | (take & g.them))
        return true;
    for (u64 b = g.them & ~kings; b; b &= b - 1) {
        const unsigned s = first(b), victim = unsigned(t0 >> s & 1) | unsigned(t1 >> s & 1) << 1 | unsigned(t2 >> s & 1) << 2;
        const u64 by = seen(s, all, rooks | queens, bishops | queens) | (TAB.leap[0][s] & knights) | (TAB.leap[1][s] & kings)
                     | (pawns & ((TAB.pawn[!White][s] & g.us) | (TAB.pawn[White][s] & g.them)));   // White's pawns stand where a black one on s would take
        const u64 mine = by & g.us;
        if (!mine)
            continue;
        const unsigned least = mine & pawns ? PAWN : mine & knights ? KNIGHT : mine & bishops ? BISHOP : mine & rooks ? ROOK : mine & queens ? QUEEN : KING;
        if (!(by & g.them) || WORTH[least] < WORTH[victim])
            return true;
    }
    return false;
}

static bool wins_something(v4 planes, u64 all, bool white)
{
    Game g{};
    const u64 black = planes[3];
    g.planes = planes;
    g.us = white ? all & ~black : black;
    g.them = all ^ g.us;
    return white ? pending<true>(g) : pending<false>(g);
}

// The other side of a mistake. A position one random move off a game comes with the best answer to that move, and this is the position behind the answer, from the side that made the
// mistake. A best answer keeps the value, so the label is known: the one before it with the sign turned (a backup of one ply, Samuel 1959). Like all others it has to be quiet
template <bool White, bool Every> static __attribute__((noinline)) Snap* answer(Reader& R, Snap* out, Game g)
{
    if (g.score == SKIP)
        return out;
    make<White>(g, R.at);
    if (pending<!White>(g))
        return out;
    g.score = -g.score;
    g.to = 0;
    Snap* const next = enter<Every>(*R.odds, out, R.state, R.marked, g, !White);
    if (next != out)
        out->tail |= 1ull << 41;
    return next;
}

// Reads a chunk: positions of 32 bytes, each followed by the number of moves that go on from it and by these moves. The 40 bytes after
// its end must be readable. False: the data are broken
template <bool Every> static bool read_chunk(Reader& R, const u8* p, const u8* end)
{
    Snap* out = R.snap;
    while (end - p >= 34) {
        const u64 all = be64(p), low = le64(p + 8), high = le64(p + 16);
        if (count(all) - 2 > 30)
            return false;
        u64 b[4];   // the men's codes bit by bit. A code is twice the type, and 1 for Black
        for (int k = 0; k < 4; ++k)
            b[k] = _pdep_u64(_pext_u64(low, NIBBLES << k) | _pext_u64(high, NIBBLES << k) << 16, all);
        // but 12 is a pawn after its double step, 13 and 14 are rooks of White and Black that may castle, 15 is Black's king with Black to move
        const u64 more = b[3] & b[2], rook_w = more & ~b[1] & b[0], rook_b = more & b[1] & ~b[0], king_b = more & b[1] & b[0];
        const u64 t0 = b[1] | (more & b[0]), t1 = (b[2] & ~more) | rook_w | rook_b, t2 = (b[3] & ~more) | king_b;
        const u64 black = (b[0] & ~more) | (more & b[1]) | (more & ~b[1] & ~b[0] & ~(RANK << 24));
        const unsigned move = be16(p + 24), about = be16(p + 28), plies = be16(p + 32), white = !king_b;
        if (!Every && unwanted(about & 0x3FFF)) {
            ++R.raw;
            ++R.marked;
            p += 34;
            continue;
        }
        const int won = unzip(about >> 14);   // the game's result for the side to move
        const unsigned result = won > 0 ? 2 : won < 0 ? 0 : 1;
        Game g;
        g.us = white ? all & ~black : black;
        g.them = all ^ g.us;
        g.still = rook_w | rook_b | (rook_w ? 1ull << 4 : 0) | (rook_b ? 1ull << 60 : 0);
        g.step = g.bit = 0;
        g.from = 1ull << (move >> 8 & 63);
        g.to = move ? 1ull << (move >> 2 & 63) : 0;
        g.score = unzip(be16(p + 26));
        g.planes = v4{t0, t1, t2, black};
        Snap* const was = out;
        out = enter<Every>(*R.odds, out, R.state, R.marked, g, (about & 0x3FFF) >= ALONE ? white : white | 8 | result << 4, R.loud == 1);
        const bool stays = out != was, best = (about & 0x3FFF) == SOUGHT, alone = !plies && R.calm && stays && g.to && (best || (about & 0x3FFF) < ALONE);
        R.raw += 1 + plies;
        p += 34;
        if (plies || (R.answers == 1 && best) || alone) {
            for (u64 m = all; m; m &= m - 1) {
                const unsigned s = first(m);
                R.at[s] = u8((t0 >> s & 1) | (t1 >> s & 1) << 1 | (t2 >> s & 1) << 2 | (black >> s & 1) << 3);
            }
            g.man = R.at[first(g.from)];
            g.kind = PLAIN;
            if (move >> 14 == 1)
                g.man = (g.man & BLACK) | (KNIGHT + (move & 3));
            else if (move >> 14 == 2)
                g.kind = CASTLE;
            else if (move >> 14 == 3)
                g.kind = PASSANT;
            else if ((g.man & 7) == PAWN && (g.from << 16 == g.to || g.to << 16 == g.from))
                g.kind = TWICE;
            const unsigned flags = white | 8 | result << 4, reply = !white | 8 | (2 - result) << 4;
            if (!g.to)
                return false;
            if (alone && (white ? gives_check<true>(g, R.at) : gives_check<false>(g, R.at)))
                out = noisy<Every>(out);
            else if (plies)
                p = white ? follow<true, Every>(R, out, stays, g, p, end, plies, flags, reply) : follow<false, Every>(R, out, stays, g, p, end, plies, flags, reply);
            else if (R.answers == 1 && best)
                out = white ? answer<true, Every>(R, out, g) : answer<false, Every>(R, out, g);
            if (!p)
                return false;
        }
        if (out - R.snap >= BATCH) {
            settle<Every>(R, out);
            out = R.snap;
        }
    }
    settle<Every>(R, out);
    return true;
}

// Centipawns by the step of a luxpack file's value. lift: what an even position's value gets on top, from -1 to 1, a decided one less and a won or lost one nothing
using Labels = std::array<std::int16_t, 1024>;
Labels labels(double lift)
{
    Labels t{};
    for (int a = 0; a < 1024; ++a) {
        const double said = luxpack::value_of(a), q = said + lift * (1 - said * said);
        t[size_t(a)] = std::int16_t(std::clamp(std::lround(660.6 * q / (1 - 0.9751875 * std::pow(q, 10))), -30000L, 30000L));
    }
    return t;
}

// The same for a block of a luxpack file. A row's place in its game says nothing here. With `answers` come the positions behind the best moves that a search has found, as in answer(), or behind
// those that Leela likes most: her look at a position is then worth a second row
template <bool Every> static bool read_lux(Reader& R, const u8* p, u32 n)
{
    static const Labels plain = labels(0);
    const std::int16_t* const label = R.label ? R.label : plain.data();
    Snap* out = R.snap;
    const auto put = [&](v4 planes, u64 all, bool black, int score, bool takes, bool answered) {
        Game g{};
        g.planes = planes;
        g.us = black ? planes[3] : all & ~planes[3];
        g.them = all ^ g.us;
        g.to = takes ? g.them : 0;   // enter() asks no more of a move
        g.score = score;
        Snap* const next = enter<Every>(*R.odds, out, R.state, R.marked, g, !black, R.loud == 1);
        if (next != out && answered)
            out->tail |= 1ull << 41;
        out = next;
        if (out - R.snap >= BATCH) {
            settle<Every>(R, out);
            out = R.snap;
        }
    };
    try {
        if (!R.lux)
            R.lux = std::make_unique<luxpack::Block>();
        luxpack::Block& b = *R.lux;
        if (!R.answers) {
            b.open(p, n, luxpack::WANT_FLAGS);
            b.quick([&](luxpack::v4 planes, u64 all, bool black, int a, unsigned said) { put(v4(planes), all, black, label[size_t(a)], said & luxpack::LOUD, false); });
        } else {
            luxpack::Pack k;
            std::vector<luxpack::Position> at;
            b.open(p, n);
            b.whole(k, &at);
            for (size_t i = 0; i < at.size(); ++i) {
                const luxpack::Said& s = k.said[i];
                const luxpack::Position& q = at[i];
                const int score = label[s.won], behind = -plain[s.won];   // what is lifted is the position before the move, not the one behind it
                const u8 made = R.answers == 2 ? s.best : s.found;
                const luxpack::Move m = made == 255 ? luxpack::Move{} : luxpack::Legal(luxpack::turned(q)).pick(made);
                const u64 to = made == 255 ? 0 : 1ull << (m.to ^ (q.black ? 56 : 0));
                const bool takes = made == 255 || R.answers == 2 ? s.flags & luxpack::LOUD : m.kind != luxpack::CASTLE && (to & q.all);   // a binpack has the found move in the row, too
                put(v4(q.planes), q.all, q.black, score, takes, false);
                if (made == 255)
                    continue;
                luxpack::Line l;
                l.begin(q);
                l.make({u8(m.from ^ (q.black ? 56 : 0)), u8(m.to ^ (q.black ? 56 : 0)), m.kind});
                if (!wins_something(v4(l.p.planes), l.p.all, !l.p.black))
                    put(v4(l.p.planes), l.p.all, l.p.black, behind, false, true);
            }
        }
        R.raw += b.rows;
    } catch (const std::exception&) {
        return false;
    }
    settle<Every>(R, out);
    return true;
}

// ---------------------------------------------------------------- the files on Hugging Face

constexpr u32 ROOM = (1 << 20) + (1 << 16);   // the largest chunk: 1 MiB and what a game more takes
constexpr int TRIES = 8;                      // for a stretch, with pauses of 1, 2, 4 seconds and so on up to a minute

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

std::mutex error_turn;
std::string error_text;

void set_error(const std::string& s)
{
    std::lock_guard<std::mutex> one(error_turn);
    error_text = s;
}

__attribute__((format(printf, 1, 2))) void say(const char* form, ...)
{
    char line[1000], clock[16];
    va_list args;
    va_start(args, form);
    std::vsnprintf(line, sizeof line, form, args);
    va_end(args);
    const std::time_t t = std::time(nullptr);
    std::tm utc;
    gmtime_r(&t, &utc);
    std::strftime(clock, sizeof clock, "%H:%M:%S", &utc);
    std::fprintf(stderr, "%s  feed: %s\n", clock, line);
    std::fflush(stderr);
}

struct File {
    std::string name, url, sum;     // the sum stands where the file must be the known one, byte for byte
    u64 size = 0, end = 0;          // its bytes, and how many of them may be read
    std::mutex turn;                // for the next two
    std::string address;            // where the site sends us for the bytes themselves, good for about an hour
    double until = 0;               // how long we use it
    std::atomic<double> shut{0};    // it is left alone until then
    std::atomic<int> failures{0};   // stretches in a row that did not come
    bool lux = false;               // a luxpack file
};

using Keep = std::function<bool(u64 at, const u8* data, u32 n)>;   // takes a chunk, whose header stands at byte `at` of the file

// Cuts a stretch into chunks while it comes in. The chunks that begin in it belong to it, so the last one ends beyond it
struct Cutter {
    u64 at, stop, size;      // the file's byte at the front of the buffer, the next stretch's first byte, the file's length
    std::vector<u8> buf;
    size_t have = 0;
    bool in_step = false;    // whether a chunk is known to begin at the front
    bool done = false;
    int lost = 0;            // how often no chunk stood where one had to
    const char* name;        // what a chunk begins with

    Cutter(u64 from, u64 to, u64 length, bool lux) : at(from), stop(to), size(length), buf(size_t(5) << 19), name(lux ? "LUXB" : "BINP") {}

    bool take(const char* p, size_t n, const Keep& keep)
    {
        if (done)
            return true;
        if (have + n > buf.size())
            buf.resize(have + n + (1 << 20));
        std::memcpy(buf.data() + have, p, n);
        have += n;
        size_t i = 0;
        const auto last = [&](const u8* b) { return *name == 'L' && !std::memcmp(b, "LUXI", 4); };   // the index behind a luxpack file's last block
        while (at + i < stop && have - i >= 8) {
            const u8* b = buf.data() + i;
            u32 m = 0;
            const size_t left = have - i;
            std::memcpy(&m, b + 4, 4);
            const bool head = !std::memcmp(b, name, 4) && m >= 34 && m <= ROOM;
            if (in_step) {
                if (last(b)) {
                    done = true;
                    return true;
                }
                if (!head) {
                    in_step = false;
                    ++lost;
                    continue;
                }
                if (left < size_t(8) + m)
                    break;
                if (!keep(at + i, b + 8, m))
                    return false;
                i += size_t(8) + m;
            } else if (!head) {
                const void* q = memmem(b + 1, left - 1, name, 4);
                i = q ? size_t(static_cast<const u8*>(q) - buf.data()) : have - 3;
            } else if (at + i + 8 + m == size) {
                in_step = true;
            } else if (left < size_t(12) + m) {
                break;
            } else if (!std::memcmp(b + 8 + m, name, 4) || last(b + 8 + m)) {   // four letters may stand there by chance, a second header where the size says does not
                in_step = true;
            } else {
                ++i;
            }
        }
        done = at + i >= stop;
        if (i) {
            std::memmove(buf.data(), buf.data() + i, have - i);
            have -= i;
            at += i;
        }
        return true;
    }
};

struct Reply {   // what the headers of an answer say
    long status = 0;
    u64 total = 0;   // the whole file's size
    std::string location, sum;
    double rest = 0;   // seconds that the server wants us to wait
};

struct Traffic {   // for a source: bytes, range requests, those that failed, and stretches that were given up
    std::atomic<u64> bytes{0}, reads{0}, failed{0}, lost{0};
};

struct Site {   // for all connections: how often the site was asked for an address, and until when it wants to be left alone
    std::atomic<u64> asked{0};
    std::atomic<double> hold{0};
};

class Connection {
public:
    Connection(const std::atomic<bool>& stop, Site& site) : stop_(stop), site_(site), h_(curl_easy_init())
    {
        if (!h_)
            throw std::bad_alloc();
        curl_easy_setopt(h_, CURLOPT_NOSIGNAL, 1L);
        curl_easy_setopt(h_, CURLOPT_USERAGENT, "binpack-feed/1");
        curl_easy_setopt(h_, CURLOPT_HTTP_VERSION, long(CURL_HTTP_VERSION_1_1));
        curl_easy_setopt(h_, CURLOPT_BUFFERSIZE, 524288L);
        curl_easy_setopt(h_, CURLOPT_CONNECTTIMEOUT, 20L);
        curl_easy_setopt(h_, CURLOPT_LOW_SPEED_LIMIT, 20000L);
        curl_easy_setopt(h_, CURLOPT_LOW_SPEED_TIME, 30L);
        curl_easy_setopt(h_, CURLOPT_TCP_KEEPALIVE, 1L);
        curl_easy_setopt(h_, CURLOPT_NOPROGRESS, 0L);
        curl_easy_setopt(h_, CURLOPT_XFERINFOFUNCTION, &Connection::on_time);
        curl_easy_setopt(h_, CURLOPT_XFERINFODATA, this);
        curl_easy_setopt(h_, CURLOPT_HEADERFUNCTION, &Connection::on_header);
        curl_easy_setopt(h_, CURLOPT_HEADERDATA, this);
        curl_easy_setopt(h_, CURLOPT_WRITEFUNCTION, &Connection::on_body);
        curl_easy_setopt(h_, CURLOPT_WRITEDATA, this);
    }
    ~Connection() { curl_easy_cleanup(h_); }
    Connection(const Connection&) = delete;
    Connection& operator=(const Connection&) = delete;

    // Reads the chunks that begin in [from, to) of a file. It goes on where it was after a failure, and gives up after some. False: given up
    bool stretch(File& f, u64 from, u64 to, Traffic& traffic, const Keep& keep)
    {
        Cutter cut(from, to, f.size, f.lux);
        traffic_ = &traffic;
        const u64 end = std::min(to + ROOM + 8, f.end);
        for (int tries = 0; !stop_;) {
            const u64 next = cut.at + cut.have;   // the first byte that is not here
            if (cut.done || next >= end) {
                if (cut.lost)
                    say("%s: %d time(s) no chunk between bytes %llu and %llu where one had to begin", f.name.c_str(), cut.lost, (unsigned long long)from,
                        (unsigned long long)to);
                f.failures = 0;
                return true;
            }
            why_.clear();
            wait_ = 0;
            never_ = false;
            const std::string url = address(f);
            if (!url.empty()) {
                cut_ = &cut;
                keep_ = &keep;
                size_ = f.size;
                const CURLcode rc = ask(url, std::to_string(next) + "-" + std::to_string(end - 1), true);
                cut_ = nullptr;
                ++traffic.reads;
                if (rc == CURLE_OK && reply_.status == 206 && cut.at + cut.have > next)
                    continue;
                if (reply_.status >= 400) {   // most often the address is too old
                    std::lock_guard<std::mutex> one(f.turn);
                    f.address.clear();
                }
                if (cut.at + cut.have > next + (4 << 20))   // it moves, so this counts as a first failure
                    tries = 0;
                explain(rc);
            }
            if (stop_)
                break;
            ++traffic.failed;
            if (never_ || ++tries >= TRIES) {
                const int row = ++f.failures;
                const double pause = never_ ? 1800 : row >= 3 ? 900 : 60;
                f.shut = now() + pause;
                ++traffic.lost;
                say("%s cannot be had at byte %llu: %s. It is left alone for %.0f minutes, the other files go on", f.name.c_str(), (unsigned long long)next,
                    why_.c_str(), pause / 60);
                return false;
            }
            const double pause = std::max(wait_, std::min(60.0, std::ldexp(1.0, tries - 1)) * (0.75 + 0.5 * chance()));
            if (tries == 3 || tries == 6)
                say("%s at byte %llu: %s, try %d of %d in %.0f s", f.name.c_str(), (unsigned long long)next, why_.c_str(), tries + 1, TRIES, pause);
            for (const double t = now() + pause; !stop_ && now() < t;)
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        return false;
    }

private:
    const std::atomic<bool>& stop_;
    Site& site_;
    Traffic* traffic_ = nullptr;
    CURL* h_;
    Reply reply_;
    Cutter* cut_ = nullptr;
    const Keep* keep_ = nullptr;
    u64 size_ = 0, beside_ = 0;
    std::string why_, text_;   // why a request failed, and the first words that came instead of data
    double wait_ = 0;
    bool never_ = false;
    u64 dice_ = u64(std::chrono::steady_clock::now().time_since_epoch().count()) ^ reinterpret_cast<u64>(this);

    double chance() { return double(mix(dice_ += GOLD) >> 11) / double(1ull << 53); }

    CURLcode ask(const std::string& url, const std::string& range, bool go_on)
    {
        reply_ = Reply{};
        beside_ = 0;
        text_.clear();
        curl_easy_setopt(h_, CURLOPT_URL, url.c_str());
        curl_easy_setopt(h_, CURLOPT_RANGE, range.c_str());
        curl_easy_setopt(h_, CURLOPT_FOLLOWLOCATION, go_on ? 1L : 0L);
        curl_easy_setopt(h_, CURLOPT_MAXREDIRS, 3L);
        return curl_easy_perform(h_);
    }

    void explain(CURLcode rc)   // after a request that failed: why, and how long to wait
    {
        const long s = reply_.status;
        if (rc != CURLE_OK && (rc != CURLE_WRITE_ERROR || s == 206))
            why_ = curl_easy_strerror(rc);
        else
            why_ = s == 200 ? "the server ignores the range" : "HTTP " + std::to_string(s) + (text_.empty() ? "" : ", " + text_);
        if (reply_.total && size_ && reply_.total != size_) {
            why_ = "it has " + std::to_string(reply_.total) + " bytes now and had " + std::to_string(size_);
            never_ = true;
        }
        if (s == 429 || s == 503)
            wait_ = std::max(reply_.rest, s == 429 ? 30.0 : 0.0);
    }

    // Where a file's bytes are. The site answers its own address with a redirect to a signed one that serves every range for an hour, so one
    // question an hour and file is enough
    std::string address(File& f)
    {
        std::lock_guard<std::mutex> one(f.turn);
        if (!f.address.empty() && now() < f.until)
            return f.address;
        if (const double hold = site_.hold - now(); hold > 0) {
            why_ = "the site wants a pause";
            wait_ = hold;
            return "";
        }
        std::string url = f.url;
        size_ = f.size;
        for (int hop = 0; hop < 4; ++hop) {
            ++site_.asked;
            const CURLcode rc = ask(url, "0-0", false);
            const long s = reply_.status;
            if (reply_.total && reply_.total != f.size) {
                explain(rc);
                return "";
            }
            if (hop == 0 && !f.sum.empty() && reply_.sum != f.sum && s >= 200 && s < 400) {
                why_ = "its sum is '" + reply_.sum + "', not the known one";
                never_ = true;
                return "";
            }
            if (s >= 300 && s < 400 && !reply_.location.empty()) {
                url = reply_.location[0] == '/' ? f.url.substr(0, f.url.find('/', 8)) + reply_.location : reply_.location;
                if (url.find("/resolve/") != std::string::npos)   // the file has moved on the site itself
                    continue;
            } else if (rc != CURLE_OK || (s != 200 && s != 206)) {
                explain(rc);
                never_ = never_ || s == 401 || s == 403 || s == 404;
                if (s == 429)
                    site_.hold = now() + wait_;
                return "";
            }
            f.address = url;
            f.until = now() + life(url);
            return url;
        }
        why_ = "one redirect after the other";
        return "";
    }

    static double life(const std::string& url)   // seconds that we use a signed address: until five minutes before its end
    {
        const size_t i = url.find("Expires=");
        double s = i == std::string::npos ? 900 : std::strtod(url.c_str() + i + 8, nullptr);
        if (s > 1e9)   // a date
            s -= double(std::time(nullptr));
        return std::clamp(s - 300, 60.0, 3300.0);
    }

    static size_t on_header(char* p, size_t, size_t n, void* user)
    {
        Reply& r = static_cast<Connection*>(user)->reply_;
        std::string s(p, n);
        while (!s.empty() && (s.back() == '\r' || s.back() == '\n' || s.back() == ' '))
            s.pop_back();
        if (s.rfind("HTTP/", 0) == 0) {   // a new answer, after a redirect for instance
            r = Reply{};
            const size_t i = s.find(' ');
            r.status = i == std::string::npos ? 0 : std::strtol(s.c_str() + i, nullptr, 10);
            return n;
        }
        const size_t colon = s.find(':');
        if (colon == std::string::npos)
            return n;
        std::string key = s.substr(0, colon);
        for (char& c : key)
            c = char(std::tolower(static_cast<unsigned char>(c)));
        const size_t from = s.find_first_not_of(' ', colon + 1);
        const std::string value = from == std::string::npos ? "" : s.substr(from);
        if (key == "location")
            r.location = value;
        else if (key == "x-linked-size")
            r.total = std::strtoull(value.c_str(), nullptr, 10);
        else if (key == "x-linked-etag")
            r.sum = value.size() > 1 && value.front() == '"' ? value.substr(1, value.size() - 2) : value;
        else if (key == "content-range" && value.find('/') != std::string::npos)
            r.total = std::strtoull(value.c_str() + value.find('/') + 1, nullptr, 10);
        else if (key == "retry-after")
            r.rest = std::max(r.rest, std::strtod(value.c_str(), nullptr));
        else if (key == "ratelimit" && value.find("t=") != std::string::npos)   // the seconds until its five minutes begin anew
            r.rest = std::max(r.rest, std::strtod(value.c_str() + value.find("t=") + 2, nullptr));
        return n;
    }

    static size_t on_body(char* p, size_t, size_t n, void* user)
    {
        Connection& c = *static_cast<Connection*>(user);
        if (c.reply_.status >= 400)
            for (size_t i = 0; i < n && c.text_.size() < 200; ++i)
                c.text_ += static_cast<unsigned char>(p[i]) < ' ' ? ' ' : p[i];
        if (!c.cut_)
            return (c.beside_ += n) > (1 << 20) ? 0 : n;   // the few words beside a redirect, and not a whole file from a server that knows no ranges
        if (c.reply_.status == 200 || (c.reply_.status == 206 && c.reply_.total != c.size_))
            return 0;   // not what was asked for, so the transfer ends here
        if (c.reply_.status != 206)
            return n;
        c.traffic_->bytes += n;
        return c.cut_->take(p, n, *c.keep_) ? n : 0;
    }

    static int on_time(void* user, curl_off_t, curl_off_t, curl_off_t, curl_off_t) { return static_cast<Connection*>(user)->stop_ ? 1 : 0; }
};

// ---------------------------------------------------------------- the feeder

enum : u8 { EMPTY, COMING, FULL, READING };

struct Slot {   // a chunk's place in the window
    u8 state = EMPTY;
    u32 size = 0, uses = 0;
    u64 last = 0;   // the number of its last reading among all of the source
    bool lux = false;
};

struct Source {
    const char* name = "";
    std::vector<File*> files;
    std::vector<u64> begin;     // the number of each file's first stretch
    std::vector<u32> order;     // the stretches as they are read in this pass
    u64 at = 0, pass = 0;
    std::vector<Slot> slot;
    std::vector<u32> fresh;     // chunks that nobody has read
    u64 base = 0;               // the first slot's byte in the window
    u64 coming = 0;             // bytes that are asked for
    int busy = 0;               // connections at work for it
    double start = 0, rate = 0;   // bytes that come as fast as they can, and bytes a second from there on
    u64 apart = 0;              // chunks that are read between two readings of the same one, a ring's worth
    bool whole = false;         // the window holds all of it, so it is fetched once
    const Chances* odds = nullptr;
    unsigned split = 0;
    int loud = 0;
    Labels label{};
    Traffic traffic;
    // counts
    u64 raw = 0, read = 0, kept = 0, chunks = 0, readings = 0, broken = 0;
    double seconds = 0, disk = 0;   // of the decoders at work, and of their waiting for the window
};

constexpr int OPEN = 64, READY = 12;   // blocks that a buffer is dealt from, and blocks that wait behind them

struct Outlet {   // one kind of record that the trainer asks for
    Source* source = nullptr;
    int side = 0;
    std::deque<std::unique_ptr<Block>> ready;
    std::vector<std::unique_ptr<Block>> spare;
    int coming = 0;
    std::mutex turn;   // for the next two, a buffer at a time
    std::unique_ptr<Block> open[OPEN];
    u64 dice = 0;
    std::atomic<u64> given{0};
    double net = 0, dec = 0;   // seconds that fill() waited for the connections and for the decoders
};

constexpr int SOURCES = 5, OUTLETS = 9;

struct Settings {
    double window, start, rate, apart, split, loud, lift;
};

// A line about a file, its fields between tabs: the source's number, name, address, bytes, bytes that may be read, sum. Gives the source
int parse(const std::string& line, File& f)
{
    std::vector<std::string> x(1);
    for (const char c : line) {
        if (c == '\t')
            x.emplace_back();
        else
            x.back() += c;
    }
    if (x.size() != 6 || x[0].size() != 1 || x[0][0] < '0' || x[0][0] >= '0' + SOURCES)
        throw std::runtime_error("this is no line about a file: " + line);
    f.name = x[1];
    f.url = x[2];
    f.lux = f.url.ends_with(".luxpack");
    f.size = std::strtoull(x[3].c_str(), nullptr, 10);
    f.end = std::min<u64>(f.size, std::strtoull(x[4].c_str(), nullptr, 10));
    f.sum = x[5];
    return x[0][0] - '0';
}

class Feeder {
public:
    Source source[SOURCES];
    Outlet outlet[OUTLETS];

    ~Feeder() { close(); }

    void open(const char* files, const Settings* set, const Chances& odds, u64 seed, int decoders, int connections, u64 stretch, const std::string& folder)
    {
        static const char* const NAMES[SOURCES] = {"games", "searched", "random", "extra", "sharp"};
        odds_ = odds;
        plain_.chance[0] = ~0u;   // everything that is quiet stays, with the weight 1
        const float one = 1;
        std::memcpy(&plain_.weight[0], &one, 4);
        seed_ = seed;
        stretch_ = stretch;
        for (const char* p = files; *p;) {
            const char* e = std::strchr(p, '\n');
            const std::string line(p, e ? size_t(e - p) : std::strlen(p));
            p += line.size() + (e != nullptr);
            auto f = std::make_unique<File>();
            const int k = parse(line, *f);
            source[k].files.push_back(f.get());
            files_.push_back(std::move(f));
        }
        u64 bytes = 0;
        for (int k = 0; k < SOURCES; ++k) {
            Source& s = source[k];
            u64 total = 0, n = 0;
            s.name = NAMES[k];
            for (File* f : s.files) {
                s.begin.push_back(n);
                n += (f->end + stretch - 1) / stretch;
                total += f->end;
            }
            s.begin.push_back(n);
            s.start = set[k].start;
            s.rate = set[k].rate;
            s.split = unsigned(set[k].split);
            s.loud = int(set[k].loud);
            s.label = labels(set[k].lift);
            s.odds = k == 0 ? &odds_ : &plain_;
            u64 slots = s.files.empty() ? 0 : std::max<u64>(u64(set[k].window / (1 << 20)), 8);
            const u64 most = total / 1000000 + 2 * s.files.size() + 8;
            s.whole = slots >= most;
            slots = std::min(slots, most);
            s.slot.resize(slots);
            s.apart = std::min(u64(set[k].apart), slots * 3 / 4);
            s.base = bytes;
            bytes += slots * ROOM;
        }
        window_open(folder, bytes);
        static const int FROM[OUTLETS][2] = {{0, 0}, {1, 0}, {1, 1}, {2, 0}, {2, 1}, {3, 0}, {4, 0}, {4, 1}, {3, 1}};
        for (int k = 0; k < OUTLETS; ++k) {
            outlet[k].source = &source[FROM[k][0]];
            outlet[k].side = FROM[k][1];
            outlet[k].dice = mix(seed ^ mix(0xDEA1 + k));
        }
        dice_ = mix(seed ^ 0xC4B1);
        born_ = now();
        for (int k = 0; k < connections; ++k)
            threads_.emplace_back([this] { fetch(); });
        for (int k = 0; k < decoders; ++k)
            threads_.emplace_back([this, k] { decode(k); });
    }

    // Deals n records of one kind. Gives how many it dealt, fewer only when the feeder ends or nothing has come for `patience` seconds
    i64 fill(Outlet& o, u8* to, i64 n, double patience)
    {
        std::lock_guard<std::mutex> one(o.turn);
        const bool even = !(reinterpret_cast<std::uintptr_t>(to) & 31);
        i64 i = 0;
        while (i < n) {
            u64 r = mix(o.dice += GOLD);
            for (const i64 e = std::min(n, i + 10); i < e; ++i, r >>= 6) {   // ten times six bits
                std::unique_ptr<Block>& b = o.open[r % OPEN];
                if (!b || b->at == b->n) [[unlikely]] {
                    if (!refill(o, b, patience)) {
                        _mm_sfence();
                        o.given += u64(i);
                        return i;
                    }
                }
                const Rec* s = b->rec + b->at++;
                _mm_prefetch(reinterpret_cast<const char*>(s + 8), _MM_HINT_T0);
                const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s));
                auto* d = reinterpret_cast<__m256i*>(to + 32 * i);
                if (even)
                    _mm256_stream_si256(d, x);
                else
                    _mm256_storeu_si256(d, x);
            }
        }
        _mm_sfence();
        o.given += u64(n);
        return n;
    }

    void close()
    {
        stop_ = true;
        work_.notify_all();
        room_.notify_all();
        ready_.notify_all();
        for (std::thread& t : threads_)
            t.join();
        threads_.clear();
        for (Outlet& o : outlet)
            std::lock_guard<std::mutex> one(o.turn);   // the last fill() has gone home
        if (memory_)
            munmap(memory_, bytes_);
        if (fd_ >= 0)
            ::close(fd_);
        memory_ = nullptr;
        fd_ = -1;
    }

    // Sixteen numbers a source, four a kind of record, then how often the site was asked for an address and the feeder's age in seconds
    void stats(double* out)
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (const Source& s : source) {
            u64 full = 0;
            for (const Slot& c : s.slot)
                full += c.state == FULL || c.state == READING;
            for (const double x : {double(s.raw), double(s.read), double(s.kept), double(s.chunks), double(s.readings), double(s.broken), s.seconds, s.disk,
                                   double(s.traffic.bytes), double(s.traffic.reads), double(s.traffic.failed), double(s.traffic.lost), double(full),
                                   double(s.slot.size()), double(s.fresh.size()), double(s.pass)})
                *out++ = x;
        }
        for (const Outlet& o : outlet)
            for (const double x : {double(o.given), o.net, o.dec, double(o.ready.size())})
                *out++ = x;
        *out++ = double(site_.asked);
        *out = now() - born_;
    }

private:
    std::vector<std::unique_ptr<File>> files_;
    Chances odds_, plain_;
    u64 seed_ = 0, stretch_ = 0, dice_ = 0;
    double born_ = 0;
    std::atomic<bool> stop_{false};
    Site site_;
    std::mutex mu_;                               // for the slots, the ready blocks and all counts
    std::condition_variable work_, room_, ready_;   // for decoders, connections and fill(). Each wait also ends by itself after a while
    std::vector<std::thread> threads_;
    int fd_ = -1;
    u8* memory_ = nullptr;
    u64 bytes_ = 0;

    // ---- the window: a file without a name in a folder, or memory without a folder

    void window_open(const std::string& folder, u64 bytes)
    {
        bytes_ = bytes + 4096;   // the decoder looks a few bytes beyond a chunk
        if (folder.empty()) {
            void* p = mmap(nullptr, bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
            if (p == MAP_FAILED)
                throw std::runtime_error("no memory for a window of " + std::to_string(bytes) + " bytes");
            memory_ = static_cast<u8*>(p);
            return;
        }
        const std::string path = folder + "/window." + std::to_string(getpid());
        fd_ = ::open(path.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
        if (fd_ < 0 || ftruncate(fd_, off_t(bytes_)) != 0)
            throw std::runtime_error("no window " + path + ": " + std::strerror(errno));
        unlink(path.c_str());   // it is gone when the process is, however that ends
    }

    void window_write(u64 at, const u8* p, u32 n)
    {
        if (memory_) {
            std::memcpy(memory_ + at, p, n);
            return;
        }
        for (u32 k = 0; k < n;) {
            const ssize_t r = pwrite(fd_, p + k, n - k, off_t(at + k));
            if (r <= 0) {
                if (r < 0 && errno == EINTR)
                    continue;
                say("the window cannot be written: %s. Is the disk full?", std::strerror(errno));
                std::this_thread::sleep_for(std::chrono::seconds(5));
                if (stop_)
                    return;
                continue;
            }
            k += u32(r);
        }
    }

    const u8* window_read(u64 at, u32 n, u8* into)   // null: it cannot be read
    {
        if (memory_)
            return memory_ + at;
        for (u32 k = 0; k < n;) {
            const ssize_t r = pread(fd_, into + k, n - k, off_t(at + k));
            if (r < 0 && errno == EINTR)
                continue;
            if (r <= 0) {
                say("the window cannot be read: %s", r ? std::strerror(errno) : "it ends too early");
                return nullptr;
            }
            k += u32(r);
        }
        return into;
    }

    // ---- which chunk next (all with the lock held)

    // The chunk to read next: any of those that nobody has read, else the one whose last reading is the longest ago, if enough others came
    // in between. -1: none. With `look` nothing is taken
    int pick(Source& s, bool look)
    {
        if (!s.fresh.empty()) {
            if (look)
                return int(s.fresh.back());
            const size_t j = size_t(mix(dice_ += GOLD) % s.fresh.size());
            const u32 k = s.fresh[j];
            s.fresh[j] = s.fresh.back();
            s.fresh.pop_back();
            return int(k);
        }
        int best = -1;
        u64 here = 0;
        for (int k = 0; k < int(s.slot.size()); ++k) {
            const Slot& c = s.slot[k];
            here += c.state == FULL || c.state == READING;
            if (c.state == FULL && (best < 0 || c.last < s.slot[best].last))
                best = k;
        }
        const bool all = s.whole && s.pass && s.at == s.order.size() && !s.busy;   // no chunk will come any more, so those that are here have to do
        return best >= 0 && s.readings - s.slot[best].last >= (all ? std::min(s.apart, here * 3 / 4) : s.apart) ? best : -1;
    }

    // The place for a new chunk: an empty one, else that of the chunk that was read most often, but never one that nobody has read
    static int place(const Source& s)
    {
        int best = -1;
        for (int k = 0; k < int(s.slot.size()); ++k) {
            const Slot& c = s.slot[k];
            if (c.state == EMPTY)
                return k;
            if (c.state == FULL && c.uses && (best < 0 || c.uses > s.slot[best].uses || (c.uses == s.slot[best].uses && c.last < s.slot[best].last)))
                best = k;
        }
        return best;
    }

    struct Task {
        Source* source;
        File* file;
        u64 from, to;
    };

    // The next stretch to fetch: for the source that has had the smallest part of what it may have by now
    bool plan(Task& t)
    {
        Source* best = nullptr;
        double least = 1;
        for (Source& s : source) {
            if (s.files.empty() || (s.whole && s.pass && s.at == s.order.size()))
                continue;
            double part = (double(s.traffic.bytes) + double(s.coming)) / std::max(1.0, s.start + s.rate * (now() - born_));
            if (s.whole)   // it is fetched to its end, whatever that takes
                part = std::min(part, 0.99);
            if (part >= least)
                continue;
            u64 loose = 0;
            for (const Slot& c : s.slot)
                loose += c.state == EMPTY || (c.state == FULL && c.uses);
            if (loose < std::min<u64>((stretch_ >> 20) + 2, s.slot.size() / 2) * u64(s.busy + 1))
                continue;
            best = &s;
            least = part;
        }
        if (!best)
            return false;
        Source& s = *best;
        for (int skipped = 0; skipped < 1000; ++skipped) {
            if (s.at == s.order.size()) {   // a new pass over all stretches, in a new order
                s.order.resize(s.begin.back());
                for (u32 i = 0; i < s.order.size(); ++i)
                    s.order[i] = i;
                u64 dice = mix(seed_ ^ mix(u64(best - source) << 32 | s.pass));
                for (u64 i = s.order.size(); i > 1; --i)
                    std::swap(s.order[i - 1], s.order[mix(dice += GOLD) % i]);
                s.at = 0;
                ++s.pass;
            }
            const u64 k = s.order[s.at++];
            const size_t f = size_t(std::upper_bound(s.begin.begin(), s.begin.end(), k) - s.begin.begin()) - 1;
            if (s.files[f]->shut > now()) {
                if (s.whole && s.at == s.order.size())
                    return false;
                continue;
            }
            t.source = best;
            t.file = s.files[f];
            t.from = (k - s.begin[f]) * stretch_;
            t.to = std::min(t.from + stretch_, t.file->end);
            s.coming += t.to - t.from;
            ++s.busy;
            return true;
        }
        return false;   // everything is shut
    }

    // ---- the threads

    void fetch()
    {
        Connection c(stop_, site_);
        Task t{};
        while (!stop_) {
            {
                std::unique_lock<std::mutex> lk(mu_);
                if (!plan(t)) {
                    room_.wait_for(lk, std::chrono::milliseconds(200));
                    continue;
                }
            }
            Source& s = *t.source;
            c.stretch(*t.file, t.from, t.to, s.traffic, [&](u64, const u8* data, u32 n) { return store(s, data, n, t.file->lux); });
            std::lock_guard<std::mutex> lk(mu_);
            s.coming -= t.to - t.from;
            --s.busy;
        }
    }

    bool store(Source& s, const u8* data, u32 n, bool lux)
    {
        int k;
        {
            std::unique_lock<std::mutex> lk(mu_);
            while ((k = place(s)) < 0) {
                if (stop_)
                    return false;
                room_.wait_for(lk, std::chrono::milliseconds(200));
            }
            s.slot[k].state = COMING;
        }
        window_write(s.base + u64(k) * ROOM, data, n);
        {
            std::lock_guard<std::mutex> lk(mu_);
            s.slot[k] = Slot{FULL, n, 0, 0, lux};
            s.fresh.push_back(u32(k));
            ++s.chunks;
        }
        work_.notify_one();
        return !stop_;
    }

    void decode(int number)
    {
        setpriority(PRIO_PROCESS, id_t(syscall(SYS_gettid)), 10);   // the trainer's own thread goes first
        const auto R = std::make_unique<Reader>();
        const std::unique_ptr<u8[]> buf(new u8[ROOM + 64]());
        R->state = mix(seed_ ^ mix(0x7415 + u64(number)));
        R->dice = mix(R->state);
        std::unique_lock<std::mutex> lk(mu_);
        while (!stop_) {
            Outlet* need = nullptr;   // the kind that has the fewest blocks waiting and a chunk to make more from
            int least = READY;
            for (Outlet& o : outlet)
                if (const int have = int(o.ready.size()) + o.coming; have < least && pick(*o.source, true) >= 0) {
                    need = &o;
                    least = have;
                }
            if (!need) {
                work_.wait_for(lk, std::chrono::milliseconds(50));
                continue;
            }
            Source& s = *need->source;
            const int k = pick(s, false);
            s.slot[k].state = READING;
            s.slot[k].last = ++s.readings;
            ++s.slot[k].uses;
            const u32 n = s.slot[k].size;
            const bool lux = s.slot[k].lux;
            std::unique_ptr<Block> got[2];
            for (Outlet& o : outlet)   // a chunk of searched positions gives two kinds. One that has plenty is left out
                if (o.source == &s && (&o == need || int(o.ready.size()) + o.coming < 2 * READY)) {
                    if (o.spare.empty()) {
                        got[o.side] = std::make_unique<Block>();
                    } else {
                        got[o.side] = std::move(o.spare.back());
                        o.spare.pop_back();
                    }
                    ++o.coming;
                }
            lk.unlock();
            const double r = now();
            const u8* data = window_read(s.base + u64(k) * ROOM, n, buf.get());
            const double t = now();
            R->odds = s.odds;
            R->split = s.split;
            R->loud = s.loud < 3 ? s.loud : 0;
            R->calm = s.loud == 3;
            R->label = s.label.data();
            R->raw = R->marked = R->kept = 0;
            for (int j = 0; j < 2; ++j) {
                R->into[j] = got[j].get();
                if (got[j])
                    got[j]->n = got[j]->at = 0;
            }
            R->answers = !got[1] ? 0 : &s == &source[3] ? 2 : &s == &source[2] || &s == &source[4];
            const bool good = data && (lux ? read_lux<false>(*R, data, n) : read_chunk<false>(*R, data, data + n));
            const double u = now();
            lk.lock();
            s.disk += t - r;
            s.seconds += u - t;
            if (good) {
                s.raw += R->raw;
                s.read += R->raw - R->marked;
                s.kept += R->kept;
            } else {
                ++s.broken;
            }
            s.slot[k].state = FULL;
            for (Outlet& o : outlet)
                if (o.source == &s && got[o.side]) {
                    --o.coming;
                    if (good && got[o.side]->n)
                        o.ready.push_back(std::move(got[o.side]));
                    else
                        o.spare.push_back(std::move(got[o.side]));
                }
            if (!good)
                say("a chunk of the %s is broken and stays out", s.name);
            ready_.notify_all();
            room_.notify_one();
        }
    }

    bool refill(Outlet& o, std::unique_ptr<Block>& b, double patience)
    {
        std::unique_lock<std::mutex> lk(mu_);
        if (b)
            o.spare.push_back(std::move(b));
        const double begun = now();
        double t = begun;
        while (o.ready.empty()) {
            if (stop_) {
                set_error("the feeder is closed");
                return false;
            }
            const bool dry = !o.coming && pick(*o.source, true) < 0;
            ready_.wait_for(lk, std::chrono::milliseconds(20));
            const double u = now();
            (dry ? o.net : o.dec) += u - t;
            t = u;
            if (u - begun > patience && o.ready.empty()) {
                set_error("no records of the " + std::string(o.source->name) + " for " + std::to_string(int(u - begun)) + " seconds, "
                          + (dry ? "nothing has come from the network" : "the decoders give none"));
                return false;
            }
        }
        b = std::move(o.ready.front());
        o.ready.pop_front();
        work_.notify_one();
        return true;
    }
};

}   // namespace

// ---------------------------------------------------------------- what feed.py calls

extern "C" {

const char* feed_error()
{
    static thread_local std::string copy;
    std::lock_guard<std::mutex> one(error_turn);
    copy = error_text;
    return copy.c_str();
}

// The table of chances: each label size's first cell (1501), what each number of men adds (64), each cell's chance of 2 to the 32 and weight
void* feed_chances(const u8* label, const u8* men, const u32* chance, const float* weight, int cells)
{
    auto* c = new Chances;
    std::memcpy(c->label, label, sizeof c->label);
    std::memcpy(c->men, men, sizeof c->men);
    std::memcpy(c->chance, chance, 4 * size_t(std::min(cells, 128)));
    std::memcpy(c->weight, weight, 4 * size_t(std::min(cells, 128)));
    return c;
}

void feed_chances_free(void* c) { delete static_cast<Chances*>(c); }

// files: a line for each, its fields between tabs: source (0 games, 1 searched, 2 random, 3 extra), name, address, bytes, bytes that may be read, sum.
// set: for each source the window's bytes, the bytes that come at full speed, the bytes a second after them, the chunks between two readings
// of the same one, the number of men under which a record goes to the second kind, and whether it gives loud positions, see Reader. An empty folder keeps the window in memory
void* feed_open(const char* files, const double* set, const void* chances, u64 seed, int decoders, int connections, u64 stretch, const char* folder)
{
    static std::once_flag once;
    std::call_once(once, [] { curl_global_init(CURL_GLOBAL_DEFAULT); });
    auto f = std::make_unique<Feeder>();
    try {
        f->open(files, reinterpret_cast<const Settings*>(set), *static_cast<const Chances*>(chances), seed, decoders, connections, stretch, folder);
    } catch (const std::exception& e) {
        set_error(e.what());
        return nullptr;
    }
    return f.release();
}

// kind: 0 games, 1 searched positions with 13 men and more, 2 with fewer, 3 those after a random move, 4 those behind the best answer to it, 5 those of further sets, 6 and 7 sharp ones and those
// behind their quiet moves, 8 those behind Leela's favourite moves in the further sets
i64 feed_fill(void* h, int kind, void* to, i64 n, double patience)
{
    auto* f = static_cast<Feeder*>(h);
    return f->fill(f->outlet[kind], static_cast<u8*>(to), n, patience);
}

void feed_stats(void* h, double* out) { static_cast<Feeder*>(h)->stats(out); }

void feed_close(void* h) { delete static_cast<Feeder*>(h); }

// out: 1 for each of n records in which the side to move can win something at once
void feed_loud(const u8* rec, i64 n, u8* out)
{
    for (i64 i = 0; i < n; ++i) {
        u64 w[4], t[4] = {};
        std::memcpy(w, rec + 32 * i, 32);
        int k = 0;
        for (u64 m = w[0]; m; m &= m - 1, ++k) {
            const unsigned code = unsigned(w[1 + k / 16] >> 4 * (k & 15) & 15), type = code % 6;
            for (int j = 0; j < 3; ++j)
                t[j] |= (type >> j & 1) ? m & -m : 0;
            t[3] |= code > 5 ? m & -m : 0;
        }
        out[i] = wins_something(v4{t[0], t[1], t[2], t[3]}, w[0], w[3] >> 16 & 1);
    }
}

// ---- for feed_test.py

// One chunk without its header. split: 1000 and more for a block of a luxpack file, 1000 more than it says. mode 0: as the feeder reads it, 1: the same in the file's order, 2: every position but
// the marked ones in the file's order, 5: as 1, with the positions behind the answers, 6: with those behind Leela's favourite moves. 8 more: those whose move gives check stay out as well, or have both bits of their kind set where every
// position is asked for. Records of fewer men than `split` go to the second buffer, or those positions. counts: positions read, marked ones left out, kept. Gives
// the records of the first buffer, -1 for broken data
i64 feed_decode(const u8* chunk, u32 n, const void* chances, u64* state, int mode, int split, void* out, void* out2, i64 room, i64* counts)
{
    const auto R = std::make_unique<Reader>();
    Block a, b;
    std::vector<u8> copy(chunk, chunk + n);
    copy.resize(n + 64);
    R->odds = static_cast<const Chances*>(chances);
    R->state = *state;
    R->dice = mix(*state);
    const bool lux = split >= 1000;
    R->split = unsigned(split) % 1000;
    R->calm = mode & 8;
    mode &= 7;
    R->ordered = mode != 0;
    R->answers = mode == 5 ? 1 : mode == 6 ? 2 : 0;
    R->into[0] = &a;
    R->into[1] = &b;
    const bool good = lux         ? (mode == 2 ? read_lux<true>(*R, copy.data(), n) : read_lux<false>(*R, copy.data(), n))
                      : mode == 2 ? read_chunk<true>(*R, copy.data(), copy.data() + n)
                                  : read_chunk<false>(*R, copy.data(), copy.data() + n);
    *state = R->state;
    counts[0] = i64(R->raw);
    counts[1] = i64(R->marked);
    counts[2] = i64(R->kept);
    counts[3] = i64(b.n);
    if (!good || i64(a.n) > room || i64(b.n) > room)
        return -1;
    if (a.n)
        std::memcpy(out, a.rec, a.n * 32);
    if (b.n)
        std::memcpy(out2, b.rec, b.n * 32);
    return i64(a.n);
}

// Reads chunks with their headers over and over on some threads for some seconds, as the feeder does. counts: positions read, records kept
double feed_bench(const u8* chunks, u64 bytes, const void* chances, int threads, double seconds, i64* counts)
{
    std::vector<std::pair<u64, u32>> list;
    for (u64 at = 0; at + 8 <= bytes;) {
        u32 n;
        std::memcpy(&n, chunks + at + 4, 4);
        list.emplace_back(at + 8, n);
        at += 8 + u64(n);
    }
    std::atomic<u64> next{0};
    std::atomic<i64> raw{0}, kept{0};
    const double begun = now();
    std::vector<std::thread> pool;
    for (int k = 0; k < threads; ++k)
        pool.emplace_back([&, k] {
            const auto R = std::make_unique<Reader>();
            const std::unique_ptr<u8[]> buf(new u8[ROOM + 64]());
            Block blocks[4];
            R->odds = static_cast<const Chances*>(chances);
            R->state = mix(u64(k));
            for (int i = 0; now() - begun < seconds; ++i) {
                const auto [at, n] = list[next++ % list.size()];
                std::memcpy(buf.get(), chunks + at, n);
                R->into[0] = &blocks[i & 3];
                R->into[0]->n = 0;
                read_chunk<false>(*R, buf.get(), buf.get() + n);
            }
            raw += i64(R->raw);
            kept += i64(R->kept);
        });
    for (std::thread& t : pool)
        t.join();
    counts[0] = raw;
    counts[1] = kept;
    return now() - begun;
}

// Fetches the chunks that begin in a stretch, each with its header, one after the other into `out`. info: the first one's byte in the file, the byte
// after the last one, chunks, bytes that came over the net, failed requests. Gives the bytes in `out`, -1 when they did not come or do not fit
i64 feed_pull(const char* line, u64 from, u64 to, u8* out, i64 room, i64* info)
{
    static std::once_flag once;
    std::call_once(once, [] { curl_global_init(CURL_GLOBAL_DEFAULT); });
    File f;
    std::atomic<bool> stop{false};
    Site site;
    Traffic traffic;
    i64 have = 0;
    info[0] = info[1] = -1;
    info[2] = 0;
    try {
        parse(line, f);
        Connection c(stop, site);
        const bool good = c.stretch(f, from, to, traffic, [&](u64 at, const u8* data, u32 n) {
            if (have + 8 + i64(n) > room)
                return false;
            std::memcpy(out + have, f.lux ? "LUXB" : "BINP", 4);
            std::memcpy(out + have + 4, &n, 4);
            std::memcpy(out + have + 8, data, n);
            have += 8 + i64(n);
            if (info[0] < 0)
                info[0] = i64(at);
            info[1] = i64(at + 8 + n);
            ++info[2];
            return true;
        });
        info[3] = i64(traffic.bytes);
        info[4] = i64(traffic.failed);
        return good ? have : -1;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    }
}

}   // extern "C"
