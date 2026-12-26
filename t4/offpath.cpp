// Positions one quiet move off Leela's games, as rows of a binpack that wait for a value: score.py builds this file, feeds it with chunks and sends the rows through Leela's network.
//
// The parent is a quiet position of a game: no check, and the move that Leela liked best takes nothing. Its move is drawn from all quiet ones with the same chance. What comes behind it has to
// be quiet too, as far as that can be seen without a network: no check, and nothing that a single capture or promotion wins. Each row comes with the legal moves of the side that answers, so
// that Leela's network can name the best one.
//
// Build: g++ -O3 -march=native -std=c++20 -shared -fPIC -pthread offpath.cpp -o liboffpath.so -lcurl
#include "feed.cpp"

namespace {

constexpr int MOST = 96;       // legal moves that a row may have, a position with more is left out
constexpr unsigned OFF = 9998; // the ply that says that no game leads here. With 9999, as xushawn's rows have it, the feeder would take the move for the best one that a search has found

struct Rows {
    u8* row;            // 34 bytes each
    std::int16_t* move; // MOST each: from, to and kind (2 castling, 3 en passant), -1 behind the last one
    std::int16_t* before;   // the parent's value for the side that is to move now, a lower bound for what the row is worth
    i64 n, room;
};

FN u32 roll(u64& dice) { return u32((dice = dice * 0x5851F42D4C957F2D + 0x14057B7EF767814F) >> 32); }   // Knuth's generator for MMIX, the upper half is used

// Whether White's or Black's king could be taken. in_check() leaves out the other king
FN bool hit(u64 all, u64 t0, u64 t1, u64 t2, u64 black, bool white)
{
    const u64 mine = white ? all & ~black : black, kings = t0 & t2 & all;
    return in_check(all, t0, t1, t2, black, white) || (TAB.leap[1][first(kings & mine)] & kings & ~mine);
}

// The board after a move, and whether it left the mover's king safe
template <bool White> FN bool tried(Game& g)
{
    u8 nobody[72];
    make<White>(g, nobody);
    return !hit(g.us | g.them, g.planes[0], g.planes[1], g.planes[2], g.planes[3], White);
}

// Calls `take` for every move that the men may make, whatever it does to the own king. Promotions come as moves onto the last rank and are the caller's to refuse
template <bool White, class Take> FN void each_move(const Game& g, Take&& take)
{
    constexpr u64 CORNER = White ? 1 : 1ull << 56;
    const u64 all = g.us | g.them, t0 = g.planes[0], t1 = g.planes[1], t2 = g.planes[2];
    for (u64 m = g.us; m; m &= m - 1) {
        const unsigned s = first(m), type = unsigned(t0 >> s & 1) | unsigned(t1 >> s & 1) << 1 | unsigned(t2 >> s & 1) << 2;
        const u64 from = m & -m;
        u64 twice = 0, goal;
        if (type == PAWN) {
            const u64 push = (White ? from << 8 : from >> 8) & ~all;
            twice = (White ? (push & RANK << 16) << 8 : (push & RANK << 40) >> 8) & ~all;
            goal = (TAB.pawn[White][s] & (g.them | g.step)) | push | twice;
        } else {
            goal = reach(s, type, all) & ~g.us;
        }
        Game h = g;
        h.from = from;
        h.man = type | (White ? 0 : BLACK);
        for (; goal; goal &= goal - 1) {
            h.to = goal & -goal;
            h.kind = type != PAWN ? PLAIN : h.to == twice ? TWICE : h.to == g.step ? PASSANT : PLAIN;
            take(h);
        }
        if (type == KING && (g.still & CORNER << 4))
            for (const u64 rook : {CORNER, CORNER << 7}) {
                const bool east = rook > CORNER;
                const u64 way = east ? from << 1 | from << 2 : from >> 1 | from >> 2, free = east ? way : way | from >> 3;
                if (!(g.still & rook) || (all & free))
                    continue;
                bool safe = true;   // the king passes no attacked square. He is not in check, since nobody asks for positions in check
                for (u64 w = way; w; w &= w - 1) {
                    const u64 to = w & -w, move = from | to;
                    safe &= !hit(all ^ move, t0 ^ move, t1, t2 ^ move, White ? g.planes[3] : g.planes[3] ^ move, White);
                }
                if (safe) {
                    h.to = rook;
                    h.kind = CASTLE;
                    take(h);
                }
            }
    }
}

// Writes the position that a move led to, where the side White is to move now
template <bool White> void write(Rows& out, const Game& g, unsigned clock, int bound)
{
    std::int16_t* const list = out.move + out.n * MOST;
    int n = 0;
    each_move<White>(g, [&](Game h) {
        const int code = int(first(h.from) | first(h.to) << 6 | (h.kind >= PASSANT ? h.kind == CASTLE ? 2 : 3 : 0) << 12);
        if (tried<White>(h)) {
            if (n < MOST)
                list[n] = std::int16_t(code);
            ++n;
        }
    });
    if (!n || n > MOST)
        return;
    std::fill(list + n, list + MOST, std::int16_t(-1));
    const u64 all = g.us | g.them, t0 = g.planes[0], t1 = g.planes[1], t2 = g.planes[2], black = g.planes[3];
    u8* const p = out.row + 34 * out.n;
    std::memset(p, 0, 34);
    const u64 squares = __builtin_bswap64(all);
    std::memcpy(p, &squares, 8);
    const u64 pawn = White ? g.step >> 8 : g.step << 8;   // the one that has just made a double step and can be taken
    int k = 0;
    for (u64 m = all; m; m &= m - 1, ++k) {
        const unsigned s = first(m), type = unsigned(t0 >> s & 1) | unsigned(t1 >> s & 1) << 1 | unsigned(t2 >> s & 1) << 2, dark = unsigned(black >> s & 1);
        const u64 at = m & -m;
        unsigned code = 2 * type + dark;
        if (at & pawn)
            code = 12;
        else if (type == ROOK && (at & g.still) && (g.still & 1ull << (dark ? 60 : 4)))   // a rook keeps its bit when the king has moved
            code = 13 + dark;
        else if (type == KING && dark && !White)
            code = 15;
        p[8 + k / 2] |= u8(code << (4 * (k & 1)));
    }
    p[28] = u8(OFF >> 8);
    p[29] = u8(OFF & 255);
    p[30] = u8(clock >> 8);
    p[31] = u8(clock & 255);
    out.before[out.n++] = std::int16_t(bound);
}

// One quiet move of a position's side to move, White or Black, if one is found that leads to a quiet position
template <bool White> void step_off(Rows& out, const Game& g, unsigned clock, u64& dice)
{
    Game list[256];
    unsigned n = 0;
    each_move<White>(g, [&](const Game& h) {
        const bool last = (h.man & 7) == PAWN && (h.to & (RANK | RANK << 56));
        if (!(h.to & g.them) && h.kind < PASSANT && !last && n < 256)
            list[n++] = h;
    });
    for (unsigned tries = 0; n && tries < 8; ++tries) {
        Game h = list[u64(roll(dice)) * n >> 32];
        const bool pawn = (h.man & 7) == PAWN;
        if (!tried<White>(h) || in_check(h.us | h.them, h.planes[0], h.planes[1], h.planes[2], h.planes[3], !White) || pending<!White>(h))
            continue;
        return write<!White>(out, h, pawn ? 0 : clock + 1, -g.score);
    }
}

struct Draw {
    u64 dice;
    u32 chance;
};

template <bool White> FN void look(Rows& out, const Game& g, unsigned clock, Draw& d)
{
    if (roll(d.dice) >= d.chance || out.n == out.room || g.score == SKIP || std::abs(g.score) > 1500 || (g.to & g.them) || g.kind == PASSANT)
        return;
    if (!in_check(g.us | g.them, g.planes[0], g.planes[1], g.planes[2], g.planes[3], White))
        step_off<White>(out, g, clock, d.dice);
}

// Moves since the last capture or pawn's move, after the move that stands in g
FN unsigned counted(const Game& g, unsigned clock)
{
    const bool pawn = !(g.from & (g.planes[0] | g.planes[1] | g.planes[2]));
    return pawn || (g.to & g.them) ? 0 : clock + 1;
}

// Follows a game as follow() in feed.cpp does and looks at each of its positions
template <bool White> const u8* walk(Rows& out, Game g, u8* at, const u8* text, const u8* end, unsigned plies, unsigned clock, Draw& d)
{
    for (;;) {
        clock = counted(g, clock);
        make<White>(g, at);
        if (!next<!White>(g, at, text))
            return nullptr;
        look<!White>(out, g, clock, d);
        if (!--plies)
            break;
        clock = counted(g, clock);
        make<!White>(g, at);
        if (!next<White>(g, at, text))
            return nullptr;
        look<White>(out, g, clock, d);
        if (!--plies)
            break;
        if (text + (g.bit >> 3) > end)
            return nullptr;
    }
    text += (g.bit + 7) >> 3;
    return text > end ? nullptr : text;
}

// The first position of a game with its move, see read_chunk() in feed.cpp. at: the men by square. plies: moves that follow
bool read_head(const u8* p, Game& g, u8* at, unsigned& plies, unsigned& clock)
{
    const u64 all = be64(p), low = le64(p + 8), high = le64(p + 16);
    if (count(all) - 2 > 30)
        return false;
    u64 b[4];
    for (int k = 0; k < 4; ++k)
        b[k] = _pdep_u64(_pext_u64(low, NIBBLES << k) | _pext_u64(high, NIBBLES << k) << 16, all);
    const u64 more = b[3] & b[2], rook_w = more & ~b[1] & b[0], rook_b = more & b[1] & ~b[0], king_b = more & b[1] & b[0];
    const u64 t0 = b[1] | (more & b[0]), t1 = (b[2] & ~more) | rook_w | rook_b, t2 = (b[3] & ~more) | king_b;
    const u64 black = (b[0] & ~more) | (more & b[1]) | (more & ~b[1] & ~b[0] & ~(RANK << 24));
    const unsigned move = be16(p + 24);
    clock = be16(p + 30);
    plies = be16(p + 32);
    g.us = king_b ? black : all & ~black;
    g.them = all ^ g.us;
    g.still = rook_w | rook_b | (rook_w ? 1ull << 4 : 0) | (rook_b ? 1ull << 60 : 0);
    g.step = g.bit = 0;
    g.from = 1ull << (move >> 8 & 63);
    g.to = move ? 1ull << (move >> 2 & 63) : 0;
    g.score = unzip(be16(p + 26));
    g.planes = v4{t0, t1, t2, black};
    std::memset(at, NOBODY, 72);
    for (u64 m = all; m; m &= m - 1) {
        const unsigned s = first(m);
        at[s] = u8((t0 >> s & 1) | (t1 >> s & 1) << 1 | (t2 >> s & 1) << 2 | (black >> s & 1) << 3);
    }
    g.man = at[first(g.from)];
    g.kind = PLAIN;
    if (move >> 14 == 1)
        g.man = (g.man & BLACK) | (KNIGHT + (move & 3));
    else if (move >> 14 == 2)
        g.kind = CASTLE;
    else if (move >> 14 == 3)
        g.kind = PASSANT;
    else if ((g.man & 7) == PAWN && (g.from << 16 == g.to || g.to << 16 == g.from))
        g.kind = TWICE;
    return !plies || g.to;
}

// A chunk without its header
bool walk_chunk(Rows& out, const u8* p, const u8* end, Draw& d)
{
    while (end - p >= 34) {
        u8 at[72];
        unsigned plies, clock;
        Game g;
        if (!read_head(p, g, at, plies, clock))
            return false;
        p += 34;
        if (!plies)
            continue;
        p = g.us & g.planes[3] ? walk<false>(out, g, at, p, end, plies, clock, d) : walk<true>(out, g, at, p, end, plies, clock, d);
        if (!p)
            return false;
    }
    return true;
}

}   // namespace

extern "C" {

// Chunks with their headers, one after the other. chance: how many of 2 to the 32 positions give a row. Gives the number of rows, -1 for broken data
i64 off_rows(const u8* chunks, u64 bytes, u64 seed, u32 chance, u8* row, std::int16_t* move, std::int16_t* before, i64 room)
{
    Rows out{row, move, before, 0, room};
    Draw d{mix(seed), chance};
    std::vector<u8> copy;
    for (u64 at = 0; at + 8 <= bytes;) {
        u32 n;
        std::memcpy(&n, chunks + at + 4, 4);
        copy.assign(chunks + at + 8, chunks + at + 8 + n);
        copy.resize(n + 64);
        if (!walk_chunk(out, copy.data(), copy.data() + n, d))
            return -1;
        at += 8 + u64(n);
    }
    return out.n;
}

int off_most() { return MOST; }

}   // extern "C"
