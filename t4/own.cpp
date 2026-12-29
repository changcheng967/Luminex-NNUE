// Positions out of our own test games, as rows that wait for Leela's value: games between versions of the engine from openings that people play, which Leela's own games hardly touch. The kinds
// in which our network is farther from Leela than Stockfish's (20,800 positions of a match, December 2026) come with a higher chance than the rest. And positions that our engine's search
// meets when it begins in such a game, own_roots() and own_met().
//
// Then positions of those games that were changed in a way that no move does it, own_changed(). A man is gone, stands elsewhere, or the other side is to move, and the choice is chance alone. In games
// everything hangs together: where a king stands, which pawns are left, who is ahead. A change by chance takes one thing out of that, so its worth can be told from the rest, as in an experiment.
//
// The same rows go into a file of our own format, where they stand beside the games that they come from and keep all that Leela says of them, see ../luxpack.
//
// Build: g++ -O3 -march=native -std=c++20 -shared -fPIC -pthread own.cpp -o libown.so -lcurl -lzstd
#include "search.cpp"

#include <tuple>

#include "../luxpack/luxpack.h"

namespace {

enum : int { WINGS = 1, BARE = 2, FAR = 4, LOCKED = 8, MIDDLE = 16, STEPPED = 32, MET = 64 };   // STEPPED: one quiet move off the game, MET: in a search of our engine
constexpr unsigned FIRST = 8100;   // the ply of a row is this and its kinds
constexpr int CASTLING = 2;        // the kind of such a move in a row's list
enum : int { GONE, KING_ELSEWHERE, MAN_ELSEWHERE, OTHER_TO_MOVE, WALK };   // what own_changed() does to a position
constexpr unsigned CHANGED = 8400; // the ply of such a row is this, 32 for each of them and its kinds

// A file and its neighbours
FN u64 around(unsigned file) { return FILE_A << file | (file ? FILE_A << (file - 1) : 0) | (file < 7 ? FILE_A << (file + 1) : 0); }

int kinds_of(const Board& b)
{
    const u64 t0 = b.planes[0], t1 = b.planes[1], t2 = b.planes[2], black = b.planes[3];
    const u64 pawns = b.all & ~(t0 | t1 | t2), queens = t2 & ~t0, kings = t0 & t2;
    const int men = int(count(b.all));
    if (men < 13)
        return 0;
    int k = men < 24 ? MIDDLE : 0;
    const u64 own[2] = {pawns & ~black, pawns & black};
    if (count(own[0] << 8 & own[1]) > 2)
        k |= LOCKED;
    const unsigned at[2] = {first(kings & ~black), first(kings & black)};
    if (queens) {
        if (std::abs(int(at[0] & 7) - int(at[1] & 7)) > 3)
            k |= WINGS;
        const u64 row[2] = {RANK << (at[0] & 56), RANK << (at[1] & 56)};
        const u64 two[2] = {row[0] << 8 | row[0] << 16, row[1] >> 8 | row[1] >> 16};   // the two ranks before each king, what falls off the board is gone
        if (!(own[0] & around(at[0] & 7) & two[0]) || !(own[1] & around(at[1] & 7) & two[1]))
            k |= BARE;
    }
    for (int c = 0; c < 2; ++c)
        for (u64 m = own[c] & (c ? RANK << 8 | RANK << 16 : RANK << 40 | RANK << 48); m; m &= m - 1) {
            const unsigned s = first(m);
            const u64 ahead = c ? (1ull << (s & 56)) - 1 : s < 56 ? ~0ull << ((s & 56) + 8) : 0;
            if (!(own[!c] & around(s & 7) & ahead))
                k |= FAR;
        }
    return k;
}

struct Seen {   // positions that have given a row, so that none comes twice
    std::vector<u64> table = std::vector<u64>(size_t(1) << 26);
    bool add(u64 key)
    {
        key |= 1;
        for (size_t i = key >> 38;; i = (i + 1) & (table.size() - 1)) {
            if (table[i] == key)
                return false;
            if (!table[i]) {
                table[i] = key;
                return true;
            }
        }
    }
};

// What becomes a luxpack file: a family is a game with its rows, or a position that a search has met. The rows come in the order in which they are given to the caller
struct Tale {
    luxpack::Pack pack;
    i64 source = 0;

    static luxpack::Position position(const Board& b)
    {
        luxpack::Position p;
        for (int k = 0; k < 4; ++k)
            p.planes[k] = b.planes[k];
        p.all = b.all;
        p.still = b.still & (1ull | 1ull << 7 | 1ull << 56 | 1ull << 63);
        p.step = b.step;
        p.clock = std::min(b.clock, 255);
        p.black = !b.white;
        return p;
    }
    void begin(const Board& b, i64 number)
    {
        end();
        pack.families.emplace_back();
        pack.families.back().root = position(b);
        pack.families.back().source = source;
        pack.families.back().number = number;
        given = false;
    }
    void move(int code, bool beside = false)
    {
        luxpack::Node n;
        n.move = {u8(code & 63), u8(code >> 6 & 63), u8(code >> 12)};
        n.type = beside ? luxpack::BESIDE : luxpack::ON_THE_WAY;
        pack.nodes.push_back(n);
        ++pack.families.back().nodes;
        given |= beside;
    }
    void row()   // the position that the line has reached is one
    {
        luxpack::Family& f = pack.families.back();
        if (f.nodes)
            pack.nodes.back().type = luxpack::KEPT;
        else
            f.row = true;
        given = true;
    }
    void end()   // a game without a row leaves nothing
    {
        if (pack.families.empty() || given)
            return;
        pack.nodes.resize(pack.nodes.size() - pack.families.back().nodes);
        pack.families.pop_back();
        given = true;
    }
    bool given = true;
};

struct Own {
    Seen seen;
    std::unique_ptr<Tale> tale;   // null when no file of our own is wanted
    u64 dice;
    u32 chance[6];   // of 2 to the 32: that a rare kind is chosen, the middle, any other, then that it gives a row with a quiet move made, and that it gives one itself. The last one
                     // comes on top for 12 men and fewer: games are full of such positions, our searches ask less about them, and an error costs least there
    i64 games = 0, broken = 0, positions = 0, roots = 0;
    bool sharp = false;   // own_met() gives the positions where something can be won by one capture, and not the calm ones
    unsigned turn = 0, turns = 0;   // where several passes go over the same games, which of them this is and how many there are: each makes other moves by chance
};

FN bool wanted(const Board& b, bool sharp)   // no check, and something to win by one capture, or nothing
{
    const Game g = game_of(b);
    return !hit(b.all, b.planes[0], b.planes[1], b.planes[2], b.planes[3], b.white) && (b.white ? pending<true>(g) : pending<false>(g)) == sharp;
}

FN bool calm(const Board& b) { return wanted(b, false); }

// Writes a row, and its legal moves in the order in which a luxpack file counts them. False when it gives none
bool give(Own& o, Rows& out, const Board& b, int kind, unsigned from = FIRST)
{
    const i64 before = out.n;
    if (out.n == out.room || !o.seen.add(b.key))
        return false;
    b.white ? write<true>(out, game_of(b), unsigned(b.clock), 0) : write<false>(out, game_of(b), unsigned(b.clock), 0);
    if (out.n > before) {
        const unsigned ply = from + unsigned(kind);
        out.row[34 * before + 28] = u8(ply >> 8);
        out.row[34 * before + 29] = u8(ply & 255);
        std::int16_t* const list = out.move + before * MOST;
        int n = 0;
        luxpack::Legal(luxpack::turned(Tale::position(b))).each([&](luxpack::Move m) {
            const int turn = b.white ? 0 : 56;
            if (n < MOST)
                list[n++] = std::int16_t((m.from ^ turn) | (m.to ^ turn) << 6 | m.kind << 12);
        });
    }
    return out.n > before;
}

void look_at(Own& o, Rows& out, const Board& b)
{
    ++o.positions;
    const int kind = kinds_of(b);
    if (roll(o.dice) >= o.chance[kind & ~MIDDLE ? 0 : kind ? 1 : 2] || (count(b.all) < 13 && roll(o.dice) >= o.chance[5]) || !calm(b))
        return;
    if (roll(o.dice) <= o.chance[4] && give(o, out, b, kind) && o.tale)
        o.tale->row();
    if (roll(o.dice) >= o.chance[3])
        return;
    std::vector<Game> quiet;
    legal_moves(b, [&](const Game& h, int how) {
        if (!how && !(h.to & h.them))
            quiet.push_back(h);
    });
    std::vector<unsigned> order;
    if (o.turns) {   // the same order by chance in every pass, and each takes the next one of its own
        u64 dice = mix(b.key);
        for (unsigned i = 0; i < quiet.size(); ++i) {
            order.push_back(i);
            std::swap(order[i], order[u64(roll(dice)) * (i + 1) >> 32]);
        }
    }
    for (unsigned tries = 0; tries < 8 && !quiet.empty(); ++tries) {
        const size_t next = o.turns ? o.turn + tries * o.turns : u64(roll(o.dice)) * quiet.size() >> 32;
        if (next >= quiet.size())
            break;
        const Game& h = quiet[o.turns ? order[next] : next];
        const Board n = after(b, h);
        if (!calm(n))
            continue;
        if (give(o, out, n, kinds_of(n) | STEPPED) && o.tale)
            o.tale->move(int(first(h.from) | first(h.to) << 6), true);
        return;
    }
}

FN unsigned one_of(u64 set, u64& dice) { return first(_pdep_u64(1ull << (u64(roll(dice)) * count(set) >> 32), set)); }

// Takes the man off a square and gives him: his type, and 8 for Black
unsigned take_off(Board& b, unsigned s)
{
    unsigned man = 0;
    for (int k = 0; k < 4; ++k) {
        man |= unsigned(b.planes[k] >> s & 1) << k;
        b.planes[k] &= ~(1ull << s);
    }
    b.all &= ~(1ull << s);
    b.still &= ~(1ull << s);
    return man;
}

void put_on(Board& b, unsigned s, unsigned man)
{
    for (int k = 0; k < 4; ++k)
        b.planes[k] |= u64(man >> k & 1) << s;
    b.all |= 1ull << s;
}

// Fills n with the board after a change by chance, or says that this try gives no quiet one:
//   GONE             any man but a king is off the board, half of the time one of the other side too
//   KING_ELSEWHERE   a king stands on another square, on one of his first two ranks as long as there are 13 men
//   MAN_ELSEWHERE    another man does, a pawn on any of the ranks that pawns have
//   OTHER_TO_MOVE    the side that has just moved is to move again
//   WALK             two or three quiet moves by chance, one after the other
bool changed(const Board& b, int how, u64& dice, Board& n)
{
    const u64 black = b.planes[3], kings = b.planes[0] & b.planes[2];
    n = b;
    if (how == WALK) {
        for (unsigned left = 2 + (roll(dice) & 1); left; --left) {
            std::vector<Game> quiet;
            legal_moves(n, [&](const Game& h, int kind) {
                if (!kind && !(h.to & h.them))
                    quiet.push_back(h);
            });
            if (quiet.empty())
                return false;
            n = after(n, quiet[u64(roll(dice)) * quiet.size() >> 32]);
        }
        return calm(n);
    }
    n.step = 0;
    n.clock = 0;
    if (how == GONE) {
        const unsigned s = one_of(b.all & ~kings, dice);
        take_off(n, s);
        const u64 others = (black >> s & 1 ? b.all & ~black : black) & ~kings;
        if ((roll(dice) & 1) && others)
            take_off(n, one_of(others, dice));
    } else if (how == OTHER_TO_MOVE) {
        n.white = !b.white;
    } else {
        const unsigned s = one_of(how == KING_ELSEWHERE ? kings : b.all & ~kings, dice), man = take_off(n, s);
        u64 free = ~b.all;
        if ((man & 7) == PAWN)
            free &= ~(RANK | RANK << 56);
        else if (how == KING_ELSEWHERE && count(b.all) > 12)
            free &= man & BLACK ? RANK << 48 | RANK << 56 : RANK | RANK << 8;
        if (!free)
            return false;
        put_on(n, one_of(free, dice), man);
    }
    if (!(n.still & 1ull << 4) || !(n.still & (1ull | 1ull << 7)))
        n.still &= ~RANK;
    if (!(n.still & 1ull << 60) || !(n.still & (1ull << 56 | 1ull << 63)))
        n.still &= ~(RANK << 56);
    n.key = key_of(n);
    return !hit(n.all, n.planes[0], n.planes[1], n.planes[2], n.planes[3], !n.white) && calm(n);   // the side that has moved left no king to take
}

void change(Own& o, Rows& out, const Board& b, int how)
{
    ++o.positions;
    if (roll(o.dice) >= o.chance[0] || (count(b.all) < 13 && roll(o.dice) >= o.chance[5]) || !(b.all & ~(b.planes[0] & b.planes[2])) || !calm(b))
        return;
    Board n;
    for (int tries = how == OTHER_TO_MOVE ? 1 : 8; tries; --tries)
        if (changed(b, how, o.dice, n)) {
            if (give(o, out, n, kinds_of(n), CHANGED + 32 * unsigned(how)) && o.tale) {
                o.tale->begin(n, o.games - 1);
                o.tale->row();
            }
            return;
        }
}

// A position that a search has met, the line that told of it, and the way there from its root if that is known
struct Met {
    Board b;
    std::int32_t line = 0;
    std::vector<luxpack::Way> way;
    bool known = false;
};

// The position of such a line. Its FEN may name the square behind a pawn where nobody can take it
Board read_met(const std::string& line)
{
    Board b = read_fen(line.substr(0, line.find(" moves")));
    if (b.step) {
        const Game g = game_of(b);
        const u64 pawn = b.white ? b.step >> 8 : b.step << 8, beside = ((pawn & ~FILE_A) >> 1 | (pawn & ~FILE_H) << 1) & g.us;
        b.step = beside ? passant(b.planes, g.us, g.them, b.step, pawn, beside) : 0;
        b.key = key_of(b);
    }
    return b;
}

// Reads a way as our engine writes it, and whether it leads from the root to this very position. The move of a child that was only looked at stands for another one, so some do not
bool way_to(const Board& root, const std::string& words, const Board& b, std::vector<luxpack::Way>& way)
{
    luxpack::Line l;
    l.begin(Tale::position(root));
    try {
        for (size_t at = words.find_first_not_of(' '); at != std::string::npos; at = words.find_first_not_of(' ', words.find(' ', at))) {
            const std::string w = words.substr(at, words.find(' ', at) - at);
            luxpack::Way m{0, 0, luxpack::PASS};
            if (w != "0000") {
                if (w.size() < 4)
                    return false;
                m = {u8(w[0] - 'a' + 8 * (w[1] - '1')), u8(w[2] - 'a' + 8 * (w[3] - '1')), 0};
                if (m.from > 63 || m.to > 63 || !(l.p.all >> m.from & 1) || bool(l.p.planes[3] >> m.from & 1) != l.p.black)
                    return false;
                const unsigned man = luxpack::kind_at(luxpack::Board{l.p.planes[0], l.p.planes[1], l.p.planes[2]}, m.from);
                if (w.size() > 4)
                    m.kind = u8(luxpack::PROMOTE + std::string("pnbrq").find(w[4]));
                else if (man == luxpack::KING && std::abs(int(m.from) - int(m.to)) == 2)
                    m.kind = luxpack::CASTLE, m.to = u8((m.from & 56) + (m.to > m.from ? 7 : 0));
                else if (man == luxpack::PAWN && (m.from & 7) != (m.to & 7) && !(l.p.all >> m.to & 1))
                    m.kind = luxpack::PASSANT;
            }
            l.make(m);
            way.push_back(m);
            if (words.find(' ', at) == std::string::npos)
                break;
        }
    } catch (const std::exception&) {
        return false;
    }
    const luxpack::Position p = Tale::position(b);
    bool same = l.p.all == p.all && l.p.black == p.black;
    for (int k = 0; k < 4; ++k)
        same &= l.p.planes[k] == p.planes[k];
    return same;
}

// The rows of one search. In a luxpack file they are one family: the ways in their order, so that what two of them have in common is told once. A position whose way is not known stands alone
void give_search(Own& o, Rows& out, const Board& root, std::vector<Met>& met, std::int32_t* of)
{
    const auto before = [](const luxpack::Way& a, const luxpack::Way& b) { return std::tie(a.from, a.to, a.kind) < std::tie(b.from, b.to, b.kind); };
    const auto alike = [](const luxpack::Way& a, const luxpack::Way& b) { return a.from == b.from && a.to == b.to && a.kind == b.kind; };
    std::stable_sort(met.begin(), met.end(), [&](const Met& a, const Met& b) {
        return a.known != b.known ? a.known : a.known && std::lexicographical_compare(a.way.begin(), a.way.end(), b.way.begin(), b.way.end(), before);
    });
    std::vector<const Met*> given;
    size_t at = 0;
    for (; at < met.size() && met[at].known; ++at)
        if (give(o, out, met[at].b, kinds_of(met[at].b) | MET)) {
            of[out.n - 1] = met[at].line;
            given.push_back(&met[at]);
        }
    if (o.tale && !given.empty()) {
        o.tale->begin(root, o.roots - 1);
        luxpack::Pack& k = o.tale->pack;
        std::vector<luxpack::Way> line;
        for (size_t i = 0; i < given.size(); ++i) {
            const std::vector<luxpack::Way>& w = given[i]->way;
            if (w.empty()) {
                k.families.back().row = true;
                continue;
            }
            const std::vector<luxpack::Way>* const next = i + 1 < given.size() ? &given[i + 1]->way : nullptr;
            const bool stays = next && next->size() > w.size() && std::equal(w.begin(), w.end(), next->begin(), alike);   // the next way goes on from here
            size_t same = 0;
            while (same < line.size() && same + 1 < w.size() && alike(line[same], w[same]))
                ++same;
            size_t back = line.size() - same;
            line.resize(same);
            for (size_t j = same; j < w.size(); ++j) {
                luxpack::Node n;
                n.move = w[j];
                n.back = u8(back);
                back = 0;
                n.type = j + 1 < w.size() ? luxpack::ON_THE_WAY : stays ? luxpack::KEPT : luxpack::BESIDE;
                k.nodes.push_back(n);
                ++k.families.back().nodes;
                if (n.type != luxpack::BESIDE)
                    line.push_back(w[j]);
            }
        }
        o.tale->given = true;
    }
    for (; at < met.size(); ++at)
        if (give(o, out, met[at].b, kinds_of(met[at].b) | MET)) {
            of[out.n - 1] = met[at].line;
            if (o.tale) {
                o.tale->begin(met[at].b, std::max<i64>(0, o.roots - 1));
                o.tale->row();
            }
        }
}

// The move that a word of a game stands for, as people write it: Nf3, exd5, R1e2, e8=Q+, O-O. Fills `next` with the board behind it and `code` with from, to and kind, or gives false
bool play(const Board& b, std::string w, Board& next, int& code)
{
    while (!w.empty() && std::strchr("+#!?", w.back()))
        w.pop_back();
    int type = PAWN, to = -1, promoted = 0, castle = 0, file = -1, rank = -1;
    if (w == "O-O" || w == "O-O-O" || w == "0-0" || w == "0-0-0") {
        castle = w.size() > 3 ? 2 : 1;
    } else {
        const char* const men = "PNBRQK";
        if (w.empty())
            return false;
        if (const char* p = std::strchr(men, w[0]); p && *p) {
            type = int(p - men);
            w.erase(0, 1);
        }
        if (const char* p = w.empty() ? nullptr : std::strchr(men, w.back()); p && *p) {
            promoted = int(p - men);
            w.pop_back();
            if (!w.empty() && w.back() == '=')
                w.pop_back();
        }
        if (w.size() < 2)
            return false;
        to = w[w.size() - 2] - 'a' + 8 * (w[w.size() - 1] - '1');
        for (size_t i = 0; i + 2 < w.size(); ++i)
            if (w[i] >= 'a' && w[i] <= 'h')
                file = w[i] - 'a';
            else if (w[i] >= '1' && w[i] <= '8')
                rank = w[i] - '1';
    }
    int found = 0;
    legal_moves(b, [&](const Game& h, int how) {
        const unsigned s = first(h.from), t = first(h.to);
        const int man = int(b.planes[0] >> s & 1) | int(b.planes[1] >> s & 1) << 1 | int(b.planes[2] >> s & 1) << 2;
        const bool good = castle ? how == 2 && (t > s) == (castle == 1)
                                 : how != 2 && man == type && int(t) == to && (how > 3 ? how - 3 : 0) == promoted && (file < 0 || int(s & 7) == file) && (rank < 0 || int(s >> 3) == rank);
        if (good && ++found == 1) {
            next = after(b, h);
            code = int(s | t << 6 | unsigned(how) << 12);
        }
    });
    return found == 1;
}

// Calls look(board, said) for the positions of a PGN file's games that lie more than `skip` plies behind the opening. said: pawns by the last comment, 99 for a mate. Before that heard(board, code) hears
// of each game's first position, with code -1, and of every move
template <class Look, class Heard> void read_games(Own& o, const char* text, u64 bytes, int skip, Look&& look, Heard&& heard)
{
    const char *p = text, *const end = text + bytes;
    const auto line_end = [&](const char* q) { const void* e = std::memchr(q, '\n', size_t(end - q)); return e ? static_cast<const char*>(e) : end; };
    std::string fen, last;
    while (p < end) {
        const char* e = line_end(p);
        if (*p == '[') {
            if (e - p > 6 && !std::memcmp(p, "[FEN \"", 6))
                fen.assign(p + 6, std::find(p + 6, e, '"'));
            p = e + (e < end);
            continue;
        }
        if (*p == '\n' || *p == '\r') {
            ++p;
            continue;
        }
        // the moves, until an empty line or the next header
        Board b;
        bool good = true;
        try {
            b = read_fen(fen.empty() ? "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1" : fen);
        } catch (const std::exception&) {
            good = false;
        }
        fen.clear();
        ++o.games;
        if (good)
            heard(b, -1);
        float said = 0;
        for (int ply = 0; p < end && *p != '[';) {
            if (*p == ' ' || *p == '\n' || *p == '\r') {
                if (*p == '\n' && p + 1 < end && p[1] == '\n')
                    break;
                ++p;
            } else if (*p == '{') {
                const void* q = std::memchr(p, '}', size_t(end - p));
                if (q)
                    said = p[2] == 'M' ? 99.f : std::strtof(p + 1, nullptr);
                p = q ? static_cast<const char*>(q) + 1 : end;
            } else {
                const char* q = p;
                while (q < end && *q != ' ' && *q != '\n' && *q != '\r' && *q != '{')
                    ++q;
                const std::string word(p, q);
                p = q;
                if ((word[0] >= '0' && word[0] <= '9' && word[1] != '-') || word[0] == '*' || word == "1-0" || word == "0-1" || word == "1/2-1/2")
                    continue;
                if (!good)
                    continue;
                Board n;
                int code = 0;
                if (!play(b, word, n, code)) {
                    good = false;
                    last = word;
                    continue;
                }
                b = n;
                heard(b, code);
                if (++ply > skip)
                    look(b, said);
            }
        }
        o.broken += !good;
    }
    if (!last.empty())
        set_error("no move: " + last);
}

// A row's position
Board board_at(const u8* row)
{
    const u64 all = be64(row), low = le64(row + 8), high = le64(row + 16);
    u64 c[4];
    for (int j = 0; j < 4; ++j)
        c[j] = _pdep_u64(_pext_u64(low, NIBBLES << j) | _pext_u64(high, NIBBLES << j) << 16, all);
    const u64 more = c[3] & c[2], pawn = more & ~c[1] & ~c[0], rook_w = more & ~c[1] & c[0], rook_b = more & c[1] & ~c[0], king_b = more & c[1] & c[0];
    Board b{};
    b.all = all;
    b.planes = v4{c[1] | (more & c[0]), (c[2] & ~more) | rook_w | rook_b, (c[3] & ~more) | king_b, (c[0] & ~more) | (more & c[1]) | (pawn & ~(RANK << 24))};
    b.white = !king_b;
    b.still = rook_w | rook_b | (rook_w ? 1ull << 4 : 0) | (rook_b ? 1ull << 60 : 0);
    b.step = b.white ? pawn << 8 : pawn >> 8;   // the square behind the other side's pawn
    b.clock = int(be16(row + 30));
    return b;
}

}   // namespace

extern "C" {

// tale: rows are kept for a luxpack file as well, with this number for where they come from. -1 for none
void* own_open(u64 seed, const u32* chance, i64 tale)
{
    auto* o = new Own;
    if (tale >= 0) {
        o->tale = std::make_unique<Tale>();
        o->tale->source = tale;
    }
    o->dice = mix(seed);
    std::copy_n(chance, 6, o->chance);
    return o;
}

// This is pass `turn` of `turns` over the same games
void own_turn(void* h, unsigned turn, unsigned turns)
{
    static_cast<Own*>(h)->turn = turn;
    static_cast<Own*>(h)->turns = turns;
}

void own_close(void* h) { delete static_cast<Own*>(h); }

// The games of a PGN file. skip: plies behind the opening that are left out. about: games, those with a word that is no move, positions. Gives the number of rows
i64 own_rows(void* h, const char* text, u64 bytes, int skip, u8* row, std::int16_t* move, std::int16_t* before, i64 room, i64* about)
{
    Own& o = *static_cast<Own*>(h);
    Rows out{row, move, before, 0, room};
    read_games(o, text, bytes, skip, [&](const Board& b, float) { look_at(o, out, b); }, [&](const Board& b, int code) {
        if (o.tale)
            code < 0 ? o.tale->begin(b, o.games - 1) : o.tale->move(code);
    });
    if (o.tale)
        o.tale->end();
    about[0] = o.games;
    about[1] = o.broken;
    about[2] = o.positions;
    return out.n;
}

// The same for positions of those games after a change by chance. A position is taken by the first of the chances, with 12 men and fewer by the last one on top
i64 own_changed(void* h, const char* text, u64 bytes, int skip, int how, u8* row, std::int16_t* move, std::int16_t* before, i64 room, i64* about)
{
    Own& o = *static_cast<Own*>(h);
    Rows out{row, move, before, 0, room};
    read_games(o, text, bytes, skip, [&](const Board& b, float) { change(o, out, b, how); }, [](const Board&, int) {});
    about[0] = o.games;
    about[1] = o.broken;
    about[2] = o.positions;
    return out.n;
}

// Positions of those games where no side is five pawns ahead, as lines of FEN: with 13 men and more by the first of the chances, with fewer by the second. Gives the bytes written
i64 own_roots(void* h, const char* text, u64 bytes, int skip, char* fens, i64 room)
{
    Own& o = *static_cast<Own*>(h);
    i64 n = 0;
    read_games(o, text, bytes, skip, [&](const Board& b, float said) {
        if (std::abs(said) > 5 || roll(o.dice) >= o.chance[count(b.all) < 13])
            return;
        const std::string s = fen_of(b) + '\n';
        if (n + i64(s.size()) <= room) {
            std::memcpy(fens + n, s.data(), s.size());
            n += i64(s.size());
        }
    }, [](const Board&, int) {});
    return n;
}

// Rows out of lines that our engine's searches have written: "root FEN" where one begins, then "FEN moves e2e4 0000 ..." for a position that it has met, with the way there. about: positions, those that
// are none, and those whose way led somewhere else. Gives the number of rows
// take: a byte for each line, nought for one that is left out, or null. of: the line of each row
void own_sharp(void* h) { static_cast<Own*>(h)->sharp = true; }

i64 own_met(void* h, const char* text, u64 bytes, const u8* take, u8* row, std::int16_t* move, std::int16_t* before, std::int32_t* of, i64 room, i64* about)
{
    Own& o = *static_cast<Own*>(h);
    Rows out{row, move, before, 0, room};
    Board root{};
    bool rooted = false;
    std::vector<Met> met;
    const auto over = [&] {
        give_search(o, out, root, met, of);
        met.clear();
    };
    std::int32_t at = -1;
    for (const char *p = text, *const end = text + bytes; p < end;) {
        const char* const e = std::find(p, end, '\n');
        std::string line(p, e);
        p = e + (e < end);
        ++at;
        const bool begins = !line.compare(0, 5, "root ");
        if (begins) {
            over();
            line.erase(0, 5);
        } else {
            ++about[0];
        }
        const size_t way = line.find(" moves");
        Met m;
        m.line = at;
        try {
            m.b = read_met(line);
        } catch (const std::exception&) {
            about[1] += !begins;
            rooted &= !begins;
            continue;
        }
        const Board& b = m.b;
        if (begins) {
            root = b;
            rooted = true;
            ++o.roots;
        } else if ((!take || take[at]) && wanted(b, o.sharp)) {
            m.known = rooted && way != std::string::npos && way_to(root, line.substr(way + 6), b, m.way);
            about[2] += rooted && !m.known;
            met.push_back(std::move(m));
        }
    }
    over();
    return out.n;
}

// Rows as lines of FEN, for an engine. Gives the bytes written
i64 own_lines(const u8* row, i64 n, char* out, i64 room)
{
    i64 k = 0;
    for (; n > 0; --n, row += 34) {
        const std::string s = fen_of(board_at(row)) + '\n';
        if (k + i64(s.size()) > room)
            break;
        std::memcpy(out + k, s.data(), s.size());
        k += i64(s.size());
    }
    return k;
}

// What Leela said of the next n rows, in their order: won less lost and drawn for the side to move, the place of her best move among the legal ones and the level of each, see luxpack.h. row and move:
// as own_rows() gave them
void own_said(void* h, const u8* row, const std::int16_t* move, i64 n, const float* q, const float* d, const std::int16_t* best, const u8* level, const std::int16_t* found)
{
    luxpack::Pack& k = static_cast<Own*>(h)->tale->pack;
    for (i64 i = 0; i < n; ++i, row += 34, move += MOST, level += MOST) {
        luxpack::Said s;
        s.won = u16(luxpack::value_step(q[i]));
        s.drawn = u8(luxpack::drawn_step(d[i], s.won));
        while (s.moves < MOST && move[s.moves] >= 0)
            ++s.moves;
        s.best = u8(best[i]);
        s.found = found[i] < 0 ? 255 : u8(found[i]);
        const int m = move[best[i]], kind = m >> 12;
        s.flags = u8(kind == 3 || kind > 3 || (kind != 2 && (be64(row) >> (m >> 6 & 63) & 1)));   // LOUD. No row is in check
        k.said.push_back(s);
        k.levels.insert(k.levels.end(), level, level + s.moves);
    }
}

// Writes the luxpack file. kinds: what a row on the line and one beside it are. Gives its rows, or -1 and feed_error()
i64 own_write(void* h, const char* path, const char* text, int kept, int beside)
{
    try {
        luxpack::Pack& k = static_cast<Own*>(h)->tale->pack;
        for (luxpack::Family& f : k.families)
            f.kept = u8(kept), f.beside = u8(beside);
        luxpack::Writer w(path, text);
        w.add(k);
        w.close();
        return i64(w.rows);
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    }
}

int own_kinds(const char* fen) { return kinds_of(read_fen(fen)); }

// For each line of a text as own_met() reads it the position and " moves" with its quiet moves, those that take nothing and promote no pawn, if it is of the wanted kind and has some, else an empty line.
// Gives the bytes written
i64 own_ask(void* h, const char* text, u64 bytes, char* out, i64 room)
{
    const Own& o = *static_cast<Own*>(h);
    i64 k = 0;
    for (const char *p = text, *const end = text + bytes; p < end;) {
        const char* const e = std::find(p, end, '\n');
        const std::string line(p, e);
        p = e + (e < end);
        std::string s, calm;
        try {
            if (line.compare(0, 5, "root ")) {
                const Board b = read_met(line);
                if (wanted(b, o.sharp)) {
                    legal_moves(b, [&](const Game& g, int how) {
                        const int code = code_of(g), from = code & 63, kind = how | code >> 12;
                        int to = code >> 6 & 63;
                        if (kind == CASTLING)
                            to = to > from ? from + 2 : from - 2;
                        else if (kind || b.all >> to & 1)
                            return;
                        calm += {' ', char('a' + (from & 7)), char('1' + (from >> 3)), char('a' + (to & 7)), char('1' + (to >> 3))};
                    });
                    if (!calm.empty())
                        s = fen_of(b) + " moves" + calm;
                }
            }
        } catch (const std::exception&) {
        }
        s += '\n';
        if (k + i64(s.size()) > room)
            return -1;
        std::memcpy(out + k, s.data(), s.size());
        k += i64(s.size());
    }
    return k;
}

// The rows behind one of each row's moves. take: its place in the row's list, or -1. known: 9 where there is such a row, 1 behind a mate, 0 behind a stalemate, -9 without a move. In all but the first case
// the row itself is given
void own_behind(const u8* row, const std::int16_t* move, const std::int16_t* take, i64 n, u8* behind, float* known)
{
    std::int16_t reply[MOST], bound[1];
    for (; n > 0; --n, row += 34, move += MOST, ++take, behind += 34, ++known) {
        std::memcpy(behind, row, 34);
        *known = -9;
        if (*take < 0)
            continue;
        const Board b = board_at(row);
        legal_moves(b, [&](const Game& h, int how) {
            if (move[*take] != std::int16_t(code_of(h) | how << 12))
                return;
            const Board c = after(b, h);
            Rows out{behind, reply, bound, 0, 1};
            c.white ? write<true>(out, game_of(c), unsigned(c.clock), 0) : write<false>(out, game_of(c), unsigned(c.clock), 0);
            *known = out.n ? 9.0f : hit(c.all, c.planes[0], c.planes[1], c.planes[2], c.planes[3], c.white) ? 1.0f : 0.0f;
        });
    }
}

}   // extern "C"
