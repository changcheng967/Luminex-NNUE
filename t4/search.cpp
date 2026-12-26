// A search with Leela's network over many positions at once, for the question what a game's moves were worth. search.py builds this file and runs the network.
//
// Every tree belongs to a stretch of a game. It searches one position after the other: when a position has its visits, the game's own move is made, and what stands below that move is kept. In each
// round every tree gives one leaf, so the card gets a full batch and no tree has to guess ahead. The rules are those of lc0 v0.32.1 with its default values: PUCT (Rosin 2011, Silver and others 2017)
// with a growing constant, moves that nobody has tried start a little below their parent, policy with a temperature, a position that comes back inside the search is a draw, mates and
// stalemates are known. What it leaves out: the moves left, noise, and endgames that spread their proof upwards.
//
// Build: g++ -O3 -march=native -std=c++20 -shared -fPIC -pthread search.cpp -o libsearch.so -lcurl
#include "offpath.cpp"

#include <array>

namespace {

constexpr float CPUCT = 1.745f, GROWTH = 3.894f, BASE = 38739.f, UNTRIED = 0.33f;
constexpr int WIDEST = 224, PAST = 7;   // legal moves of a position, boards before the one that is looked at

struct Board {   // White's side is not turned here, that is done on the way to the network
    v4u planes;
    u64 all, still, step, key;
    int clock;       // moves since a capture or a pawn's move
    int back;        // how often it has been there before
    bool white;      // to move
};

struct Edge {
    std::int16_t move;   // from, to and kind: 2 castling, 3 en passant, 4 to 7 a promotion to a knight, bishop, rook, queen
    float p;
    int child;
};

struct Node {
    Board b;
    int parent = -1, edges = -1, many = 0;   // many: legal moves, known once the network has looked or the game is over
    int n = 0;
    double q = 0, d = 0;                     // sums over the visits: won less lost for the side to move here, and drawn
    float q0 = 0, d0 = 0;                    // what the network said at its first look
    bool over = false;                       // the game ends here
};

u64 key_of(const Board& b)
{
    return mix(b.planes[0] ^ mix(b.planes[1] ^ mix(b.planes[2] ^ mix(b.planes[3] ^ mix(b.all ^ mix(b.still ^ mix(b.step * 2 + b.white)))))));
}

Game game_of(const Board& b)
{
    Game g;
    g.planes = b.planes;
    const u64 black = b.planes[3];
    g.us = b.white ? b.all & ~black : black;
    g.them = b.all ^ g.us;
    g.still = b.still;
    g.step = b.step;
    g.from = g.to = g.bit = 0;
    g.man = g.kind = 0;
    g.score = 0;
    return g;
}

int code_of(const Game& h) { return int(first(h.from) | first(h.to) << 6); }

// All legal moves of a position, each with its game after which the board is still the old one
template <bool White, class Take> void legal_moves(const Board& b, Take&& take)
{
    each_move<White>(game_of(b), [&](const Game& h) {
        if (h.kind == CASTLE && hit(b.all, b.planes[0], b.planes[1], b.planes[2], b.planes[3], White))
            return;
        Game after = h;
        if (!tried<White>(after))
            return;
        const bool last = (h.man & 7) == PAWN && (h.to & (White ? RANK << 56 : RANK));
        if (!last)
            return take(h, h.kind >= PASSANT ? h.kind == CASTLE ? 2 : 3 : 0);
        for (unsigned to = KNIGHT; to <= QUEEN; ++to) {
            Game p = h;
            p.man = (h.man & BLACK) | to;
            take(p, int(to) + 3);
        }
    });
}

template <class Take> void legal_moves(const Board& b, Take&& take) { b.white ? legal_moves<true>(b, take) : legal_moves<false>(b, take); }

// The board behind a legal move
Board after(const Board& b, const Game& h)
{
    Game g = h;
    u8 nobody[72];
    const int clock = int(counted(h, unsigned(b.clock)));
    b.white ? make<true>(g, nobody) : make<false>(g, nobody);
    Board n;
    n.planes = g.planes;
    n.all = g.us | g.them;
    n.still = g.still;
    if (!(n.still & 1ull << 4) || !(n.still & (1ull | 1ull << 7)))
        n.still &= ~RANK;
    if (!(n.still & 1ull << 60) || !(n.still & (1ull << 56 | 1ull << 63)))
        n.still &= ~(RANK << 56);
    n.step = g.step;
    n.white = !b.white;
    n.clock = clock;
    n.back = 0;
    n.key = key_of(n);
    return n;
}

bool nobody_can_mate(const Board& b)
{
    const u64 t0 = b.planes[0], t1 = b.planes[1], t2 = b.planes[2], pawns = b.all & ~(t0 | t1 | t2), knights = t0 & ~(t1 | t2), bishops = t1 & ~(t0 | t2), kings = t0 & t2;
    if (pawns || (b.all & ~(knights | bishops | kings)))
        return false;
    if (count(b.all) < 4)
        return true;
    constexpr u64 LIGHT = 0x55AA55AA55AA55AA;
    return !knights && (!(bishops & LIGHT) || !(bishops & ~LIGHT));
}

Board read_fen(const std::string& fen)
{
    Board b{};
    u64 p[4] = {};
    size_t i = 0;
    for (int s = 56; i < fen.size() && fen[i] != ' '; ++i) {
        const char c = fen[i];
        if (c == '/')
            s -= 16;
        else if (c >= '1' && c <= '8')
            s += c - '0';
        else {
            const size_t k = std::string("PNBRQKpnbrqk").find(c);
            if (k == std::string::npos || s < 0 || s > 63)
                throw std::runtime_error("no position: " + fen);
            for (int j = 0; j < 3; ++j)
                p[j] |= u64(k % 6 >> j & 1) << s;
            p[3] |= u64(k > 5) << s;
            b.all |= 1ull << s++;
        }
    }
    b.planes = v4{p[0], p[1], p[2], p[3]};
    char side = 'w', rights[8] = "-", step[8] = "-";
    int clock = 0;
    std::sscanf(fen.c_str() + i, " %c %7s %7s %d", &side, rights, step, &clock);
    b.white = side == 'w';
    for (const char* r = rights; *r; ++r)
        b.still |= *r == 'K' ? 1ull << 4 | 1ull << 7 : *r == 'Q' ? 1ull << 4 | 1 : *r == 'k' ? 1ull << 60 | 1ull << 63 : *r == 'q' ? 1ull << 60 | 1ull << 56 : 0;
    if (step[0] != '-')
        b.step = 1ull << (step[0] - 'a' + 8 * (step[1] - '1'));
    b.clock = clock;
    b.key = key_of(b);
    return b;
}

std::string text_of(int move)   // as UCI writes it, castling as the king's own way
{
    const int from = move & 63, kind = move >> 12;
    int to = move >> 6 & 63;
    if (kind == 2)
        to = (from & 56) | (to > from ? 6 : 2);
    std::string s{char('a' + (from & 7)), char('1' + (from >> 3)), char('a' + (to & 7)), char('1' + (to >> 3))};
    if (kind > 3)
        s += "nbrq"[kind - 4];
    return s;
}

std::string fen_of(const Board& b)
{
    std::string s;
    for (int y = 7; y >= 0; --y) {
        int gap = 0;
        for (int x = 0; x < 8; ++x) {
            const int at = 8 * y + x;
            if (!(b.all >> at & 1)) {
                ++gap;
                continue;
            }
            if (gap)
                s += char('0' + gap);
            gap = 0;
            const unsigned type = unsigned(b.planes[0] >> at & 1) | unsigned(b.planes[1] >> at & 1) << 1 | unsigned(b.planes[2] >> at & 1) << 2;
            s += "PNBRQKpnbrqk"[type + 6 * (b.planes[3] >> at & 1)];
        }
        if (gap)
            s += char('0' + gap);
        s += y ? "/" : b.white ? " w " : " b ";
    }
    const auto may = [&](int king, int rook, char c) {
        if (b.still >> king & 1 && b.still >> rook & 1)
            s += c;
    };
    const size_t before = s.size();
    may(4, 7, 'K');
    may(4, 0, 'Q');
    may(60, 63, 'k');
    may(60, 56, 'q');
    if (s.size() == before)
        s += '-';
    s += ' ';
    if (b.step)
        s += {char('a' + (first(b.step) & 7)), char('1' + (first(b.step) >> 3))};
    else
        s += '-';
    return s + " " + std::to_string(b.clock) + " 1";
}

struct Stretch {   // a part of a game: its boards from the game's start on, and which of them are searched
    int game, begin, end;
};

struct Tree {
    int stretch = -1, ply = 0;   // of the root
    std::vector<Node> node;
    std::vector<Edge> edge;
    int root = 0, leaf = -1;     // the leaf that waits for the network
};

struct Search {
    int visits;
    std::vector<std::vector<Board>> games;
    std::vector<std::vector<int>> played;   // moves
    std::vector<Stretch> stretches;
    u64 start = read_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1").key;
    size_t next = 0;
    std::vector<Tree> trees;
    std::vector<int> asked;                 // trees whose leaf is in the batch
    std::string out;
    i64 looks = 0, kept = 0;                // evaluations, and visits that came with the tree of the move before
};

// The boards on the way from the game's start to a node, the newest first, at most as many as asked for
template <class Take> void way_back(const Search& S, const Tree& t, int node, Take&& take)
{
    for (int k = node; k != t.root; k = t.node[size_t(k)].parent)
        if (!take(t.node[size_t(k)].b))
            return;
    const auto& game = S.games[size_t(S.stretches[size_t(t.stretch)].game)];
    for (int k = t.ply; k >= 0; --k)
        if (!take(game[size_t(k)]))
            return;
}

void count_repeats(const Search& S, const Tree& t, int node)
{
    Node& n = const_cast<Node&>(t.node[size_t(node)]);
    int far = 0, back = 0;
    bool inside = false;   // the search itself, or the root, has had it
    int depth = 0;
    for (int k = node; k != t.root; k = t.node[size_t(k)].parent)
        ++depth;
    way_back(S, t, node, [&](const Board& b) {
        if (far && b.key == n.b.key) {
            ++back;
            inside |= far <= depth;
        }
        return ++far <= n.b.clock;
    });
    n.b.back = back;
    if (back >= 2 || (back && inside)) {
        n.over = true;
        n.q0 = 0;
        n.d0 = 1;
    }
}

// Whether a node's game is over by the rules. Finds its legal moves otherwise
void open_node(Tree& t, int node)
{
    Node& n = t.node[size_t(node)];
    const Board b = n.b;
    const int at = int(t.edge.size());
    legal_moves(b, [&](const Game& h, int kind) { t.edge.push_back({std::int16_t(code_of(h) | kind << 12), 0, -1}); });
    n.edges = at;
    n.many = int(t.edge.size()) - at;
    if (!n.many) {
        n.over = true;
        const bool mate = hit(b.all, b.planes[0], b.planes[1], b.planes[2], b.planes[3], b.white);
        n.q0 = mate ? -1 : 0;
        n.d0 = mate ? 0 : 1;
    } else if (b.clock >= 100 || nobody_can_mate(b)) {
        n.over = true;
        n.q0 = 0;
        n.d0 = 1;
    }
    if (n.many > WIDEST)
        throw std::runtime_error("a position with too many moves");
}

void back_up(Tree& t, int node, double q, double d)
{
    for (int k = node;; k = t.node[size_t(k)].parent, q = -q) {
        Node& n = t.node[size_t(k)];
        ++n.n;
        n.q += q;
        n.d += d;
        if (k == t.root)
            return;
    }
}

int choose(const Tree& t, int node)   // the edge that PUCT takes
{
    const Node& n = t.node[size_t(node)];
    const Edge* const e = t.edge.data() + n.edges;
    float seen = 0;
    int below = 0;
    for (int k = 0; k < n.many; ++k)
        if (e[k].child >= 0) {
            seen += e[k].p;
            below += t.node[size_t(e[k].child)].n;
        }
    const float grow = CPUCT + GROWTH * std::log((float(n.n) + BASE) / BASE), pull = grow * std::sqrt(float(std::max(below, 1)));
    const float untried = float(n.q / n.n) - UNTRIED * std::sqrt(seen);
    int best = 0;
    float top = -1e9f;
    for (int k = 0; k < n.many; ++k) {
        const Node* const c = e[k].child >= 0 ? &t.node[size_t(e[k].child)] : nullptr;
        const float v = (c ? float(-c->q / c->n) : untried) + pull * e[k].p / float(1 + (c ? c->n : 0));
        if (v > top)
            top = v, best = k;
    }
    return best;
}

Board board_after(const Board& b, int move)
{
    Board out{};
    bool found = false;
    legal_moves(b, [&](const Game& h, int kind) {
        if ((code_of(h) | kind << 12) == move) {
            out = after(b, h);
            found = true;
        }
    });
    if (!found)
        throw std::runtime_error("an illegal move: " + text_of(move));
    return out;
}

void plant(Search& S, Tree& t)   // a new root without anything below it
{
    t.node.clear();
    t.edge.clear();
    t.root = 0;
    t.node.emplace_back();
    t.node[0].b = S.games[size_t(S.stretches[size_t(t.stretch)].game)][size_t(t.ply)];
    open_node(t, 0);
    t.node[0].over = t.node[0].over && !t.node[0].many;   // a drawn root is searched all the same
}

void report(Search& S, const Tree& t)
{
    const Stretch& s = S.stretches[size_t(t.stretch)];
    const Node& r = t.node[size_t(t.root)];
    const auto& moves = S.played[size_t(s.game)];
    const int real = t.ply < int(moves.size()) ? moves[size_t(t.ply)] : -1;
    char line[600];
    const double q = r.n ? r.q / r.n : r.q0, d = r.n ? r.d / r.n : r.d0;
    const auto three = [](double q, double d) { return std::array<double, 3>{(1 + q - d) / 2, d, (1 - q - d) / 2}; };
    const auto v = three(q, d), raw = three(r.q0, r.d0);
    std::vector<int> by(size_t(r.many));
    for (int k = 0; k < r.many; ++k)
        by[size_t(k)] = r.edges + k;
    const auto n_of = [&](int e) { return t.edge[size_t(e)].child < 0 ? 0 : t.node[size_t(t.edge[size_t(e)].child)].n; };
    std::stable_sort(by.begin(), by.end(), [&](int a, int b) { return n_of(a) != n_of(b) ? n_of(a) > n_of(b) : t.edge[size_t(a)].p > t.edge[size_t(b)].p; });
    int below = 0;
    for (const int e : by)
        below += n_of(e);
    std::snprintf(line, sizeof line, "%d\t%d\t%c\t%d\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f", s.game, t.ply, r.b.white ? 'w' : 'b', r.n, v[0], v[1], v[2], raw[0], raw[1], raw[2]);
    S.out += line;
    const auto tell = [&](int e) {   // move, visits, share, W, D, L for the side that makes it, prior
        const Edge& x = t.edge[size_t(e)];
        const Node* const c = x.child < 0 ? nullptr : &t.node[size_t(x.child)];
        const auto w = c && c->n ? three(-c->q / c->n, c->d / c->n) : std::array<double, 3>{NAN, NAN, NAN};
        std::snprintf(line, sizeof line, "\t%s\t%d\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f", text_of(x.move).c_str(), c ? c->n : 0, below ? double(c ? c->n : 0) / below : 0., w[0], w[1], w[2], double(x.p));
        S.out += line;
    };
    int mine = -1;
    for (const int e : by)
        if (t.edge[size_t(e)].move == real)
            mine = e;
    const std::string none = "\t-\t0\tnan\tnan\tnan\tnan\tnan";
    by.empty() ? void(S.out += none) : tell(by[0]);
    by.size() < 2 ? void(S.out += none) : tell(by[1]);
    mine < 0 ? void(S.out += none) : tell(mine);
    std::string line_of;   // the main line
    for (int k = t.root, far = 0; far < 8 && t.node[size_t(k)].many && t.node[size_t(k)].n > 1; ++far) {
        const Node& n = t.node[size_t(k)];
        int best = -1;
        for (int e = n.edges; e < n.edges + n.many; ++e)
            if (n_of(e) && (best < 0 || n_of(e) > n_of(best)))
                best = e;
        if (best < 0)
            break;
        line_of += (far ? " " : "") + text_of(t.edge[size_t(best)].move);
        k = t.edge[size_t(best)].child;
    }
    S.out += "\t" + (line_of.empty() ? "-" : line_of) + "\t" + fen_of(r.b) + "\n";
}

// Goes on to the next position of the stretch with what stands below the game's move, or to another stretch. False: nothing is left
bool step_on(Search& S, Tree& t)
{
    const Stretch& s = S.stretches[size_t(t.stretch)];
    if (t.ply + 1 >= s.end) {
        if (S.next == S.stretches.size()) {
            t.stretch = -1;
            return false;
        }
        t.stretch = int(S.next++);
        t.ply = S.stretches[size_t(t.stretch)].begin;
        plant(S, t);
        return true;
    }
    const int real = S.played[size_t(s.game)][size_t(t.ply)];
    int child = -1;
    const Node& r = t.node[size_t(t.root)];
    for (int e = r.edges; e < r.edges + r.many; ++e)
        if (t.edge[size_t(e)].move == real)
            child = t.edge[size_t(e)].child;
    ++t.ply;
    if (child < 0 || t.node[size_t(child)].over) {
        plant(S, t);
        return true;
    }
    // the part below that move moves into new lists
    std::vector<Node> node;
    std::vector<Edge> edge;
    std::vector<std::pair<int, int>> todo{{child, -1}};
    for (size_t k = 0; k < todo.size(); ++k) {
        const auto [old, parent] = todo[k];
        Node n = t.node[size_t(old)];
        const int from = n.edges;
        n.parent = parent;
        n.edges = int(edge.size());
        for (int e = from; e < from + n.many; ++e) {
            edge.push_back(t.edge[size_t(e)]);
            if (edge.back().child >= 0) {
                todo.emplace_back(edge.back().child, int(k));
                edge.back().child = int(todo.size()) - 1;
            }
        }
        node.push_back(n);
    }
    t.node = std::move(node);
    t.edge = std::move(edge);
    t.root = 0;
    S.kept += t.node[0].n;
    return true;
}

// Goes down from the root to a node that the network has not seen. False: this tree has nothing to ask any more
bool descend(Search& S, Tree& t)
{
    for (;;) {
        while (t.node[size_t(t.root)].n >= S.visits || t.node[size_t(t.root)].over) {
            report(S, t);
            if (!step_on(S, t))
                return false;
        }
        int k = t.root;
        while (t.node[size_t(k)].n && !t.node[size_t(k)].over) {
            const int e = t.node[size_t(k)].edges + choose(t, k);
            if (t.edge[size_t(e)].child < 0) {
                Node n;
                n.b = board_after(t.node[size_t(k)].b, t.edge[size_t(e)].move);
                n.parent = k;
                t.edge[size_t(e)].child = int(t.node.size());
                t.node.push_back(n);
                const int c = int(t.node.size()) - 1;
                count_repeats(S, t, c);
                if (!t.node[size_t(c)].over)
                    open_node(t, c);
            }
            k = t.edge[size_t(e)].child;
        }
        if (!t.node[size_t(k)].over) {
            t.leaf = k;
            return true;
        }
        back_up(t, k, t.node[size_t(k)].q0, t.node[size_t(k)].d0);
    }
}

// The network's input for a leaf: 112 bitboards as the side to move sees them, but the moves on the clock go apart
void encode(const Search& S, const Tree& t, u64* mask, float* clock)
{
    const Board& now = t.node[size_t(t.leaf)].b;
    std::memset(mask, 0, 112 * 8);
    const auto turned = [&](u64 x) { return now.white ? x : __builtin_bswap64(x); };
    int k = 0;
    const auto put = [&](const Board& b, bool undo) {
        const u64 t0 = b.planes[0], t1 = b.planes[1], t2 = b.planes[2], black = b.planes[3];
        const u64 men[6] = {b.all & ~(t0 | t1 | t2), t0 & ~(t1 | t2), t1 & ~(t0 | t2), t0 & t1, t2 & ~t0, t0 & t2};
        for (int j = 0; j < 6; ++j) {
            const u64 mine = now.white ? men[j] & ~black : men[j] & black;
            mask[13 * k + j] = turned(mine);
            mask[13 * k + 6 + j] = turned(men[j] ^ mine);
        }
        if (undo && b.step) {   // the board before the first one we know: the pawn has not made its double step
            const u64 pawn = b.white ? b.step >> 8 : b.step << 8, home = b.white ? b.step << 8 : b.step >> 8;
            mask[13 * k + (b.white == now.white ? 6 : 0)] ^= turned(pawn | home);
        }
        if (b.back)
            mask[13 * k + 12] = ~0ull;
        ++k;
    };
    const Board* oldest = nullptr;
    way_back(S, t, t.leaf, [&](const Board& b) {
        put(b, false);
        oldest = &b;
        return k <= PAST;
    });
    while (k <= PAST && oldest->key != S.start)   // nothing comes before a game's usual start. Before any other the same board stands again
        put(*oldest, true);
    const u64 s = now.still;
    const auto may = [&](int king, int rook) { return s >> king & 1 && s >> rook & 1 ? ~0ull : 0ull; };
    const int us = now.white ? 0 : 56, them = 56 - us;
    mask[104] = may(us + 4, us);
    mask[105] = may(us + 4, us + 7);
    mask[106] = may(them + 4, them);
    mask[107] = may(them + 4, them + 7);
    mask[108] = now.white ? 0 : ~0ull;
    mask[111] = ~0ull;
    *clock = float(now.clock);
}

// The games of a chunk as lines: start, moves, and Leela's value of each position from the second one on. at, text: see walk() in offpath.cpp
struct Lines {
    std::string out;
    i64 room;
};

Board board_of(const Game& g, bool white, int clock)
{
    Board b;
    b.planes = g.planes;
    b.all = g.us | g.them;
    b.still = g.still;
    b.step = g.step;
    b.clock = clock;
    b.back = 0;
    b.white = white;
    b.key = key_of(b);
    return b;
}

std::string word_of(const Game& g)   // the move that stands in a game
{
    const bool pawn = !(g.from & (g.planes[0] | g.planes[1] | g.planes[2])), last = pawn && (g.to & (RANK | RANK << 56));
    return text_of(code_of(g) | (g.kind == CASTLE ? 2 : g.kind == PASSANT ? 3 : last ? int(g.man & 7) + 3 : 0) << 12);
}

template <bool White> const u8* tell_game(Lines& lines, Game g, u8* at, const u8* text, const u8* end, unsigned plies, int clock)
{
    const Board b = board_of(g, White, clock);
    std::string moves, values;
    bool white = White;
    do {
        moves += (moves.empty() ? "" : " ") + word_of(g);
        white ? make<true>(g, at) : make<false>(g, at);
        white = !white;
        if (!(white ? next<true>(g, at, text) : next<false>(g, at, text)) || text + (g.bit >> 3) > end)
            return nullptr;
        values += (values.empty() ? "" : " ") + std::to_string(g.score);
    } while (--plies);
    if (i64(lines.out.size() + moves.size() + values.size()) + 100 < lines.room)
        lines.out += fen_of(b) + "\t" + moves + "\t" + values + "\n";
    text += (g.bit + 7) >> 3;
    return text > end ? nullptr : text;
}

}   // namespace

extern "C" {

// The games of a chunk without its header, see tell_game(). Gives the length of the lines, -1 for broken data
i64 search_games(const u8* chunk, u32 n, char* out, i64 room)
{
    Lines lines{{}, room};
    std::vector<u8> copy(chunk, chunk + n);
    copy.resize(n + 64);
    const u8 *p = copy.data(), *const end = p + n;
    while (end - p >= 34 && i64(lines.out.size()) + 20000 < room) {
        u8 at[72];
        unsigned plies, clock;
        Game g;
        if (!read_head(p, g, at, plies, clock))
            return -1;
        p += 34;
        if (!plies)
            continue;
        p = !(g.us & g.planes[3]) ? tell_game<true>(lines, g, at, p, end, plies, int(clock)) : tell_game<false>(lines, g, at, p, end, plies, int(clock));
        if (!p)
            return -1;
    }
    std::memcpy(out, lines.out.data(), lines.out.size());
    return i64(lines.out.size());
}

// A row as its position, a tab and its move. Gives the length, -1 for a broken one
int search_row(const u8* row, char* out)
{
    u8 at[72];
    unsigned plies, clock;
    Game g;
    if (!read_head(row, g, at, plies, clock))
        return -1;
    const std::string s = fen_of(board_of(g, !(g.us & g.planes[3]), int(clock))) + "\t" + word_of(g);
    std::memcpy(out, s.data(), s.size());
    return int(s.size());
}

// lines: a game each, its start as a FEN, a tab, its moves as UCI writes them. length: positions in a stretch. begin: the first ply that is searched. Null for broken input, see feed_error()
void* search_open(const char* lines, int visits, int trees, int length, int begin)
{
    auto S = std::make_unique<Search>();
    S->visits = visits;
    try {
        for (const char* p = lines; *p;) {
            const char* e = std::strchr(p, '\n');
            const std::string line(p, e ? size_t(e - p) : std::strlen(p));
            p += line.size() + (e ? 1 : 0);
            const size_t tab = line.find('\t');
            std::vector<Board> boards{read_fen(line.substr(0, tab))};
            std::vector<int> moves;
            for (size_t at = tab == std::string::npos ? line.size() : tab + 1; at < line.size();) {
                const size_t end = std::min(line.find(' ', at), line.size());
                const std::string word = line.substr(at, end - at);
                at = end + 1;
                int move = -1;
                legal_moves(boards.back(), [&](const Game& h, int kind) {
                    if (text_of(code_of(h) | kind << 12) == word)
                        move = code_of(h) | kind << 12;
                });
                if (move < 0)
                    throw std::runtime_error("no legal move: " + word + " in " + line.substr(0, 80));
                moves.push_back(move);
                Board b = board_after(boards.back(), move);
                for (int k = int(boards.size()) - 1, far = 1; k >= 0 && far <= b.clock; --k, ++far)
                    b.back += boards[size_t(k)].key == b.key;
                boards.push_back(b);
            }
            const int game = int(S->games.size()), n = int(boards.size());
            for (int at = begin; at < n; at += length)
                S->stretches.push_back({game, at, std::min(at + length, n)});
            S->games.push_back(std::move(boards));
            S->played.push_back(std::move(moves));
        }
        S->trees.resize(std::min(size_t(trees), S->stretches.size()));
        for (Tree& t : S->trees) {
            t.stretch = int(S->next++);
            t.ply = S->stretches[size_t(t.stretch)].begin;
            plant(*S, t);
        }
        return S.release();
    } catch (const std::exception& e) {
        set_error(e.what());
        return nullptr;
    }
}

// Fills a batch: 112 bitboards, the clock, the side to move (1 Black) and the legal moves of each leaf, -1 behind the last one. Gives the leaves, 0 when all is done, -1 for an error
int search_ask(void* h, u64* mask, float* clock, u8* black, std::int16_t* move)
{
    Search& S = *static_cast<Search*>(h);
    S.asked.clear();
    try {
        for (size_t k = 0; k < S.trees.size(); ++k) {
            Tree& t = S.trees[k];
            if (t.stretch < 0 || !descend(S, t))
                continue;
            const size_t at = S.asked.size();
            encode(S, t, mask + 112 * at, clock + at);
            const Node& n = t.node[size_t(t.leaf)];
            black[at] = !n.b.white;
            for (int j = 0; j < WIDEST; ++j)
                move[at * WIDEST + size_t(j)] = j < n.many ? t.edge[size_t(n.edges + j)].move : std::int16_t(-1);
            S.asked.push_back(int(k));
        }
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    }
    return int(S.asked.size());
}

// The network's answer to the last batch: won less lost and drawn for the side to move, and the chance of each move
void search_tell(void* h, const float* q, const float* d, const float* p)
{
    Search& S = *static_cast<Search*>(h);
    for (size_t at = 0; at < S.asked.size(); ++at) {
        Tree& t = S.trees[size_t(S.asked[at])];
        Node& n = t.node[size_t(t.leaf)];
        n.q0 = q[at];
        n.d0 = d[at];
        for (int j = 0; j < n.many; ++j)
            t.edge[size_t(n.edges + j)].p = p[at * WIDEST + size_t(j)];
        back_up(t, t.leaf, q[at], d[at]);
        t.leaf = -1;
    }
    S.looks += i64(S.asked.size());
}

// Copies the lines that are ready and forgets them. Gives their length. about: stretches begun and all, looks of the network, visits that came for nothing
i64 search_lines(void* h, char* out, i64 room, i64* about)
{
    Search& S = *static_cast<Search*>(h);
    const i64 n = std::min(room, i64(S.out.size()));
    std::memcpy(out, S.out.data(), size_t(n));
    S.out.erase(0, size_t(n));
    about[0] = i64(S.next);
    about[1] = i64(S.stretches.size());
    about[2] = S.looks;
    about[3] = S.kept;
    return n;
}

void search_close(void* h) { delete static_cast<Search*>(h); }

int search_widest() { return WIDEST; }

// The number of move orders of a length from a position, for the check of the moves
i64 search_perft(const char* fen, int depth)
{
    std::function<i64(const Board&, int)> all = [&](const Board& b, int d) -> i64 {
        i64 n = 0;
        legal_moves(b, [&](const Game& h, int) { n += d == 1 ? 1 : all(after(b, h), d - 1); });
        return n;
    };
    return all(read_fen(fen), depth);
}

}   // extern "C"
