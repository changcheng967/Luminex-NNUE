// luxpack on real rows: games of a test with the rows that were scored one random move off them. Sizes by column, a round trip, every row's position against the 34 bytes that binpack has, and the speed
#include "../luxpack.h"
#include <chrono>
#include <fstream>
#include <random>
#include <sstream>
using namespace luxpack;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
struct Row34 { const u8* p; };
static int cp_of(const u8* p) { const int w = p[26] << 8 | p[27]; return w & 1 ? -(w + 1) / 2 : w / 2; }
static double q_of(int cp) { static std::vector<double> t; if (t.empty()) for (int c = 0; c <= 33000; ++c) { double lo = 0, hi = 1; for (int k = 0; k < 40; ++k) { const double m = (lo + hi) / 2; (660.6 * m / (1 - 0.9751875 * std::pow(m, 10)) < c ? lo : hi) = m; } t.push_back(lo); } return cp < 0 ? -t[size_t(-cp)] : t[size_t(cp)]; }
static void planes_of(const u8* p, u64 out[5], bool& black)   // a row of a binpack
{
    u64 all = 0; for (int i = 0; i < 8; ++i) all = all << 8 | p[i]; int k = 0; out[0] = out[1] = out[2] = out[3] = 0; black = false;
    for (u64 m = all; m; m &= m - 1, ++k) { int c = p[8 + k / 2] >> 4 * (k & 1) & 15; const u64 at = m & -m; int kind = c >> 1, dark = c & 1; if (c == 12) kind = 0, dark = at >> 32 != 0; else if (c == 13) kind = 3, dark = 0; else if (c == 14) kind = 3, dark = 1; else if (c == 15) kind = 5, dark = 1, black = true;
        for (int j = 0; j < 3; ++j) if (kind >> j & 1) out[j] |= at; if (dark) out[3] |= at; }
    out[4] = all;
}
// The levels of a teacher made by dice, for every row's legal moves
static void add_levels(Pack& k)
{
    std::mt19937 dice(7); std::normal_distribution<double> bell; size_t n = 0, r = 0;
    for (const Family& a : k.families) {
        std::vector<Line> line(1); line[0].begin(a.root);
        const auto one = [&](const Line& l) { const Legal m(turned(l.p)); std::vector<float> p(size_t(m.n)); double sum = 0; for (float& x : p) sum += x = float(std::exp(2 * bell(dice)) + 0.01); for (float& x : p) x = float(x / sum);
            Said& s = k.said[r++]; s.moves = u8(m.n); const size_t at = k.levels.size(); k.levels.resize(at + p.size()); levels_of(p.data(), m.n, &k.levels[at]); if (m.n) s.best = u8(std::max_element(p.begin(), p.end()) - p.begin()); if (m.n && dice() % 3) s.found = dice() % 2 ? s.best : u8(dice() % unsigned(m.n)); };
        if (a.row) one(line[0]);
        for (u32 i = 0; i < a.nodes; ++i, ++n) { const Node& x = k.nodes[n]; line.resize(line.size() - x.back); Line l = line.back(); l.make(x.move); if (x.type != ON_THE_WAY) one(l); if (x.type != BESIDE) line.push_back(l); }
    }
}

int main(int argc, char** argv)
{
    {   // the sum against its own definition, bit by bit
        std::mt19937 dice(2); std::string s(900, 0); for (char& c : s) c = char(dice()); int bad = 0;
        for (size_t n = 0; n < 700; ++n) { const size_t at = dice() % 190; u32 c = ~0u; for (size_t i = 0; i < n; ++i) { c ^= u8(s[at + i]); for (int k = 0; k < 8; ++k) c = c & 1 ? 0xEDB88320 ^ c >> 1 : c >> 1; } bad += ~c != crc32(s.data() + at, n); }
        std::printf(bad || crc32("123456789", 9) != 0xCBF43926 ? "SUMS WRONG\n" : "sums right\n"); if (bad) return 1;
    }
    std::ifstream rf(argv[1], std::ios::binary); std::string raw((std::istreambuf_iterator<char>(rf)), {}); std::vector<const u8*> rows;
    for (size_t at = 0; at + 8 <= raw.size();) { u32 n; std::memcpy(&n, raw.data() + at + 4, 4); for (u32 k = 0; k + 34 <= n; k += 34) rows.push_back(reinterpret_cast<const u8*>(raw.data()) + at + 8 + k); at += 8 + n; }
    std::ifstream f(argv[2]); std::string line; const size_t most = argc > 3 ? size_t(std::atoll(argv[3])) : ~size_t(0); const int effort = argc > 4 ? std::atoi(argv[4]) : 19;
    Pack k; std::vector<int> which; std::mt19937 dice(1); int game = 0;
    while (std::getline(f, line) && k.said.size() < most) {
        if (line[0] == 'G') { Family a; a.root = straight(read_fen(line.substr(2))); a.source = 595; a.number = game++; a.result = 1 + int(dice() % 3); k.families.push_back(a); continue; }
        std::istringstream in(line.substr(2)); int from, to, how, r = 0; in >> from >> to >> how; if (line[0] == 'r') in >> r;
        Node x; x.move = {u8(from), u8(to), u8(how)}; x.type = line[0] == 'r' ? BESIDE : ON_THE_WAY; k.nodes.push_back(x); ++k.families.back().nodes;
        if (line[0] == 'r') { Said s; const double q = q_of(cp_of(rows[size_t(r)])); s.won = u16(value_step(q)); s.drawn = u8(std::clamp(int(drawn_steps(s.won) * (0.72 + 0.12 * (double(dice()) / 4294967296.0 + double(dice()) / 4294967296.0 - 1))), 0, drawn_steps(s.won))); s.flags = dice() % 9 == 0; k.said.push_back(s); which.push_back(r); }
    }
    {   // what follows a game's last row is not packed
        Pack z; size_t n = 0; for (Family& a : k.families) { u32 last = 0; for (u32 i = 0; i < a.nodes; ++i) if (k.nodes[n + i].type != ON_THE_WAY) last = i + 1; z.nodes.insert(z.nodes.end(), k.nodes.begin() + i64(n), k.nodes.begin() + i64(n + last)); n += a.nodes; a.nodes = last; }
        k.nodes = std::move(z.nodes);
    }
    std::vector<std::string> bodies; size_t fa = 0, no = 0, ro = 0, le = 0; double t0 = now(); u64 bytes = 0; u64 by[COLUMNS] = {}, un[COLUMNS] = {};
    while (fa < k.families.size()) { bodies.push_back(make_block(k, fa, no, ro, le, effort)); bytes += bodies.back().size() + 8; u32 n; std::memcpy(&n, bodies.back().data() + 20, 4); for (u32 i = 0; i < n; ++i) { Column c; std::memcpy(&c, bodies.back().data() + 24 + 16 * i, 16); for (int j = 0; j < COLUMNS; ++j) if (!std::memcmp(c.name, NAMES[j], 4)) by[j] += c.bytes, un[j] += c.size; } }
    const double R = double(k.said.size());
    std::printf("%zu rows, %zu games, %zu moves, %zu blocks in %.1f s: %.3f bytes a row, binpack 34\n", k.said.size(), k.families.size(), k.nodes.size(), bodies.size(), now() - t0, double(bytes) / R);
    for (int j = 0; j < COLUMNS; ++j) if (un[j]) std::printf("  %s %.3f of %.3f", NAMES[j], double(by[j]) / R, double(un[j]) / R); std::printf("\n");
    // the round trip
    Pack w; std::vector<Position> at; Block b; bool good = true; for (const std::string& s : bodies) { b.open(reinterpret_cast<const u8*>(s.data()), s.size()); b.whole(w, &at); }
    good &= w.families.size() == k.families.size() && w.nodes.size() == k.nodes.size() && w.said.size() == k.said.size() && at.size() == k.said.size();
    for (size_t i = 0; good && i < k.nodes.size(); ++i) good &= !std::memcmp(&w.nodes[i], &k.nodes[i], sizeof(Node)); std::printf(good ? "moves back\n" : "MOVES WRONG\n");
    for (size_t i = 0; good && i < k.said.size(); ++i) good &= w.said[i].won == k.said[i].won && w.said[i].drawn == k.said[i].drawn && w.said[i].flags == k.said[i].flags; std::printf(good ? "values back\n" : "VALUES WRONG\n");
    for (size_t i = 0; good && i < k.families.size(); ++i) good &= w.families[i].number == k.families[i].number && w.families[i].result == k.families[i].result && w.families[i].nodes == k.families[i].nodes && fen_of(turned(w.families[i].root)) == fen_of(turned(k.families[i].root)); std::printf(good ? "families back\n" : "FAMILIES WRONG\n");
    size_t row = 0, wrong = 0, clocks = 0; for (const std::string& s : bodies) { b.open(reinterpret_cast<const u8*>(s.data()), s.size(), WANT_FLAGS | WANT_DRAWN); b.quick([&](v4 p, u64 all, bool black, int a, unsigned fl, int e) { u64 o[5]; bool bl; planes_of(rows[size_t(which[row])], o, bl); wrong += p[0] != o[0] || p[1] != o[1] || p[2] != o[2] || p[3] != o[3] || all != o[4] || black != bl || a != k.said[row].won || fl != k.said[row].flags || e != k.said[row].drawn || at[row].all != all || at[row].planes[2] != p[2]; clocks += at[row].clock != (rows[size_t(which[row])][30] << 8 | rows[size_t(which[row])][31]); ++row; }); }
    std::printf("%zu rows against binpack's: %zu wrong, %zu of them come back in their game with another count of moves\n", row, wrong, clocks); good &= !wrong && row == k.said.size();
    if (argc > 5) {   // a small file with everything in it for the reader that shares no line with this one, some rows deep in branches, and what becomes of a wrong byte
        Pack z; size_t n = 0;
        for (Family a : k.families) {
            const u32 many = a.nodes; const size_t first_ = z.nodes.size(); a.nodes = 0;
            for (u32 i = 0; i < many; ++i) { Node x = k.nodes[n + i]; if (x.type == ON_THE_WAY && dice() % 5 == 0) x.type = KEPT; z.nodes.push_back(x); ++a.nodes; if (x.type != ON_THE_WAY) { Said s; s.won = u16(dice() % 1024); s.drawn = u8(dice() % unsigned(drawn_steps(s.won) + 1)); s.flags = u8(dice() % 4); z.said.push_back(s); } }
            while (a.nodes && z.nodes.back().type == ON_THE_WAY) z.nodes.pop_back(), --a.nodes;
            a.ply = int(dice() % 1100); a.row = dice() % 2; if (a.row) { Said s; s.won = 300; s.drawn = 5; z.said.insert(z.said.end() - i64(std::count_if(z.nodes.begin() + i64(first_), z.nodes.end(), [](const Node& x) { return x.type != ON_THE_WAY; })), s); }
            // a branch: some of the line is taken back and played again another way
            std::vector<Line> line(1); line[0].begin(a.root); for (size_t i = first_; i < z.nodes.size(); ++i) if (z.nodes[i].type != BESIDE) { Line l = line.back(); l.make(z.nodes[i].move); line.push_back(l); }
            for (int branch = 0; branch < 3 && line.size() > 3 && z.nodes.back().type != ON_THE_WAY; ++branch) {
                int back = 1 + int(dice() % std::min<size_t>(line.size() - 1, 40)); line.resize(line.size() - size_t(back)); const int more = 1 + int(dice() % 4);
                for (int i = 0; i < more; ++i) { const Board b = turned(line.back().p); const Legal l(b); Node x; const bool checked = l.hit & b.own & b.t0 & b.t2; if (checked && !l.n) break; if (!l.n || (!checked && dice() % 16 == 0)) x.move = {0, 0, PASS}; else { const Move m = l.pick(int(dice() % unsigned(l.n))); const int t = b.black ? 56 : 0; x.move = {u8(m.from ^ t), u8(m.to ^ t), m.kind}; }
                    Line y = line.back(); y.make(x.move); x.back = i ? 0 : u8(back); x.type = i + 1 == more ? (dice() % 2 ? KEPT : BESIDE) : ON_THE_WAY; z.nodes.push_back(x); ++a.nodes; if (x.type != BESIDE) line.push_back(y); if (x.type != ON_THE_WAY) { Said s; s.won = u16(dice() % 1024); z.said.push_back(s); } }
            }
            z.families.push_back(a); n += many; if (z.said.size() > 20000) break;
        }
        add_levels(z); { Writer f_(argv[5], "{\"what\": \"a test of luxpack\"}"); f_.add(z); f_.close(); }
        File f_(argv[5]); Pack y; Block c; for (size_t i = 0; i < f_.blocks.size(); ++i) { f_.load(i, c); c.whole(y); }
        bool same = y.said.size() == z.said.size() && y.levels == z.levels && y.nodes.size() == z.nodes.size(); for (size_t i = 0; same && i < z.said.size(); ++i) same &= !std::memcmp(&y.said[i], &z.said[i], sizeof(Said)); for (size_t i = 0; same && i < z.nodes.size(); ++i) same &= !std::memcmp(&y.nodes[i], &z.nodes[i], sizeof(Node));
        std::printf("a file with shares and branches, %zu rows: %s\n", z.said.size(), same ? "comes back" : "WRONG"); good &= same;
        size_t caught = 0; const std::string& s = bodies[0]; for (int i = 0; i < 300; ++i) { std::string x = s; x[dice() % x.size()] ^= char(1 << dice() % 8); try { c.open(reinterpret_cast<const u8*>(x.data()), x.size()); } catch (const std::exception&) { ++caught; } }
        std::printf("%zu of 300 wrong bits are found\n", caught); good &= caught == 300;
    }
    // the speed: opening a block and playing through it, all rows summed up so that nothing is left out
    std::vector<int> cps(1024); for (int a = 0; a < 1024; ++a) cps[size_t(a)] = int(1000 * value_of(a));
    for (int part = 0; part < 3; ++part) { double best = 1e9; u64 sum = 0; for (int round = 0; round < 4; ++round) { const double t = now(); for (const std::string& s : bodies) { if (part != 1 || !round) b.open(reinterpret_cast<const u8*>(s.data()), s.size(), WANT_FLAGS); if (part != 0) b.quick([&](v4 p, u64 all, bool black, int a, unsigned fl) { sum += p[0] ^ p[1] ^ p[2] ^ p[3] ^ all ^ u64(black) ^ u64(cps[size_t(a)]) ^ u64(fl); }); } if (part != 1 || round) best = std::min(best, now() - t); }
        std::printf("%s %.1f ns a row (%llu)\n", part == 0 ? "unpacking" : part == 1 ? "playing  " : "together ", best / R * 1e9, (unsigned long long)(sum & 7)); if (part == 1 && bodies.size() > 1) std::printf("  (the playing alone holds for files of one block)\n"); }
    std::printf(good ? "PACK GOOD\n" : "PACK WRONG\n"); return !good;
}
