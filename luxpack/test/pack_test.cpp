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
int main(int argc, char** argv)
{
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
    size_t row = 0, wrong = 0, clocks = 0; for (const std::string& s : bodies) { b.open(reinterpret_cast<const u8*>(s.data()), s.size(), WANT_FLAGS); b.quick([&](v4 p, u64 all, bool black, int a, unsigned fl) { u64 o[5]; bool bl; planes_of(rows[size_t(which[row])], o, bl); wrong += p[0] != o[0] || p[1] != o[1] || p[2] != o[2] || p[3] != o[3] || all != o[4] || black != bl || a != k.said[row].won || fl != k.said[row].flags || at[row].all != all || at[row].planes[2] != p[2]; clocks += at[row].clock != (rows[size_t(which[row])][30] << 8 | rows[size_t(which[row])][31]); ++row; }); }
    std::printf("%zu rows against binpack's: %zu wrong, %zu of them come back in their game with another count of moves\n", row, wrong, clocks); good &= !wrong && row == k.said.size();
    // the speed: opening a block and playing through it, all rows summed up so that nothing is left out
    std::vector<int> cps(1024); for (int a = 0; a < 1024; ++a) cps[size_t(a)] = int(1000 * value_of(a));
    for (int part = 0; part < 3; ++part) { double best = 1e9; u64 sum = 0; for (int round = 0; round < 4; ++round) { const double t = now(); for (const std::string& s : bodies) { if (part != 1 || !round) b.open(reinterpret_cast<const u8*>(s.data()), s.size(), WANT_FLAGS); if (part != 0) b.quick([&](v4 p, u64 all, bool black, int a, unsigned fl) { sum += p[0] ^ p[1] ^ p[2] ^ p[3] ^ all ^ u64(black) ^ u64(cps[size_t(a)]) ^ u64(fl); }); } if (part != 1 || round) best = std::min(best, now() - t); }
        std::printf("%s %.1f ns a row (%llu)\n", part == 0 ? "unpacking" : part == 1 ? "playing  " : "together ", best / R * 1e9, (unsigned long long)(sum & 7)); if (part == 1 && bodies.size() > 1) std::printf("  (the playing alone holds for files of one block)\n"); }
    std::printf(good ? "PACK GOOD\n" : "PACK WRONG\n"); return !good;
}
