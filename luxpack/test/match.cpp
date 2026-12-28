// Puts the scored rows of a file back where they come from: the games of the test, their moves, and which row is one random move off which ply.
// Writes text: "G fen", then for each ply "m from to kind", and "r from to kind row" for a row one move off the position reached so far
#include "../../t4/own.cpp"
#include <unordered_map>
#include <fstream>
#include <iostream>
int main(int argc, char** argv)
{
    std::ifstream f(argv[1], std::ios::binary);
    std::string raw((std::istreambuf_iterator<char>(f)), {});
    std::unordered_map<u64, int> where;
    std::vector<const u8*> row;
    for (size_t at = 0; at + 8 <= raw.size();) {
        u32 n; std::memcpy(&n, raw.data() + at + 4, 4);
        for (u32 k = 0; k + 34 <= n; k += 34) row.push_back(reinterpret_cast<const u8*>(raw.data()) + at + 8 + k);
        at += 8 + n;
    }
    std::string lines(row.size() * 100, 0);
    std::vector<u8> flat(34 * row.size());
    for (size_t i = 0; i < row.size(); ++i) std::memcpy(&flat[34 * i], row[i], 34);
    const i64 size = own_lines(flat.data(), i64(row.size()), lines.data(), i64(lines.size()));
    size_t i = 0;
    for (const char *p = lines.data(), *end = p + size; p < end; ++i) { const char* e = std::find(p, end, '\n'); where.emplace(read_fen(std::string(p, e)).key, int(i)); p = e + 1; }
    std::fprintf(stderr, "%zu rows, %zu keys\n", row.size(), where.size());
    std::vector<char> used(row.size());
    Own o; o.chance[0] = 0;
    i64 found = 0, plies = 0; int games = 0; const int most = argc > 3 ? std::atoi(argv[3]) : 1 << 30;
    std::ofstream out(argv[2]);
    std::string text((std::istreambuf_iterator<char>(std::cin)), {});
    // one game after the other: the text is cut before each [Event
    for (size_t a = 0; a < text.size() && games < most;) {
        size_t b = text.find("[Event ", a + 1); if (b == std::string::npos) b = text.size();
        const size_t q = text.find("[FEN \"", a); std::string fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
        if (q < b) fen = text.substr(q + 6, text.find('"', q + 6) - q - 6);
        Board last = read_fen(fen);
        out << "G " << fen << "\n"; ++games;
        int ply = 0;
        read_games(o, text.data() + a, b - a, 0, [&](const Board& n, float) {
            int code = -1;
            legal_moves(last, [&](const Game& h, int how) { if (code < 0 && after(last, h).key == n.key) code = int(first(h.from) | first(h.to) << 6 | how << 12); });
            out << "m " << (code & 63) << " " << (code >> 6 & 63) << " " << (code >> 12) << "\n";
            last = n; ++plies;
            if (++ply > 6)
                legal_moves(n, [&](const Game& h, int how) {
                    if (how || (h.to & h.them)) return;
                    const auto it = where.find(after(n, h).key);
                    if (it == where.end() || used[size_t(it->second)]) return;
                    used[size_t(it->second)] = 1; ++found;
                    out << "r " << first(h.from) << " " << first(h.to) << " " << how << " " << it->second << "\n";
                });
        }, [](const Board&, int) {});
        a = b;
    }
    std::fprintf(stderr, "%d games, %ld plies, %ld rows found\n", games, long(plies), long(found));
}
