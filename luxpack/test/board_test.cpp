// The board and the legal moves of luxpack.h: counts of whole trees that the Chess Programming Wiki gives, numbers against picks, and the speed of one position
#include "../luxpack.h"
#include <chrono>
#include <cstdio>
using namespace luxpack;
static u64 perft(const Board& b, int d) { const Legal l(b); if (d == 1) return u64(l.n); u64 n = 0; l.each([&](Move m) { Board c = b; play(c, m); n += perft(c, d - 1); }); return n; }
static u64 picks(const Board& b, int d, u64& bad)   // the same tree, each move by its number
{
    const Legal l(b); int k = 0; l.each([&](Move m) { const Move p = l.pick(k); bad += p.from != m.from || p.to != m.to || p.kind != m.kind || l.number(m) != k; ++k; }); bad += k != l.n;
    if (d == 1) return u64(l.n);
    u64 n = 0; for (int i = 0; i < l.n; ++i) { Board c = b; play(c, l.pick(i)); n += picks(c, d - 1, bad); } return n;
}
int main()
{
    struct { const char* fen; int d; u64 n; } T[] = {{"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 6, 119060324}, {"r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 5, 193690690}, {"8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 7, 178633661},
        {"r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 5, 15833292}, {"rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 5, 89941194}, {"r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", 5, 164075551},
        {"r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1", 0, 0}};
    bool good = true;
    for (auto& t : T) if (t.d) {
        const Board b = read_fen(t.fen); const auto t0 = std::chrono::steady_clock::now(); const u64 n = perft(b, t.d); const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        u64 bad = 0; const u64 m = picks(b, t.d - 2, bad), m0 = perft(b, t.d - 2); good &= n == t.n && m == m0 && !bad && fen_of(b).substr(0, 30) == std::string(t.fen).substr(0, 30);
        std::printf("%s depth %d: %llu of %llu, %.0f million a second, %llu wrong picks\n", n == t.n ? "good" : "WRONG", t.d, (unsigned long long)n, (unsigned long long)t.n, double(n) / s / 1e6, (unsigned long long)bad); std::fflush(stdout);
    }
    std::printf(good ? "BOARD GOOD\n" : "BOARD WRONG\n"); return !good;
}
