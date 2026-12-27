// Blocks with wrong bytes whose sum has been made right again: the readers have to refuse them or to give nonsense, but never to touch what is not theirs. Built with the sanitizers
#include "../luxpack.h"
#include <random>
using namespace luxpack;
int main(int argc, char** argv)
{
    File f(argv[1]); Block b; f.load(0, b); Pack k, small; b.whole(k);
    size_t nodes = 0, rows = 0, levels = 0;   // the first families alone, so that a round is short
    for (size_t i = 0; i < 6 && i < k.families.size(); ++i) { small.families.push_back(k.families[i]); nodes += k.families[i].nodes; rows += k.families[i].row; }
    for (size_t i = 0; i < nodes; ++i) rows += k.nodes[i].type != ON_THE_WAY;
    small.nodes.assign(k.nodes.begin(), k.nodes.begin() + i64(nodes)); small.said.assign(k.said.begin(), k.said.begin() + i64(rows)); for (const Said& s : small.said) levels += s.moves; small.levels.assign(k.levels.begin(), k.levels.begin() + i64(levels));
    size_t a = 0, c = 0, d = 0, e = 0; const std::string plain = make_block(small, a, c, d, e, 0);
    std::mt19937 dice(3); int refused = 0, read = 0; u64 sum = 0; const int rounds = argc > 2 ? std::atoi(argv[2]) : 3000;
    for (int i = 0; i < rounds; ++i) {
        std::string x = plain;
        for (int n = 1 + int(dice() % 4); n; --n) x[4 + dice() % (x.size() - 4)] = char(dice());
        const u32 s = crc32(x.data() + 4, x.size() - 4); std::memcpy(x.data(), &s, 4);
        for (const bool quick : {true, false}) {
            try { Block z; z.open(reinterpret_cast<const u8*>(x.data()), x.size()); if (quick) z.quick([&](v4 p, u64 all, bool, int v, unsigned, int e) { sum += p[0] ^ all ^ u64(v) ^ u64(e); }); else { Pack y; z.whole(y); sum += y.said.size(); } ++read; }
            catch (const std::exception&) { ++refused; }
        }
    }
    std::printf("%d blocks with wrong bytes: %d readings refused, %d gave something (%llu)\nFUZZ GOOD\n", rounds, refused, read, (unsigned long long)(sum & 7));
}
