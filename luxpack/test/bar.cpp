// How fast our binpack reader is, one thread: Leela's games, where one position follows the other, and rows that stand alone. All positions kept, records written
#include "../../t4/feed.cpp"
#include <fstream>
int main(int argc, char** argv)
{
    u8 label[1501], men[64]; u32 chance[128]; float weight[128];
    std::fill_n(label, 1501, u8(0)); std::fill_n(men, 64, u8(0)); std::fill_n(chance, 128, ~0u); std::fill_n(weight, 128, 1.f);
    void* c = feed_chances(label, men, chance, weight, 128);
    if (!c) { std::printf("%s\n", feed_error()); return 1; }
    for (int i = 1; i < argc; ++i) {
        std::ifstream f(argv[i], std::ios::binary); std::vector<char> b(64 << 20); f.read(b.data(), i64(b.size())); size_t have = size_t(f.gcount()), end = 0;
        while (end + 8 <= have) { u32 n; std::memcpy(&n, b.data() + end + 4, 4); if (end + 8 + n > have) break; end += 8 + n; }
        for (int round = 0; round < 2; ++round) {
            i64 k[8] = {}; const double s = feed_bench(reinterpret_cast<const u8*>(b.data()), end, c, 1, 1.5, k);
            std::printf("%s: %.1f million positions a second read, %.1f kept, %.1f ns a position, %.2f bytes a position\n", argv[i], double(k[0]) / s / 1e6, double(k[1]) / s / 1e6, s / double(k[0]) * 1e9, 0.0);
        }
    }
}
