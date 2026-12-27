// luxpack against binpack on the same positions, one thread, both up to the trainer's records of 32 bytes: rows that stand beside our games, and Leela's games, where every position is one
#include "../../t4/offpath.cpp"
#include "../luxpack.h"
#include <fstream>
#include <sstream>

static double q_of(int cp)   // the inverse of 660.6 q / (1 - 0.9751875 q^10)
{
    static std::vector<double> t;
    if (t.empty())
        for (int c = 0; c <= 33000; ++c) {
            double lo = 0, hi = 1;
            for (int k = 0; k < 40; ++k) { const double m = (lo + hi) / 2; (660.6 * m / (1 - 0.9751875 * std::pow(m, 10)) < c ? lo : hi) = m; }
            t.push_back(lo);
        }
    return cp < 0 ? -t[size_t(std::min(33000, -cp))] : t[size_t(std::min(33000, cp))];
}

static std::int16_t LABEL[1024];

// settle() of feed.cpp for positions of which the file says that they are quiet
static __attribute__((noinline)) void settle_known(Reader& R, const Snap* end)
{
    Block* b = R.into[0];
    b->grow(b->n + u64(end - R.snap));
    for (const Snap* s = R.snap; s != end; ++s) {
        const u64 all = s->all, t0 = s->planes[0], t1 = s->planes[1], t2 = s->planes[2], black = s->planes[3];
        const u64 a = _pext_u64(t0, all), p = _pext_u64(t1, all), q = _pext_u64(t2, all), c = _pext_u64(black, all);
        const u64 one = p ^ c, two = q ^ c ^ (p & c), three = c & (p | q);
        Rec r;
        r.w[0] = all;
        r.w[1] = _pdep_u64(a, NIBBLES) | _pdep_u64(one, NIBBLES << 1) | _pdep_u64(two, NIBBLES << 2) | _pdep_u64(three, NIBBLES << 3);
        r.w[2] = _pdep_u64(a >> 16, NIBBLES) | _pdep_u64(one >> 16, NIBBLES << 1) | _pdep_u64(two >> 16, NIBBLES << 2) | _pdep_u64(three >> 16, NIBBLES << 3);
        r.w[3] = u32(s->tail) | u64(R.odds->weight[s->tail >> 32 & 127]) << 32;
        ++R.kept;
        const u64 i = b->n++;
        R.dice = R.dice * 0x5851F42D4C957F2D + 0x14057B7EF767814F;
        const u64 j = (R.dice >> 32) * (i + 1) >> 32;
        b->rec[i] = b->rec[j];
        b->rec[j] = r;
    }
}

static void read_block(Reader& R, luxpack::Block& B, const std::string& body)
{
    B.open(reinterpret_cast<const u8*>(body.data()), body.size(), luxpack::WANT_FLAGS);
    Snap* out = R.snap;
    u64 state = R.state;
    const Chances& c = *R.odds;
    B.quick([&](luxpack::v4 planes, u64 all, bool black, int a, unsigned flags) __attribute__((always_inline)) {
        const int label = LABEL[a];
        const unsigned men = count(all), cell = c.label[std::min(std::abs(label), 1500)] + c.men[men & 63];
        state += GOLD;
        out->planes = planes;
        out->all = all;
        out->tail = (u32(u16(label)) | u32(!black) << 16 | men << 24) | u64(cell) << 32;
        out += !flags & (u32(mix(state) >> 32) < c.chance[cell]);
        if (out - R.snap == BATCH) [[unlikely]] {
            settle_known(R, out);
            out = R.snap;
        }
    });
    settle_known(R, out);
    R.state = state;
    R.raw += B.rows;
}

static std::vector<std::string> blocks_of(const luxpack::Pack& k, int effort)
{
    std::vector<std::string> out;
    for (size_t f = 0, n = 0, r = 0, l = 0; f < k.families.size();)
        out.push_back(luxpack::make_block(k, f, n, r, l, effort));
    return out;
}

// Leela's games out of a binpack: a chain of positions is a family, every position a row but those that its maker marks as ones to leave out
static luxpack::Pack chains(const std::string& raw)
{
    luxpack::Pack k;
    for (size_t at = 0; at + 8 <= raw.size();) {
        u32 n;
        std::memcpy(&n, raw.data() + at + 4, 4);
        std::vector<u8> copy(raw.data() + at + 8, raw.data() + at + 8 + n);
        copy.resize(n + 64);
        at += 8 + n;
        for (const u8 *p = copy.data(), *end = p + n; end - p >= 34;) {
            u8 men[72];
            unsigned plies, clock;
            Game g;
            if (!read_head(p, g, men, plies, clock))
                throw std::runtime_error("broken");
            const unsigned about = be16(p + 28);
            const int won = unzip(about >> 14);
            bool white = !(g.us & g.planes[3]);
            luxpack::Family a;
            a.root.planes = g.planes, a.root.all = g.us | g.them, a.root.clock = int(std::min(255u, clock)), a.root.black = !white;
            a.root.still = g.still & (1ull | 1ull << 7 | 1ull << 56 | 1ull << 63);
            a.ply = int(about & 0x3FFF), a.result = won == 0 ? 2 : (won > 0) == white ? 3 : 1, a.nodes = plies, a.row = g.score != SKIP;
            p += 34;
            const auto say_ = [&] {
                if (g.score == SKIP)
                    return;
                luxpack::Said s;
                s.won = u16(luxpack::value_step(q_of(g.score)));
                const u64 black = g.planes[3];
                s.flags = u8(((g.to & g.them) != 0) | in_check(g.us | g.them, g.planes[0], g.planes[1], g.planes[2], black, white) << 1);
                k.said.push_back(s);
            };
            say_();
            k.families.push_back(a);
            g.bit = 0;
            for (unsigned i = 0; i < plies; ++i) {
                luxpack::Node x;
                x.move = {u8(first(g.from)), u8(first(g.to)), u8(g.kind == CASTLE ? luxpack::CASTLE : g.kind == PASSANT ? luxpack::PASSANT : 0)};
                if (((g.planes[0] | g.planes[1] | g.planes[2]) & g.from) == 0 && (g.to & (RANK | RANK << 56)))
                    x.move.kind = u8(luxpack::PROMOTE + (g.man & 7));
                white ? make<true>(g, men) : make<false>(g, men);
                white = !white;
                if (!(white ? next<true>(g, men, p) : next<false>(g, men, p)))
                    throw std::runtime_error("broken");
                x.type = g.score == SKIP ? luxpack::ON_THE_WAY : luxpack::KEPT;
                k.nodes.push_back(x);
                say_();
            }
            if (plies)
                p += (g.bit + 7) >> 3;
        }
    }
    return k;
}

int main(int argc, char** argv)
{
    u8 label[1501], men[64]; u32 chance[128]; float weight[128];
    std::fill_n(label, 1501, u8(0)); std::fill_n(men, 64, u8(0)); std::fill_n(chance, 128, ~0u); std::fill_n(weight, 128, 1.f);
    void* const odds = feed_chances(label, men, chance, weight, 128);
    for (int a = 0; a < 1024; ++a) { const double q = luxpack::value_of(a); LABEL[a] = std::int16_t(std::clamp(std::lround(660.6 * q / (1 - 0.9751875 * std::pow(q, 10))), -30000L, 30000L)); }
    const auto file = [](const char* name, size_t most) { std::ifstream f(name, std::ios::binary); std::string s(most, 0); f.read(s.data(), i64(most)); s.resize(size_t(f.gcount())); size_t end = 0; while (end + 8 <= s.size()) { u32 n; std::memcpy(&n, s.data() + end + 4, 4); if (end + 8 + n > s.size()) break; end += 8 + n; } s.resize(end); return s; };
    const std::string rows = file(argv[1], size_t(1) << 30), games = file(argv[3], size_t(48) << 20);
    luxpack::Pack beside;   // the rows with the games that they stand beside
    {
        std::vector<const u8*> r;
        for (size_t at = 0; at + 8 <= rows.size();) { u32 n; std::memcpy(&n, rows.data() + at + 4, 4); for (u32 k = 0; k + 34 <= n; k += 34) r.push_back(reinterpret_cast<const u8*>(rows.data()) + at + 8 + k); at += 8 + n; }
        std::ifstream f(argv[2]); std::string line; int game = 0;
        while (std::getline(f, line)) {
            if (line[0] == 'G') { luxpack::Family a; a.root = luxpack::straight(luxpack::read_fen(line.substr(2))); a.source = 152; a.number = game++; beside.families.push_back(a); continue; }
            std::istringstream in(line.substr(2)); int from, to, how, i = 0; in >> from >> to >> how; if (line[0] == 'r') in >> i;
            luxpack::Node x; x.move = {u8(from), u8(to), u8(how)}; x.type = line[0] == 'r' ? luxpack::BESIDE : luxpack::ON_THE_WAY; beside.nodes.push_back(x); ++beside.families.back().nodes;
            if (line[0] == 'r') { luxpack::Said s; s.won = u16(luxpack::value_step(q_of(unzip(be16(r[size_t(i)] + 26))))); const unsigned mv = be16(r[size_t(i)] + 24); s.flags = be64(r[size_t(i)]) >> (mv >> 2 & 63) & 1; beside.said.push_back(s); }
        }
    }
    const luxpack::Pack whole = chains(games);
    const auto R = std::make_unique<Reader>();
    R->odds = static_cast<const Chances*>(odds);
    R->state = 1;
    Block block;
    R->into[0] = &block;
    const std::unique_ptr<u8[]> buf(new u8[ROOM + 64]());
    const auto old_ = [&](const std::string& raw) { for (size_t at = 0; at + 8 <= raw.size();) { u32 n; std::memcpy(&n, raw.data() + at + 4, 4); std::memcpy(buf.get(), raw.data() + at + 8, n); block.n = 0; read_chunk<false>(*R, buf.get(), buf.get() + n); at += 8 + n; } };
    const auto time_ = [&](auto&& f) { double best = 1e9; u64 raw = 0, kept = 0; for (int k = 0; k < 7; ++k) { R->raw = R->kept = R->marked = 0; const double t = now(); f(); best = std::min(best, now() - t); raw = R->raw, kept = R->kept; } return std::tuple{best, raw, kept}; };
    struct Kind { const char* name; const std::string* old_; const luxpack::Pack* pack; };
    luxpack::Block B;
    for (const Kind& k : {Kind{"one random move off our games", &rows, &beside}, Kind{"Leela's games", &games, &whole}}) {
        const auto [t, raw, kept] = time_([&] { old_(*k.old_); });
        std::printf("%s\n  binpack        %7.3f bytes a position, %5.1f ns to a record, %.1f million a second (%llu read, %llu kept)\n", k.name, double(k.old_->size()) / double(raw), t / double(raw) * 1e9, double(raw) / t / 1e6, (unsigned long long)raw, (unsigned long long)kept);
        for (const int effort : {1, 19}) {
            const std::vector<std::string> bodies = blocks_of(*k.pack, effort);
            size_t bytes = 0;
            for (const std::string& s : bodies)
                bytes += s.size() + 8;
            const auto [u, raw2, kept2] = time_([&] { for (const std::string& s : bodies) { block.n = 0; read_block(*R, B, s); } });
            const auto [v, raw3, kept3] = time_([&] { for (const std::string& s : bodies) B.open(reinterpret_cast<const u8*>(s.data()), s.size(), luxpack::WANT_FLAGS); });
            std::printf("  luxpack zstd %-2d %6.3f bytes a position, %5.1f ns to a record, %.1f million a second (%llu read, %llu kept), %.1f ns of it unpacking\n", effort, double(bytes) / double(raw2), u / double(raw2) * 1e9, double(raw2) / u / 1e6, (unsigned long long)raw2, (unsigned long long)kept2, v / double(raw2) * 1e9);
            u32 n; std::memcpy(&n, bodies[0].data() + 20, 4);
            for (u32 i = 0; i < n; ++i) { luxpack::Column c; std::memcpy(&c, bodies[0].data() + 24 + 16 * i, 16); u32 first_rows; std::memcpy(&first_rows, bodies[0].data() + 8, 4); std::printf("   %.4s %.3f/%.3f", c.name, double(c.bytes) / first_rows, double(c.size) / first_rows); }
            std::printf("\n");
        }
    }
}
