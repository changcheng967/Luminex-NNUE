// The command line tool of luxpack.
//
//   luxpack info FILE               what the file says of itself, its rows and the bytes of each column
//   luxpack rows FILE [N]           the first rows as text: FEN, the value's step and the drawn one, flags, her best move, and the level of each legal move, and the best one that a search has found
//   luxpack pack FILE OUT [FORM]    the same rows once more, as `packed` (the smallest, for disks and networks), `light` (the moves left as they are, quickest to read from memory for its size) or `plain`
//   luxpack binpack FILE OUT        its rows as a binpack, 34 bytes each: position, her best move and her value in the centipawns that Leela's public binpacks have,
//                                   660.6 q / (1 - 0.9751875 q^10). Where a search has looked for the best move it is that one, with the ply 9999. The rest has no place there
//   luxpack take FILE OUT TEXT KIND SOURCE   the single positions of a binpack, each a family of its own. TEXT is a file with what the new one says of itself, KIND the number that it gives to such rows
//                                   (0: 2 for a row that our own games gave with a quiet move made, else 1), SOURCE where they come from. The move of a row with the ply 9999 is one that a
//                                   search has found and stays. Any other is the teacher's own, and without her shares only whether it takes something is kept
//   luxpack join OUT TEXT FILE...   the blocks of several files in one, as they stand
//
// Build: g++ -O3 -march=native -std=c++20 tool.cpp -o luxpack -lzstd
#include "luxpack.h"

#include <cinttypes>
#include <map>

using namespace luxpack;

static std::string name_of(Way w)
{
    if (w.kind == PASS)
        return "0000";
    const unsigned to = w.kind == CASTLE ? (w.from & 56) + (w.to > w.from ? 6 : 2) : w.to;
    std::string s{char('a' + (w.from & 7)), char('1' + (w.from >> 3)), char('a' + (to & 7)), char('1' + (to >> 3))};
    if (w.kind > PROMOTE)
        s += "pnbrq"[w.kind - PROMOTE];
    return s;
}

static Way way_of(Move m, bool black) { return {u8(m.from ^ (black ? 56 : 0)), u8(m.to ^ (black ? 56 : 0)), m.kind}; }

static int info(File& f)
{
    std::printf("%s\n", f.text.c_str());
    u64 rows = 0, families = 0, moves = 0;
    std::map<std::string, std::pair<u64, u64>> bytes;
    Block b;
    for (size_t i = 0; i < f.blocks.size(); ++i) {
        f.load(i, b, 0);
        rows += b.rows, families += b.families, moves += b.moves;
        for (const Column& c : b.columns) {
            auto& [here, plain] = bytes[std::string(c.name, 4)];
            here += c.bytes, plain += c.size;
        }
    }
    std::printf("%zu blocks, %" PRIu64 " rows in %" PRIu64 " families, %" PRIu64 " moves\nbytes a row, in the file and unpacked:\n", f.blocks.size(), rows, families, moves);
    for (const auto& [name, n] : bytes)
        std::printf("  %s %8.3f %8.3f\n", name.c_str(), double(n.first) / double(rows), double(n.second) / double(rows));
    return 0;
}

static int pack(File& f, const char* path, const std::string& form)
{
    if (form != "packed" && form != "light" && form != "plain")
        throw std::runtime_error("no such form: " + form);
    Writer w(path, f.text);
    Block b;
    for (size_t i = 0; i < f.blocks.size(); ++i) {
        f.load(i, b);
        Pack k;
        b.whole(k);
        w.add(k, form == "plain" ? 0 : 19, form == "light" ? LIGHT : 1);
    }
    w.close();
    std::printf("%" PRIu64 " rows, %.3f bytes each\n", w.rows, double(w.at) / double(w.rows));
    return 0;
}

static int rows(File& f, u64 most)
{
    Block b;
    for (size_t i = 0; i < f.blocks.size() && most; ++i) {
        f.load(i, b);
        Pack k;
        std::vector<Position> at;
        b.whole(k, &at);
        size_t level = 0;
        for (size_t r = 0; r < k.said.size() && most; ++r, --most) {
            const Said& s = k.said[r];
            std::string line = fen_of(turned(at[r])) + " | " + std::to_string(s.won) + " " + std::to_string(s.drawn) + " " + std::to_string(s.flags);
            if (s.moves) {
                const Legal l(turned(at[r]));
                line += " | " + name_of(way_of(l.pick(s.best), at[r].black)) + " |";
                int j = 0;
                l.each([&](Move m) { line += " " + name_of(way_of(m, at[r].black)) + ":" + std::to_string(k.levels[level + size_t(j++)]); });
                level += s.moves;
            }
            if (s.found != 255)
                line += " | found " + name_of(way_of(Legal(turned(at[r])).pick(s.found), at[r].black));
            std::puts(line.c_str());
        }
    }
    return 0;
}

static int binpack(File& f, const char* path)
{
    std::FILE* const out = std::fopen(path, "wb");
    if (!out)
        throw std::runtime_error(std::string("cannot write ") + path);
    constexpr size_t CHUNK = (1 << 20) / 34 * 34;
    std::string wait;
    const auto flush = [&] {
        const u32 n = u32(wait.size());
        if (n && (std::fwrite("BINP", 1, 4, out) != 4 || std::fwrite(&n, 1, 4, out) != 4 || std::fwrite(wait.data(), 1, n, out) != n))
            throw std::runtime_error("the disk is full");
        wait.clear();
    };
    Block b;
    u64 rows = 0;
    for (size_t i = 0; i < f.blocks.size(); ++i) {
        f.load(i, b);
        Pack k;
        std::vector<Position> at;
        b.whole(k, &at);
        for (size_t r = 0; r < k.said.size(); ++r, ++rows) {
            const Said& s = k.said[r];
            const Position& p = at[r];
            u8 row[34] = {};
            for (int j = 0; j < 8; ++j)
                row[j] = u8(p.all >> (56 - 8 * j));
            const u64 stepped = p.step && Legal(turned(p)).passants ? p.black ? p.step << 8 : p.step >> 8 : 0;   // the pawn that can be taken en passant
            int n = 0;
            for (u64 m = p.all; m; m &= m - 1, ++n) {
                const unsigned at_ = first(m), kind = unsigned(p.planes[0] >> at_ & 1) | unsigned(p.planes[1] >> at_ & 1) << 1 | unsigned(p.planes[2] >> at_ & 1) << 2, dark = unsigned(p.planes[3] >> at_ & 1);
                const u64 bit = m & -m;
                const unsigned code = bit & stepped ? 12 : bit & p.still ? 13 + dark : kind == KING && dark && p.black ? 15 : 2 * kind + dark;
                row[8 + n / 2] |= u8(code << 4 * (n & 1));
            }
            const bool found = s.found != 255;
            if (s.moves || found) {
                const Way w = way_of(Legal(turned(p)).pick(found ? s.found : s.best), p.black);
                const unsigned type = w.kind == CASTLE ? 2 : w.kind == PASSANT ? 3 : w.kind > PROMOTE ? 1 : 0, code = type << 14 | w.from << 8 | w.to << 2 | (type == 1 ? w.kind - PROMOTE - KNIGHT : 0);
                row[24] = u8(code >> 8), row[25] = u8(code);
            }
            const double q = value_of(s.won), cp = std::clamp(660.6 * q / (1 - 0.9751875 * std::pow(q, 10)), -30000.0, 30000.0);
            const int c = int(std::lround(cp)), word = c < 0 ? -2 * c - 1 : 2 * c;
            row[26] = u8(word >> 8), row[27] = u8(word);
            row[28] = 9998 >> 8, row[29] = u8(found ? 9999 & 255 : 9998 & 255);   // a position without a game, as others write it
            row[30] = u8(p.clock >> 8), row[31] = u8(p.clock);
            wait.append(reinterpret_cast<const char*>(row), 34);
            if (wait.size() == CHUNK)
                flush();
        }
    }
    flush();
    if (std::fclose(out))
        throw std::runtime_error("the disk is full");
    std::printf("%" PRIu64 " rows\n", rows);
    return 0;
}

static std::string read_all(const char* path)
{
    std::FILE* const f = std::fopen(path, "rb");
    if (!f)
        throw std::runtime_error(std::string("cannot read ") + path);
    std::string s;
    char part[1 << 16];
    for (size_t n; (n = std::fread(part, 1, sizeof part, f)) > 0;)
        s.append(part, n);
    std::fclose(f);
    return s;
}

// The step on the half circle whose value a binpack writes as c centipawns
static int step_of(int c)
{
    static const std::vector<u16> steps = [] {
        std::vector<u16> t(32768);
        double q = 0;
        for (int i = 0; i < 32768; ++i) {
            for (double hi = 1; hi - q > 1e-9;) {   // the value grows with the centipawns, so the search begins where the last one ended
                const double mid = (q + hi) / 2;
                (660.6 * mid / (1 - 0.9751875 * std::pow(mid, 10)) < i ? q : hi) = mid;
            }
            t[size_t(i)] = u16(value_step(q));
        }
        return t;
    }();
    return c < 0 ? HALF_TURN - steps[size_t(std::min(-c, 32767))] : steps[size_t(c)];
}

static int take(const char* in, const char* path, const char* text, int kind, i64 source)
{
    const std::string data = read_all(in);
    Writer w(path, read_all(text));
    Pack k;
    for (size_t at = 0; at < data.size();) {
        u32 n;
        if (at + 8 > data.size() || data.compare(at, 4, "BINP") || (std::memcpy(&n, data.data() + at + 4, 4), at + 8 + n > data.size()) || n % 34)
            throw std::runtime_error("not a binpack of single positions");
        for (const u8 *row = reinterpret_cast<const u8*>(data.data()) + at + 8, *const end = row + n; row < end; row += 34) {
            const auto two = [&](int i) { return unsigned(row[i] << 8 | row[i + 1]); };
            if (two(32))
                throw std::runtime_error("a game and not a single position");
            Family a;
            Position& p = a.root;
            for (int i = 0; i < 8; ++i)
                p.all = p.all << 8 | row[i];
            int i = 0;
            for (u64 m = p.all; m; m &= m - 1, ++i) {
                const u64 bit = m & -m;
                const unsigned code = row[8 + i / 2] >> 4 * (i & 1) & 15, man = code < 12 ? code : code == 12 ? unsigned(first(m) > 31) : code == 15 ? 2 * KING + 1 : 2 * ROOK + code - 13;
                for (int j = 0; j < 3; ++j)
                    p.planes[j] |= man >> (j + 1) & 1 ? bit : 0;
                p.planes[3] |= man & 1 ? bit : 0;
                p.step |= code != 12 ? 0 : man ? bit << 8 : bit >> 8;
                p.still |= code == 13 || code == 14 ? bit : 0;
                p.black |= code == 15;
            }
            p.clock = int(std::min(two(30), 255u));
            const unsigned move = two(24), type = move >> 14, from = move >> 8 & 63, to = move >> 2 & 63, score = two(26), ply = two(28) & 0x3FFF;
            Said s;
            s.won = u16(step_of(score & 1 ? -int(score + 1) / 2 : int(score / 2)));
            s.flags = u8(move && (type == 1 || type == 3 || (type == 0 && (p.all >> to & 1))));
            if (ply == 9999 && move) {
                const unsigned want = type == 1 ? unsigned(PROMOTE) + unsigned(KNIGHT) + (move & 3) : type == 2 ? unsigned(CASTLE) : type == 3 ? unsigned(PASSANT) : unsigned(PLAIN);
                int j = 0;
                Legal(turned(p)).each([&](Move m) {
                    const Way x = way_of(m, p.black);
                    if (x.from == from && x.to == to && x.kind == want)
                        s.found = u8(j);
                    ++j;
                });
                if (s.found == 255)
                    throw std::runtime_error("a move that is not legal: " + fen_of(turned(p)));
            }
            a.row = true;
            a.kept = u8(kind ? kind : ply >= 8100 && ((ply - 8100) & 32) ? 2 : 1);
            a.source = source;
            k.families.push_back(a);
            k.said.push_back(s);
            if (k.families.size() == MOST_ROWS)
                w.add(std::exchange(k, {}));
        }
        at += 8 + size_t(n);
    }
    w.add(k);
    w.close();
    std::printf("%" PRIu64 " rows, %.3f bytes each\n", w.rows, double(w.at) / double(w.rows));
    return 0;
}

static int join(const char* path, const char* text, char** in, int n)
{
    Writer w(path, read_all(text));
    Block b;
    for (int i = 0; i < n; ++i) {
        File f(in[i]);
        for (size_t j = 0; j < f.blocks.size(); ++j) {
            f.load(j, b, 0);
            w.copy(b);
        }
    }
    w.close();
    std::printf("%d files, %u blocks, %" PRIu64 " rows, %.3f bytes each\n", n, w.blocks, w.rows, double(w.at) / double(w.rows));
    return 0;
}

int main(int argc, char** argv)
{
    const std::string what = argc > 2 ? argv[1] : "";
    try {
        if (what == "take" && argc == 7)
            return take(argv[2], argv[3], argv[4], std::atoi(argv[5]), std::atoll(argv[6]));
        if (what == "join" && argc > 4)
            return join(argv[2], argv[3], argv + 4, argc - 4);
        if (what == "info" || what == "rows" || ((what == "binpack" || what == "pack") && argc > 3)) {
            File f(argv[2]);
            return what == "info" ? info(f) : what == "rows" ? rows(f, argc > 3 ? std::strtoull(argv[3], nullptr, 10) : 10) : what == "pack" ? pack(f, argv[3], argc > 4 ? argv[4] : "packed") : binpack(f, argv[3]);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    std::fprintf(stderr, "luxpack info FILE | rows FILE [N] | pack FILE OUT [packed|light|plain] | binpack FILE OUT | take FILE OUT TEXT KIND SOURCE | join OUT TEXT FILE...\n");
    return 2;
}
