// Twin files: the same games of Leela's under two sets of values, read side by side. test91 exists with the value of one look of a strong network (what our networks learn from) and with the
// value that Leela's own search gave while she played. twins_write() writes the first file once more with every value moved a step away from the search's, or towards it. twins.py calls it.
//
// Build: g++ -O3 -march=native -std=c++20 -shared -fPIC -pthread twins.cpp -o libtwins.so -lcurl
#include "feed.cpp"

namespace {

constexpr int CLIP = 1500;   // the loss cuts values there

struct Chain {   // the positions of a game, or of a part of it, one after the other
    Game g;
    const u8* text;   // the moves
    unsigned left;    // positions that follow
    bool white;       // whose turn it is
    u8 at[72];

    bool open(const u8* p)   // the first position, as read_chunk() takes it
    {
        const u64 all = be64(p), low = le64(p + 8), high = le64(p + 16);
        if (count(all) - 2 > 30)
            return false;
        u64 b[4];
        for (int k = 0; k < 4; ++k)
            b[k] = _pdep_u64(_pext_u64(low, NIBBLES << k) | _pext_u64(high, NIBBLES << k) << 16, all);
        const u64 more = b[3] & b[2], rook_w = more & ~b[1] & b[0], rook_b = more & b[1] & ~b[0], king_b = more & b[1] & b[0];
        const u64 t0 = b[1] | (more & b[0]), t1 = (b[2] & ~more) | rook_w | rook_b, t2 = (b[3] & ~more) | king_b;
        const u64 black = (b[0] & ~more) | (more & b[1]) | (more & ~b[1] & ~b[0] & ~(RANK << 24));
        const unsigned move = be16(p + 24);
        white = !king_b;
        g.us = white ? all & ~black : black;
        g.them = all ^ g.us;
        g.still = rook_w | rook_b | (rook_w ? 1ull << 4 : 0) | (rook_b ? 1ull << 60 : 0);
        g.step = g.bit = 0;
        g.from = 1ull << (move >> 8 & 63);
        g.to = 1ull << (move >> 2 & 63);
        g.score = unzip(be16(p + 26));
        g.planes = v4{t0, t1, t2, black};
        for (u64 m = all; m; m &= m - 1) {
            const unsigned s = first(m);
            at[s] = u8((t0 >> s & 1) | (t1 >> s & 1) << 1 | (t2 >> s & 1) << 2 | (black >> s & 1) << 3);
        }
        g.man = at[first(g.from)];
        g.kind = PLAIN;
        if (move >> 14 == 1)
            g.man = (g.man & BLACK) | (KNIGHT + (move & 3));
        else if (move >> 14 == 2)
            g.kind = CASTLE;
        else if (move >> 14 == 3)
            g.kind = PASSANT;
        else if ((g.man & 7) == PAWN && (g.from << 16 == g.to || g.to << 16 == g.from))
            g.kind = TWICE;
        left = be16(p + 32);
        text = p + 34;
        return true;
    }

    bool step()
    {
        white ? make<true>(g, at) : make<false>(g, at);
        white = !white;
        --left;
        return white ? next<true>(g, at, text) : next<false>(g, at, text);
    }
};

struct Tape {   // a file's chains, chunk after chunk. A chunk that is not there as a whole ends it
    const u8 *at, *end, *p = nullptr, *stop = nullptr;

    const u8* chain()
    {
        while (p == stop) {
            u32 n;
            if (end - at < 8 || std::memcmp(at, "BINP", 4))
                return nullptr;
            std::memcpy(&n, at + 4, 4);
            if (n > ROOM || end - at - 8 < i64(n))
                return nullptr;
            p = at + 8;
            at = stop = p + n;
        }
        return p;
    }
    void past(const Chain& c) { p = c.text + ((c.g.bit + 7) >> 3); }
};

FN u16 zip(int x) { const auto d = std::int16_t(x); return u16(d << 1 ^ d >> 15); }                      // the way back from unzip(), in 16 bits as the format has it
FN unsigned parts(u16 v) { return 1 + (v > 0xF) + (v > 0xFF) + (v > 0xFFF); }                            // of five bits each, see next() in feed.cpp

struct Text {   // moves and values under construction, a byte's highest bit first
    std::vector<u8>& out;
    u64 hold = 0;
    unsigned n = 0;
    void put(u64 bits, unsigned many)
    {
        hold = hold << many | bits;
        for (n += many; n >= 8; n -= 8)
            out.push_back(u8(hold >> (n - 8)));
    }
    void value(u16 v)
    {
        for (; v > 0xF; v >>= 4)
            put(0x10 | (v & 0xF), 5);
        put(v, 5);
    }
    void end() { if (n) put(0, 8 - n); }
};

double score_of(int cp) { return 1 / (1 + std::exp(std::clamp(cp, -CLIP, CLIP) / -400.0)); }             // the expected score in which the loss measures

struct Away {   // a position's new value: so many steps away from the search's. Curves for each readout's number of men keep the sizes of all values as they are in the first file
    double steps;
    const float *searched, *moved;   // 8 readouts, CLIP + 1 sizes: for the search's value before the step, and for the result, or null
    float point[2 * CLIP + 1];
    Away(double steps, const float* searched, const float* moved) : steps(steps), searched(searched), moved(moved)
    {
        for (int i = 0; i <= 2 * CLIP; ++i)
            point[i] = float(score_of(i - CLIP));
    }
    static float curved(const float* curve, unsigned men, int size) { return curve[((men - 1) >> 2) * (CLIP + 1) + unsigned(std::min(size, CLIP))]; }
    int operator()(int value, int other, unsigned men) const
    {
        if (value == SKIP || std::abs(value) >= CLIP || men < 5)   // with four men both sets say little but won, drawn and lost
            return value;
        const float size = curved(searched, men, std::abs(other));
        const double p = point[value + CLIP], q = score_of(int(std::lround(other < 0 ? -size : size))), r = std::clamp(p - steps * (q - p), score_of(-CLIP), score_of(CLIP));
        const int t = int(std::lround(400 * std::log(r / (1 - r))));
        return moved ? int(std::lround(std::copysign(curved(moved, men, std::abs(t)), float(t)))) : t;
    }
};

// Goes through both files side by side and calls each(a, b, first) for every position. False when they part
template <class Each> bool side_by_side(Tape a, Tape b, Each&& each)
{
    static thread_local Chain x, y;
    for (;;) {
        const u8 *p = a.chain(), *q = b.chain();
        if (!p || !q)
            return true;
        if (std::memcmp(p, q, 26) || std::memcmp(p + 28, q + 28, 6) || !x.open(p) || !y.open(q))
            return false;
        each(x, y, p);
        while (x.left) {
            if (!x.step() || !y.step() || x.g.from != y.g.from || x.g.to != y.g.to || x.g.man != y.g.man || (x.g.score == SKIP) != (y.g.score == SKIP))
                return false;
            each(x, y, nullptr);
        }
        a.past(x);
        b.past(y);
    }
}

}   // namespace

extern "C" {

// How often each size of a value from 0 to CLIP comes among the quiet positions of each readout's number of men: in the first file, in the second one, and so many steps away. sizes: 3 times 8 times
// CLIP + 1. Gives the positions read, or -1 when the files part
i64 twins_count(const u8* a, u64 na, const u8* b, u64 nb, double steps, const float* searched, i64* sizes)
{
    i64 n = 0;
    const Away away(steps, searched, nullptr);
    const bool whole = side_by_side(Tape{a, a + na}, Tape{b, b + nb}, [&](const Chain& x, const Chain& y, const u8*) {
        ++n;
        const Game& g = x.g;
        if (g.score == SKIP || (g.to & g.them) || in_check(g.us | g.them, g.planes[0], g.planes[1], g.planes[2], g.planes[3], x.white))
            return;
        const unsigned men = count(g.us | g.them);
        const int size[3] = {g.score, y.g.score, away(g.score, y.g.score, men)};
        for (int k = 0; k < 3; ++k)
            ++sizes[(8 * k + ((men - 1) >> 2)) * (CLIP + 1) + std::min(std::abs(size[k]), CLIP)];
    });
    return whole ? n : -1;
}

// Writes the first file `many` times more, to paths[k] with its values steps[k] away from the second file's (below nought: towards them). moved: a curve after the other. Gives the bytes, or -1
i64 twins_write(const u8* a, u64 na, const u8* b, u64 nb, int many, const double* steps, const float* searched, const float* moved, const char* const* paths)
{
    struct Copy {
        Away away;
        std::FILE* f;
        std::vector<u8> chunk;
        Text text{chunk};
        int last = 0;   // the last position's value here
        Copy(double steps, const float* searched, const float* moved, const char* path) : away(steps, searched, moved), f(std::fopen(path, "wb")) { chunk.reserve(ROOM + (1 << 16)); }
        Copy(const Copy&) = delete;
        bool flush()
        {
            const u32 n = u32(chunk.size());
            const bool good = f && n <= ROOM && std::fwrite("BINP", 1, 4, f) == 4 && std::fwrite(&n, 4, 1, f) == 1 && std::fwrite(chunk.data(), 1, n, f) == n;
            chunk.clear();
            return good;
        }
    };
    std::deque<Copy> copies;
    for (int k = 0; k < many; ++k)
        copies.emplace_back(steps[k], searched, moved + size_t(k) * 8 * (CLIP + 1), paths[k]);
    u64 bit = 0;
    int last = 0;
    i64 bytes = 0;
    bool good = true;
    good &= side_by_side(Tape{a, a + na}, Tape{b, b + nb}, [&](const Chain& x, const Chain& y, const u8* head) {
        const unsigned men = count(x.g.us | x.g.them), move = head ? 0 : unsigned(x.g.bit - bit) - 5 * parts(zip(x.g.score + last));
        const u64 bits = head ? 0 : be64(x.text + (bit >> 3)) << (bit & 7) >> (64 - move);
        for (Copy& c : copies) {
            const int fresh = c.away(x.g.score, y.g.score, men);
            if (head) {
                const u16 v = zip(fresh);
                c.chunk.insert(c.chunk.end(), head, head + 34);
                c.chunk[c.chunk.size() - 8] = u8(v >> 8);
                c.chunk[c.chunk.size() - 7] = u8(v);
            } else {
                c.text.put(bits, move);
                c.text.value(zip(fresh + c.last));
            }
            c.last = fresh;
            if (!x.left) {
                c.text.end();
                if (c.chunk.size() >= 1 << 20) {
                    bytes += c.chunk.size() + 8;
                    good &= c.flush();
                }
            }
        }
        bit = head ? 0 : x.g.bit;
        last = x.g.score;
    });
    for (Copy& c : copies) {
        if (!c.chunk.empty()) {
            bytes += c.chunk.size() + 8;
            good &= c.flush();
        }
        good &= c.f && std::fclose(c.f) == 0;
    }
    return good ? bytes : -1;
}

}
