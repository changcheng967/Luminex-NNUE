"""Exact contents of small sets of squares as rows of the relation table: their keys for a batch's views, the same keys without the kernel, and which attacks of one man on another each of them tells.
Lines on which a bishop, a rook or a queen sees somebody, their halves as seen from each such man, the four squares that a knight reaches upward and the four downward, what stands before a king and what
beside and behind him, the two squares that a pawn covers. The idea of tuples of squares is Bledsoe's and Browning's (1959), patterns on lines are known from Othello (Michael Buro)"""
import numpy as np

PARTS = {"lines": (0, 46), "halves of lines": (46, 94), "knights, four squares each": (94, 106), "what stands around a king": (106, 108), "the same in two parts": (108, 112), "a pawn's two squares": (112, 128)}
MANY = 128
LINES = [(8 * k, 1, 8) for k in range(8)] + [(k, 8, 8) for k in range(8)] \
    + [(d - 7 if d >= 7 else 8 * (7 - d), 9, 8 - abs(d - 7)) for d in range(15)] + [(a if a <= 7 else 7 + 8 * (a - 7), 7, 8 - abs(a - 7)) for a in range(15)]   # first square, step, squares
CODE = """
extern "C" __global__ void tuple_keys(const u64* rec, u64* out, int n) {   // [2n, 128], see PARTS. 0 where nothing is told
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const Board b = board_of(rec + (u64)i * 4);
    for (int p = 0; p < 2; ++p) {
        const int turn = (p ? 56 : 0) ^ ((king_of(b, p) & 7) < 4 ? 7 : 0);
        unsigned char man[64];
        for (int s = 0; s < 64; ++s) man[s] = 0;
        for (u64 o = b.occ; o; o &= o - 1) { const int s = first64(o), c = code_at(b, s), side = c >= 6; man[s ^ turn] = (unsigned char)(1 + 2 * (c - 6 * side) + (side != p)); }
        u64* const o = out + ((u64)p * n + i) * 128;
        for (int k = 0; k < 128; ++k) o[k] = 0;
        int half = 46, knight = 94, pawn = 112;
        for (int l = 0; l < 46; ++l) {
            const int d = l - 16, a = l - 31, straight = l < 16;
            const int from = l < 8 ? 8 * l : l < 16 ? l - 8 : l < 31 ? (d >= 7 ? d - 7 : 8 * (7 - d)) : a <= 7 ? a : 7 + 8 * (a - 7), step = l < 8 ? 1 : l < 16 ? 8 : l < 31 ? 9 : 7;
            const int many = straight ? 8 : l < 31 ? 8 - iabs(d - 7) : 8 - iabs(a - 7);
            int c[8], who[8], men = 0, slides = 0;
            u64 whole = 0;
            for (int k = 0; k < many; ++k) { c[k] = man[from + k * step]; whole |= (u64)c[k] << (4 * k); if (c[k]) who[men++] = k; }
            if (men < 2) continue;
            for (int m = 0; m < men; ++m) {
                const int kind = (c[who[m]] - 1) >> 1;
                if (kind != 4 && kind != (straight ? 3 : 2)) continue;
                slides = 1;
                const u64 below = (1ull << (4 * who[m] + 4)) - 1;   // him and all before him
                if (m > 0 && half < 94) o[half++] = 2ull << 40 | (u64)l << 32 | (whole & below);
                if (m < men - 1 && half < 94) o[half++] = 2ull << 40 | 1ull << 38 | (u64)l << 32 | (whole & ~(below >> 4));
            }
            if (slides) o[l] = 1ull << 40 | (u64)l << 32 | whole;
        }
        for (int s = 0; s < 64; ++s) {
            if (!man[s]) continue;
            const int kind = (man[s] - 1) >> 1, his = (man[s] - 1) & 1, r = s >> 3, f = s & 7, up = his ? -1 : 1;
            auto at = [&](int y, int x) { return (u32)((y | x) & ~7 ? 0 : man[8 * y + x]); };
            if (kind == 1) for (int w = 0; w < 2; ++w) {
                const int v = w ? -1 : 1;
                const u32 four = at(r + v, f - 2) | at(r + 2 * v, f - 1) << 4 | at(r + 2 * v, f + 1) << 8 | at(r + v, f + 2) << 12;
                if (four && knight < 106) o[knight++] = 3ull << 40 | (u64)(w << 30 | his << 29 | s << 16 | four);
            }
            if (kind == 5) {
                const u32 before = at(r + up, f - 1) | at(r + up, f) << 4 | at(r + up, f + 1) << 8;
                const u32 beside = at(r, f - 1) | at(r, f + 1) << 4 | at(r - up, f - 1) << 8 | at(r - up, f) << 12 | at(r - up, f + 1) << 16;
                const u64 place = (u64)(his << 6 | s) << 32;
                if (before | beside) o[106 + his] = 4ull << 40 | place | before << 20 | beside;
                if (before) o[108 + 2 * his] = 5ull << 40 | place | before;
                if (beside) o[109 + 2 * his] = 6ull << 40 | place | beside;
            }
            if (kind == 0) {
                const u32 two = at(r + up, f - 1) | at(r + up, f + 1) << 4;
                if (two && pawn < 128) o[pawn++] = 7ull << 40 | (u64)(his << 16 | s << 8 | two);
            }
        }
    }
}
"""


def slides(c, line):   # whether a man, 1 + 2 * kind + (1 for the other side's), moves along a line
    return (c - 1) >> 1 in (4, 3 if line < 16 else 2)


def plain_keys(men, view):
    """The keys of a position by their definitions. men: a code from 0 to 11 by the square, as in a record. view: 0 White's, 1 Black's"""
    king = next(q for q, c in men.items() if c == 5 + 6 * view)
    turn = 56 * view ^ (7 if king % 8 < 4 else 0)
    at = {q ^ turn: 1 + 2 * (c % 6) + (c // 6 != view) for q, c in men.items()}
    on = lambda r, f: at.get(8 * r + f, 0) if 0 <= r < 8 and 0 <= f < 8 else 0   # noqa: E731
    out = []
    for l, (first, step, many) in enumerate(LINES):
        there = [(k, at[first + k * step]) for k in range(many) if first + k * step in at]
        for m, (_, c) in enumerate(there):
            if slides(c, l):
                for up, part in ((0, there[:m + 1]), (1, there[m:])):
                    if len(part) > 1:
                        out.append(2 << 40 | up << 38 | l << 32 | sum(x << 4 * k for k, x in part))
        if len(there) > 1 and any(slides(c, l) for _, c in there):
            out.append(1 << 40 | l << 32 | sum(x << 4 * k for k, x in there))
    for q, c in at.items():
        kind, his, r, f = (c - 1) >> 1, (c - 1) & 1, q // 8, q % 8
        up, put = -1 if his else 1, lambda squares: sum(on(*x) << 4 * k for k, x in enumerate(squares))
        if kind == 1:
            for w, v in ((0, 1), (1, -1)):
                four = put(((r + v, f - 2), (r + 2 * v, f - 1), (r + 2 * v, f + 1), (r + v, f + 2)))
                out += [3 << 40 | w << 30 | his << 29 | q << 16 | four] if four else []
        if kind == 5:
            before, beside = put(((r + up, f - 1), (r + up, f), (r + up, f + 1))), put(((r, f - 1), (r, f + 1), (r - up, f - 1), (r - up, f), (r - up, f + 1)))
            place = (his << 6 | q) << 32
            out += [4 << 40 | place | before << 20 | beside] if before or beside else []
            out += [5 << 40 | place | before] if before else []
            out += [6 << 40 | place | beside] if beside else []
        if kind == 0:
            two = put(((r + up, f - 1), (r + up, f + 1)))
            out += [7 << 40 | his << 16 | q << 8 | two] if two else []
    return out


def table_of_pairs(attacks):
    """int [768, 768]: the relation row for two men by their rows of the board table, whichever comes first, -1 for none. attacks: rows.attack_table()"""
    t = attacks.transpose(1, 0, 2, 4, 3, 5).reshape(768, 768)
    return np.where(t >= 0, t, t.T)


def tells(key, pairs, most):
    """The rows below `most` for attacks that a key's contents hold, each told by one key of a position: a line by its neighbours, a half by the man it is seen from, but not a second time for another
    such man below him, two knights by the lower one, a king and a pawn only what no line tells"""
    tag, found = key >> 40, []
    nibble = lambda x, k: x >> 4 * k & 15   # noqa: E731
    if tag in (1, 2):
        l = key >> 32 & 63
        first, step, many = LINES[l]
        men = [(nibble(key, k), first + k * step) for k in range(many) if nibble(key, k)]
        if tag == 1:
            found = [(a, b) for a, b in zip(men, men[1:]) if slides(a[0], l) or slides(b[0], l)]
        elif key >> 38 & 1:
            found = [(men[0], men[1])]
        elif not slides(men[-2][0], l):
            found = [(men[-1], men[-2])]
    elif tag == 3:
        w, c, q = key >> 30 & 1, 3 + (key >> 29 & 1), key >> 16 & 63
        r, f, v = q // 8, q % 8, -1 if w else 1
        for k, (y, x) in enumerate(((r + v, f - 2), (r + 2 * v, f - 1), (r + 2 * v, f + 1), (r + v, f + 2))):
            m = nibble(key, k)
            if m and not (w and (m - 1) >> 1 == 1):
                found.append(((c, q), (m, 8 * y + x)))
    elif tag in (4, 5, 6):
        his, q = key >> 38 & 1, key >> 32 & 63
        r, f, up = q // 8, q % 8, -1 if his else 1
        before, beside = [(r + up, f - 1), (r + up, f), (r + up, f + 1)], [(r, f - 1), (r, f + 1), (r - up, f - 1), (r - up, f), (r - up, f + 1)]
        where = {4: beside + before, 5: before, 6: beside}[tag]
        for k, (y, x) in enumerate(where):
            m = nibble(key, k)
            if m and (m - 1) >> 1 not in (4, 3 if y == r or x == f else 2):
                found.append(((11 + his, q), (m, 8 * y + x)))
    elif tag == 7:
        his, q = key >> 16 & 1, key >> 8 & 63
        r, f, up = q // 8, q % 8, -1 if his else 1
        found = [((1 + his, q), (nibble(key, k), 8 * (r + up) + x)) for k, x in enumerate((f - 1, f + 1)) if (nibble(key, k) - 1) >> 1 in (1, 3) and nibble(key, k)]
    rows = [int(pairs[(a - 1) * 64 + p, (b - 1) * 64 + q]) for (a, p), (b, q) in found]
    return [x for x in rows if 0 <= x < most]
