// Rows of ideas that are tried on a finished network before anybody builds a kernel for them, see ideas.py. This file is compiled behind rows.h.
//
// cover, ours: a row for each man but the kings that the other side attacks: whose he is, what and where, the cheapest man that attacks him and whether nothing, a piece or a pawn protects him.
// ring: a row for each knight, bishop, rook and queen that attacks squares beside the other side's king: whose king it is, the man's type, where he stands from there and whether he attacks one such
// square, two or more. What stands near the king has been told to networks since NeuroChess, the form is ours.
#define COVER_ROWS (2 * 5 * 64 * 5 * 3)
#define RING_ROWS (2 * 4 * 225 * 3)

HD u64 reach_of(const Board& b, int s, int side, int type) {   // the squares that a man attacks
    u64 x = 1ull << s, hit = 0;
    if (type == 0) return pawn_hits(x, side);
    if (type == 1) return knight_hits(x);
    if (type == 5) return king_hits(x);
    u64 dia, ant, fil, ran;
    line_masks(s, x, &dia, &ant, &fil, &ran);
    if (type != 3) hit |= line_hits(b.occ, x, dia) | line_hits(b.occ, x, ant);
    if (type != 2) hit |= line_hits(b.occ, x, fil) | line_hits(b.occ, x, ran);
    return hit;
}

HD int first_class(const u64* by, int s) {   // the cheapest class of men that attacks a square: pawn, minor piece, rook, queen, king, or 5
    for (int k = 0; k < 5; ++k)
        if (by[k] >> s & 1) return k;
    return 5;
}

HD void idea_of(const Board& b, int idea, List& white, List& black) {
    const int king[2] = {king_of(b, 0), king_of(b, 1)}, turn[2] = {(king[0] & 7) < 4 ? 7 : 0, 56 ^ ((king[1] & 7) < 4 ? 7 : 0)};
    u64 by[2][5] = {{0, 0, 0, 0, 0}, {0, 0, 0, 0, 0}};
    for (u64 o = b.occ; o; o &= o - 1) {
        const int s = first64(o), c = code_at(b, s), side = c >= 6, t = c - 6 * side;
        const u64 hit = reach_of(b, s, side, t);
        by[side][t - (t > 1)] |= hit;   // bishops go with the knights
        const int many = idea == 2 && t > 0 && t < 5 ? imin(count64(hit & king_hits(1ull << king[!side])), 3) : 0;
        for (int p = 0; many && p < 2; ++p) {
            const int at = s ^ turn[p], k = king[!side] ^ turn[p];
            (p ? black : white).put((((side == p) * 4 + t - 1) * 225 + ((at >> 3) - (k >> 3) + 7) * 15 + (at & 7) - (k & 7) + 7) * 3 + many - 1);   // the view's own king comes first
        }
    }
    for (u64 o = idea == 1 ? b.occ : 0; o; o &= o - 1) {
        const int s = first64(o), c = code_at(b, s), side = c >= 6, t = c - 6 * side, from = first_class(by[!side], s);
        if (t == 5 || from == 5) continue;
        const int held = by[side][0] >> s & 1 ? 2 : first_class(by[side], s) < 5;
        for (int p = 0; p < 2; ++p) (p ? black : white).put(((((side ^ p) * 5 + t) * 64 + (s ^ turn[p])) * 5 + from) * 3 + held);
    }
}

#ifdef __CUDACC__
// rows [2n, cap] of an idea for n records' views, White's of all records first, of which the first cnt [2n] count
extern "C" __global__ void idea_rows(const u64* rec, int* rows, int* cnt, int idea, int n, int cap) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    List white = {rows + (u64)i * cap, cap, 0}, black = {rows + (u64)(n + i) * cap, cap, 0};
    idea_of(board_of(rec + (u64)i * 4), idea, white, black);
    cnt[i] = white.n;
    cnt[n + i] = black.n;
}
#endif
