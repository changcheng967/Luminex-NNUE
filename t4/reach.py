"""Rows for where a bishop, a rook or a queen can go: one for the exact set of squares that it reaches along its two lines, up to the first man on each side, whoever that is. A queen has two, one for its
straight lines and one for its diagonals. Knights, kings and pawns need none, since where they go hangs on their square alone, which the board's rows tell.

How far each sliding piece goes in each direction has been told to a chess network as numbers by Matthew Lai (Giraffe, 2015), and which squares each kind of piece reaches as a row for each of them by
Martin Emiliano Lombardo (2024), whose loss fell by a tenth, at ten changed rows a move. One row for a man's whole set is ours, as far as we know."""
import numpy as np

STRAIGHT, DIAGONAL = ((1, 0), (-1, 0), (0, 1), (0, -1)), ((1, 1), (-1, 1), (1, -1), (-1, -1))   # files and ranks to go, as the kernel takes them
CODE = """
extern "C" __global__ void reach_rows(const u64* rec, const int* first, int* out, int n) {   // [2n, 20], -1 for none. first [8][64]: where the sets of a group's man on a square begin
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const Board b = board_of(rec + (u64)i * 4);
    for (int p = 0; p < 2; ++p) {
        const int turn = (p ? 56 : 0) ^ ((king_of(b, p) & 7) < 4 ? 7 : 0);
        unsigned char man[64];
        for (int s = 0; s < 64; ++s) man[s] = 0;
        for (u64 o = b.occ; o; o &= o - 1) { const int s = first64(o), c = code_at(b, s), side = c >= 6; man[s ^ turn] = (unsigned char)(1 + 2 * (c - 6 * side) + (side != p)); }
        int* const o = out + ((u64)p * n + i) * 20;
        for (int k = 0; k < 20; ++k) o[k] = -1;
        int to = 0;
        for (int s = 0; s < 64; ++s) {
            const int kind = man[s] ? (man[s] - 1) >> 1 : 0, his = (man[s] - 1) & 1;
            if (kind < 2 || kind > 4) continue;
            for (int g = 0; g < 2; ++g) {   // straight lines, diagonals
                if (kind == (g ? 3 : 2)) continue;
                int at = 0;
                for (int d = 0; d < 4; ++d) {
                    const int df = g ? (d & 1 ? -1 : 1) : (d == 0) - (d == 1), dr = g ? (d & 2 ? -1 : 1) : (d == 2) - (d == 3);
                    int edge = 0, hit = 0;
                    for (int y = (s >> 3) + dr, x = (s & 7) + df; !((x | y) & ~7); y += dr, x += df) { ++edge; if (!hit && man[8 * y + x]) hit = edge; }
                    at = at * imax(edge, 1) + (hit ? hit : imax(edge, 1)) - 1;
                }
                if (to < 20) o[to++] = first[(4 * g + 2 * (kind == 4) + his) * 64 + s] + at;
            }
        }
    }
}
"""


def far(square, way, men=()):   # squares to go to the board's edge or to the first man, whose square counts
    f, r, k = square % 8 + way[0], square // 8 + way[1], 0
    while 0 <= f < 8 and 0 <= r < 8:
        k += 1
        if 8 * r + f in men:
            break
        f, r = f + way[0], r + way[1]
    return k


def firsts():
    """int32 [512], the first row of each group and square, and how many rows there are. Groups: rooks, then queens on straight lines, bishops, then queens on diagonals, the view's own before the others"""
    size = [[int(np.prod([max(1, far(q, way)) for way in ways])) for q in range(64)] for ways in (STRAIGHT, DIAGONAL)]
    many = np.array([size[g // 4][q] for g in range(8) for q in range(64)])
    return (np.cumsum(many) - many).astype(np.int32), int(many.sum())


def by_lines(first):
    """What each row says line by line, for a form with a row for each line of a man in place of one for both: int64 [rows, 2] numbers from 0 on, and how many there are"""
    groups, out, at = [(g, q) for g in range(8) for q in range(64)], [], 0
    for g, q in groups:
        ways = STRAIGHT if g < 4 else DIAGONAL
        size = [max(1, far(q, way)) for way in ways]
        lines = ((0, 1), (2, 3)) if g < 4 else ((0, 3), (1, 2))   # the two ways of each line
        begins = at, at + size[lines[0][0]] * size[lines[0][1]]
        at = begins[1] + size[lines[1][0]] * size[lines[1][1]]
        if len(out) != first[g * 64 + q]:
            raise ValueError("the rows are not in the order of their groups and squares")
        for d in np.ndindex(*size):
            out.append([b + d[i] * size[j] + d[j] for b, (i, j) in zip(begins, lines)])
    return np.array(out), at


def plain_rows(men, view, first):
    """The rows of a view by their definition. men: a code from 0 to 11 by the square"""
    king = next(q for q, c in men.items() if c == 5 + 6 * view)
    turn, out = 56 * view ^ (7 if king % 8 < 4 else 0), []
    at = {q ^ turn: (c % 6, c // 6 != view) for q, c in men.items()}
    for q, (kind, his) in at.items():
        for g, ways in enumerate((STRAIGHT, DIAGONAL)):
            if kind in (4, 2 if g else 3):
                row = 0
                for way in ways:
                    row = row * max(1, far(q, way)) + max(1, far(q, way, at)) - 1
                out.append(int(first[(4 * g + 2 * (kind == 4) + his) * 64 + q]) + row)
    return out
