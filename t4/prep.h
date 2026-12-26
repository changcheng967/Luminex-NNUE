// Records to the lists that forward() and backward() read. rows.h stands before this file.
#define ALL 96         // places for a view's relation rows
#ifndef RS
#define RS 64          // for those that are not among the most used, and for those that are
#define RH 64
#endif
#ifndef NREL
#define NREL 121724    // rows of the relation table, the row after them is all zeros
#endif

// A view's cell (view_key) times four plus (men - 1) % 4, so that sorting puts views of one cell together, those with fewer men first.
extern "C" __global__ void view_cells(const u64* rec, short* key, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const u64* r = rec + (u64)i * 4;
    Board b = board_of(r);
    int men = count64(b.occ), white_to_move = (int)(r[3] >> 16) & 1, low = (men - 1) & 3;
    key[i] = (short)(view_key(b, men, white_to_move, 0) * 4 + low);
    key[n + i] = (short)(view_key(b, men, white_to_move, 1) * 4 + low);
}

// Each view's rows into its slot. lists [slots][32]: its men's rows of the board table as places in a tile (64 bytes a row, 0 after the last one), all but its own king,
// which has one row for the whole block. rel [slots][ALL], cnt [slots]: its relation rows. The same in two parts for relations() in board.h: hot [slots][RH] the most used
// ones as places in its tile, hcnt how many pairs of them, cold [slots][RS] the others, filled up to whole fours with the row of zeros, ccnt how many.
// place [NREL]: a row's number among the most used ones, 0 for the others.
extern "C" __global__ void fill_lists(const u64* rec, const u64* shapes, const u64* balances, const int* attacks, const short* place, const int* view_slot, unsigned short* lists,
                                      int* rel, int* cnt, unsigned short* hot, unsigned char* hcnt, int* cold, unsigned char* ccnt, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    Board b = board_of(rec + (u64)i * 4);
    int at[2] = {view_slot[i], view_slot[n + i]};
    List white = {rel + (u64)at[0] * ALL, ALL, 0}, black = {rel + (u64)at[1] * ALL, ALL, 0};
    attack_rows(b, attacks, white, black);
    own_rows(b, shapes, balances, white, black);
    for (int p = 0; p < 2; ++p) {
        u64 v = (u64)at[p];
        int m = imin(p ? black.n : white.n, ALL), k = 0, h = 0, c = 0;
        const int* r = rel + v * ALL;
        unsigned short* ho = hot + v * RH;
        int* co = cold + v * RS;
        cnt[v] = m;
        for (int j = 0; j < m; ++j) {
            int x = place[r[j]];
            if (x && h < RH) ho[h++] = (unsigned short)(x << 6);
            else if (c < RS) co[c++] = r[j];
        }
        hcnt[v] = (unsigned char)((h + 1) >> 1);
        if (h & 1) ho[h] = 0;
        ccnt[v] = (unsigned char)c;
        for (; c & 3; ++c) co[c] = NREL;
        unsigned short* out = lists + v * 32;
        u64 planes[12], some = (v ^ (v >> 1)) & 1 ? 0xAAAAAAAAAAAAAAAAull : 0x5555555555555555ull;   // half of the slots begin with the odd rows, see board.h
        view_planes(b, p, planes);
        for (int turn = 0; turn < 2; ++turn, some = ~some)
            for (int t = 0; t < 12; ++t)
                if (t != 2 * 5)
                    for (u64 x = planes[t] & some; x; x &= x - 1) out[k++] = (unsigned short)((t * 64 + first64(x)) << 6);
        for (int e = imin(k + 4, 32); k < e; ++k) out[k] = 0;   // a group reads as far as its largest view, which has at most three men more
    }
}
