// Records to the lists that forward() and backward() read. rows.h stands before this file.
#ifndef RS
#define RS 96          // places for a view's relation rows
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

// Each view's rows into its slot: lists [slots, 32] the rows of the board table as places in a tile (64 bytes a row, 0 after the last man), rel [slots, RS]
// those of the relation table, filled up to whole fours with the row of zeros, cnt [slots] how many of them are real.
extern "C" __global__ void fill_lists(const u64* rec, const u64* shapes, const u64* balances, const int* attacks, const int* view_slot, unsigned short* lists, int* rel, int* cnt, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    Board b = board_of(rec + (u64)i * 4);
    int at[2] = {view_slot[i], view_slot[n + i]};
    List white = {rel + (u64)at[0] * RS, RS, 0}, black = {rel + (u64)at[1] * RS, RS, 0};
    attack_rows(b, attacks, white, black);
    own_rows(b, shapes, balances, white, black);
    for (int p = 0; p < 2; ++p) {
        int m = imin(p ? black.n : white.n, RS), k = 0;
        int* r = rel + (u64)at[p] * RS;
        cnt[at[p]] = m;
        for (; m & 3; ++m) r[m] = NREL;
        unsigned short* out = lists + (u64)at[p] * 32;
        u64 planes[12];
        view_planes(b, p, planes);
        for (int t = 0; t < 12; ++t)
            for (u64 x = planes[t]; x; x &= x - 1) out[k++] = (unsigned short)((t * 64 + first64(x)) << 6);
        for (int e = imin(k + 4, 32); k < e; ++k) out[k] = 0;   // a group reads as far as its largest view, which has at most three men more
    }
}
