// The views' cells, by which they are sorted. rows.h stands before this file.
// A view's cell (view_key) times four plus (men - 1) % 4, so that sorting puts views of one cell together, those with fewer men first.
extern "C" __global__ void view_cells(const u64* rec, short* key, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const u64* r = rec + (u64)i * 4;
    Board b = board_of(r);
    int men = count64(b.occ), flags = (int)(r[3] >> 16) & 255, white_to_move = flags & 1, low = (men - 1) & 3, readout = readout_of(men, flags);
    key[i] = (short)(view_key(b, men, white_to_move, 0, readout) * 4 + low);
    key[n + i] = (short)(view_key(b, men, white_to_move, 1, readout) * 4 + low);
}
