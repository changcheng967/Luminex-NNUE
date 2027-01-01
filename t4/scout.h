// The scout of pick() in step.py: a tiny network that says how hard a position will pull on the big one. Every position's men by square, as each side sees them, are summed up out of a table of LANES
// bytes a row, which lies in the second level cache whole. What of a sum lies between 0 and 1 goes to the 32 numbers of the second layer as half floats, over the tensor cores. See scout.py
typedef unsigned long long u64;
typedef unsigned int u32;
typedef unsigned short u16;
#define DEV __device__ __forceinline__
#define ONE (LANES == 64)                     // a thread has one word of one view, else WORDS words of both
#define WORDS (ONE ? 1 : LANES / 64)          // words of four lanes that a thread has
#define PARTS (ONE ? 1 : LANES / 128)         // of these for each view

DEV u32 half_of(float v) { return (__float_as_uint(v * 1.925929944387236e-34f) + 0xFFFu) >> 13; }   // of a number from 0 to 1. What is under 2^-14 becomes 0
DEV float of_half(u32 h) {
    const float v = __uint_as_float((h & 0x7FFFu) << 13) * 5.192296858534828e33f;
    return h & 0x8000u ? -v : v;
}

// rec [n][4]: the records, see feed.h. table [768][LANES / 4]: four weights in a word, each a whole number of steps plus 128. bias [LANES]. x [n][2 * LANES] out, the side to move's view first
extern "C" __global__ __launch_bounds__(256) void men_by_square(const u64* rec, const u32* table, const float* bias, u32* x, float step, int n) {
    const int tid = threadIdx.x, me = tid & 31, word = ONE ? me & 15 : me;
    for (int i = blockIdx.x * 8 + (tid >> 5); i < n; i += gridDim.x * 8) {
        const u64* r = rec + (size_t)i * 4;
        u64 occ = r[0], men = r[1];
        const bool white = r[3] >> 16 & 1;
        const float less = 128.f * (float)__popcll(occ);
        u32 even[WORDS], odd[WORDS];
#pragma unroll
        for (int k = 0; k < WORDS; ++k) even[k] = odd[k] = 0u;
        for (int j = 0; occ; ++j, occ &= occ - 1) {
            if (j == 16) men = r[2];
            const int code = (int)men & 15, s = (__ffsll(occ) - 1) ^ (white ? 0 : 56), kind = code < 6 ? code : code - 6;
            const bool own = (code < 6) == white;
            men >>= 4;
            const int row[2] = {(own ? kind : kind + 6) * 64 + s, (own ? kind + 6 : kind) * 64 + (s ^ 56)};
#pragma unroll
            for (int k = 0; k < WORDS; ++k) {
                const int view = ONE ? me >> 4 : k / PARTS, part = k % PARTS;
                const u32 w = table[row[view] * (LANES / 4) + part * 32 + word];
                even[k] += w & 0x00FF00FFu;
                odd[k] += w >> 8 & 0x00FF00FFu;
            }
        }
#pragma unroll
        for (int k = 0; k < WORDS; ++k) {
            const int view = ONE ? me >> 4 : k / PARTS, part = k % PARTS, at = (part * 32 + word) * 4;
            const float a = __saturatef(((float)(even[k] & 0xFFFFu) - less) * step + bias[at]), b = __saturatef(((float)(odd[k] & 0xFFFFu) - less) * step + bias[at + 1]);
            const float c = __saturatef(((float)(even[k] >> 16) - less) * step + bias[at + 2]), d = __saturatef(((float)(odd[k] >> 16) - less) * step + bias[at + 3]);
            u32* to = x + (size_t)i * LANES + view * (LANES / 2) + at / 2;
            to[0] = half_of(a) | half_of(b) << 16;
            to[1] = half_of(c) | half_of(d) << 16;
        }
    }
}

// mid [n][32]: what the men give to each number of the second layer. side [32][25]: what the other facts give, in scout_test.py's order, and a constant. out [32], last: the one answer's weights
extern "C" __global__ __launch_bounds__(256) void answer(const u64* rec, const u16* mid, const float* side, const float* out, float* s, float last, int n) {
    const int tid = threadIdx.x, me = tid & 31;
    const float* w = side + me * 25;
    for (int i = blockIdx.x * 8 + (tid >> 5); i < n; i += gridDim.x * 8) {
        const u64 r = rec[(size_t)i * 4 + 3];
        const float label = tanhf((float)(short)(r & 0xFFFFu) / 800.f), a = fabsf(label);
        const int men = (int)(r >> 24 & 255u);
        float z = of_half(mid[(size_t)i * 32 + me]) + w[24] + label * w[0] + a * w[1] + label * label * w[2] + (float)men * 0.03125f * w[3] + w[16 + (men - 1 >> 2)];
#pragma unroll
        for (int k = 0; k < 9; ++k) z += fmaxf(1.f - fabsf(a - 0.125f * (float)k) * 8.f, 0.f) * w[4 + k];
#pragma unroll
        for (int k = 0; k < 3; ++k) z += r >> (17 + k) & 1u ? w[13 + k] : 0.f;
        z = fmaxf(z, 0.f) * out[me];
#pragma unroll
        for (int k = 16; k; k >>= 1) z += __shfl_xor_sync(0xFFFFFFFFu, z, k);
        if (!me) s[i] = expf(fminf(fmaxf(z + last, -7.f), 7.f));
    }
}
