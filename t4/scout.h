// The scout of pick() in step.py: a tiny network that says how hard a position will pull on the big one. Every position's men by square, as each side sees them, are summed up out of a table that lies in
// the second level cache whole. What of a sum lies between 0 and 1 goes to the 32 numbers of the second layer as half floats, over the tensor cores. See scout.py
typedef unsigned long long u64;
typedef unsigned int u32;
typedef unsigned short u16;
#define DEV __device__ __forceinline__
#define WORDS (LANES / 64)   // words of four lanes that a thread has: threads 0 to 15 White's view, 16 to 31 Black's

DEV u32 half_of(float v) { return (__float_as_uint(v * 1.925929944387236e-34f) + 0xFFFu) >> 13; }   // of a number from 0 to 1. What is under 2^-14 becomes 0
DEV float of_half(u32 h) {
    const float v = __uint_as_float((h & 0x7FFFu) << 13) * 5.192296858534828e33f;
    return h & 0x8000u ? -v : v;
}

// rec [n][8]: the records, see feed.h. table [12 kinds][64 squares][WORDS][32]: what a man adds to White's view in the first 16 words and to Black's in the others, so that one load of a warp is one line of
// the cache. Four weights are in a word, each a whole number of steps plus 128. bias [LANES]. x [n][2 * LANES] out, the side to move's view first
extern "C" __global__ __launch_bounds__(256) void men_by_square(const u32* rec, const u32* table, const float* bias, u32* x, float step, int n) {
    __shared__ u32 rows[8][32];   // for each position under way where its men's lines begin. A thread looks for the men on two squares
    const int tid = threadIdx.x, me = tid & 31, word = me & 15;
    const u32 below = (1u << me) - 1u, *const own = table + me;
    u32* const at = rows[tid >> 5];
    for (int i = blockIdx.x * 8 + (tid >> 5); i < n; i += gridDim.x * 8) {
        const u32* r = rec + (size_t)i * 8;
        const u32 occ[2] = {r[0], r[1]};
        const int low = __popc(occ[0]), many = low + __popc(occ[1]), view = (me >> 4) ^ (r[6] >> 16 & 1 ? 0 : 1);   // 0: the side to move's
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            if (!(occ[h] >> me & 1u)) continue;
            const int j = __popc(occ[h] & below) + (h ? low : 0);
            at[j] = (((r[2 + (j >> 3)] >> (4 * (j & 7)) & 15u) * 64 + h * 32 + me) * WORDS) * 32;
        }
        __syncwarp();
        u32 even[WORDS], odd[WORDS];
#pragma unroll
        for (int k = 0; k < WORDS; ++k) even[k] = odd[k] = 0u;
        for (int j = 0; j < many; ++j) {
            const u32* w = own + at[j];
#pragma unroll
            for (int k = 0; k < WORDS; ++k) {
                const u32 v = w[k * 32];
                even[k] += v & 0x00FF00FFu;
                odd[k] += v >> 8 & 0x00FF00FFu;
            }
        }
        __syncwarp();   // nobody writes the next position's lines while another thread still reads these
        const float less = 128.f * (float)many;
        u32* to = x + (size_t)i * LANES + view * (LANES / 2) + word * 2;
#pragma unroll
        for (int k = 0; k < WORDS; ++k) {
            const float* b = bias + (k * 16 + word) * 4;
            const float c = __saturatef(((float)(even[k] & 0xFFFFu) - less) * step + b[0]), d = __saturatef(((float)(odd[k] & 0xFFFFu) - less) * step + b[1]);
            const float e = __saturatef(((float)(even[k] >> 16) - less) * step + b[2]), f = __saturatef(((float)(odd[k] >> 16) - less) * step + b[3]);
            to[k * 32] = half_of(c) | half_of(d) << 16;
            to[k * 32 + 1] = half_of(e) | half_of(f) << 16;
        }
    }
}

// mid [n][32]: what the men give to each number of the second layer. side [25][32]: what the other facts give, in scout_test.py's order, and a constant. out [32], last: the one answer's weights
extern "C" __global__ __launch_bounds__(256) void answer(const u32* rec, const u16* mid, const float* side, const float* out, float* s, float last, int n) {
    const int tid = threadIdx.x, me = tid & 31;
    float w[25];
#pragma unroll
    for (int k = 0; k < 25; ++k) w[k] = side[k * 32 + me];
    const float* const by_men = side + 16 * 32 + me;
    const float weight = out[me];
    for (int i = blockIdx.x * 8 + (tid >> 5); i < n; i += gridDim.x * 8) {
        const u32 r = rec[(size_t)i * 8 + 6];
        const float label = tanhf((float)(short)(r & 0xFFFFu) * 0.00125f), a = fabsf(label);
        const int men = (int)(r >> 24);
        float z = of_half(mid[(size_t)i * 32 + me]) + w[24] + label * w[0] + a * w[1] + label * label * w[2] + (float)men * 0.03125f * w[3] + by_men[(men - 1 >> 2) * 32];
#pragma unroll
        for (int k = 0; k < 9; ++k) z += __saturatef(1.f - fabsf(a - 0.125f * (float)k) * 8.f) * w[4 + k];
#pragma unroll
        for (int k = 0; k < 3; ++k) z += r >> (17 + k) & 1u ? w[13 + k] : 0.f;
        z = fmaxf(z, 0.f) * weight;
#pragma unroll
        for (int k = 16; k; k >>= 1) z += __shfl_xor_sync(0xFFFFFFFFu, z, k);
        if (!me) s[i] = expf(fminf(fmaxf(z + last, -7.f), 7.f));
    }
}
