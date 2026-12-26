// The small layers after the second one, the loss, and the way back to dL/dz, a position a thread. The weights are few (8 buckets of 8 to 32 to 1),
// so a block of threads copies them into shared memory and adds up their gradients there before it adds them to the card's sums.
typedef unsigned long long u64;
typedef unsigned int u32;
#define DEV static __device__ __forceinline__
#define BUCKETS 8
#define L2 8
#define L3 32
// a bucket's numbers in one row: W3 [32][8], b3 [32], Wo [32], bo, b2 [8], the draw head's bias and its weight for the size of the value
#define P_W3 0
#define P_B3 256
#define P_WO 288
#define P_BO 320
#define P_B2 321
#define P_DB 329
#define P_DP 330
#ifndef STEPS127
#define STEPS127 0   // 1: activations in steps of 1/127 as the engine has them, their gradient passes straight through
#endif
// 1: the engine's own arithmetic, bit for bit, on the weights as its file has them. W3, Wo and the second layer's weights behind zs are whole numbers then, activations are counted
// in whole steps of 1/127, and a sum of products is a whole number too. Three more groups say what one of its steps is worth in each row: the second layer's [8], W3's [32] and
// Wo's. That product and the bias are rounded once. The gradients are those of the weights and activations that the whole numbers stand for, they pass every rounding
#ifndef ENGINE
#define ENGINE 0
#endif
#define P_U2 331
#define P_U3 339
#define P_UO 371
#define PARAMS (ENGINE ? 372 : 331)
#define ONE (ENGINE ? 1.f / 127.f : 1.f)   // what an activation's number counts in

DEV float unit(float x) { return fminf(fmaxf(x, 0.f), 1.f); }
DEV float product(float a, float b) { float r; asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }   // keeps the engine's order, whatever fast math allows
DEV float squared(float c) {
    if (ENGINE) return rintf(product(product(c, c), 127.f));
    float a = c * c;
    return STEPS127 ? rintf(a * 127.f) * (1.f / 127.f) : a;
}
DEV float logistic(float x) { return 1.f / (1.f + expf(-x)); }

extern __shared__ float room[];   // the weights, then their gradients, PARAMS a bucket each

// rec [n][4] records, view_slot [2n], zs [slots][16] each view's share of the nine sums, par [8][PARAMS], wn [n] the position's weight over the sum of all,
// kn [n] the draw head's weight of the position (0 where the result is unknown). Out: gz [n][9] = dL/dz, value [n] in centipawns, loss [n] and
// loss2 [n] the value's and the draw head's share of the loss, grad [8][PARAMS] added to.
extern "C" __global__ void tail(const u64* rec, const int* view_slot, const float* zs, const float* par, const float* wn, const float* kn, float clip,
                                float* gz, float* value, float* loss, float* loss2, float* grad, int n) {
    float *w = room, *d = room + BUCKETS * PARAMS;
    int T = blockDim.x;
    for (int i = threadIdx.x; i < BUCKETS * PARAMS; i += T) { w[i] = par[i]; d[i] = 0.f; }
    __syncthreads();
    const int each = 8;   // positions a thread takes one after the other
    for (int r = 0; r < each; ++r) {
        int p = (blockIdx.x * each + r) * T + threadIdx.x;
        if (p >= n) break;
        const u64* x = rec + (u64)p * 4;
        int men = __popcll(x[0]), b = (men - 1) >> 2, white = (int)(x[3] >> 16) & 1, flags = (int)(x[3] >> 16) & 255;
        int own = view_slot[white ? p : n + p], other = view_slot[white ? n + p : p];
        const float *v = w + b * PARAMS, *zo = zs + (u64)own * 16, *zt = zs + (u64)other * 16;
        float* g = d + b * PARAMS;
        float a2[L2], s2[L2], g3[L3];
#pragma unroll
        for (int k = 0; k < L2; ++k) {
            // forward() has taken 127 out of the sums, so times 127 they are whole numbers again
            float z = ENGINE ? fmaf(rintf((zo[k] + zt[k]) * 127.f), v[P_U2 + k], v[P_B2 + k]) : zo[k] + zt[k] + v[P_B2 + k], c = unit(z);
            a2[k] = squared(c);
            s2[k] = z >= 0.f && z <= 1.f ? 2.f * c : 0.f;
        }
        float y = ENGINE ? 0.f : v[P_BO];
#pragma unroll 8
        for (int j = 0; j < L3; ++j) {
            float s = ENGINE ? 0.f : v[P_B3 + j];
#pragma unroll
            for (int k = 0; k < L2; ++k) s = fmaf(v[P_W3 + j * L2 + k], a2[k], s);
            if (ENGINE) s = fmaf(s, v[P_U3 + j], v[P_B3 + j]);
            float c = unit(s), a = squared(c);
            y = fmaf(v[P_WO + j], a, y);
            g3[j] = s >= 0.f && s <= 1.f ? s : -1.f;   // where the unit is alive its input, which gives both a and the slope again
            if (s > 1.f) g3[j] = 2.f;                    // at its limit: an activation of 1 without a slope
        }
        if (ENGINE) y = fmaf(y, v[P_UO], v[P_BO]);
        float cp = 300.f * y, t = fminf(fmaxf((float)(short)(x[3] & 0xFFFFull), -clip), clip);
        float ps = logistic(cp * (1.f / 400.f)), e = ps - logistic(t * (1.f / 400.f)), ae = fabsf(e);
        value[p] = cp;
        loss[p] = ae * ae * ae * wn[p];
        float dy = 3.f * e * ae * ps * (1.f - ps) * (300.f / 400.f) * wn[p];
        // the draw head: a logit from the lanes and from the size of the value, which it does not teach
        float size = fabsf(cp) * (1.f / 400.f), l = zo[8] + zt[8] + v[P_DB] + v[P_DP] * size, drawn = ((flags >> 4) & 3) == 1 ? 1.f : 0.f;
        float q = logistic(l), dl = (q - drawn) * kn[p];
        loss2[p] = (fmaxf(l, 0.f) - drawn * l + log1pf(expf(-fabsf(l)))) * kn[p];
        float g2[L2];
#pragma unroll
        for (int k = 0; k < L2; ++k) g2[k] = 0.f;
        if (dy != 0.f) {
            atomicAdd(g + P_BO, dy);
            const float wo = ENGINE ? v[P_UO] * 127.f : 1.f;   // what a whole number of Wo is worth
            for (int j = 0; j < L3; ++j) {
                if (g3[j] < 0.f) continue;
                float s = g3[j], c = unit(s), h = s <= 1.f ? dy * (v[P_WO + j] * wo) * 2.f * c : 0.f;
                atomicAdd(g + P_WO + j, dy * squared(c) * ONE);
                if (h == 0.f) continue;
                atomicAdd(g + P_B3 + j, h);
                const float h3 = ENGINE ? h * (v[P_U3 + j] * 127.f) : h;
#pragma unroll
                for (int k = 0; k < L2; ++k) {
                    g2[k] = fmaf(h3, v[P_W3 + j * L2 + k], g2[k]);
                    if (a2[k] != 0.f) atomicAdd(g + P_W3 + j * L2 + k, h * a2[k] * ONE);
                }
            }
        }
        float* o = gz + (u64)p * 9;
#pragma unroll
        for (int k = 0; k < L2; ++k) {
            float f = g2[k] * s2[k];
            o[k] = f;
            if (f != 0.f) atomicAdd(g + P_B2 + k, f);
        }
        o[8] = dl;
        if (dl != 0.f) { atomicAdd(g + P_DB, dl); atomicAdd(g + P_DP, dl * size); }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < BUCKETS * PARAMS; i += T)
        if (d[i] != 0.f) atomicAdd(grad + i, d[i]);
}
