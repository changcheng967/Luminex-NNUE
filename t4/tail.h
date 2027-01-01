// The small layers after the second one, the loss, and the way back to dL/dz, a position a thread. The weights are few (8 buckets of 8 to 32 to 1),
// so a block of threads copies them into shared memory and adds up their gradients there before it adds them to the card's sums.
//
// An atomic add of floats is a loop there: load, add, and store if nobody else has stored meanwhile. Threads of a warp that add to one number at the same moment go round once for each of
// them. So the 32 threads go through the 32 units of the third layer one place apart, and the few numbers that every position adds to have a copy for each of them. Shared memory has 32 banks
// of 4 bytes, and units next to each other lie in different ones, in every bucket alike.
typedef unsigned long long u64;
typedef unsigned int u32;
#define DEV static __device__ __forceinline__
#define BUCKETS 8
#define L2 8
#define L3 32
// 2: the third layer reads both sides of the second one's sums, clamp(z, 0, 1) squared and behind these eight clamp(-z, 0, 1) squared. Known as concatenated ReLU (Shang and others 2016)
#ifndef SIDES
#define SIDES 1
#endif
#define IN (L2 * SIDES)   // what a unit of the third layer reads
// The numbers, in par and in shared memory. First those of the third layer's units, a row for each bucket: W3 [IN][32], b3 [32], Wo [32], and with ENGINE what a step of a unit's sum
// is worth [32]. Then the single ones, eight places for the buckets each: bo, b2 [8], the draw head's bias and its weight for the size of the value, and with ENGINE what a step of
// the second layer's sums [8] and of the output's is worth
#define P_W3 0
#define P_B3 (IN * L3)
#define P_WO (P_B3 + L3)
#define P_U3 (P_WO + L3)
#define S_BO 0
#define S_B2 1
#define S_DB 9
#define S_DP 10
#define S_U2 11
#define S_UO 19
#define TAUGHT P_U3   // numbers of a row that have a gradient
#define FEW 11       // single ones that have one
#define COPIES (BUCKETS * 32)   // places that a single one has among the gradients
#ifndef STEPS127
#define STEPS127 0   // 1: activations in steps of 1/127 as the engine has them, their gradient passes straight through
#endif
// 1: the engine's own arithmetic, bit for bit, on the weights as its file has them. W3, Wo and the second layer's weights behind zs are whole numbers then, activations are counted
// in whole steps of 1/127, and a sum of products is a whole number too. Its product with what a step is worth and the bias are rounded once. The gradients are those of the weights and
// activations that the whole numbers stand for, they pass every rounding
#ifndef ENGINE
#define ENGINE 0
#endif
// How many steps the activations that the second layer reads have, 128 with PLAIN in board.h
#ifndef STEPS
#define STEPS 127.f
#endif
// A position that the network and the label both call won, or both lost, by DECIDED centipawns and more weighs LESS of its weight. Its exact value decides no move. 0: all weigh the same
#ifndef DECIDED
#define DECIDED 0
#define LESS 1.f
#endif
// A position that the network rates too high for the side to move weighs UNEVEN times its weight more. In a search such an error ends a node wrongly, while one that is too low costs only the
// time to look on. Stockfish's networks have had 0.1 to 0.2 of it since 2024 (Linmiao Xu). 0: both sides weigh the same
#ifndef UNEVEN
#define UNEVEN 0.f
#endif
// A position that the network holds for even weighs EVEN of its weight, one of LEVEL centipawns and more all of it, on a line between. Leela's games are full of even positions and a search's
// evaluations are not (one in seven lies under 60 centipawns), and there an error costs least: errors of 8 points in every position under 60 cost 31 Elo, 52 up to 180 and 69 up to 400. 0: none of it
#ifndef LEVEL
#define LEVEL 0.f
#define EVEN 1.f
#endif
// An error of more than HELD, in points of expected score, pulls no harder than one of HELD: the loss goes on in a straight line from there, as Huber (1964) has it for the square. One position in
// twenty makes nine tenths of the gradient's noise, all of them with errors of a quarter of a point and more, and most of that is tactics that no look at rest sees. 0: the cube everywhere
#ifndef HELD
#define HELD 0.f
#endif
// The power of the error that the loss is made of
#ifndef POWER
#define POWER 3.f
#endif
// The score that a value stands for: logistic(value / 400), or with CURVE_AT the curves of curve.py, one for each readout: logarithms of the odds at KNOTS values that lie CURVE_STEP centipawns apart,
// with straight lines between them that go on beyond the ends
// The loss of a quick look that gives a floor: a number that the label passes in all but FLOOR of the cases. Too much costs 1 - FLOOR for each point of expected score and too little FLOOR, whose
// least sum lies at that quantile (Koenker and Bassett 1978). Within NEAR of the label the slope goes through nought in a line. 0: the cube of the error
#ifndef FLOOR
#define FLOOR 0.f
#endif
#define NEAR 0.01f
// 1: from the slope of each position's loss a number of its own is taken off, see teach.py
#ifndef SPARED
#define SPARED 0
#endif
#ifndef THREADS
#define THREADS 512   // of a block, 96 or more
#endif
#define ROW (ENGINE ? TAUGHT + L3 : TAUGHT)
#define PARAMS (BUCKETS * (ROW + (ENGINE ? 20 : 11)))
#define ROOM (PARAMS + BUCKETS * (TAUGHT + FEW * 32))
#define ONE (ENGINE ? 1.f / 127.f : 1.f)   // what an activation's number counts in

DEV float unit(float x) { return fminf(fmaxf(x, 0.f), 1.f); }
DEV float product(float a, float b) { float r; asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }   // keeps the engine's order, whatever fast math allows
DEV float squared(float c) {
    if (ENGINE) return rintf(product(product(c, c), 127.f));
    float a = c * c;
    return STEPS127 ? rintf(a * 127.f) * (1.f / 127.f) : a;
}
DEV float logistic(float x) { return 1.f / (1.f + expf(-x)); }

#ifdef CURVE_AT
__constant__ float curve_at[BUCKETS][KNOTS] = CURVE_AT;
#endif
// up: how fast the score rises with the network's output, which counts in 300 centipawns
DEV float score_of(float cp, int b, float& up) {
#ifdef CURVE_AT
    const float at = cp * (1.f / CURVE_STEP) + (KNOTS - 1) * 0.5f;
    const int k = min(max((int)floorf(at), 0), KNOTS - 2);
    const float low = curve_at[b][k], rise = curve_at[b][k + 1] - low, s = logistic(low + (at - k) * rise);
    up = s * (1.f - s) * rise * (300.f / CURVE_STEP);
#else
    const float s = logistic(cp * (1.f / 400.f));
    up = s * (1.f - s) * (300.f / 400.f);
#endif
    return s;
}

extern __shared__ float room[];   // ROOM floats: the numbers, the gradients of the units' ones [8][TAUGHT], and those of the single ones [FEW][8][32], a copy for each thread of a warp

// rec [n][4] records, view_slot [2n], zs [slots][16] each view's share of the nine sums, par [PARAMS], wn [n] the position's weight over the sum of all,
// kn [n] the draw head's weight of the position (0 where the result is unknown). Out: gz [n][9] = dL/dz, value [n] in centipawns, loss [n] and
// loss2 [n] the value's and the draw head's share of the loss, grad [8 * TAUGHT + FEW * 8] added to, in par's order. spared [n], with SPARED: what is taken off the slope at the value's score.
extern "C" __global__ __launch_bounds__(THREADS) void tail(const u64* rec, const int* view_slot, const float* zs, const float* par, const float* wn, const float* kn, float clip,
                                float* gz, float* value, float* loss, float* loss2, float* grad, int n
#if SPARED
                                , const float* spared
#endif
                                ) {
    float *d = room + PARAMS, *few = d + BUCKETS * TAUGHT;
    const int T = blockDim.x, tid = threadIdx.x, lane = tid & 31;
    for (int i = tid; i < ROOM; i += T) room[i] = i < PARAMS ? par[i] : 0.f;
    __syncthreads();
    for (int p = blockIdx.x * T + tid; p < n; p += gridDim.x * T) {
        const u64* x = rec + (u64)p * 4;
        int flags = (int)(x[3] >> 16) & 255, white = flags & 1, b = ((__popcll(x[0]) - 1) >> 2) + (flags >> 7 & 1) - (flags >> 6 & 1);   // readout_of() in rows.h
        int own = view_slot[white ? p : n + p], other = view_slot[white ? n + p : p];
        const float *v = room + b * ROW, *single = room + BUCKETS * ROW + b, *zo = zs + (u64)own * 16, *zt = zs + (u64)other * 16;
        float *g = d + b * TAUGHT, *mine = few + b * 32 + lane;
        float a2[IN], s2[IN], g3[L3];
#pragma unroll
        for (int k = 0; k < L2; ++k) {
            // forward() has taken STEPS out of the sums, so times STEPS they are whole numbers again
            float z = ENGINE ? fmaf(rintf((zo[k] + zt[k]) * STEPS), single[BUCKETS * (S_U2 + k)], single[BUCKETS * (S_B2 + k)]) : zo[k] + zt[k] + single[BUCKETS * (S_B2 + k)], c = unit(z);
            a2[k] = squared(c);
            s2[k] = z >= 0.f && z <= 1.f ? 2.f * c : 0.f;
#if SIDES == 2
            const float below = unit(-z);
            a2[L2 + k] = squared(below);
            s2[L2 + k] = z < 0.f && z >= -1.f ? -2.f * below : 0.f;
#endif
        }
        float y = ENGINE ? 0.f : single[BUCKETS * S_BO];
#pragma unroll
        for (int i = 0; i < L3; ++i) {
            const float* u = v + ((lane + i) & 31);   // this thread's unit at this moment
            float s = ENGINE ? 0.f : u[P_B3];
#pragma unroll
            for (int k = 0; k < IN; ++k) s = fmaf(u[P_W3 + k * L3], a2[k], s);
            if (ENGINE) s = fmaf(s, u[P_U3], u[P_B3]);
            float c = unit(s), a = squared(c);
            y = fmaf(u[P_WO], a, y);
            g3[i] = s >= 0.f && s <= 1.f ? s : -1.f;   // where the unit is alive its input, which gives both a and the slope again
            if (s > 1.f) g3[i] = 2.f;                    // at its limit: an activation of 1 without a slope
        }
        if (ENGINE) y = fmaf(y, single[BUCKETS * S_UO], single[BUCKETS * S_BO]);
        float cp = 300.f * y, t = fminf(fmaxf((float)(short)(x[3] & 0xFFFFull), -clip), clip);
        float up, e = score_of(cp, b, up) - logistic(t * (1.f / 400.f)), ae = fabsf(e);
        float w = (DECIDED && fminf(fabsf(cp), fabsf(t)) >= DECIDED && cp * t > 0.f ? wn[p] * LESS : wn[p]) * (e > 0.f ? 1.f + UNEVEN : 1.f);
        if (fabsf(cp) < LEVEL) w *= EVEN + (1.f - EVEN) * (fabsf(cp) / fmaxf(LEVEL, 1.f));
        value[p] = cp;
        const float side = e > 0.f ? 1.f - FLOOR : FLOOR;
        const float far = HELD > 0.f ? fminf(ae, HELD) : ae, pull = POWER == 3.f ? 3.f * far * far : POWER * powf(far, POWER - 1.f);
        loss[p] = (FLOOR > 0.f ? side * (ae < NEAR ? ae * ae / (2.f * NEAR) : ae - NEAR / 2.f) : (POWER == 3.f ? far * far * far : powf(far, POWER)) + pull * (ae - far)) * w;
#if SPARED
        float dy = ((e > 0.f ? pull : -pull) - spared[p]) * up * w;
#else
        float dy = (FLOOR > 0.f ? side * fminf(fmaxf(e / NEAR, -1.f), 1.f) : e > 0.f ? pull : -pull) * up * w;
#endif
        // the draw head: a logit from the lanes and from the size of the value, which it does not teach
        float size = fabsf(cp) * (1.f / 400.f), l = zo[8] + zt[8] + single[BUCKETS * S_DB] + single[BUCKETS * S_DP] * size, drawn = ((flags >> 4) & 3) == 1 ? 1.f : 0.f;
        float q = logistic(l), dl = (q - drawn) * kn[p];
        loss2[p] = (fmaxf(l, 0.f) - drawn * l + log1pf(expf(-fabsf(l)))) * kn[p];
        float g2[IN];
#pragma unroll
        for (int k = 0; k < IN; ++k) g2[k] = 0.f;
        if (dy != 0.f) {
            atomicAdd(mine + COPIES * S_BO, dy);
            const float wo = ENGINE ? single[BUCKETS * S_UO] * 127.f : 1.f;   // what a whole number of Wo is worth
#pragma unroll
            for (int i = 0; i < L3; ++i) {
                if (g3[i] < 0.f) continue;
                const int j = (lane + i) & 31;
                const float* u = v + j;
                float *to = g + j, s = g3[i], c = unit(s), h = s <= 1.f ? dy * (u[P_WO] * wo) * 2.f * c : 0.f;
                atomicAdd(to + P_WO, dy * squared(c) * ONE);
                if (h == 0.f) continue;
                atomicAdd(to + P_B3, h);
                const float h3 = ENGINE ? h * (u[P_U3] * 127.f) : h;
#pragma unroll
                for (int k = 0; k < IN; ++k) {
                    g2[k] = fmaf(h3, u[P_W3 + k * L3], g2[k]);
                    if (a2[k] != 0.f) atomicAdd(to + P_W3 + k * L3, h * a2[k] * ONE);
                }
            }
        }
        float* o = gz + (u64)p * 9;
#pragma unroll
        for (int k = 0; k < L2; ++k) {
            float f = g2[k] * s2[k];
#if SIDES == 2
            f = fmaf(g2[L2 + k], s2[L2 + k], f);
#endif
            o[k] = f;
            if (f != 0.f) atomicAdd(mine + COPIES * (S_B2 + k), f);
        }
        o[8] = dl;
        if (dl != 0.f) { atomicAdd(mine + COPIES * S_DB, dl); atomicAdd(mine + COPIES * S_DP, dl * size); }
    }
    __syncthreads();
    for (int i = tid; i < BUCKETS * TAUGHT; i += T)
        if (d[i] != 0.f) atomicAdd(grad + i, d[i]);
    if (tid < BUCKETS * FEW) {   // a thread for each of the single ones adds up its 32 copies
        float sum = 0.f;
        for (int k = 0; k < 32; ++k) sum += few[tid * 32 + ((tid + k) & 31)];
        if (sum != 0.f) atomicAdd(grad + BUCKETS * TAUGHT + tid, sum);
    }
}
