// The step of the parts that rows share while they learn, see COMMON in board.h and kin() in rows.py: the rule of the rows themselves (AdamW with amsgrad, no decay) in one pass over memory.
// w, m, v and x [n]: four parts each, their first and second moments and the second one's largest value. g [n]: their gradients, at nought afterwards. words [n] or none: the parts in whole steps of
// 1/2048, two in a summable word, as forward() in board.h reads them. a1 and a2: 1 less b1 and 1 less b2, which single precision would have wrong in the fifth digit
__device__ __forceinline__ float moved(float w, float& m, float& v, float& x, float g, float rate, float b1, float a1, float b2, float a2, float eps, float root) {
    m = m * b1 + g * a1;
    v = v * b2 + g * g * a2;
    x = fmaxf(x, v);
    return w - rate * m / (sqrtf(x) * root + eps);
}

extern "C" __global__ void step_parts(float4* w, float4* m, float4* v, float4* x, float4* g, int2* words, int n, float rate, float b1, float a1, float b2, float a2, float eps, float root) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        float4 W = w[i], M = m[i], V = v[i], X = x[i];
        const float4 G = g[i];
        W.x = moved(W.x, M.x, V.x, X.x, G.x, rate, b1, a1, b2, a2, eps, root);
        W.y = moved(W.y, M.y, V.y, X.y, G.y, rate, b1, a1, b2, a2, eps, root);
        W.z = moved(W.z, M.z, V.z, X.z, G.z, rate, b1, a1, b2, a2, eps, root);
        W.w = moved(W.w, M.w, V.w, X.w, G.w, rate, b1, a1, b2, a2, eps, root);
        w[i] = W; m[i] = M; v[i] = V; x[i] = X;
        g[i] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (words) words[i] = make_int2(((int)rintf(W.y * 2048.f) << 16) + (int)rintf(W.x * 2048.f), ((int)rintf(W.w * 2048.f) << 16) + (int)rintf(W.z * 2048.f));
    }
}
