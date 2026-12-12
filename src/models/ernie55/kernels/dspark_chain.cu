// src/models/ernie55/kernels/dspark_chain.cu - see dspark_chain.hpp. The math lives in BASALT_HD
// functions so nvcc and the host compiler compile the identical code: the CUDA kernels and the CPU
// fallback differ only in how elements are iterated. Without a toolkit this file is plain C++ (compile
// with `-x c++`); the CMake build compiles it with nvcc and takes the GPU path.
// Per column (sequential, B columns): (1) R threads gather the markov bottleneck m; (2) V threads each
// compute one final logit (base + markov_w2 @ m, multimax with masked_fill semantics); (3) one thread
// computes the column's confidence; (4) one thread scans the column for the argmax that conditions the
// next column.
#include "models/ernie55/kernels/dspark_chain.hpp"

#if defined(__CUDACC__)
#include <cuda_runtime.h>
#define BASALT_HD __host__ __device__
#else
#define BASALT_HD
#endif

#include <cmath>
#include <vector>

namespace basalt::models::ernie55::kernels {

namespace {

BASALT_HD float sigmoid_f32(float x) { return 1.f / (1.f + expf(-x)); }

// one bottleneck element: m[k] = markov_w1[k][prev]
BASALT_HD void dchain_gather(const DsparkChainArgs& a, int k, int32_t prev, float* m) {
    m[k] = a.markov_w1[(size_t) k * a.V + (size_t) prev];
}

// one final logit: base[i][v] + markov_w2[v] . m, then multimax with masked_fill semantics
BASALT_HD void dchain_logit(const DsparkChainArgs& a, int i, int v, const float* m) {
    double acc = 0.0;  // double accumulation, like the CPU reference, keeps parity at fp32 rounding
    const float* row = a.markov_w2 + (size_t) v * a.R;
    for (int k = 0; k < a.R; ++k) acc += (double) row[k] * m[k];
    const float col = a.base[(size_t) i * a.V + v] + (float) acc;
    const float* r = a.multimax;
    const float* t = a.multimax + 4;
    const float clamped = fminf(1e30f, fmaxf(-1e30f, col));
    const float mm = clamped + t[0] * fmaxf(r[0] - clamped, 0.f) + t[1] * fmaxf(clamped - r[1], 0.f) +
                     t[2] * fmaxf(r[2] - clamped, 0.f) * fmaxf(r[2] - clamped, 0.f) +
                     t[3] * fmaxf(clamped - r[3], 0.f) * fmaxf(clamped - r[3], 0.f);
    a.out_logits[(size_t) i * a.V + v] = mm + (col - clamped);
}

// one column's confidence: sigmoid(conf_proj . [hidden_i; m])
BASALT_HD void dchain_conf(const DsparkChainArgs& a, int i, const float* m) {
    double acc = 0.0;
    const float* h = a.hidden + (size_t) i * a.H;
    for (int j = 0; j < a.H; ++j) acc += (double) a.conf_proj[j] * h[j];
    for (int k = 0; k < a.R; ++k) acc += (double) a.conf_proj[a.H + k] * m[k];
    a.out_conf[i] = sigmoid_f32((float) acc);
}

// one column's argmax, first strictly-greatest scan (the reference's tie semantics: lowest index wins)
BASALT_HD int32_t dchain_argmax(const DsparkChainArgs& a, int i) {
    const float* col = a.out_logits + (size_t) i * a.V;
    int32_t arg = 0;
    for (int v = 1; v < a.V; ++v)
        if (col[v] > col[arg]) arg = (int32_t) v;
    return arg;
}

#if defined(__CUDACC__)
__global__ void dchain_gather_kernel(DsparkChainArgs a, int32_t prev, float* m) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < a.R) dchain_gather(a, k, prev, m);
}
__global__ void dchain_logit_kernel(DsparkChainArgs a, int i, const float* m) {
    const int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v < a.V) dchain_logit(a, i, v, m);
}
__global__ void dchain_conf_kernel(DsparkChainArgs a, int i, const float* m) { dchain_conf(a, i, m); }
__global__ void dchain_argmax_kernel(DsparkChainArgs a, int i, int32_t* out) {
    *out = dchain_argmax(a, i);
}
#endif

bool args_ok(const DsparkChainArgs& a) {
    return a.B > 0 && a.V > 0 && a.H > 0 && a.R > 0 && a.markov_w1 != nullptr &&
           a.markov_w2 != nullptr && a.conf_proj != nullptr && a.multimax != nullptr &&
           a.hidden != nullptr && a.base != nullptr && a.out_logits != nullptr &&
           a.out_conf != nullptr && a.out_drafted != nullptr;
}

}  // namespace

bool dspark_chain_forward_is_cuda() {
#if defined(__CUDACC__)
    return true;
#else
    return false;
#endif
}

bool dspark_chain_forward(const DsparkChainArgs& a) {
    if (!args_ok(a)) return false;
#if defined(__CUDACC__)
    DsparkChainArgs d = a;
    float *dw1 = nullptr, *dw2 = nullptr, *dcp = nullptr, *dmm = nullptr, *dh = nullptr,
          *db = nullptr, *dm = nullptr, *dlog = nullptr, *dconf = nullptr;
    int32_t* dprev = nullptr;
    bool ok = cudaMalloc(&dw1, (size_t) a.R * a.V * 4) == cudaSuccess &&
              cudaMalloc(&dw2, (size_t) a.V * a.R * 4) == cudaSuccess &&
              cudaMalloc(&dcp, (size_t) (a.H + a.R) * 4) == cudaSuccess &&
              cudaMalloc(&dmm, 8 * 4) == cudaSuccess &&
              cudaMalloc(&dh, (size_t) a.B * a.H * 4) == cudaSuccess &&
              cudaMalloc(&db, (size_t) a.B * a.V * 4) == cudaSuccess &&
              cudaMalloc(&dm, (size_t) a.R * 4) == cudaSuccess &&
              cudaMalloc(&dlog, (size_t) a.B * a.V * 4) == cudaSuccess &&
              cudaMalloc(&dconf, (size_t) a.B * 4) == cudaSuccess &&
              cudaMalloc(&dprev, 4) == cudaSuccess;
    if (ok)
        ok = cudaMemcpy(dw1, a.markov_w1, (size_t) a.R * a.V * 4, cudaMemcpyHostToDevice) ==
                 cudaSuccess &&
             cudaMemcpy(dw2, a.markov_w2, (size_t) a.V * a.R * 4, cudaMemcpyHostToDevice) ==
                 cudaSuccess &&
             cudaMemcpy(dcp, a.conf_proj, (size_t) (a.H + a.R) * 4, cudaMemcpyHostToDevice) ==
                 cudaSuccess &&
             cudaMemcpy(dmm, a.multimax, 8 * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemcpy(dh, a.hidden, (size_t) a.B * a.H * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemcpy(db, a.base, (size_t) a.B * a.V * 4, cudaMemcpyHostToDevice) == cudaSuccess;
    if (ok) {
        d.markov_w1 = dw1; d.markov_w2 = dw2; d.conf_proj = dcp; d.multimax = dmm; d.hidden = dh;
        d.base = db; d.out_logits = dlog; d.out_conf = dconf;
        const int threads = 256;
        int32_t prev = a.anchor;
        for (int i = 0; i < a.B && ok; ++i) {
            ok = cudaMemcpy(dprev, &prev, 4, cudaMemcpyHostToDevice) == cudaSuccess;
            if (!ok) break;
            dchain_gather_kernel<<<(a.R + threads - 1) / threads, threads>>>(d, prev, dm);
            dchain_logit_kernel<<<(a.V + threads - 1) / threads, threads>>>(d, i, dm);
            dchain_conf_kernel<<<1, 1>>>(d, i, dm);
            dchain_argmax_kernel<<<1, 1>>>(d, i, dprev);
            ok = cudaGetLastError() == cudaSuccess;
            if (!ok) break;
            ok = cudaMemcpy(&prev, dprev, 4, cudaMemcpyDeviceToHost) == cudaSuccess;
            if (ok && i + 1 < a.B)
                ok = cudaMemcpy(a.out_drafted + i, dprev, 4, cudaMemcpyDeviceToHost) == cudaSuccess;
        }
        if (ok) ok = cudaDeviceSynchronize() == cudaSuccess;
    }
    if (ok)
        ok = cudaMemcpy(a.out_logits, dlog, (size_t) a.B * a.V * 4, cudaMemcpyDeviceToHost) ==
                 cudaSuccess &&
             cudaMemcpy(a.out_conf, dconf, (size_t) a.B * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
    cudaFree(dw1); cudaFree(dw2); cudaFree(dcp); cudaFree(dmm); cudaFree(dh); cudaFree(db);
    cudaFree(dm); cudaFree(dlog); cudaFree(dconf); cudaFree(dprev);
    return ok;
#else
    std::vector<float> m((size_t) a.R);
    int32_t prev = a.anchor;
    for (int i = 0; i < a.B; ++i) {
        for (int k = 0; k < a.R; ++k) dchain_gather(a, k, prev, m.data());
        for (int v = 0; v < a.V; ++v) dchain_logit(a, i, v, m.data());
        dchain_conf(a, i, m.data());
        prev = dchain_argmax(a, i);
        if (i + 1 < a.B) a.out_drafted[i] = prev;
    }
    return true;
#endif
}

}  // namespace basalt::models::ernie55::kernels
