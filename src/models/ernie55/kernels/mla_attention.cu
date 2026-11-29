// src/models/ernie55/kernels/mla_attention.cu - see mla_attention.hpp. Without a toolkit this file is
// plain C++ (compile with `-x c++`); the CMake build compiles it with nvcc and takes the GPU path.
#include "models/ernie55/kernels/mla_attention.hpp"

#if defined(__CUDACC__)
#include <cuda_runtime.h>
#define BASALT_HD __host__ __device__
#else
#define BASALT_HD
#endif

#include <cmath>
#include <cstddef>
#include <vector>

namespace basalt::models::ernie55::kernels {

namespace {

BASALT_HD float dot_f32(const float* a, const float* b, int n) {
    double acc = 0.0;  // double accumulation, like the CPU reference, keeps the parity bound at fp32 rounding
    for (int i = 0; i < n; ++i) acc += (double) a[i] * b[i];
    return (float) acc;
}

// One (token, head) of the absorbed MLA attention core. a (the weighted latent sum) goes through the
// scratch slice at a_ptr[kv_lora] because a per-thread kv_lora-array (512 on the real model) would spill;
// the same code runs on CPU where scratch is just heap.
BASALT_HD void mla_attention_head(const float* q_abs, const float* q_pe, const float* kv_c,
                                  const float* k_pe, const float* kv_b, float sink, int t, int nh,
                                  int kv_lora, int rot, int nope, int v, float scale, float* a_ptr,
                                  float* out) {
    float mx = sink;
    for (int j = 0; j <= t; ++j) {
        const float s = scale * (dot_f32(q_abs, kv_c + (size_t) j * kv_lora, kv_lora) +
                                 dot_f32(q_pe, k_pe + (size_t) j * rot, rot));
        mx = mx > s ? mx : s;
    }
    double den = exp((double) sink - mx);
    for (int c = 0; c < kv_lora; ++c) a_ptr[c] = 0.f;
    for (int j = 0; j <= t; ++j) {
        const float w = (float) exp((double) (scale * (dot_f32(q_abs, kv_c + (size_t) j * kv_lora, kv_lora) +
                                                       dot_f32(q_pe, k_pe + (size_t) j * rot, rot))) -
                                    mx);
        den += w;
        const float* kc = kv_c + (size_t) j * kv_lora;
        for (int c = 0; c < kv_lora; ++c) a_ptr[c] += w * kc[c];
    }
    const float inv = (float) (1.0 / den);
    for (int c = 0; c < kv_lora; ++c) a_ptr[c] *= inv;
    // v_b: rows [h*(nope+v)+nope, (h+1)*(nope+v)) of kv_b; h recovered from the out/q pointers' owner
    (void) nh;
    for (int r = 0; r < v; ++r) out[r] = dot_f32(kv_b + (size_t) r * kv_lora, a_ptr, kv_lora);
}

// One indexer score: sum over heads of relu(iq[t][h] . ik[j]) * iw[t][h].
BASALT_HD float mla_indexer_score(const float* iq_t, const float* ik_j, const float* iw_t, int idx_heads,
                                  int idx_dim) {
    float s = 0.f;
    for (int h = 0; h < idx_heads; ++h) {
        const float d = dot_f32(iq_t + (size_t) h * idx_dim, ik_j, idx_dim);
        s += (d > 0.f ? d : 0.f) * iw_t[h];
    }
    return s;
}

#if defined(__CUDACC__)
__global__ void mla_attention_kernel(const float* q_abs, const float* q_pe, const float* kv_c,
                                     const float* k_pe, const float* kv_b, const float* sinks, int T,
                                     int nh, int kv_lora, int rot, int nope, int v, float scale,
                                     float* scratch, float* out) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * nh) return;
    const int t = idx / nh, h = idx % nh;
    mla_attention_head(q_abs + (size_t) idx * kv_lora, q_pe + (size_t) idx * rot, kv_c, k_pe,
                       kv_b + (size_t) (h * (nope + v) + nope) * kv_lora, sinks[h], t, nh, kv_lora, rot,
                       nope, v, scale, scratch + (size_t) idx * kv_lora, out + (size_t) idx * v);
}

__global__ void mla_indexer_kernel(const float* iq, const float* ik, const float* iw, int T,
                                   int idx_heads, int idx_dim, float* out) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * T) return;
    const int t = idx / T, j = idx % T;
    out[idx] = j > t ? -INFINITY
                     : mla_indexer_score(iq + (size_t) t * idx_heads * idx_dim,
                                         ik + (size_t) j * idx_dim, iw + (size_t) t * idx_heads,
                                         idx_heads, idx_dim);
}
#endif

}  // namespace

bool mla_kernels_are_cuda() {
#if defined(__CUDACC__)
    return true;
#else
    return false;
#endif
}

bool mla_attention_forward(const float* q_abs, const float* q_pe, const float* kv_c, const float* k_pe,
                           const float* kv_b, const float* sinks, int T, int nh, int kv_lora, int rot,
                           int nope, int v, float* out) {
    if (T <= 0 || nh <= 0 || kv_lora <= 0 || rot <= 0 || nope <= 0 || v <= 0) return false;
    const float scale = 1.f / std::sqrt((float) (nope + rot));
#if defined(__CUDACC__)
    const size_t n = (size_t) T * nh;
    float *dqa = nullptr, *dqp = nullptr, *dkc = nullptr, *dkp = nullptr, *dkb = nullptr, *ds = nullptr,
          *dsc = nullptr, *dout = nullptr;
    bool ok = cudaMalloc(&dqa, n * kv_lora * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&dqp, n * rot * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&dkc, (size_t) T * kv_lora * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&dkp, (size_t) T * rot * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&dkb, (size_t) nh * (nope + v) * kv_lora * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&ds, nh * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&dsc, n * kv_lora * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&dout, n * v * sizeof(float)) == cudaSuccess;
    if (ok)
        ok = cudaMemcpy(dqa, q_abs, n * kv_lora * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemcpy(dqp, q_pe, n * rot * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemcpy(dkc, kv_c, (size_t) T * kv_lora * sizeof(float), cudaMemcpyHostToDevice) ==
                 cudaSuccess &&
             cudaMemcpy(dkp, k_pe, (size_t) T * rot * sizeof(float), cudaMemcpyHostToDevice) ==
                 cudaSuccess &&
             cudaMemcpy(dkb, kv_b, (size_t) nh * (nope + v) * kv_lora * sizeof(float),
                        cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemcpy(ds, sinks, nh * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
    if (ok) {
        const int threads = 256, blocks = ((int) n + threads - 1) / threads;
        mla_attention_kernel<<<blocks, threads>>>(dqa, dqp, dkc, dkp, dkb, ds, T, nh, kv_lora, rot, nope,
                                                  v, scale, dsc, dout);
        ok = cudaGetLastError() == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess;
    }
    if (ok) ok = cudaMemcpy(out, dout, n * v * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
    cudaFree(dqa);
    cudaFree(dqp);
    cudaFree(dkc);
    cudaFree(dkp);
    cudaFree(dkb);
    cudaFree(ds);
    cudaFree(dsc);
    cudaFree(dout);
    return ok;
#else
    std::vector<float> scratch((size_t) T * nh * kv_lora);
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < nh; ++h) {
            const size_t idx = (size_t) t * nh + h;
            mla_attention_head(q_abs + idx * kv_lora, q_pe + idx * rot, kv_c, k_pe,
                               kv_b + (size_t) (h * (nope + v) + nope) * kv_lora, sinks[h], t, nh,
                               kv_lora, rot, nope, v, scale, scratch.data() + idx * kv_lora,
                               out + idx * v);
        }
    return true;
#endif
}

bool mla_indexer_forward(const float* iq, const float* ik, const float* iw, int T, int idx_heads,
                         int idx_dim, float* out) {
    if (T <= 0 || idx_heads <= 0 || idx_dim <= 0) return false;
#if defined(__CUDACC__)
    const size_t nq = (size_t) T * idx_heads * idx_dim, nk = (size_t) T * idx_dim,
                 nw = (size_t) T * idx_heads, ns = (size_t) T * T;
    float *diq = nullptr, *dik = nullptr, *diw = nullptr, *dout = nullptr;
    bool ok = cudaMalloc(&diq, nq * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&dik, nk * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&diw, nw * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&dout, ns * sizeof(float)) == cudaSuccess;
    if (ok)
        ok = cudaMemcpy(diq, iq, nq * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemcpy(dik, ik, nk * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemcpy(diw, iw, nw * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
    if (ok) {
        const int threads = 256, blocks = ((int) ns + threads - 1) / threads;
        mla_indexer_kernel<<<blocks, threads>>>(diq, dik, diw, T, idx_heads, idx_dim, dout);
        ok = cudaGetLastError() == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess;
    }
    if (ok) ok = cudaMemcpy(out, dout, ns * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
    cudaFree(diq);
    cudaFree(dik);
    cudaFree(diw);
    cudaFree(dout);
    return ok;
#else
    for (int t = 0; t < T; ++t)
        for (int j = 0; j < T; ++j)
            out[(size_t) t * T + j] =
                j > t ? -INFINITY
                      : mla_indexer_score(iq + (size_t) t * idx_heads * idx_dim,
                                          ik + (size_t) j * idx_dim, iw + (size_t) t * idx_heads,
                                          idx_heads, idx_dim);
    return true;
#endif
}

}  // namespace basalt::models::ernie55::kernels
