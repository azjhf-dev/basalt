// src/models/ernie55/kernels/dstage_attention.cu - see dstage_attention.hpp. The math lives in BASALT_HD
// functions so nvcc and the host compiler compile the identical code: the CUDA kernels and the CPU
// fallback differ only in how elements are iterated. Without a toolkit this file is plain C++ (compile
// with `-x c++`); the CMake build compiles it with nvcc and takes the GPU path.
// Four element-parallel steps (no shared memory, no big per-thread state): (1) per (token, head) the
// block-uniform attention over ring + block keys and the inverse rope; (2) per (token, head) the VHA
// postmix; (3) per (token, o-group row) the gated o_a projection; (4) per (token, hidden row) the o_b
// matvec. Correctness-first: dots recomputed per pass - tuning is a later iteration.
#include "models/ernie55/kernels/dstage_attention.hpp"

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

// ggml's YaRN with ext_factor 0 (ref.cpp's rope_inv_freq).
BASALT_HD float rope_inv_freq(const DstageAttnArgs& a, int i) {
    float theta = powf(a.rope_base, -2.f * i / a.rot);
    if (a.rope_n_ctx_orig > 0 && a.rope_freq_scale != 1.f) {
        const float pi = 3.14159265358979323846f;
        const float wavelen = 2.f * pi / theta;
        const float low = (float) a.rope_n_ctx_orig / a.rope_beta_fast;
        const float high = (float) a.rope_n_ctx_orig / a.rope_beta_slow;
        if (wavelen > high) {
            theta *= a.rope_freq_scale;
        } else if (wavelen >= low) {
            const float smooth = ((float) a.rope_n_ctx_orig / wavelen - a.rope_beta_slow) /
                                 (a.rope_beta_fast - a.rope_beta_slow);
            theta = theta * (1.f - smooth) + theta * a.rope_freq_scale * smooth;
        }
    }
    return theta;
}

// ref.cpp's rope_back_inplace: the inverse rotation at the query position, on the head's tail dims.
BASALT_HD void rope_back(float* x, int off, int64_t pos, const DstageAttnArgs& a) {
    for (int i = 0; i < a.rot / 2; ++i) {
        const float ang = (float) pos * rope_inv_freq(a, i);
        const float c = cosf(ang), s = sinf(ang);
        const float v0 = x[off + 2 * i], v1 = x[off + 2 * i + 1];
        x[off + 2 * i] = v0 * c + v1 * s;
        x[off + 2 * i + 1] = -v0 * s + v1 * c;
    }
}

// Step 1, one (token, head): softmax-with-sink over every live ring entry plus every block key, the
// weighted sum of the same vectors, then the inverse rope at the query position. Two passes over the
// keys, dots recomputed - simple beats fast here.
BASALT_HD void dstage_attention_head(const DstageAttnArgs& a, int t, int h, float* heads) {
    const float* qh = a.q + ((size_t) t * a.nh + h) * a.hd;
    const float scale = 1.f / sqrtf((float) a.hd);
    float mx = a.sinks[h];
    for (int s = 0; s < a.slots; ++s)
        if (a.ring_pos[s] >= 0) {
            const float sc = scale * dot_f32(qh, a.ring_lat + (size_t) s * a.hd, a.hd);
            mx = mx > sc ? mx : sc;
        }
    for (int j = 0; j < a.B; ++j) {
        const float sc = scale * dot_f32(qh, a.kv + (size_t) j * a.hd, a.hd);
        mx = mx > sc ? mx : sc;
    }
    double den = exp((double) a.sinks[h] - mx);
    float* oh = heads + ((size_t) t * a.nh + h) * a.hd;
    for (int d = 0; d < a.hd; ++d) oh[d] = 0.f;
    for (int s = 0; s < a.slots; ++s)
        if (a.ring_pos[s] >= 0) {
            const float w =
                (float) exp((double) (scale * dot_f32(qh, a.ring_lat + (size_t) s * a.hd, a.hd)) - mx);
            den += w;
            const float* v = a.ring_lat + (size_t) s * a.hd;
            for (int d = 0; d < a.hd; ++d) oh[d] += w * v[d];
        }
    for (int j = 0; j < a.B; ++j) {
        const float w = (float) exp((double) (scale * dot_f32(qh, a.kv + (size_t) j * a.hd, a.hd)) - mx);
        den += w;
        const float* v = a.kv + (size_t) j * a.hd;
        for (int d = 0; d < a.hd; ++d) oh[d] += w * v[d];
    }
    const float inv = (float) (1.0 / den);
    for (int d = 0; d < a.hd; ++d) oh[d] *= inv;
    rope_back(oh, a.hd - a.rot, a.pos0 + t, a);
}

// Step 2, one (token, head): mixed[h] = sum_g vha[h*nh+g] * heads[g], float accumulation like the ref.
BASALT_HD void dstage_vha(const DstageAttnArgs& a, int t, int h, const float* heads, float* mixed) {
    float* m = mixed + ((size_t) t * a.nh + h) * a.hd;
    for (int d = 0; d < a.hd; ++d) m[d] = 0.f;
    for (int g2 = 0; g2 < a.nh; ++g2) {
        const float w = a.vha[(size_t) h * a.nh + g2];
        const float* src = heads + ((size_t) t * a.nh + g2) * a.hd;
        for (int d = 0; d < a.hd; ++d) m[d] += w * src[d];
    }
}

// Step 3, one (token, o-group row): oa[row] = sigmoid(gate[row] . qr_t) * (o_a[row] . mixed group slice).
BASALT_HD void dstage_group(const DstageAttnArgs& a, int t, int row, const float* mixed, float* oa) {
    const int nhg = a.nh / a.og;
    const int gg = row / a.ol;
    const float v = dot_f32(a.gate + (size_t) row * a.ql, a.qr + (size_t) t * a.ql, a.ql);
    const float g = 1.f / (1.f + expf(-v));
    const float d =
        dot_f32(a.o_a + (size_t) row * (nhg * a.hd), mixed + ((size_t) t * a.nh + gg * nhg) * a.hd, nhg * a.hd);
    oa[(size_t) t * a.og * a.ol + row] = d * g;
}

// Step 4, one (token, hidden row): out[t][r] = o_b[r] . oa[t].
BASALT_HD void dstage_out(const DstageAttnArgs& a, int t, int r, const float* oa) {
    a.out[(size_t) t * a.H + r] =
        dot_f32(a.o_b + (size_t) r * (a.og * a.ol), oa + (size_t) t * a.og * a.ol, a.og * a.ol);
}

#if defined(__CUDACC__)
__global__ void dstage_attention_kernel(DstageAttnArgs a, float* heads) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= a.B * a.nh) return;
    dstage_attention_head(a, idx / a.nh, idx % a.nh, heads);
}
__global__ void dstage_vha_kernel(DstageAttnArgs a, const float* heads, float* mixed) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= a.B * a.nh) return;
    dstage_vha(a, idx / a.nh, idx % a.nh, heads, mixed);
}
__global__ void dstage_group_kernel(DstageAttnArgs a, const float* mixed, float* oa) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= a.B * a.og * a.ol) return;
    dstage_group(a, idx / (a.og * a.ol), idx % (a.og * a.ol), mixed, oa);
}
__global__ void dstage_out_kernel(DstageAttnArgs a, const float* oa) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= a.B * a.H) return;
    dstage_out(a, idx / a.H, idx % a.H, oa);
}
#endif

bool args_ok(const DstageAttnArgs& a) {
    return a.B > 0 && a.nh > 0 && a.hd > 0 && a.ql > 0 && a.og > 0 && a.ol > 0 && a.H > 0 &&
           a.nh % a.og == 0 && a.rot > 0 && a.rot <= a.hd && a.q != nullptr && a.kv != nullptr &&
           a.qr != nullptr && a.sinks != nullptr && a.vha != nullptr && a.gate != nullptr &&
           a.o_a != nullptr && a.o_b != nullptr && a.out != nullptr &&
           (a.slots <= 0 || (a.ring_lat != nullptr && a.ring_pos != nullptr));
}

}  // namespace

bool dstage_attention_forward_is_cuda() {
#if defined(__CUDACC__)
    return true;
#else
    return false;
#endif
}

bool dstage_attention_forward(const DstageAttnArgs& a) {
    if (!args_ok(a)) return false;
#if defined(__CUDACC__)
    DstageAttnArgs d = a;
    const size_t nq = (size_t) a.B * a.nh * a.hd, nkv = (size_t) a.B * a.hd, nqr = (size_t) a.B * a.ql,
                 nlat = (size_t) a.slots * a.hd, noa = (size_t) a.B * a.og * a.ol;
    float *dq = nullptr, *dkv = nullptr, *dqr = nullptr, *dlat = nullptr, *dsinks = nullptr,
          *dvha = nullptr, *dgate = nullptr, *doa_w = nullptr, *dob = nullptr, *dheads = nullptr,
          *dmixed = nullptr, *doa = nullptr, *dout = nullptr;
    int64_t* dpos = nullptr;
    bool ok = cudaMalloc(&dq, nq * 4) == cudaSuccess && cudaMalloc(&dkv, nkv * 4) == cudaSuccess &&
              cudaMalloc(&dqr, nqr * 4) == cudaSuccess &&
              cudaMalloc(&dlat, (nlat ? nlat : 1) * 4) == cudaSuccess &&
              cudaMalloc(&dpos, (a.slots ? a.slots : 1) * 8) == cudaSuccess &&
              cudaMalloc(&dsinks, a.nh * 4) == cudaSuccess &&
              cudaMalloc(&dvha, (size_t) a.nh * a.nh * 4) == cudaSuccess &&
              cudaMalloc(&dgate, (size_t) a.og * a.ol * a.ql * 4) == cudaSuccess &&
              cudaMalloc(&doa_w, (size_t) a.og * a.ol * (a.nh / a.og) * a.hd * 4) == cudaSuccess &&
              cudaMalloc(&dob, (size_t) a.H * a.og * a.ol * 4) == cudaSuccess &&
              cudaMalloc(&dheads, nq * 4) == cudaSuccess && cudaMalloc(&dmixed, nq * 4) == cudaSuccess &&
              cudaMalloc(&doa, noa * 4) == cudaSuccess &&
              cudaMalloc(&dout, (size_t) a.B * a.H * 4) == cudaSuccess;
    if (ok)
        ok = cudaMemcpy(dq, a.q, nq * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemcpy(dkv, a.kv, nkv * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemcpy(dqr, a.qr, nqr * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemcpy(dsinks, a.sinks, a.nh * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemcpy(dvha, a.vha, (size_t) a.nh * a.nh * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemcpy(dgate, a.gate, (size_t) a.og * a.ol * a.ql * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemcpy(doa_w, a.o_a, (size_t) a.og * a.ol * (a.nh / a.og) * a.hd * 4,
                        cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemcpy(dob, a.o_b, (size_t) a.H * a.og * a.ol * 4, cudaMemcpyHostToDevice) == cudaSuccess;
    if (ok && a.slots > 0)
        ok = cudaMemcpy(dlat, a.ring_lat, nlat * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemcpy(dpos, a.ring_pos, (size_t) a.slots * 8, cudaMemcpyHostToDevice) == cudaSuccess;
    if (ok) {
        d.q = dq; d.kv = dkv; d.qr = dqr; d.ring_lat = dlat; d.ring_pos = dpos; d.sinks = dsinks;
        d.vha = dvha; d.gate = dgate; d.o_a = doa_w; d.o_b = dob; d.out = dout;
        const int threads = 256;
        const int nh_pairs = a.B * a.nh, nrows = a.B * a.og * a.ol, nout = a.B * a.H;
        dstage_attention_kernel<<<(nh_pairs + threads - 1) / threads, threads>>>(d, dheads);
        dstage_vha_kernel<<<(nh_pairs + threads - 1) / threads, threads>>>(d, dheads, dmixed);
        dstage_group_kernel<<<(nrows + threads - 1) / threads, threads>>>(d, dmixed, doa);
        dstage_out_kernel<<<(nout + threads - 1) / threads, threads>>>(d, doa);
        ok = cudaGetLastError() == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess;
    }
    if (ok) ok = cudaMemcpy(a.out, dout, (size_t) a.B * a.H * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
    cudaFree(dq); cudaFree(dkv); cudaFree(dqr); cudaFree(dlat); cudaFree(dpos); cudaFree(dsinks);
    cudaFree(dvha); cudaFree(dgate); cudaFree(doa_w); cudaFree(dob); cudaFree(dheads); cudaFree(dmixed);
    cudaFree(doa); cudaFree(dout);
    return ok;
#else
    std::vector<float> heads((size_t) a.B * a.nh * a.hd), mixed((size_t) a.B * a.nh * a.hd),
        oa((size_t) a.B * a.og * a.ol);
    for (int t = 0; t < a.B; ++t)
        for (int h = 0; h < a.nh; ++h) dstage_attention_head(a, t, h, heads.data());
    for (int t = 0; t < a.B; ++t)
        for (int h = 0; h < a.nh; ++h) dstage_vha(a, t, h, heads.data(), mixed.data());
    for (int t = 0; t < a.B; ++t)
        for (int row = 0; row < a.og * a.ol; ++row) dstage_group(a, t, row, mixed.data(), oa.data());
    for (int t = 0; t < a.B; ++t)
        for (int r = 0; r < a.H; ++r) dstage_out(a, t, r, oa.data());
    return true;
#endif
}

}  // namespace basalt::models::ernie55::kernels
