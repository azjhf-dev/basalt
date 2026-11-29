// src/models/ernie55/kernel_test_mla.cpp - parity between the MLA-DSA CUDA kernels (absorbed-q attention
// core + lightning indexer) and the CPU reference. Loads a converted tiny pack (argv[1]), prepares inputs
// with ref::mla_prepare, runs the kernels (GPU on CUDA builds, the identical-math CPU fallback otherwise)
// and the reference cores, and compares every output element. Prints which path ran.
#include "models/ernie55/kernels/mla_attention.hpp"
#include "models/ernie55/ref.hpp"

#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

using namespace basalt::models::ernie55;

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

}  // namespace

int main(int argc, char** argv) {
    check(kernels::mla_attention_forward(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, 0, 0,
                                         0, 0, nullptr) == false,
          "attention rejects empty inputs");
    check(kernels::mla_indexer_forward(nullptr, nullptr, nullptr, 0, 0, 0, nullptr) == false,
          "indexer rejects empty inputs");
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s PACK - pure checks only without a pack\n", argv[0]);
        if (failures) return 1;
        std::fprintf(stderr, "ernie55 mla kernel: all checks passed (pure only)\n");
        return 0;
    }

    Pack p;
    std::string err;
    check(open_pack(argv[1], p, err), "open_pack: " + err);
    if (failures) return 1;

    ref::MlaWeights mw;
    check(ref::load_mla(argv[1], p, 2, mw, err), "load_mla: " + err);  // tiny: layer 2 is the MLA-DSA layer
    if (failures) return 1;

    const Geometry& g = p.geo;
    const int T = 64;  // same span as the reference test: dense attention (< top_k + window)
    std::mt19937 rng(43);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<ref::Vec> x(T, ref::Vec(g.n_embd));
    for (auto& v : x)
        for (float& f : v) f = nd(rng);

    const ref::MlaPrepared prep = ref::mla_prepare(g, mw, x);
    const int nope = g.mla_qk - g.rope_dim;
    check(prep.T == T && (int) prep.q_abs.size() == T * g.n_head * g.kv_lora &&
              (int) prep.k_pe.size() == T * g.rope_dim && (int) prep.iq.size() == T * g.idx_heads * g.idx_dim,
          "prepared flat buffers");
    check((int) mw.kv_b.cols == g.kv_lora && (int) mw.kv_b.rows == g.n_head * (nope + g.mla_v),
          "kv_b layout");

    // the attention kernel
    std::vector<float> got((size_t) T * g.n_head * g.mla_v, -1.f);
    bool ran = kernels::mla_attention_forward(prep.q_abs.data(), prep.q_pe.data(), prep.kv_c.data(),
                                              prep.k_pe.data(), mw.kv_b.w.data(), mw.sinks.data(), T,
                                              g.n_head, g.kv_lora, g.rope_dim, nope, g.mla_v, got.data());
    check(ran, "mla_attention_forward ran");

    // the indexer kernel
    std::vector<float> idx_got((size_t) T * T, 0.f);
    ran = kernels::mla_indexer_forward(prep.iq.data(), prep.ik.data(), prep.iw.data(), T, g.idx_heads,
                                       g.idx_dim, idx_got.data()) &&
          ran;
    check(ran, "mla_indexer_forward ran");
    std::fprintf(stderr, "path: %s\n", kernels::mla_kernels_are_cuda() ? "cuda" : "cpu fallback");
    if (failures) return 1;

    double max_attn = 0.0, max_idx = 0.0;
    std::vector<float> want(g.mla_v);
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < g.n_head; ++h) {
            ref::mla_attention_ref(g, mw, prep, t, h, want.data());
            const float* o = got.data() + ((size_t) t * g.n_head + h) * g.mla_v;
            for (int r = 0; r < g.mla_v; ++r) {
                check(std::isfinite(o[r]), "attention output finite");
                const double rel = std::fabs((double) o[r] - want[r]) / (1.0 + std::fabs((double) want[r]));
                if (rel > max_attn) max_attn = rel;
            }
        }
    for (int t = 0; t < T; ++t)
        for (int j = 0; j < T; ++j) {
            const float o = idx_got[(size_t) t * T + j];
            if (j > t) {
                check(o == -INFINITY, "indexer is -inf above the diagonal");
                continue;
            }
            const float w = ref::mla_indexer_ref(g, prep, t, j);
            check(std::isfinite(o), "indexer output finite");
            const double rel = std::fabs((double) o - w) / (1.0 + std::fabs((double) w));
            if (rel > max_idx) max_idx = rel;
        }
    check(max_attn < 1e-5, "attention kernel matches the CPU reference");
    check(max_idx < 1e-5, "indexer kernel matches the CPU reference");
    std::fprintf(stderr, "kernels vs ref max rel |diff|: attention %.3g  indexer %.3g\n", max_attn,
                 max_idx);

    if (failures) {
        std::fprintf(stderr, "ernie55 mla kernel: %d check(s) failed\n", failures);
        return 1;
    }
    std::fprintf(stderr, "ernie55 mla kernel: all checks passed\n");
    return 0;
}
