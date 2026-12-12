// src/models/ernie55/kernel_test_dchain.cpp - parity between the DSpark chain tail kernel and the CPU
// reference. Loads a converted tiny pack (argv[1]), pulls the chain fixtures out of the oracle bin
// (argv[2]: hidden, base logits, anchor, and the oracle's final logits/confidence/drafted), runs
// kernels::dspark_chain_forward (GPU on CUDA builds, the identical-math CPU fallback otherwise) and
// ref::dstage_chain, and compares every output: final logits and confidences within fp32 rounding,
// drafted tokens exact (the argmax conditioning is the semantics). Usage:
// kernel_test_dchain [PACK ORACLE_BIN] - pure arg-validation only without the files.
#include "models/ernie55/dspark_ref.hpp"
#include "models/ernie55/kernels/dspark_chain.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace basalt::models::ernie55;
using basalt::models::ernie55::ref::Mat;
using basalt::models::ernie55::ref::Vec;

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

struct Bin {
    std::vector<char> buf;
    size_t at = 0;
    template <typename T>
    void read(T* dst, size_t n) {
        std::memcpy(dst, buf.data() + at, n * sizeof(T));
        at += n * sizeof(T);
    }
    void skip(size_t bytes) { at += bytes; }
};

// the trunk ref_test's convention: |got - want| / (1 + |want|)
double max_rel_diff(const float* got, const float* want, size_t n) {
    double worst = 0;
    for (size_t i = 0; i < n; ++i) {
        const double r = std::fabs((double) got[i] - want[i]) / (1.0 + std::fabs((double) want[i]));
        if (r > worst) worst = r;
    }
    return worst;
}

}  // namespace

int main(int argc, char** argv) {
    kernels::DsparkChainArgs empty{};
    check(!kernels::dspark_chain_forward(empty), "forward rejects empty args");
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s PACK ORACLE_BIN - pure checks only without files\n", argv[0]);
        if (failures) return 1;
        std::fprintf(stderr, "ernie55 dchain kernel: all checks passed (pure only)\n");
        return 0;
    }
    std::string err;
    Pack p;
    check(open_pack(argv[1], p, err), "open_pack: " + err);
    Dspark d;
    check(resolve_dspark(p, d, err), "resolve_dspark: " + err);
    ref::DchainHeads heads;
    check(ref::load_dchain_heads(p, d, heads, err), "load_dchain_heads: " + err);
    if (failures) return 1;
    const int H = p.geo.n_embd, V = p.geo.n_vocab, R = p.geo.dspark_markov_rank;

    // the oracle bin: skip to the chain section (after hca, mla+idx, hc, moe, multimax, dspark attn+moe)
    Bin b;
    {
        std::ifstream f(argv[2], std::ios::binary);
        b.buf.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    }
    int T;
    b.read(&T, 1);
    b.skip((size_t) 2 * T * H * 4);  // hca
    b.read(&T, 1);
    b.skip((size_t) 2 * T * H * 4 + (size_t) T * T * 4);  // mla + idx
    b.read(&T, 1);
    b.skip((size_t) (4 * H + 4 + 4 + 16 + H + 4 * H + H) * T * 4);  // hc
    b.read(&T, 1);
    b.skip((size_t) 2 * T * H * 4);  // moe
    b.read(&T, 1);
    b.skip((size_t) 2 * T * 4);  // multimax
    b.read(&T, 1);
    b.skip((size_t) 2 * T * H * 4);  // dspark attn
    b.read(&T, 1);
    b.skip((size_t) 2 * T * H * 4);  // dspark moe
    int Tc;
    b.read(&Tc, 1);
    std::vector<float> hidden((size_t) Tc * H), base((size_t) Tc * V), want_final((size_t) Tc * V),
        want_conf((size_t) Tc);
    b.skip((size_t) 4 * H * 4);  // feats + gfold
    b.read(hidden.data(), hidden.size());
    b.read(base.data(), base.size());
    int anchor;
    b.read(&anchor, 1);
    b.read(want_final.data(), want_final.size());
    b.read(want_conf.data(), want_conf.size());
    std::vector<int32_t> want_drafted((size_t) Tc - 1);
    b.read(want_drafted.data(), want_drafted.size());

    // the reference on the same fixtures
    Vec hidden_v(hidden.begin(), hidden.end()), base_v(base.begin(), base.end());
    const ref::DchainResult want = ref::dstage_chain(p.geo, heads, hidden_v, base_v, (int32_t) anchor);

    // the kernel
    std::vector<float> got_logits((size_t) Tc * V), got_conf((size_t) Tc);
    std::vector<int32_t> got_drafted((size_t) Tc - 1, -1);
    kernels::DsparkChainArgs a{};
    a.markov_w1 = heads.markov_w1.w.data();
    a.markov_w2 = heads.markov_w2.w.data();
    a.conf_proj = heads.conf_proj.data();
    a.multimax = p.geo.multimax.data();
    a.hidden = hidden.data();
    a.base = base.data();
    a.B = Tc; a.V = V; a.H = H; a.R = R;
    a.anchor = (int32_t) anchor;
    a.out_logits = got_logits.data();
    a.out_conf = got_conf.data();
    a.out_drafted = got_drafted.data();
    check(kernels::dspark_chain_forward(a), "dspark_chain_forward");
    std::fprintf(stderr, "path: %s\n", kernels::dspark_chain_forward_is_cuda() ? "cuda" : "cpu");

    // kernel vs oracle (float64) and vs the reference
    const double d_log = max_rel_diff(got_logits.data(), want_final.data(), got_logits.size());
    check(d_log < 1e-4, "chain logits vs oracle, max rel " + std::to_string(d_log));
    const double d_conf = max_rel_diff(got_conf.data(), want_conf.data(), got_conf.size());
    check(d_conf < 1e-5, "chain confidences vs oracle, max rel " + std::to_string(d_conf));
    check(got_drafted == want_drafted, "kernel drafted tokens diverge from the oracle's");
    const double d_refl = max_rel_diff(got_logits.data(), want.logits.w.data(), got_logits.size());
    check(d_refl < 1e-5, "chain logits vs reference, max rel " + std::to_string(d_refl));
    const double d_refc = max_rel_diff(got_conf.data(), want.conf.data(), got_conf.size());
    check(d_refc < 1e-5, "chain confidences vs reference, max rel " + std::to_string(d_refc));
    check(got_drafted == want.drafted, "kernel drafted tokens diverge from the reference's");

    std::fprintf(stderr, "chain kernel vs oracle max rel |diff|: logits %.3g  conf %.3g\n", d_log,
                 d_conf);
    if (failures) {
        std::fprintf(stderr, "ernie55 dchain kernel: %d check(s) failed\n", failures);
        return 1;
    }
    std::fprintf(stderr, "ernie55 dchain kernel: all checks passed\n");
    return 0;
}
