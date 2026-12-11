// src/models/ernie55/dspark_runtime_test.cpp - the host DSpark runtime (dspark_runtime.hpp) against an
// independent re-derivation from the same pack: the test loads the chain heads and one stage's attention
// through the raw reference loaders and recomputes the inject path (feature fold -> stage kv -> weighted
// rmsnorm -> rope at the position) and the draft block (dstage_loop) itself, then compares against the
// runtime's ring state and draft output: a fresh window drafts the block-only loop, and once history is
// injected the draft matches dstage_loop over per-stage rings built from the test's own inject math.
// Also pins the window bookkeeping (slot placement, forget_from, close). Usage: dspark_runtime_test PACK
#include "models/ernie55/dspark_runtime.hpp"

#include <cmath>
#include <cstdio>
#include <random>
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

// the trunk ref_test's convention: |got - want| / (1 + |want|)
double max_rel_diff(const float* got, const float* want, size_t n) {
    double worst = 0;
    for (size_t i = 0; i < n; ++i) {
        const double r = std::fabs((double) got[i] - want[i]) / (1.0 + std::fabs((double) want[i]));
        if (r > worst) worst = r;
    }
    return worst;
}

// the same two local ops the runtime carries, written independently here
Vec matvec(const Mat& m, const float* x) {
    Vec out((size_t) m.rows, 0.f);
    for (int r = 0; r < m.rows; ++r) {
        const float* row = m.row(r);
        float s = 0.f;
        for (int c = 0; c < m.cols; ++c) s += row[c] * x[c];
        out[(size_t) r] = s;
    }
    return out;
}

void rmsnorm(Vec& x, const Vec& w, float eps) {
    double ss = 0.0;
    for (float v : x) ss += (double) v * v;
    const float inv = 1.f / std::sqrt((float) (ss / x.size()) + eps);
    for (size_t i = 0; i < x.size(); ++i) x[i] = x[i] * inv * w[i];
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: dspark_runtime_test PACK\n");
        return 2;
    }
    std::string err;

    std::unique_ptr<DsparkRuntime> rt = DsparkRuntime::create(argv[1], err);
    check(rt != nullptr, "create: " + err);
    if (!rt) return 1;

    Pack p;
    check(open_pack(argv[1], p, err), "open_pack: " + err);
    Dspark d;
    check(resolve_dspark(p, d, err), "resolve_dspark: " + err);
    const Geometry& g = p.geo;
    const int H = g.n_embd, B = g.dspark_block;

    check(rt->feature_floats() == 3 * H, "feature_floats == 3*n_embd");
    check(rt->window() == g.window, "window() == geometry window");
    check(rt->block() == B, "block() == geometry dspark block");
    check(rt->stages() == (int) d.stages.size(), "stages() == contract stage count");

    // independent load of what the inject path consumes
    ref::DchainHeads chain;
    check(ref::load_dchain_heads(p, d, chain, err), "load_dchain_heads: " + err);
    std::vector<ref::DstageAttn> attn(d.stages.size());
    for (size_t s = 0; s < d.stages.size(); ++s)
        check(ref::load_dstage_attn(p, d.stages[s], attn[s], err),
              "load_dstage_attn stage " + std::to_string(s) + ": " + err);

    // window bookkeeping + the inject math
    const int w0 = rt->open_window(), w1 = rt->open_window();
    check(w0 >= 0 && w1 >= 0 && w0 != w1, "open_window returns distinct handles");

    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> feats((size_t) 3 * H);
    for (float& v : feats) v = nd(rng);

    const int64_t pos = 5;
    check(rt->inject(w0, pos, feats.data(), err), "inject: " + err);
    const int slot = (int) (pos % rt->window());
    check(rt->window_pos(w0, slot) == pos, "ring slot records the injected position");
    check(rt->window_pos(w1, slot) == -1, "the other window's ring is untouched");

    const Vec gf = ref::feature_fold(g, chain, feats);
    ref::RopeParams rp;
    rp.rot = g.rope_dim;
    rp.base = g.comp_rope_base;
    rp.freq_scale = 1.f / g.yarn_factor;
    rp.n_ctx_orig = g.yarn_orig_ctx;
    rp.beta_fast = g.yarn_beta_fast;
    rp.beta_slow = g.yarn_beta_slow;
    const int off = g.head_dim - g.rope_dim;
    // the independent inject computation, kept as the ring the reference loop is compared against below
    std::vector<std::vector<float>> ringlat(attn.size(),
                                            std::vector<float>((size_t) g.window * g.head_dim, 0.f));
    std::vector<int64_t> ringpos((size_t) g.window, -1);
    ringpos[(size_t) slot] = pos;
    for (size_t s = 0; s < attn.size(); ++s) {
        Vec kv = matvec(attn[s].kv, gf.data());
        rmsnorm(kv, attn[s].kv_norm, g.rms_eps);
        ref::rope_inplace(kv.data(), off, pos, rp);
        std::copy(kv.begin(), kv.end(), ringlat[s].begin() + (size_t) slot * g.head_dim);
        const float* got = rt->window_latent(w0, (int) s, slot);
        check(got != nullptr, "window_latent stage " + std::to_string(s));
        if (got) {
            const double d = max_rel_diff(got, kv.data(), kv.size());
            check(d < 1e-4, "inject latent stage " + std::to_string(s) + " vs independent path, max rel " +
                                std::to_string(d));
        }
    }

    // draft output equals the reference loop on the same pack: the fresh window runs block-only, the
    // injected window runs the windowed loop over the ring derived above
    ref::DloopWeights lw;
    lw.stages.resize(d.stages.size());
    for (size_t s = 0; s < d.stages.size(); ++s)
        check(ref::load_dstage_block(p, d.stages[s], lw.stages[s], err),
              "load_dstage_block stage " + std::to_string(s) + ": " + err);
    check(ref::load_dloop_heads(p, d, lw, err), "load_dloop_heads: " + err);
    Mat tok_embd, lm_head;
    check(ref::read_mat(argv[1], *p.find("token_embd.weight"), tok_embd, err), "read token_embd: " + err);
    check(ref::read_mat(argv[1], *p.find("output.weight"), lm_head, err), "read output: " + err);

    const int64_t anchor = 3, pos0 = 9;
    auto check_draft = [&](int w, const ref::DloopResult& want, const char* tag) {
        err.clear();
        DsparkDraft out;
        check(rt->draft(w, anchor, pos0, out, err), std::string("draft ") + tag + ": " + err);
        check(out.n == B, "draft block size");
        if (err.empty() && out.n == B) {
            for (int i = 0; i < B - 1; ++i)
                check(out.token[i] == want.chain.drafted[(size_t) i],
                      std::string("draft token ") + tag + " " + std::to_string(i) + " == chain draw");
            int best = 0;
            for (int v = 1; v < want.chain.logits.rows; ++v)
                if (want.chain.logits.w[(size_t) v * B + (B - 1)] >
                    want.chain.logits.w[(size_t) best * B + (B - 1)])
                    best = v;
            check(out.token[B - 1] == best,
                  std::string("draft's last token ") + tag + " is the last column's argmax");
            const double dc = max_rel_diff(out.conf, want.chain.conf.data(), (size_t) B);
            check(dc < 1e-5,
                  std::string("draft confidences ") + tag + " vs reference, max rel " + std::to_string(dc));
        }
    };
    // fresh window: no live ring entries, the draft is the block-only loop
    err.clear();
    const ref::DloopResult want_block =
        ref::dstage_loop(p, g, d, lw, tok_embd, lm_head, (int32_t) anchor, pos0, err);
    check(err.empty(), "reference dstage_loop (block-only): " + err);
    check_draft(w1, want_block, "fresh");
    // injected window: the draft sees the ring history
    std::vector<ref::DstageRing> rings(attn.size());
    for (size_t s = 0; s < attn.size(); ++s)
        rings[s] = ref::DstageRing{ringlat[s].data(), ringpos.data(), g.window};
    err.clear();
    const ref::DloopResult want_ring =
        ref::dstage_loop(p, g, d, lw, tok_embd, lm_head, (int32_t) anchor, pos0, err, rings.data());
    check(err.empty(), "reference dstage_loop (windowed): " + err);
    check_draft(w0, want_ring, "windowed");

    // forgetting: entries at/after the position clear, earlier entries survive
    check(rt->inject(w0, 3, feats.data(), err), "inject pos 3: " + err);
    check(rt->inject(w0, 7, feats.data(), err), "inject pos 7: " + err);
    rt->forget_from(w0, 5);
    check(rt->window_pos(w0, 3 % rt->window()) == 3, "forget_from keeps earlier positions");
    check(rt->window_pos(w0, 7 % rt->window()) == -1, "forget_from clears later positions");
    check(rt->window_pos(w0, (int) (pos % rt->window())) == -1, "forget_from clears the position itself");

    // close: the window rejects further work and the handle recycles
    DsparkDraft out;
    rt->close(w0);
    check(!rt->inject(w0, 1, feats.data(), err), "closed window refuses inject");
    check(!rt->draft(w0, anchor, pos0, out, err), "closed window refuses draft");
    check(rt->open_window() == w0, "closed handle recycles");

    if (failures == 0)
        std::fprintf(stderr, "dspark runtime: %d stages, window %d, block %d: inject/draft/bookkeeping ok\n",
                     rt->stages(), rt->window(), rt->block());
    return failures ? 1 : 0;
}
