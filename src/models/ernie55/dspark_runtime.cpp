// src/models/ernie55/dspark_runtime.cpp - see dspark_runtime.hpp.
#include "models/ernie55/dspark_runtime.hpp"

#include <cmath>

namespace basalt::models::ernie55 {

namespace {

constexpr int kMaxWindows = 64;  // session cap, mirroring deepseek41's bounded window table

// Local copies of the reference's file-local helpers (the runtime needs exactly two ops).
ref::Vec matvec(const ref::Mat& m, const float* x) {
    ref::Vec out((size_t) m.rows, 0.f);
    for (int r = 0; r < m.rows; ++r) {
        const float* row = m.row(r);
        float s = 0.f;
        for (int c = 0; c < m.cols; ++c) s += row[c] * x[c];
        out[(size_t) r] = s;
    }
    return out;
}

void rmsnorm(ref::Vec& x, const ref::Vec& w, float eps) {
    double ss = 0.0;
    for (float v : x) ss += (double) v * v;
    const float inv = 1.f / std::sqrt((float) (ss / x.size()) + eps);
    for (size_t i = 0; i < x.size(); ++i) x[i] = x[i] * inv * w[i];
}

}  // namespace

std::unique_ptr<DsparkRuntime> DsparkRuntime::create(const std::string& pack_path, std::string& err) {
    std::unique_ptr<DsparkRuntime> rt(new DsparkRuntime());
    if (!open_pack(pack_path, rt->pack_, err)) {
        err = "dspark runtime: " + err;
        return nullptr;
    }
    rt->geo_ = rt->pack_.geo;
    if (rt->geo_.window < rt->geo_.dspark_block) {
        err = "dspark runtime: sliding window smaller than the draft block";
        return nullptr;
    }
    if (!resolve_dspark(rt->pack_, rt->dspark_, err)) {
        err = "dspark runtime: " + err;
        return nullptr;
    }
    rt->loop_.stages.resize(rt->dspark_.stages.size());
    for (size_t s = 0; s < rt->dspark_.stages.size(); ++s)
        if (!ref::load_dstage_block(rt->pack_, rt->dspark_.stages[s], rt->loop_.stages[s], err)) {
            err = "dspark runtime: stage " + std::to_string(s) + ": " + err;
            return nullptr;
        }
    if (!ref::load_dloop_heads(rt->pack_, rt->dspark_, rt->loop_, err)) {
        err = "dspark runtime: " + err;
        return nullptr;
    }
    const TensorRef* te = rt->pack_.find("token_embd.weight");
    const TensorRef* oh = rt->pack_.find("output.weight");
    if (te == nullptr || oh == nullptr) {
        err = "dspark runtime: pack token_embd/output tensors missing";
        return nullptr;
    }
    if (!ref::read_mat(pack_path, *te, rt->tok_embd_, err) ||
        !ref::read_mat(pack_path, *oh, rt->lm_head_, err)) {
        err = "dspark runtime: " + err;
        return nullptr;
    }
    if (rt->tok_embd_.rows != rt->geo_.n_vocab || rt->tok_embd_.cols != rt->geo_.n_embd) {
        err = "dspark runtime: token_embd shape disagrees with the geometry";
        return nullptr;
    }
    return rt;
}

int DsparkRuntime::open_window() {
    for (size_t i = 0; i < windows_.size(); ++i)
        if (!windows_[i].open) {
            windows_[i] = Window{};
            windows_[i].lat.assign(loop_.stages.size(),
                                   std::vector<float>((size_t) geo_.window * geo_.head_dim, 0.f));
            windows_[i].pos.assign((size_t) geo_.window, -1);
            return (int) i;
        }
    if ((int) windows_.size() >= kMaxWindows) return -1;
    Window w;
    w.lat.assign(loop_.stages.size(), std::vector<float>((size_t) geo_.window * geo_.head_dim, 0.f));
    w.pos.assign((size_t) geo_.window, -1);
    windows_.push_back(std::move(w));
    return (int) windows_.size() - 1;
}

bool DsparkRuntime::inject(int w, int64_t pos, const float* features, std::string& err) {
    if (w < 0 || (size_t) w >= windows_.size() || !windows_[(size_t) w].open) {
        err = "dspark inject: bad window";
        return false;
    }
    if (features == nullptr) {
        err = "dspark inject: null features";
        return false;
    }
    // fold the target's features (3H, the +1-shifted target-layer inputs) to the hidden size
    const ref::Vec feats(features, features + feature_floats());
    const ref::Vec g = ref::feature_fold(geo_, loop_.chain, feats);
    // each stage's latent key: exactly the per-token kv path of dstage_attn (weighted norm, rope at pos)
    ref::RopeParams rp;
    rp.rot = geo_.rope_dim;
    rp.base = geo_.comp_rope_base;
    rp.freq_scale = 1.f / geo_.yarn_factor;
    rp.n_ctx_orig = geo_.yarn_orig_ctx;
    rp.beta_fast = geo_.yarn_beta_fast;
    rp.beta_slow = geo_.yarn_beta_slow;
    const int off = geo_.head_dim - geo_.rope_dim;
    Window& W = windows_[(size_t) w];
    const int slot = (int) (pos % geo_.window);
    for (size_t s = 0; s < loop_.stages.size(); ++s) {
        const ref::DstageAttn& a = loop_.stages[s].attn;
        ref::Vec kv = matvec(a.kv, g.data());
        rmsnorm(kv, a.kv_norm, geo_.rms_eps);
        ref::rope_inplace(kv.data(), off, pos, rp);
        std::copy(kv.begin(), kv.end(), W.lat[s].begin() + (size_t) slot * geo_.head_dim);
    }
    W.pos[(size_t) slot] = pos;
    return true;
}

bool DsparkRuntime::draft(int w, int64_t anchor, int64_t pos0, DsparkDraft& out, std::string& err) {
    if (w < 0 || (size_t) w >= windows_.size() || !windows_[(size_t) w].open) {
        err = "dspark draft: bad window";
        return false;
    }
    // the window's injected history, as the ref's per-stage rings; an empty window is the block-only pass
    const Window& W = windows_[(size_t) w];
    bool live = false;
    for (int64_t pp : W.pos)
        if (pp >= 0) {
            live = true;
            break;
        }
    std::vector<ref::DstageRing> rings;
    if (live) {
        rings.resize(loop_.stages.size());
        for (size_t s = 0; s < loop_.stages.size(); ++s)
            rings[s] = ref::DstageRing{W.lat[s].data(), W.pos.data(), geo_.window};
    }
    err.clear();
    const ref::DloopResult r =
        ref::dstage_loop(pack_, geo_, dspark_, loop_, tok_embd_, lm_head_, (int32_t) anchor, pos0, err,
                         live ? rings.data() : nullptr);
    if (!err.empty()) {
        err = "dspark draft: " + err;
        return false;
    }
    const int B = geo_.dspark_block;
    out.n = B;
    // proposed token for block position i is argmax of the i-th multimax column; the chain records the
    // first B-1 (they condition the next position), the last comes from the logits directly
    for (int i = 0; i < B - 1; ++i) out.token[i] = r.chain.drafted[(size_t) i];
    int best = 0;
    for (int v = 1; v < r.chain.logits.rows; ++v)
        if (r.chain.logits.w[(size_t) v * B + (B - 1)] > r.chain.logits.w[(size_t) best * B + (B - 1)])
            best = v;
    out.token[B - 1] = best;
    for (int i = 0; i < B; ++i) out.conf[i] = r.chain.conf[(size_t) i];
    return true;
}

void DsparkRuntime::forget_from(int w, int64_t pos) {
    if (w < 0 || (size_t) w >= windows_.size()) return;
    Window& W = windows_[(size_t) w];
    for (size_t s = 0; s < W.pos.size(); ++s)
        if (W.pos[s] >= pos) W.pos[s] = -1;
}

void DsparkRuntime::close(int w) {
    if (w < 0 || (size_t) w >= windows_.size()) return;
    windows_[(size_t) w].open = false;
    windows_[(size_t) w].pos.assign(windows_[(size_t) w].pos.size(), -1);
}

int64_t DsparkRuntime::window_pos(int w, int slot) const {
    if (w < 0 || (size_t) w >= windows_.size() || slot < 0 || slot >= geo_.window) return -1;
    return windows_[(size_t) w].pos[(size_t) slot];
}

const float* DsparkRuntime::window_latent(int w, int stage, int slot) const {
    if (w < 0 || (size_t) w >= windows_.size() || slot < 0 || slot >= geo_.window) return nullptr;
    const Window& W = windows_[(size_t) w];
    if (stage < 0 || (size_t) stage >= W.lat.size() || W.pos[(size_t) slot] < 0) return nullptr;
    return W.lat[(size_t) stage].data() + (size_t) slot * geo_.head_dim;
}

}  // namespace basalt::models::ernie55
