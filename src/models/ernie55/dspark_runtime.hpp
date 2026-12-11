// src/models/ernie55/dspark_runtime.hpp - host-side bring-up of the ERNIE 5.5 Flash DSpark draft/verify
// runtime: the session/window contract the CUDA drafter will mirror, computed through the CPU reference
// (dspark_ref) so the whole draft path is exercisable without a GPU.
//
// The API mirrors deepseek41's DsparkDrafter (src/models/deepseek41/dspark.hpp), the proven sibling
// runtime: one runtime per model, one window per session, the target hands the mean of its
// hyper-connection streams' inputs to the drafter's target layers for every committed position, the
// drafter turns those into per-stage latent keys in a position ring, and a draft block runs from the
// last committed token. Design and the verify loop: docs/models/ernie55-dspark-runtime.md.
//
// What is pinned here (host, tested):
//   - window bookkeeping: per-stage latent rings, slot = position % window, per-slot position validity;
//   - the inject path's math: feature fold -> per-stage kv -> weighted rmsnorm -> rope at the position,
//     exactly the per-token kv path of dstage_attn (so injected latents are commensurate with the keys
//     a draft block computes for its own tokens);
//   - draft(): the full block pass of dstage_loop, returning B candidate tokens with confidences.
// What is deliberately NOT here yet: the CUDA kernels, and windowed attention that CONSUMES the ring
// (the CPU reference is block-only, no prefix); the ring is written and validated now so the CUDA
// attention lands on settled bookkeeping.
#pragma once

#include "models/ernie55/dspark.hpp"
#include "models/ernie55/dspark_ref.hpp"
#include "models/ernie55/pack.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::ernie55 {

/// One draft block's proposal: B candidate tokens (the positions after the anchor) with the chain's
/// per-position acceptance confidence.
struct DsparkDraft {
    int n = 0;
    int32_t token[7] = {};
    float conf[7] = {};
};

class DsparkRuntime {
public:
    /// Opens a converted pack, resolves the drafter contract, and loads every weight the draft path
    /// needs: the 3 stage blocks, the shared heads (markov/confidence/feature/hc/norm), and the
    /// target's token embeddings + lm head. Host-only; no device work. nullptr with `err` on the
    /// first violation.
    static std::unique_ptr<DsparkRuntime> create(const std::string& pack_path, std::string& err);

    /// Floats of target features per committed position: 3 * n_embd (the +1 shift of the checkpoint's
    /// dspark_target_layer_ids; see docs/models/ernie55-dspark-chain.md).
    int feature_floats() const { return 3 * geo_.n_embd; }
    int window() const { return geo_.window; }
    int block() const { return geo_.dspark_block; }
    int stages() const { return (int) loop_.stages.size(); }

    /// Confidence policy knob (documented in the design doc): positions of a draft block whose chain
    /// confidence falls below the floor are marked unconfident for the serve layer's accept policy.
    /// Default 0: report all confidences, gate nothing (greedy verification decides).
    void set_confidence_floor(float f) { conf_floor_ = f; }
    float confidence_floor() const { return conf_floor_; }

    /// Opens a session window. Returns its handle, or -1 when the session cap is reached.
    int open_window();

    /// Injects one committed position's target features: folds them to the drafter's hidden size and
    /// writes each stage's latent key (rmsnorm with the stage's kv_norm, then rope at `pos`) into the
    /// window's ring slot pos % window. False with `err` on a bad window or feature size.
    bool inject(int w, int64_t pos, const float* features, std::string& err);

    /// One draft block pass from `anchor` (the last committed token) at sequence position `pos0`.
    /// out.n == block(); out.token[i]/out.conf[i] are the candidate for position pos0 + 1 + i.
    bool draft(int w, int64_t anchor, int64_t pos0, DsparkDraft& out, std::string& err);

    /// Forgets every ring entry at or after `pos` (rejected suffix). Mirrors deepseek41's forget_from.
    void forget_from(int w, int64_t pos);
    void close(int w);

    // Test/inspection hooks into a window's ring state.
    int64_t window_pos(int w, int slot) const;
    const float* window_latent(int w, int stage, int slot) const;  // head_dim floats, nullptr if empty

private:
    struct Window {
        bool open = true;
        std::vector<std::vector<float>> lat;  // [stage][slots * head_dim], flat for the ref's DstageRing
        std::vector<int64_t> pos;           // [slot], -1 = empty
    };

    Pack pack_;
    Geometry geo_;
    Dspark dspark_;
    ref::DloopWeights loop_;
    ref::Mat tok_embd_, lm_head_;
    float conf_floor_ = 0.f;
    std::vector<Window> windows_;
};

}  // namespace basalt::models::ernie55
