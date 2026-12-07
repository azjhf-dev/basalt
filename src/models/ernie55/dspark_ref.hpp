// src/models/ernie55/dspark_ref.hpp - the float64-grade CPU reference of one DSpark draft stage, over the
// pack's raw drafter bytes. Mirrors the oracle in tools/convert/ernie55_ref_oracle.py formula for formula,
// the same way ref.cpp mirrors the trunk. The stage's attention is the trunk HCA minus the compressor
// (the draft block is 7 tokens, far inside the window); the MoE is the trunk latent MoE with experts read
// from the raw safetensors slices instead of the repacked experts section.
//
// Scope honesty: this is the per-block MATH of a stage plus the draft chain tail (feature fold, markov
// bias chain, confidence head, multimax), cross-checked against the Python oracle. The chain semantics
// follow the community DSpark driver the official checkpoint validates against (llama.cpp PR #33875; see
// docs/models/ernie55-dspark-chain.md). How the hyper-connection streams wrap a draft stage stays open
// (docs/models/ernie55-dspark-contract.md).
#pragma once

#include "models/ernie55/dspark.hpp"
#include "models/ernie55/ref.hpp"

namespace basalt::models::ernie55::ref {

// ------------------------------------------------------------ raw safetensors readers
// All read from the pack's dspark/raw section through a manifest view. False with `err` on a dtype or
// shape the reader does not cover.

/// BF16 or F32, 1D.
bool draw_vec(const Pack& p, const DsparkTensor& t, Vec& out, std::string& err);
/// BF16 or F32, 2D [rows, cols].
bool draw_mat(const Pack& p, const DsparkTensor& t, Mat& out, std::string& err);
/// FP8 E4M3 codes + an F32 scale grid of 128x128 blocks (the checkpoint's storage), dequantized [rows, cols].
bool draw_mat_fp8(const Pack& p, const DsparkTensor& codes, const DsparkTensor& scales, Mat& out,
                  std::string& err);
/// Checkpoint MXFP4: I8 pairs [rows, cols/2] + E8M0 scales [rows, cols/32], dequantized [rows, cols].
bool draw_mxfp4(const Pack& p, const DsparkTensor& codes, const DsparkTensor& scales, Mat& out,
                std::string& err);

// ------------------------------------------------------------ one draft stage

struct DstageAttn {
    Mat q_a, q_b, kv, o_a, o_b, gate;   ///< o_a/o_b/gate keep the trunk HCA names (o_group/o_proj/gate_proj)
    Vec q_norm, kv_norm, sinks, vha;    ///< vha folded: m = I + V U^T, [nh x nh]
};

struct DstageMoe {
    Mat gate_inp;     ///< gate.weight and gate.weight_1 stacked [2*n_expert][n_embd]
    Vec probs_b, exp_scale;
    Mat latent_down;  ///< fc1_latent_proj [latent][n_embd]
    Vec latent_norm;
    Mat latent_up;    ///< fc2_latent_proj [n_embd][latent]
    Mat sh_gate, sh_up, sh_down;
};

bool load_dstage_attn(const Pack& p, const DsparkStage& st, DstageAttn& w, std::string& err);
bool load_dstage_moe(const Pack& p, const DsparkStage& st, DstageMoe& w, std::string& err);

/// The compressor-free HCA block of one draft stage over x[0..T) (post input-norm hidden states), rope at
/// positions pos0..pos0+T-1: causal sliding-window attention with sinks, VHA postmix, gated o-projection.
std::vector<Vec> dstage_attn(const Geometry& g, const DstageAttn& w, const std::vector<Vec>& x,
                             int64_t pos0);

/// One token through a draft stage's latent MoE + shared expert; experts decoded from the stage's raw
/// MXFP4 slices. Same formula as moe_forward.
Vec dstage_moe(const Pack& p, const Geometry& g, const DsparkStage& st, const DstageMoe& w, const Vec& x,
               std::string& err);

// ------------------------------------------------------------ the draft chain tail
// Grounded in llama.cpp PR #33875's graph_dspark_ernie + build_dspark_markov_head (validated end-to-end
// against the official checkpoint: greedy acceptance 0.62-0.73). See docs/models/ernie55-dspark-chain.md.

struct DchainHeads {
    Mat markov_w1;      ///< [rank][vocab]
    Mat markov_w2;      ///< [vocab][rank]
    Vec conf_proj;      ///< [n_embd + rank]
    Mat feature_proj;   ///< [n_embd][3*n_embd], dequantized from FP8
    Vec feature_norm;   ///< [n_embd]
};

bool load_dchain_heads(const Pack& p, const Dspark& d, DchainHeads& w, std::string& err);

/// The feature fold: g = rmsnorm(feature_projection @ feats, feature_norm), where feats is the
/// concatenation of the target's inputs to layers 41, 42, 43 (the +1 shift of HF's post-layer
/// dspark_target_layer_ids [40, 41, 42]).
Vec feature_fold(const Geometry& g, const DchainHeads& w, const Vec& feats);

struct DchainResult {
    Mat logits;                  ///< [vocab][B]: base + markov bias, then multimax
    Vec conf;                    ///< [B]: per-position acceptance confidence
    std::vector<int32_t> drafted;  ///< [B-1]: the in-chain argmax draw conditioning the next position
};

/// The chain over one draft block of B positions: prev = anchor; at each position i,
///   m = markov_w1[:, prev];  col_i = base_i + markov_w2 @ m;
///   conf_i = sigmoid(conf_proj . [hidden_i; m]);  final_i = multimax(col_i);
///   prev = argmax(final_i) (the next position's conditioning token).
/// hidden is the B post-norm collapsed states (the lm_head input), base the B raw logit rows, both [B*H]
/// and [B*V] flat. Multimax keeps llama's masked_fill semantics: multimax(clamp(x, +-1e30)) + (x - clamp).
DchainResult dstage_chain(const Geometry& g, const DchainHeads& w, const Vec& hidden, const Vec& base,
                          int32_t anchor);

}  // namespace basalt::models::ernie55::ref
