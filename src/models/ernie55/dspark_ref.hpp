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
/// (The grounded DRAFT attention is the block-uniform variant below; this causal form stays for the
/// iteration-14 cross-check.)
std::vector<Vec> dstage_attn(const Geometry& g, const DstageAttn& w, const std::vector<Vec>& x,
                             int64_t pos0);

/// The draft block's real attention: block-uniform, non-causal inside the block (llama.cpp PR #33875:
/// the whole block shares the anchor's mask row; every block query sees the prefix plus EVERY block key).
/// In the block-only reference there is no prefix, so each query attends to all T block keys + sinks.
std::vector<Vec> dstage_attn_block(const Geometry& g, const DstageAttn& w, const std::vector<Vec>& x,
                                   int64_t pos0);

/// A window's ring of injected latent keys (dspark_runtime's layout): lat[s] is head_dim floats, roped at
/// pos[s]; pos[s] < 0 marks an empty slot.
struct DstageRing {
    const float* lat = nullptr;    // [slots][head_dim]
    const int64_t* pos = nullptr;  // [slots]
    int slots = 0;
};

/// The draft block's attention over the prefix: every block query sees every LIVE ring entry plus every
/// block key, block-uniform (llama.cpp PR #33875: "block queries see the main-KV ring plus every block
/// key"). No per-query window cut: the ring's capacity is the window, so eviction enforces recency the
/// way llama's SWA cache does. The block's first key is the anchor embedding's kv; the anchor's injected
/// latent, when present in the ring, is a separate entry (the fold of the target's features), and both
/// are visible - the grounded double coverage.
std::vector<Vec> dstage_attn_windowed(const Geometry& g, const DstageAttn& w, const std::vector<Vec>& x,
                                      int64_t pos0, const DstageRing& ring);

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

// ------------------------------------------------------------ the full draft block (iteration 16)
// The end-to-end draft pass over one block, with the hyper-connection stream plumbing the trunk ref
// already implements (hc_mixes/hc_combine_pre/hc_post_combine/hc_head) and the per-stage tensors read
// from dspark/raw: input/post_attention layernorms and the self_attention/mlp hyper_connection pieces
// (mapping_proj stored [4H, 24], transposed here; scale = cat(alpha_pre, alpha_post, alpha_res)).

struct DstageBlock {
    DstageAttn attn;
    DstageMoe moe;
    Vec attn_norm, ffn_norm;
    HcWeights hc_attn, hc_ffn;
};

bool load_dstage_block(const Pack& p, const DsparkStage& st, DstageBlock& w, std::string& err);

struct DloopWeights {
    std::vector<DstageBlock> stages;   ///< in stage order (0, 1, 2)
    HcWeights hc_head;                 ///< the drafter's mhc_contract head (fn transposed to [4][4H])
    Vec norm;                          ///< model.mtp.norm
    DchainHeads chain;
};

/// Loads the shared head pieces (hc_head, final norm, chain heads). Stages load per stage.
bool load_dloop_heads(const Pack& p, const Dspark& d, DloopWeights& w, std::string& err);

struct DloopResult {
    std::vector<Vec> hidden;   ///< [B][H]: hc_head collapse + final norm (the lm_head input)
    Mat logits;                ///< [V][B]: the raw lm_head output the chain consumes
    DchainResult chain;        ///< the chain tail over those logits
};

/// The full draft pass: tokens [anchor, noise_token x (B-1)] through the TARGET's embeddings (tok_embd
/// [vocab][H], lm_head [vocab][H]), each embedding repeated to the hc streams; per stage, hc_pre ->
/// attn_norm -> block-uniform attention -> hc_post -> hc_pre -> ffn_norm -> latent MoE -> hc_post; then
/// the mhc head collapse, final norm, lm_head, and the chain tail. pos0 is the anchor's sequence
/// position (rope base for the block). `rings`, when non-null, holds one DstageRing per stage (the
/// window's injected history) and each stage's attention runs windowed (dstage_attn_windowed); null is
/// the block-only pass. This mirrors llama's per-layer draft KV caches: every stage has its own ring,
/// all stages share the position set.
DloopResult dstage_loop(const Pack& p, const Geometry& g, const Dspark& d, const DloopWeights& w,
                        const Mat& tok_embd, const Mat& lm_head, int32_t anchor, int64_t pos0,
                        std::string& err, const DstageRing* rings = nullptr);

}  // namespace basalt::models::ernie55::ref
