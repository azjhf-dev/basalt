// src/models/ernie55/ref.hpp - CPU-reference forward math for one HCA layer and one MLA-DSA layer of an
// ERNIE 5.5 Flash Preview pack. This is the ground truth the CUDA kernels will be held to: plain fp32 loops,
// no runtime, no CUDA, reading weights straight out of a converted pack. The semantics mirror the unmerged
// llama.cpp draft PR ggml-org/llama.cpp#31925 (Flash Base; the Preview shares the architecture), cross-checked
// against the checkpoint's own tensor shapes:
//   - HCA (compress_ratio 128): low-rank q (q_a + rmsnorm + q_b), a per-head plain RMS norm, partial
//     interleaved YaRN rope at the compress base (offset head_dim - rot); a single roped KV vector per token;
//     a compressor that reduces each completed 128-token block to one entry (per-dim softmax over the block of
//     the gate scores + APE, weighted sum of the compressor kv, rmsnorm, rope at the block's last position);
//     attention over [raw window of 128 | completed compressed blocks] with per-head sinks; inverse rope; the
//     VHA head mix (folded I + V U^T, out[h] = sum_g M[h][g] in[g]); grouped low-rank output with a sigmoid
//     gate from the normalized q latent.
//   - MLA-DSA (compress_ratio 0): absorbed form - q_a + rmsnorm, gate from q_c, q_b split [nope | rope], kv_a
//     split [kv latent | rope] with rmsnorm on the latent, plain interleaved rope at rope_theta on the rope
//     parts, k_b absorbed into the query, attention over the [latent | rope] keys with the latent as value and
//     v_b applied per head after the weighted sum, sinks, VHA, gate, o_proj. The lightning indexer
//     (LayerNorm + NEOX rope keys, per-head relu scores weighted by a projection) is computed and returned so
//     tests can check it; on a sequence shorter than top_k + window its top-k selects everything and attention
//     is dense.
// Assumptions flagged for the eventual HF-parity run on real weights (no HF modeling code is published yet):
//   - the compressed entry of a block is roped at the block's LAST token position;
//   - kv_b rows are per-head [qk_nope | v] contiguous (the DeepSeek convention);
//   - rope pair order is interleaved (config rope_interleave=true; llama rope type NORM) with the indexer the
//     only NEOX (half-split) consumer.
// Pure std, no CUDA: the ref test compiles and runs without the runtime.
#pragma once

#include "models/ernie55/pack.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::ernie55::ref {

/// A dense fp32 matrix, [rows=out, cols=in] row-major (the checkpoint's layout).
struct Mat {
    int rows = 0, cols = 0;
    std::vector<float> w;

    const float* row(int r) const { return w.data() + (size_t) r * cols; }
};

using Vec = std::vector<float>;

// ------------------------------------------------------------ dequant (pure)

float fp16_to_f32(uint16_t h);
float bf16_to_f32(uint16_t h);

/// Dequantizes a pack tensor to a Mat (2D) or Vec (1D). Q8_0 rows must be multiples of 32 values, as the
/// converter guarantees. False with `err` on a type/shape the reader does not support.
bool read_mat(const std::string& path, const TensorRef& t, Mat& out, std::string& err);
bool read_vec(const std::string& path, const TensorRef& t, Vec& out, std::string& err);

// ------------------------------------------------------------ rope (pure)

struct RopeParams {
    int rot = 0;             ///< rotated dims at the tail of each head vector
    float base = 0.f;        ///< theta
    float freq_scale = 1.f;  ///< 1 / yarn factor (1 = no YaRN)
    int64_t n_ctx_orig = 0;  ///< YaRN original context (0 = no YaRN)
    float beta_fast = 0.f, beta_slow = 0.f;
};

/// The YaRN-ramped inverse frequency of pair i, per ggml's yarn with ext_factor 0 (attention factor 1).
float rope_inv_freq(const RopeParams& p, int i);

/// Interleaved (GPT-J style) rope on x[off, off+rot): pairs (2i, 2i+1), angle pos * inv_freq_i.
void rope_inplace(float* x, int off, int64_t pos, const RopeParams& p);
/// The exact inverse of rope_inplace with the same arguments.
void rope_back_inplace(float* x, int off, int64_t pos, const RopeParams& p);
/// NEOX (half-split) rope on x[0, rot): pairs (i, i + rot/2). The indexer only.
void rope_neox_inplace(float* x, int64_t pos, const RopeParams& p);

// ------------------------------------------------------------ layers

struct HcaWeights {
    Mat q_a, q_b, kv, o_a, o_b, gate;
    Vec q_a_norm, kv_norm, sinks, vha, comp_norm;
    Mat comp_kv, comp_gate, ape;   ///< ape is [ratio][head_dim]
};

struct MlaWeights {
    Mat q_a, q_b, kv_a, kv_b, o, gate, idx_q_b;
    Vec q_a_norm, kv_a_norm, sinks, vha;
    Mat idx_k, idx_proj;
    Vec idx_k_norm, idx_k_norm_b;
};

/// Loads and shape-checks one layer's weights from an opened pack. Every check compares the tensor table
/// against the geometry, so a mismatch between meta and shapes fails here, not in the math.
bool load_hca(const std::string& path, const Pack& p, int layer, HcaWeights& w, std::string& err);
bool load_mla(const std::string& path, const Pack& p, int layer, MlaWeights& w, std::string& err);

/// The prepared attention inputs of one HCA layer: everything before the per-(token, head) attention core,
/// flattened the way the CUDA kernel consumes it. Produced by hca_prepare.
struct HcaPrepared {
    std::vector<Vec> qr;  ///< [T][q_lora] normalized low-rank query (drives the output gate)
    Vec q;                ///< [T*nh*hd] roped per-head queries, (t*nh + h)*hd
    Vec kv;               ///< [T*hd] roped raw KV
    Vec comp;             ///< [nb*hd] normed + roped compressed block entries
    int nb = 0;           ///< completed compressed blocks, T / ratio
    int T = 0;
};

/// The pre-attention half of hca_forward: low-rank query, roped q/kv, and the compressor. Exposed so the
/// kernel parity test can feed the CUDA attention core exactly what the reference feeds its own.
HcaPrepared hca_prepare(const Geometry& g, const HcaWeights& w, const std::vector<Vec>& x);

/// One (token, head) of the HCA attention core: softmax-with-sink over the sliding raw window plus the
/// completed compressed blocks, weighted sum of the same vectors, written pre-inverse-rope into out[hd].
void hca_attention_ref(const Geometry& g, const HcaWeights& w, const HcaPrepared& p, int t, int h,
                       float* out);

/// One HCA attention block over x[0..T) (post-attn_norm hidden states), returning out[0..T) (pre hc-post).
std::vector<Vec> hca_forward(const Geometry& g, const HcaWeights& w, const std::vector<Vec>& x);

/// The prepared attention inputs of one MLA-DSA layer: everything before the per-(token, head) attention
/// core, flattened the way the CUDA kernel consumes it. Produced by mla_prepare.
struct MlaPrepared {
    Vec q_c;    ///< [T*q_lora] normalized query latent (drives gate + indexer queries)
    Vec gate;   ///< [T*nh*v] sigmoid output gate
    Vec q_abs;  ///< [T*nh*kv_lora] query with k_b absorbed, (t*nh + h)*kv_lora
    Vec q_pe;   ///< [T*nh*rot] roped query rope part
    Vec kv_c;   ///< [T*kv_lora] normed kv latent (K part 1 and V)
    Vec k_pe;   ///< [T*rot] roped kv rope part (K part 2)
    Vec ik;     ///< [T*idx_dim] indexer keys: LayerNorm + NEOX rope
    Vec iq;     ///< [T*idx_heads*idx_dim] indexer queries, NEOX roped
    Vec iw;     ///< [T*idx_heads] indexer head weights, scaled 1/sqrt(idx_dim*idx_heads)
    int T = 0;
};

/// The pre-attention half of mla_forward: low-rank query, absorbed q, roped q_pe/k_pe, normed kv_c, gate,
/// and the indexer inputs. Exposed so the kernel parity test can feed the CUDA cores exactly what the
/// reference feeds its own.
MlaPrepared mla_prepare(const Geometry& g, const MlaWeights& w, const std::vector<Vec>& x);

/// One (token, head) of the MLA-DSA attention core: softmax-with-sink over j <= t of
/// scale * (q_abs . kv_c[j] + q_pe . k_pe[j]), weighted sum of kv_c, then the per-head v_b rows of kv_b,
/// written pre-VHA into out[v].
void mla_attention_ref(const Geometry& g, const MlaWeights& w, const MlaPrepared& p, int t, int h,
                       float* out);

/// One lightning-indexer score: sum over heads of relu(iq[t][h] . ik[j]) * iw[t][h]. Caller checks j <= t.
float mla_indexer_ref(const Geometry& g, const MlaPrepared& p, int t, int j);

struct MlaResult {
    std::vector<Vec> out;          ///< [T][n_embd]
    std::vector<Vec> idx_scores;   ///< [T][T]: the lightning indexer scores, -inf above the diagonal
};

/// One MLA-DSA attention block over x[0..T). Dense attention is correct while T <= top_k + window; the
/// indexer scores are returned for inspection regardless.
MlaResult mla_forward(const Geometry& g, const MlaWeights& w, const std::vector<Vec>& x);

// ------------------------------------------------------------ mHC-4 hyper-connections

/// The hyper-connection weights of one block (attn or ffn) or of the trunk head. fn is the mapping
/// projection [n_mix][4*n_embd] (n_mix 24 at a block, 4 at the head), scale the (pre, post, res) alphas
/// (one entry at the head, broadcast), base the additive bias [n_mix].
struct HcWeights {
    Mat fn;
    Vec scale;
    Vec base;
};

bool load_hc(const std::string& path, const Pack& p, int layer, bool attn, HcWeights& w, std::string& err);
bool load_hc_head(const std::string& path, const Pack& p, HcWeights& w, std::string& err);

/// The per-token mHC mixes. flat = concat(streams) [4H]; the block form divides after the projection (the
/// ERNIE variant): mixes = (fn @ flat) / (sqrt(mean(flat^2)) + rms_eps). pre = sigmoid(m[0:4]*scale[0] +
/// base[0:4]) + hc_eps; post = 2*sigmoid(m[4:8]*scale[1] + base[4:8]); comb is the Sinkhorn
/// doubly-stochastic projection of m[8:24]*scale[2] + base[8:24]. comb[src*4 + dst].
struct HcMixes {
    Vec pre;   ///< [4]
    Vec post;  ///< [4]
    Vec comb;  ///< [16]
};

HcMixes hc_mixes(const Geometry& g, const HcWeights& w, const std::vector<Vec>& streams);

/// In-place Sinkhorn on a positive 4x4 matrix m[src*4 + dst]: softmax over dst per src and +eps happen in
/// hc_mixes; this runs one normalization over src per dst, then iters-1 rounds of (over dst per src, over
/// src per dst), eps added to every sum. Exposed for tests.
void sinkhorn(Vec& m, int iters, float eps);

/// The block input: sum_s pre[s] * streams[s].
Vec hc_combine_pre(const std::vector<Vec>& streams, const Vec& pre);

/// The block output folded back into 4 streams: out[dst] = x*post[dst] + sum_src residual[src] *
/// comb[src*4 + dst].
std::vector<Vec> hc_post_combine(const Vec& x, const std::vector<Vec>& residual, const Vec& post,
                                 const Vec& comb);

/// The trunk head: one [4][4H] projection over a standard rms-normed flat (rsqrt(mean + rms_eps), unlike
/// the block form), pre = sigmoid(mixes*scale[0] + base) + hc_eps, out = sum_s pre[s] * streams[s].
Vec hc_head(const Geometry& g, const HcWeights& w, const std::vector<Vec>& streams);

/// Mean of the 4 streams (the residual handed to each block's hc_post).
Vec hc_mean(const std::vector<Vec>& streams);

// ------------------------------------------------------------ latent MoE + SiTU

/// SiTU piece on the gate: beta * tanh(v / beta) * sigmoid(v).
float situ_gate(float v, float beta);
/// SiTU piece on the up projection: lb * tanh(v / lb) (plain identity when lb <= 0).
float situ_up(float v, float lb);

struct MoeWeights {
    Mat gate_inp;     ///< [2*n_expert][n_embd]: two stacked sigmoid routers
    Vec probs_b;      ///< [n_expert] correction bias (selection only)
    Vec exp_scale;    ///< [n_expert] per-expert scale
    Mat latent_down;  ///< [latent][n_embd]
    Vec latent_norm;  ///< [latent]
    Mat latent_up;    ///< [n_embd][latent]
    Mat sh_gate;      ///< [n_ff_exp][n_embd] shared expert (on the token x, not the latent)
    Mat sh_up;        ///< [n_ff_exp][n_embd]
    Mat sh_down;      ///< [n_embd][n_ff_exp]
};

bool load_moe(const std::string& path, const Pack& p, int layer, MoeWeights& w, std::string& err);

/// Reads expert e's role matrix (0 gate, 1 up, 2 down) of MoE layer `moe_index` (index into Pack::experts)
/// from the pack's experts section, dequantized [out][in].
bool read_expert(const std::string& path, const Pack& p, int moe_index, int e, int role, Mat& out,
                 std::string& err);

/// One token through the latent MoE + shared expert: probs = sigmoid(r0 @ x) + sigmoid(r1 @ x); the n_used
/// highest probs + probs_b are selected; w_e = probs[e]*exp_scale[e]/clamp(sum_selected probs, 1e-20);
/// routed = latent_down @ x; per selected expert y = w2 @ (situ_gate(w1 @ routed) * situ_up(w3 @ routed));
/// moe = latent_up @ rmsnorm(sum w_e*y, latent_norm); out = moe + sh_down @ (situ_gate(sh_gate @ x) *
/// situ_up(sh_up @ x)).
Vec moe_forward(const Geometry& g, const std::string& path, const Pack& p, int moe_index,
                const MoeWeights& w, const Vec& x, std::string& err);

// ------------------------------------------------------------ MultiMax

/// l + t0*relu(r0-l) + t1*relu(l-r1) + t2*relu(r2-l)^2 + t3*relu(l-r3)^2 with r = g.multimax[0:4],
/// t = g.multimax[4:8].
Vec multimax(const Geometry& g, const Vec& logits);

}  // namespace basalt::models::ernie55::ref
