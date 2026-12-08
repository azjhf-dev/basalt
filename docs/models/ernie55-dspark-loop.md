---
id: ernie55-dspark-loop
type: doc
aliases: [ernie55-dspark-loop-ref]
---
# ERNIE 5.5 DSpark: the full draft block end to end (CPU reference)

Iteration 16, 2026-12-08. The draft pass now runs end to end on CPU: `ref::dstage_loop`
(src/models/ernie55/dspark_ref.{hpp,cpp}) takes one anchor token through the whole drafter, cross-checked
against the oracle's `dstage_loop` over the tiny pack. Semantics follow llama.cpp PR #33875 (see
docs/models/ernie55-dspark-chain.md); the hyper-connection plumbing reuses the trunk's hc helpers, which
already implement the ERNIE block variant (mixes = (fn @ flat) / (sqrt(mean(flat^2)) + eps)).

## The pass

1. **Block input.** Tokens [anchor, noise_token x (block_size - 1)] through the *target's* token
   embedding, each repeated to the 4 hc streams.
2. **Per stage (3 of them).** hc_pre mixes -> input_layernorm -> block-uniform attention -> hc_post, then
   hc_pre mixes -> post_attention_layernorm -> latent MoE -> hc_post. The per-stage hc tensors
   (`self_attention/mlp_hyper_connection.{mapping_proj, alpha_pre, alpha_post, alpha_res, bias}`) are read
   raw: mapping_proj is stored [4H, 24] and transposed here, scale = cat(alpha_pre, alpha_post, alpha_res).
3. **Head.** The mhc_contract head collapses the 4 streams (fn stored [4H, 4], transposed), then
   `model.mtp.norm`, then the target's lm_head.
4. **Chain.** The iteration-15 chain tail over the 7 logit rows: markov bias, confidence, multimax,
   in-chain argmax.

## The block-uniform correction

Iteration 14's stage attention was causal sliding-window, an assumption: the checkpoint does not say. The
grounded semantics (PR #33875's `block_uniform` mask) are **non-causal inside the block**: every block
query attends to the prefix plus *every* block key, sharing the anchor's mask row. `dstage_attn_block`
implements it; the causal `dstage_attn` stays for the iteration-14 cross-check. In the block-only
reference there is no prefix, so each query attends to all 7 block keys plus the sinks. (The prefix ring
wiring, including the injected feature-K at the anchor position, is runtime cache plumbing and belongs to
the adapter stage, not this reference.)

## Verification

`ernie55_dspark_ref_test` now reads the oracle's loop section: hidden states max rel |diff| 1.73e-05,
logits 1.47e-04, chain logits 3.65e-04 (3 stages of hc/attention/MoE amplify float32 noise; the trunk
convention |d-e|/(1+|e|) with a 2e-3 bound), confidence below 1e-04, drafted token ids exactly equal.
One fixture fix: the tiny checkpoint's `dspark_noise_token_id` was 1024 (the real value) against a
512-token tiny vocab; it is now 9 so the loop can actually embed the noise token. Full regression green:
pack/ref/contract/kernel/MLA/hc-moe/dspark suites, 7,069-case tokenizer parity, 11 converter unit tests.
All CPU; no CUDA touched.

## What stays open

The verify side of the loop as a runtime flow (prefix KV ring, injected feature-K at the anchor, draft
length / confidence policy), and GPU execution. The next stage is the runtime bring-up: wiring this
reference's flow into the adapter/serve path.
