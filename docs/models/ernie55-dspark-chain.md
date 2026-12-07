---
id: ernie55-dspark-chain
type: doc
aliases: [ernie55-dspark-semantics]
---
# ERNIE 5.5 DSpark draft/verify semantics + the chain tail

Iteration 15, 2026-12-07. The draft/verify semantics that the checkpoint alone does not reveal are now
grounded in llama.cpp PR #33875 (`model : add ERNIE 5.5 + validated DSpark draft path`, 2026-12-06), a
community driver validated end-to-end against the official checkpoint: greedy draft acceptance 0.62-0.73
on free-form text and 39-88% decode throughput gain, which only a semantically correct draft path can
produce. Sources: the PR description and its `src/models/dspark.cpp` (`graph_dspark_ernie`,
`build_dspark_markov_head`, `dspark_multimax`), `conversion/ernie5.py`,
`scripts/ernie5-dflash-draft-export.py`, and master's `src/models/dflash.cpp` (`build_inject_inp`).
`src/models/ernie55/dspark_ref.{hpp,cpp}` gains the chain tail; the oracle grows a chain section.

## What the source grounds (new this iteration)

- **Feature fold (KV injection).** The target records the *inputs* of layers 41, 42, 43: HF's
  `dspark_target_layer_ids` [40, 41, 42] are post-layer ids (the `output_hidden_states` convention), so
  the runtime convention shifts +1. The three hidden states concatenate to 3*n_embd, then
  `g = rmsnorm(feature_projection @ concat, feature_norm)`. Per draft stage, the stage's latent K
  `rope(kv_norm(wkv @ g))` is written into the stage's sliding-window ring at the anchor position.
- **Draft block formation.** A draft block is 7 tokens: the anchor (last committed token) followed by 6
  copies of the noise token 1024, embedded with the *target's* token embedding, then repeated to the 4
  hyper-connection streams. The whole block shares the anchor's mask row (block-uniform): every block
  query sees the committed prefix plus every block key, non-causally inside the block.
- **The markov chain.** Per block position i (prev starts at the anchor token):
  `m = markov_w1[:, prev]` (a rank-256 row slice), `col_i = logits_i + markov_w2 @ m`,
  `conf_i = sigmoid(confidence_proj . [hidden_i; m])`, `final_i = multimax(col_i)`, and the next
  position's conditioning token is `argmax(final_i)`. The chain conditions on pre-multimax logits plus the
  markov bias but samples (argmax) post-multimax, because multimax is not monotone over the full range.
- **Multimax masked_fill semantics.** `multimax(clamp(x, +-1e30)) + (x - clamp(x, +-1e30))`, so masked
  (-inf) rows stay -inf through the calibration.
- **Confidence head.** One scalar per position, the predicted acceptance probability, read from the
  post-norm collapsed hidden state and the markov slice. (The HF checkpoint carries no bias on the markov
  or confidence projections; the driver's bias tensors are optional for other backbones.)

## What it confirms about iteration 14

The stage block math written from the checkpoint alone matches the driver: weightless per-head RMSNorm on
q *before* rope (a fused qnorm_rope in the reference implementations), the inverse rope on attention
outputs before the VHA mix, split-feature routing (`sigmoid(router0) + sigmoid(router1)`), and
bias-corrected selection with renormalized dense-score weights.

## Verification

`ernie55_dspark_ref_test` cross-checks the C++ against the oracle's new chain section: feature fold max
rel |diff| 8.03e-08, chain logits 1.41e-06, confidence below 1e-05, drafted token ids exactly equal.
Full regression green: pack/ref/contract/kernel/MLA/hc-moe/dspark suites, 7,069-case tokenizer parity, 11
converter unit tests. All CPU; no CUDA touched.

## What stays open

How the hyper-connection streams wrap a draft stage inside the full draft pass (the stage carries mHC
tensors, but the stream plumbing around a draft block is runtime machinery, and the driver implements it
with llama.cpp's own hc helpers), the verify-side use of the confidence values (thresholding / early
exit policy is a serving decision), and GPU execution of any of the above.
