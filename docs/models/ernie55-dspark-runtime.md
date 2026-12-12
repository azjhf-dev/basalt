---
id: ernie55-dspark-runtime
type: doc
aliases: [ernie55-dspark-runtime-design]
---
# ERNIE 5.5 DSpark: draft/verify runtime design and host bring-up

Iteration 17, 2026-12-09; updated iteration 20, 2026-12-12 (the chain tail kernel lands). The
drafter's math has been settled and oracle-cross-checked end to end
(iterations 13-16). This iteration pins how the runtime DRIVES that math in a serving loop: sessions,
windows, the inject path, and forgetting, as a host-side runtime (`src/models/ernie55/dspark_runtime.*`)
computed through the CPU reference, mirroring the API of the proven sibling runtime
(`src/models/deepseek41/dspark.hpp`, DsparkDrafter). The CUDA drafter mirrors this contract; until it
lands, the host runtime is the serve-level test harness.

## Sources

- deepseek41's DsparkDrafter (this tree): the window/ring/inject/forget shape, one drafter serving every
  session, kInjectRows staging, ring slot = position % window slots, per-slot position validity.
- llama.cpp PR #33875 (`graph_dspark_ernie`): the verify loop's semantics - the target hands the drafter,
  for every committed position, the inputs of its target layers (the +1 shift of HF's
  `dspark_target_layer_ids` [40, 41, 42], i.e. the inputs of layers 41, 42, 43), and the drafter folds
  them into its stages' latents.
- docs/models/ernie55-dspark-chain.md and ernie55-dspark-loop.md: the block/chain semantics this runtime
  drives.

## The serving loop

1. **Prefill.** The target runs the prompt. For every position it commits, it hands the drafter 3*H
   floats: the mean over its 4 hyper-connection streams of the inputs of layers 41, 42, 43. The drafter
   `inject`s each position.
2. **Draft.** From the last committed token (the anchor) at position pos0, `draft` runs one block pass
   (iteration 16's dstage_loop, since iteration 19 over the window's rings when history is live) and
   returns B=7 candidate tokens with per-position confidences.
3. **Verify.** The target scores the drafted tokens in one pass. The longest accepted prefix commits;
   those positions' features are injected, and the ring entries of the rejected suffix are forgotten
   (`forget_from`). The next draft anchors on the last accepted token.
4. **Session teardown / rollback.** `close` releases the window; `forget_from` also backs speculative
   state out of a window on any rollback (KV trim, user edit).

## Windows and rings

One runtime per model, one window per session (cap 64, mirroring deepseek41's bounded table). A window
holds, per draft stage, a ring of `window` slots (the geometry's attention.sliding_window; the draft
block of 7 always fits); slot = position % window, and a per-slot position record decides validity, so a
stale slot from a distant position never reads as current. This is exactly deepseek41's `ring_pos`
scheme.

## The inject path

For committed position p with target features f (3H floats):

```
g   = rmsnorm(feature_projection @ f, feature_norm)     # the iteration-15 feature fold
per stage s:
    kv = W_kv_s @ g                                      # head_dim floats, shared across heads
    kv = rmsnorm(kv, kv_norm_s)                          # the stage's weighted norm
    kv = rope(kv, off = head_dim - rope_dim, pos = p)    # HCA rope: comp_rope_base + YaRN
    ring_s[p % window] = kv
```

This is deliberately the same sequence as the per-token kv path of `dstage_attn` (dspark_ref.cpp), so an
injected latent is commensurate with the keys a draft block computes for its own tokens: the windowed
attention the CUDA drafter adds can mix ring keys and block keys without a second convention.

## What is pinned now, and what is not

Pinned and tested on CPU (`dspark_runtime_test`): pack open + contract resolve + full weight load;
window bookkeeping (slot placement, per-window isolation, forget_from, close/recycle); the inject math
against an independent re-derivation; `draft` output token-for-token against `dstage_loop` on the tiny
pack.

**Iteration 18 added the ring's consumer.** `ref::dstage_attn_windowed` (dspark_ref.{hpp,cpp}) is the
windowed draft attention: every block query attends to every live ring entry plus every block key,
block-uniform, sink per head; no per-query window cut - the ring's capacity enforces recency the way
llama's SWA cache eviction does (grounded in PR #33875's mask comment: "block queries see the main-KV
ring plus every block key"). The anchor is covered twice when its injected latent is in the ring - once
there (the fold of the target's features), once as block token 0's kv (the embedding path) - which is
the PR's actual sequencing. Cross-checked against the oracle's windowed section (max rel 8.8e-5 over
all 3 stages of the tiny pack). `kernels/dstage_attention.{hpp,cu}` is the same math as a CUDA kernel
(element-parallel over (token, head) for the attention + inverse rope, then VHA, gated o-group rows and
the o_b matvec as separate element-parallel steps; CPU fallback compiles the identical code), parity-
tested against the reference at 2.4e-5 and collapsing exactly to the block-only reference on an empty
ring (`kernel_test_dstage`).

**Iteration 19 added the loop over the ring.** `ref::dstage_loop` takes an optional per-stage ring
array (one `DstageRing` per stage, the window's injected history); when set, each stage's attention
runs windowed (`dstage_attn_windowed`), and the chain tail is unchanged. The host runtime's window now
stores its latents flat per stage (the ring's exact layout) and `draft` builds the ring array from the
window whenever any entry is live - an empty window collapses to the block-only pass exactly. Tested
three ways (`dspark_runtime_test`, `dspark_ref_test` against the oracle's new windowed-loop section):
a fresh window's draft is token-for-token the block-only loop; an injected window's draft matches the
reference loop over the test's own independently injected ring (tokens and confidences); the full
windowed loop cross-checks the oracle end to end (hidden 1.4e-4, logits 7.4e-4, chain logits 2.8e-3
under the unit-variance random weights, drafted tokens exact).

**Iteration 20 added the chain tail kernel.** `kernels/dspark_chain.{hpp,cu}` is the whole chain tail
(markov bias over the previous draw, base-logit add, confidence head, multimax with masked_fill
semantics, in-chain argmax conditioning) as a CUDA kernel: sequential over the block's columns, V
threads per column for the logits, one scan for the argmax (first-strictly-greatest, the reference's
tie semantics), CPU fallback compiling the identical code. Parity-tested against the oracle's chain
fixtures and `ref::dstage_chain` (logits 1.4e-6 vs the float64 oracle, drafted tokens exact). The
windowed-attention kernel and both DSpark kernel tests are now also wired into CMake (model_ernie55
gains the dspark sources; `ernie55_dstage_kernel_test`, `ernie55_dchain_kernel_test`).

Not here yet:
- **Verify staging (stage/commit).** deepseek41 stages a candidate verify window's latents on a stream
  and commits the accepted prefix. The host runtime injects synchronously per committed position; the
  staged variant matters only for overlap on device.
- **The CUDA draft runtime** itself: the stage loop's quantized matvecs and MoE kernels, plus the
  orchestration that drives attention + chain kernels per draft, are future iterations (deepseek41's
  dspark_kernels.cu is the model).

## Confidence policy

`draft` reports the chain's per-position confidences; `set_confidence_floor` marks the floor below which
a position counts as unconfident. Default 0: no gating, greedy verification decides, matching the PR's
validated configuration (greedy acceptance 0.62-0.73 on free-form text). A serve-layer policy that stops
the block early at low confidence is a throughput knob, not a correctness one, and is deliberately left
to the serve dialect work.

## Status

Host-only; compiles and passes on the tiny pack (3 stages, window 128, block 7). No GPU execution
anywhere yet; first device run is on Ash's box.
