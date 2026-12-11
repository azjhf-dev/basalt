# LoRA adapters on the dense stack (qwen35 / Qwen3.8-27B)

Fork-only feature branch: `lora-adapter` on azjhf-dev/basalt. Nothing here is proposed upstream.
Pinned base: jesdga95/basalt @ `d0f35a8f` (`git describe`: v0.5.7-157-gd0f35a8f, 2026-11-26).

Status: **iteration 14 (per-request adapters, the last piece of #418: each batch slot's session binds to a resident adapter with `LORABIND <slot> <name>|off|follow` - its prompts and decode windows run with it until rebinding, `off` forces the base model, `follow` (the default) tracks the active slot. The batch window applies the rows' adapters through a device-side per-row slot array the masked delta kernels read, so a rebinding between windows needs no graph re-capture; the set of launches follows the resident slots, which `lora_epoch` already guards. A session's own windows and prompt chunks run its bound slot). Iteration 13 (graph epoch: every adapter-state change - LORALOAD/LORAUNLOAD/LORAUSE, LORASWAP, LORASCALE - bumps the model's new `lora_epoch`, which is mixed into the batch windows' graph key and checked before a decode window's graph replay, so a graph captured under the old adapter state (stale scale as a baked kernel argument, an old slot's device pointers, a freed slot's copies) is never replayed: the next window runs direct and is captured afresh. This closed a real replay-staleness hole in iterations 9-12's commands). Iteration 12 (multi-adapter: several adapters resident on the card at once, each under a name - `--lora`'s is `default` - with `LORALOAD <name> <path> [scale]`, `LORAUSE <name>|off`, `LORAUNLOAD <name>` and `LORALIST` on the serve protocol; switching is a pointer flip, nothing re-uploads, `LORAUSE off` is the fused base path; each rank-96 slot costs ~0.9 GiB plus the one shared scratch, and runtime-loaded adapters sit outside the load-time memory plan, so leave headroom; the qwen35 model adapter keeps its adapters in an `std::map` - address-stable nodes, so `Options::lora`'s pointer survives swaps - and keeps its own copy of the pack's geometry for runtime loads, `Loaded::geo_` being unset off the multi-card path; `dense::set_lora_ptr` re-points the model's stored `Options::lora` for loader TUs that see `Model` only forward-declared). Iteration 11 (hot-swap: `LoraAdapter` gained `reset()` and moves, `load()` now always starts empty, `dense::detach_lora` frees the adapter's device copies and scratch - and out of the model's `owned` list, so no double free at destruction - and the model adapter's new `swap_lora` virtual validates the new file host-side before the running adapter is touched, so a failed swap keeps it; the serve protocol takes `LORASWAP <path> [scale]` between requests and batch windows, `LORASWAP off` unloads and frees the VRAM, and replies `LORASWAP ok` / `LORASWAP off` or `ERR <why>`; lora_test check 16 covers reload/move/unload, the host gate is 16/16 and warning-free). Iteration 10the control channel for iteration 9's runtime scale: `basalt serve` takes `LORASCALE <s>` between requests and batch windows - refused while slots decode, like VRAM/PROBE - re-arms the loaded adapter through the model adapter's new `set_lora_scale` virtual (qwen35's override calls `set_user_scale` + `sync_lora_scale`), and replies `LORASCALE <s>` or `ERR <why>`; `LORASCALE 0` is the adapter off. The other models' default refuses with "no LoRA adapter"). Iteration 9runtime scale: `LoraAdapter::set_user_scale` re-arms (alpha / rank) x user_scale without reloading the file - a negative value refused, 0 switching the adapter off - and `sync_lora_scale` re-reads it into every device copy, the scale being a kernel argument rather than device data; forward's `lora_layer` treats a zero scale as no adapter at all, so the fused epilogues come back and no delta launches happen. lora_test gains checks 13-15; the host-only CPU gate passes 15/15 and forward.cpp/model.cpp syntax-check against the CUDA stub. No control channel calls it yet - the serve-time endpoint is the remaining half). Iteration 8lora_test gains checks 9-12 - multi-row apply, F32 factors, rank-mismatch refusal, ffn_down/attn_output shapes - and the CPU gate now builds and runs host-only with plain g++, no CUDA toolchain; command in the iterations list). Iteration 7 (the gold anchor: tools/lora/gold_peft.py dumps the HF+PEFT BF16 runs in the BSLOGIT1 format, and parity.py --mode compare diffs any two engines' dump pairs offline - verified end to end on synthetic dumps of both containers). Iteration 6 (5090 runbook in this file + BASALT_LORA_STATS launch/row/FLOP counters in the dense forward, so the first real run measures the cost estimate). Iteration 5 (per-position logit deltas: `--diag-logits` gained a self-describing header and parity.py a `logits` mode that diffs (adapted − base) log-probs per position against llama-perplexity's `--kl-divergence-base` dumps; flag spellings verified against the pinned llama.cpp tree; the build and parity run still wait on a CUDA box). Iteration 4 (planner accounting; parity.py drives the real `basalt generate --model --tokens ids --max-new` CLI and reads its `T <id>` lines, with llama-tokenize supplying shared prompt ids). Iteration 3 — the adapter is applied: device upload (attach_lora), the two factor products as CUDA kernels, and injection into every decode-window, batch-window and prompt-chunk path of the dense stack, plus the parity harness scaffold. Compiles and runs need Ash's 5090 (no local CUDA toolchain); the parity run gates iteration 4.**

Upstream asks for this in jesdga95/basalt#418 (open since 2026-11-18, no maintainer reply):
`--lora adapter.gguf --lora-scale 0.8`, multiple adapters, swap without reloading the base.

## Target adapter: harness-hub's super-adapter

The concrete adapter this work is built and tested against:

- PEFT repo `harness-hub/Qwen3.8-27B-super-adapter` — `adapter_config.json`: PEFT LORA, r=96,
  lora_alpha=192 (scale alpha/r = 2.0), bias none, base `Qwen/Qwen3.8-27B`, targets
  `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`. Single F32 safetensors.
- GGUF repo `harness-hub/Qwen3.8-27B-super-adapter-GGUF` — `Qwen3.8-27B-super-adapter-lora-F16.gguf`,
  956,336,640 bytes, GGUF v3, `general.architecture=qwen35`, `general.type=adapter`,
  `adapter.type=lora`, `adapter.lora.alpha=192`, 512 F16 tensors named
  `blk.N.<proj>.weight.lora_a` / `.lora_b`. This is the llama.cpp `--lora` format and the file v1 loads
  directly, no conversion step.

Measured tensor anatomy (both published artifacts agree):

| Basalt tensor | HF module | in -> out | layers |
| --- | --- | --- | --- |
| `attn_q` | `q_proj` (includes the output gate: Basalt's fused 2*AQ = 12,288) | 5,120 -> 12,288 | the 16 attention layers |
| `attn_k` | `k_proj` | 5,120 -> 1,024 | 16 attention layers |
| `attn_v` | `v_proj` | 5,120 -> 1,024 | 16 attention layers |
| `attn_output` | `o_proj` | 6,144 -> 5,120 | 16 attention layers |
| `ffn_gate` | `gate_proj` | 5,120 -> 17,408 | all 64 layers |
| `ffn_up` | `up_proj` | 5,120 -> 17,408 | all 64 layers |
| `ffn_down` | `down_proj` | 17,408 -> 5,120 | all 64 layers |

Not covered by the adapter: the GDN mixers (`attn_qkv`, `attn_gate`, `ssm_out`, ...), all norms,
the token embedding, the output head, and both drafters. Basalt's tensor names in the pack match the
GGUF adapter names one to one, so the loader is a name lookup, not a mapping table.

## Why runtime LoRA (and why the merge fallback is weak here)

For llama.cpp the fallback is easy: merge into BF16 with PEFT, reconvert to any GGUF quant. For
Basalt it is not: the pack moves NVIDIA's NVFP4 (MLP, head) and FP8 E4M3 (GDN/attention projections)
bit for bit, and the tree has no BF16 -> NVFP4 quantizer with calibration. A merge would mean
dequantizing the NVFP4 base to BF16, merging, and requantizing with calibration data — lossy,
heavy, and unverifiable against the published evaluation. Runtime LoRA leaves the pack untouched.

## Design

Semantics, matching PEFT and llama.cpp: for each targeted projection with base weight W,

```
y = x·Wᵀ + s · (x·A)·B        s = (lora_alpha / r) · user_scale = 2.0 · user_scale
```

with A/B the adapter's two factors (A: in×96, B: 96×out as stored in the GGUF). The adapter GGUF
ships F16; keep it bit for bit and run the two small products in BF16/FP32 accumulation, the same
rounding class as the stack's other FP32-accumulated products.

### Loader and CLI (iteration 2)

- `--lora path.gguf` loads a `general.type=adapter`, `adapter.type=lora` GGUF whose
  `general.architecture` must match the pack's (`qwen35`). Refuse anything else with a clear error.
- `--lora-scale S` (default 1.0) multiplies the alpha/r scale; kept in pinned device-visible memory
  so changing it never recaptures decode graphs.
- Loader walks the adapter's tensors, looks each name up in the pack's geometry
  (`blk.N.attn_q` -> layer N's `Linear q`, ...), skips nothing silently: a tensor whose base is not a
  qwen35 dense linear is a hard error, so a Flash-Next or GDN-targeting adapter cannot load half-way.
- Weights live in their own device allocation (~0.96 GB F16), separate from the pack's arena, so a
  later hot-swap reloads the adapter without touching the base.

### Injection points (upstream main, src/dense/forward.cpp)

All targeted products funnel through four helpers; the adapter math hooks there, not in the kernels:

- `prod_group` — the attention q/k/v products (line ~280)
- `prod_swiglu` — `ffn_gate` + `ffn_up` (line ~314)
- `prod_add` — `attn_output` and `ffn_down`, folding into the residual (lines ~245, ~315)
- the prompt-chunk products — `fp4_dense::product_bf16` / FP8 segment path (lines ~344-444)

The hook computes `h = x·A` into a scratch row set (decode window: ≤16×96 floats; prompt chunk:
4096×96 floats = 1.6 MB) from the *normed, pre-quantization* activations (`b.xn` / the chunk's `xn`),
then `y += s·h·B` on the product's FP32 output before `prod_add` folds it into the residual. This is
exactly llama.cpp's ordering: LoRA reads the float activation, not the quantized product input.

Because the single-window and batched-window decode paths share these helpers, covering the helpers
covers both. Decode windows are captured as CUDA graphs per row count; the LoRA products are captured
inside them, legal because adapter weights and the scale are device constants at capture time. A
scale change or adapter swap updates device memory only — no recapture.

### Where the delta joins (iteration 3)

`attach_lora` (src/dense/model.cpp) uploads the factors fp16 to the card, one `LoraDev` per layer and target
(Model::lora_w), plus scratch (one rank-wide buffer per path, one fp32 row set for the residual-adding targets).
The products are two small kernels (src/kernels/cuda/lora_ops.cu): `tmp = x·A` a warp per (row, k), `y += scale·tmp·B`
a thread per (row, n), fp32 accumulation, same ordering as `lora_apply_ref`. Injection points (src/dense/forward.cpp):

- q/k/v: into the product's fp32 rows right after prod_group / gemm, from the normed input (`lora_add`).
- gate/up: with an adapter the fused SwiGLU epilogue has no room for the delta, so the run takes the two-product
  path (scaled products, deltas, then SwiGLU) — window and chunk alike.
- attention out / FFN down (outputs that land in the BF16 residual): the delta is built in fp32 scratch and added
  with add_scaled — one more rounding than the fused epilogue's single add, the documented v1 difference.
  The attention merge runs ungated when the adapter targets o_proj (the delta needs the gated fp32 rows).
- prompt chunks: with an adapter the F8/NVFP4 fused chunk paths (BF16 intermediates, norm fused in the quantizer)
  give way to the FP32 path, whose rows the deltas join; prompt throughput drops, decode is untouched. Bringing
  the delta into the fused chunk kernels is an iteration-4+ perf item.
- drafters (MTP / block): no adapter tensors, run the base weights as before (target verifies; output stays exact).

The memory planner counts the adapter (iteration 4): `dense::lora_bytes` (the F16 factors, ~0.9 GiB for the 27B
super-adapter, plus ((kBatch + kChunk) x (hidden + rank)) fp32 scratch, ~90 MiB) is added to the qwen35 fit check
(adapter.cpp `need_b`) and to the main card's `split_spec` fixed bytes. Not compiled here (no CUDA toolchain); a
5090 build confirms it.

### Cost estimate

Per targeted projection the two factor products add `2·r·(in+out)` FLOPs against `in·out` for the
base, e.g. q_proj ≈ 5.3%, ffn_down ≈ 4.9%. Across a full layer: roughly 4-5% more decode math,
before the fixed cost of two small kernel launches per product (dominant at window size 1-16;
batched windows and drafted windows amortize it). Prompt chunks take the unfused FP32 path while an
adapter is on (see above), the bigger cost; both to be measured, not guessed, on the first 5090 run
(`BASALT_LORA_STATS=1` counts the launches, rows and factor FLOPs; iteration 6).

### Runtime scale (iteration 9)

`--lora-scale` sets the scale at load; `LoraAdapter::set_user_scale(S)` changes it after, cheaply:
scale is recomputed as (alpha / rank) x S on the host - no file reload, no device re-upload, the
factors never move - and `sync_lora_scale(model)` copies it into the device-side structs, where it
rides each product kernel as an argument. S = 0 is the adapter off: forward's `lora_layer` returns
none, the fused epilogues and prompt-chunk fast paths come back and not one delta kernel launches
(the launch stats stay flat), so an A/B against the base model costs a host call, not a restart.
S < 0 is refused and the previous scale stands. The control channel is the serve protocol's
`LORASCALE <s>` command (iteration 10): between requests and batch windows it re-arms the loaded
adapter through the model adapter's `set_lora_scale` and replies `LORASCALE <s>` (or `ERR <why>` -
not while slots decode, no adapter loaded, or a bad number). `LORASCALE 0` is the A/B switch against
the base model; it re-arms the active slot (multi-adapter, iteration 12). Hot-swap landed in iteration 11:
`LORASWAP <path> [scale]` validates the new file host-side first - a bad file keeps the running
adapter - then frees the old device copies and scratch (detach_lora, which also drops them from the
model's owned list so destruction never double-frees), moves the validated adapter in and uploads it.
`LORASWAP off` unloads: the VRAM is the run's again and forward takes the fused paths. A swapped-in
adapter can differ in rank (the scratch is rebuilt); what the planner reserved at load is not
revisited, so a much larger adapter's device allocation can fail - the error says so and the run is
left without an adapter. Multi-card stays refused: the second card would need its own copy swapped
too.

Graph caveat (iteration 13): the decode windows and batch windows run as captured CUDA graphs, and a
capture bakes in whatever adapter state was live at capture time - which delta kernels launch, their
device pointers, the scale as a kernel argument. An adapter-state change under a live graph would
replay the stale state (after LORAUNLOAD, a freed slot's copies). Every change therefore bumps the
model's `lora_epoch`: the epoch is an element of the batch windows' graph key, and a decode window's
graph is destroyed and re-captured when its capture epoch no longer matches. The next window after a
change runs direct once and captures afresh; the stale graph is never replayed.

### Multi-adapter (iteration 12)

More than one adapter can be resident at once, each under a name, and forward switches between them
instantly - the factors are already on the card, so a switch is a pointer flip, not an upload.
`--lora`'s adapter is the slot named `default`; the model adapter keeps the set in an `std::map`
(address-stable nodes, so the `Options::lora` pointer and the dense slots never dangle across a
swap) and a `geo_own_` copy of the pack's geometry, so runtime loads re-validate long after
plan_load's locals are gone (`Loaded::geo_` only points at one on the multi-card path).

- `LORALOAD <name> <path> [scale]` uploads another adapter under `name` (scale defaults to 1.0,
  meaning the adapter's own alpha/rank ratio, as --lora-scale). A name already on the card and a
  bad file are both refused, the resident set untouched; the first slot loaded becomes active.
- `LORAUSE <name>|off` picks the adapter forward applies. `off` runs the base model: the fused
  paths come back, the copies stay resident. Replies `LORAUSE <name>` / `LORAUSE off`.
- `LORAUNLOAD <name>` frees a slot's device copies; unloading the active one drops back to the
  base model.
- `LORALIST` reports the resident slots, one `name rank r scale s` each, the active one marked:
  replies `LORAS ...` or `LORAS none`.

Each resident rank-96 adapter costs about 0.9 GiB on the card plus the one shared scratch buffer
(sized for the widest rank seen). All four commands are refused while batch slots are decoding,
with `ERR` and the reason. Planner caveat: `--lora`'s adapter is counted in the memory plan;
adapters loaded at runtime with `LORALOAD` are not, so leave headroom for them.

### Per-request adapters (iteration 14)

`LORABIND <slot> <name>|off|follow` binds a batch slot's session to a resident adapter: that session's prompts and
decode windows run with it until rebinding. `off` forces the base model for the slot; `follow` (the default) tracks
the model's active adapter, so existing single-adapter use is unchanged. Refused while batch slots decode, like the
other LoRA commands; a name not resident is an `ERR`, the binding unchanged.

How the mixed batch window works: `batch_stage` resolves each segment's binding into a per-row slot array
(`Model::lora_row_slot`, kBatch int32 on the card, uploaded beside the tokens every window) and the delta kernels
take it as a mask - every resident slot's products launch for each adapted (layer, target), each writing only its
bound rows; rows bound to no adapter keep the base values. Because the array is read on the device, a captured
batch graph replays correctly after a rebinding: the launch set depends on the resident slots (epoch-guarded), not
on the bindings. A slot's prompts take the same binding through the chunk path, and a lone (non-batch) session's
windows run its bound slot - both resolve `lora_binding` per forward.

Cost: a mixed window runs the delta products once per resident slot per adapted target (the unbound rows are
skipped on write, their product-A FLOPs wasted - rank-sized, small). With one resident adapter the row mask is the
only addition to today's path. Binding changes bump `lora_epoch`, so every session's captured windows re-form once
per rebind.

### Drafters, vision, multi-card

- MTP and the block drafter carry no adapter tensors and run the base weights: drafts are base-model
  proposals the adapted target still verifies, so output stays exact for the adapted model. Expect a
  small acceptance-rate drop (the drafter no longer predicts the target quite as well); measure.
- Vision: untouched (no adapter tensors in the tower or projector).
- Second-card stage (new since v0.5.7): v1 refuses `--lora` together with a layer split; the stage's
  card needs its own adapter copy, queued for a later iteration. Single-card dense serving is the
  documented qwen35 setup anyway.

### Out of scope for v1

Per-request adapter selection landed in iteration 14 (`LORABIND`). Still out of scope: a serve-time
`POST /lora-adapters`-style HTTP API (asked for in #418) - the named-slot and per-row layout is chosen so it is
additive later.

## Parity and tests

Reference implementation: llama.cpp at a pinned commit, serving the card's exact recipe —
`ggml-org/Qwen3.8-27B-GGUF` Q8_0 base + the F16 adapter GGUF, `-c 131072`, temp 0.

1. **Contract tests, CPU, no GPU needed (iteration 2).** Parse the adapter GGUF; check every tensor
   name resolves against the qwen35 geometry, every shape matches its base linear, and alpha parses.
   Cross-check values against the PEFT safetensors (both published): same math, two containers.
   Landed: `src/dense/lora_test.cpp` (8 fixture checks plus real-file mode) and
   `tools/lora/verify_adapter.py` (GGUF↔PEFT container cross-check; all 512 tensors match, max abs
   diff 7.1e-06 = F16 rounding).
2. **Delta parity on GPU (iteration 3's run, on Ash's 5090).** llama.cpp's own numbers on an NVFP4/FP8
   base do not exist, so absolute logits against it are dominated by the base quant difference.
   Instead compare *deltas*: for a fixed prompt set, the logit change from adding the adapter must
   match between engines — cosine similarity and KL of (logits_lora − logits_base) per position,
   plus top-1 agreement of the adapted models, plus exact-match greedy decodes (256 tokens) on a
   handful of code and prose prompts. The NVFP4/FP8 base will sit further from the evaluated BF16
   behavior than llama.cpp's Q8_0 base does (the card warns lower-bit quants drift); the delta
   comparison isolates our implementation from that known drift. Harness: `tools/lora/parity.py`
   (builds llama.cpp at the pinned commit, runs both engines base and adapted). Two modes:
   `tokens` compares greedy decodes (256 tokens) end to end; `logits` compares per-position
   log-prob deltas — basalt dumps every prompt position's logits with `basalt generate
   --diag-serial-prompt --diag-logits FILE` (a 16-byte `BSLOGIT1` header: magic, uint32 n_vocab,
   uint32 0; then float32 rows of n_vocab, row i = logits after consuming token i), llama.cpp
   dumps quantized log-probs with `llama-perplexity -c N -b N --chunks 1 --kl-divergence-base
   FILE` (magic `_logits_`, n_ctx/n_vocab/n_chunk/tokens, then per scored position a row of
   [scale:f32, min:f32][n_vocab uint16], logp = scale·q + min, clamped −16 below max). Only the
   second half of perplexity's first window carries full context, so the mode compares positions
   n_ctx/2..n_ctx−2 with n_ctx = ⌊len/2⌋; entries at llama.cpp's clamp floor are skipped. Hard
   gate: the adapted engines' argmax agrees at every compared position; max/mean |Δerr| and the
   base-vs-base drift are reported for context (thresholds land after the first real run).
3. **Gold run (landed, iteration 7):** `tools/lora/gold_peft.py` runs the HF base + PEFT adapter in
   BF16 (CPU on Ash's 128 GB box, or `--device cuda`) and dumps per-position logits in the same
   BSLOGIT1 format; `parity.py --mode compare --a-base F --a-lora F --b-base F --b-lora F` diffs any
   two engines' dump pairs offline (both containers auto-detect), so basalt-vs-gold and
   llama-vs-gold run from files after the live modes.

### Running the parity harness (Ash's 5090 box)

Prereqs on the box:

- this branch checked out and built with CUDA 13+: `cmake -B build -DBASALT_CUDA_CC=12.0
  -DCMAKE_BUILD_TYPE=Release && cmake --build build -j` (the 5090 is capability 12.0); the binary
  is `build/basalt`
- the dense Qwen3.8-27B pack as shipped (NVFP4/FP8)
- the Q8_0 base GGUF for llama.cpp and the F16 adapter GGUF (the harness-hub cards)

Then, from the repo root (the harness clones and builds llama.cpp at the pinned commit into
`--workdir`, runs both engines base and adapted, and writes the reports there):

    python3 tools/lora/parity.py --mode tokens --basalt build/basalt --basalt-pack <pack> \
        --llama-base <Q8_0 gguf> --adapter <adapter gguf>
    python3 tools/lora/parity.py --mode logits --basalt build/basalt --basalt-pack <pack> \
        --llama-base <Q8_0 gguf> --adapter <adapter gguf>

Pass bar: tokens mode — exact-match greedy on all 6 prompts; logits mode — the adapted engines'
argmax agrees at every compared position. The delta-error and base-drift numbers feed the cost
section; thresholds land after this first run. Expect ~15-30 min for the llama.cpp build, then a
few minutes of runs.

For the launch/row/FLOP numbers behind the cost estimate: prefix any adapted `basalt generate`
run with `BASALT_LORA_STATS=1` and the counts print at exit (host-side counters, no timing skew).

Optional outer anchor (needs the HF base weights and the PEFT adapter dir, and torch/transformers/
peft installed):

    python3 tools/lora/gold_peft.py --hf-base <hf dir> --peft-adapter <peft dir> \
        --llama-bin /tmp/lora-parity/llama.cpp/build/bin --llama-base <Q8_0 gguf>
    python3 tools/lora/parity.py --mode compare \
        --a-base /tmp/lora-gold/p0-gold-base.bin --a-lora /tmp/lora-gold/p0-gold-lora.bin \
        --b-base /tmp/lora-parity/p0-basalt-base.bin --b-lora /tmp/lora-parity/p0-basalt-lora.bin

Paste back to Instinct: the two report JSONs and the console tail — on a failure, the stderr of
the engine command that died.

## Iterations

1. This document: feasibility, anatomy, injection points, plan. (Done; posted to #inference.)
2. GGUF adapter loader + `--lora` / `--lora-scale` + CPU contract tests. Compile-checked only.
   Iteration 8 widened the fixture checks to 12 (multi-row apply, F32 factors, rank mismatch,
   ffn_down/attn_output shapes) and verified the gate is host-only - no CUDA toolchain needed
   (iteration 9 adds checks 13-15, set_user_scale's re-arm/refusal/defaulted-alpha):

       g++ -std=c++20 -Wall -Wextra -Iinclude -Isrc -o /tmp/lora_test \
           src/dense/lora_test.cpp src/dense/lora.cpp src/platform/{file,memory,direct_file,process,mapped_file,cpu,system,dynlib}.cpp -ldl
       /tmp/lora_test     # or, with the adapter file: /tmp/lora_test super-adapter-lora-F16.gguf
3. Decode-window products (plain + batched windows) + parity harness scripts. Gate: first real run
   on Ash's RTX 5090.
4. Planner accounting (`dense::lora_bytes` in the qwen35 fit check and split spec), parity.py
   token mode, and the logit-delta path (the `--diag-logits` header and parity.py `logits` mode).
   Gate: first real run on Ash's RTX 5090. Perf item still open: fused-chunk delta.
   Iteration 6 adds the runbook above and `BASALT_LORA_STATS` launch/row/FLOP counters
   (src/dense/forward.cpp) so that first run measures the estimate instead of guessing it.
5. Hot-swap / scale-at-runtime, dual-card stage support, docs and limits. Revisit multi-adapter.
   Iteration 9 lands the model-side half of scale-at-runtime (`set_user_scale` + `sync_lora_scale`,
   scale 0 switching the adapter off in forward) and iteration 10 its control channel (the serve
   protocol's `LORASCALE <s>` command). Iteration 11 lands hot-swap (`LORASWAP <path> [scale]` /
   `LORASWAP off`, detach_lora freeing the device copies). Iteration 12 lands multi-adapter:
   named resident slots with instant switching (`LORALOAD` / `LORAUSE` / `LORAUNLOAD` / `LORALIST`).
   Iteration 13 lands the graph epoch: adapter-state changes invalidate the captured window/batch
   graphs, so a replay never applies stale adapter state. Iteration 14 lands per-request selection
   (`LORABIND <slot> <name>|off|follow`, the batch window's masked per-row deltas), the last piece of
   #418's list. Dual-card stays open.

## References

- Adapter card: https://huggingface.co/harness-hub/Qwen3.8-27B-super-adapter
- GGUF artifact: https://huggingface.co/harness-hub/Qwen3.8-27B-super-adapter-GGUF
- Upstream request: https://github.com/jesdga95/basalt/issues/418
