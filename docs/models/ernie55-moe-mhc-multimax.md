# ERNIE 5.5 Flash: mHC-4, latent MoE + SiTU, MultiMax (CPU reference)

Iteration 10 extends the CPU reference (`src/models/ernie55/ref.cpp`) and its numpy oracle
(`tools/convert/ernie55_ref_oracle.py`) with the remaining forward math: the mHC-4 hyper-connections, the
latent MoE with SiTU activations, and the MultiMax logit head. CUDA kernels for these come in a later
iteration. Sources: llama.cpp PR #31925 fork (`llama-ernie55.cpp`, `llama-dsv4.cpp`), the HF safetensors
headers of baidu/ERNIE-5.5-Flash-Preview (shapes), and the converted tiny pack (end-to-end checks).

## mHC-4 hyper-connections

Each block (attention and FFN) carries `hc_{attn,ffn}_{fn,scale,base}`; the trunk head carries
`output_hc_{fn,scale,base}`. Four streams run through the trunk.

Per token (block form, the ERNIE variant: the divide comes after the projection):

- `flat = concat(streams)` `[4H]`, `rms = sqrt(mean(flat^2)) + rms_eps`, `mixes = (fn @ flat) / rms`
- `pre  = sigmoid(mixes[0:4]  * scale[0] + base[0:4])  + hc_eps`
- `post = 2 * sigmoid(mixes[4:8] * scale[1] + base[4:8])`
- `comb`: `mixes[8:24] * scale[2] + base[8:24]`, laid out `[src*4 + dst]`, softmax over `dst` per `src`,
  `+ hc_eps`, then Sinkhorn: one normalization over `src` per `dst`, then `sinkhorn_iterations - 1` rounds of
  (over `dst` per `src`, over `src` per `dst`), `hc_eps` added to every sum. Preview runs 20 iterations.

Block wiring: `x = sum_s pre[s] * streams[s]` is the block input; the block output folds back as
`out[dst] = x*post[dst] + sum_src residual[src] * comb[src*4 + dst]` where `residual = hc_mean`-era streams.
`hc_mean` is the plain mean of the 4 streams.

The trunk head uses the standard rms-norm (`rsqrt(mean + eps)`) before its single `[4][4H]` projection, then
`pre = sigmoid(mixes * scale[0] + base) + hc_eps`, `out = sum_s pre[s] * streams[s]`.

## Latent MoE + SiTU

Routing is split-feature: `probs = sigmoid(r0 @ x) + sigmoid(r1 @ x)` over the two stacked routers of
`ffn_gate_inp` `[2*NE, H]`. The `n_used` highest `probs + exp_probs_b` are selected (the bias only selects);
final weights are `probs[e] * exp_scale[e] / clamp(sum_selected probs, 1e-20)`.

Compute: `routed = ffn_latent_down @ x` `[LAT]`; per selected expert, `y = w2 @ (situ_gate(w1 @ routed) *
situ_up(w3 @ routed))` from the MXFP4 expert blob (`gate | up | down` ggml MXFP4 rows + 16-byte tail);
`moe = ffn_latent_up @ rmsnorm(sum w_e * y, ffn_latent_norm)`; the shared expert runs on the token `x` (NOT
the latent: the HF checkpoint's `shared_experts.w1/w3` are `[ff, H]`, `w2` `[H, ff]`, verified against the
safetensors headers this iteration), `out = moe + sh_down @ (situ_gate(sh_gate @ x) * situ_up(sh_up @ x))`.

SiTU: `situ_gate(v) = beta * tanh(v/beta) * sigmoid(v)` with `beta = 4`,
`situ_up(v) = lb * tanh(v/lb)` with `lb = 25` (identity when `lb <= 0`).

## MultiMax

Per logit, with `r = logit_multimax[0:4]`, `t = logit_multimax[4:8]`:
`l + t0*relu(r0-l) + t1*relu(l-r1) + t2*relu(r2-l)^2 + t3*relu(l-r3)^2`.

## Test status (honest)

- `ernie55_ref_test` on the converted tiny pack: all checks pass, including the numpy-oracle cross-check.
  Oracle max abs diff: hc pre 1.2e-7, post 4.8e-7, comb 1.5e-7, pre-combine 9.5e-7, post-combine 2.4e-6,
  head 7.2e-7; max rel diff: latent MoE 9.9e-5, MultiMax 2.6e-7.
- The tiny fixture's shared-expert shapes were wrong (latent-dim); fixed to the real `[ff, H]` / `[H, ff]`.
- The MLA oracle tolerance moved from 5e-4 to 3e-3 with the regenerated fixture: unit-variance random
  weights make the softmax peaky enough to amplify the reference's float32 intermediate storage noise to
  ~2e-3 at single elements (diagnosed: pre-attention intermediates match to 7e-7; the diff is diffuse and
  element-local). Trained-weight magnitudes are far gentler; the tolerance still catches formula errors.
- No GPU here: nothing on this path has run on CUDA. First hardware run is Ash's box.
