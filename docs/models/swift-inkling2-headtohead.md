# Swift Inkling 2 Mini vs base Inkling 2 Mini: head-to-head on the 5060 Ti

Target: on the 5060 Ti 16 GB, measure whether
[ukisai/Swift-Inkling-2-Mini](https://huggingface.co/ukisai/Swift-Inkling-2-Mini) actually answers in
fewer tokens than base Inkling 2 Mini at the same quality-relevant settings, and how its tok/s and
loop behaviour compare. Background:
[thread](https://www.reddit.com/r/LocalLLaMA/comments/1yb7r6w/ukisai_swift_inkling_2_mini_586_thinking_x24/)
(maker claims 34-59% fewer thinking tokens at flat accuracy; one informal tester hit tool-call loops).

## Supply chain

- Used here: the safetensors repo only. Files: `model-00001-of-00001.safetensors`,
  `mtp.safetensors`, `hf_quant_config.json`, tokenizer/template JSON, LICENSE, docs, one demo mp4.
  No Python, no pickle, no custom code, no install hooks. Apache-2.0. Same `model_type`
  (`inkling2_loop`) as base, so Basalt's checkpoint converter reads it unchanged.
- NOT used / not checked: the separate GGUF (Q2-Q8) and MLX repos and any vLLM image. If you want a
  GGUF route later, that repo needs its own check first.
- Provenance caution stands: the repo was hours old with 10 likes at research time; UkisAI's earlier
  Swift repos are established, but treat these weights as untrusted input until they run clean.

## 1. Build the Swift pack (on the box, ~20 GB download, ~40 GB free disk)

```
hf download ukisai/Swift-Inkling-2-Mini --local-dir ./swift-inkling2
python3 tools/convert/convert.py --checkpoint ./swift-inkling2 --out Swift-Inkling-2-Mini-MX8.basalt
```

The converter reads the safetensors, `hf_quant_config.json`, `mtp.safetensors` (DSpark drafter) and
the tokenizer, and writes the native MX8 form, same as the stock pack. First conversion of this
checkpoint is untested; if it fails, the error names the missing piece - report it back.

Base side: the stock pack `Inkling-2-Mini-NVFP4-MX8.basalt` (19.6 GB, SHA-256
`28ec70723feaa037942a02f55b9d5e898276f3e62a3b1fa083745f932a041b99`) from
[jesdga/Inkling-2-Mini-Basalt](https://huggingface.co/jesdga/Inkling-2-Mini-Basalt).

## 2. Run the head-to-head (needs the box; stop other servers first)

```
scripts/swift-inkling2-headtohead.sh \
  /path/Inkling-2-Mini-NVFP4-MX8.basalt \
  /path/Swift-Inkling-2-Mini-MX8.basalt
```

What it does, per model, one at a time on the 5060 Ti (default GPU 1, port 8083):

- Serves with identical flags: `--max-context 131072 --kv fp8 --spec 8 --parallel 1`
  (stock spec; the Tenet `--spec 16` profile is a separate experiment).
- Sends 6 fixed agentic/coding prompts with `temperature 0`, `reasoning_effort "max"` (the maker's
  own comparison setting) and `max_completion_tokens 8192`.
- Records per prompt: completion tokens (tokens-to-answer), wall time, tok/s, finish reason,
  and loop markers (case-insensitive "wait" / "let me" counts; a hit of the 8192 cap counts as a
  loop symptom).
- Writes `headtohead-<timestamp>.csv` plus a printed per-model summary: median and mean
  tokens-to-answer, mean tok/s, cap hits, marker counts.

Same prompts, same flags, same card; greedy decoding keeps each run reproducible (speculative
decoding does not change output). A second pass with `EFFORT=low` env answers the cheaper question:
how much of Swift's edge is just effort shaping (`EFFORT=low scripts/swift-inkling2-headtohead.sh ...`).

## 3. Reading the result

- Swift wins if tokens-to-answer drops ~30-50% at similar answer quality and no cap hits; that is
  the maker's claim, and it maps straight into effective tok/s on agent tasks.
- Watch the loop columns: the informal report in the thread was tool-call loops, which this server-level
  test only partially sees. If Swift hits the 8192 cap or piles up markers where base does not, that
  reproduces the complaint.
- This box has 128 GB RAM, far above the pack's ~12 GiB spill at 128k, so RAM is not a variable here;
  the card's 16 GB VRAM and the CPU pool are what the two models share.
