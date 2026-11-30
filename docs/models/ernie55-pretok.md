# ERNIE 5.5 Flash Preview: C++ ernie5 pre-tokenizer, parity-checked on the real vocabulary

Iteration 8, 2026-11-30. A prompt can now be split into BPE pieces by C++ alone: the ernie5 pre-tokenizer
exists, held to the Python reference over 7,069 cases on the real 201,216-token ERNIE vocabulary with zero
mismatches.

## What landed

- `src/models/ernie55/tokenizer/pretok_ernie5.cpp` - `pretok_ernie5()`: the five-regex Sequence from the
  checkpoint's tokenizer.json, hand-written without backtracking, in the same shape as deepseek41's
  `pretok_joyai`: UTF-8 decode + category flags, then each regex applied over the pieces the previous one
  left:
  1. digit runs as a leading `len mod 510` piece plus 510-chunks (the end-aligned lookahead and the `\G`
     arm reduce to that, because matches are only ever evaluated at chunk boundaries);
  2. the leading 1-2 digits of an all-digit piece whose length mod 3 is 1 or 2, with at least one full
     triple after (the `\A` anchor is the piece start, the `\z` the piece end);
  3. digit triples;
  4. CJK runs;
  5. the words/punct/space pattern - identical to joyai-llm's third regex (same pattern string in both
     checkpoints).
- `\p{Nd}` gets its own 72-range table, **generated from the Python `regex` module the reference tokenizer
  runs** (version 2026.9.29). The shared flags table's `kNumber` is `\p{N}` - it also covers superscripts
  and Roman numerals, which the ERNIE digit rules must not group - so reusing it would have been a real
  split difference the round trip could not catch.
- `tests/program/tokenizer_test.cpp` picks `pretok_ernie5` when a pack's tokenizer.json names
  `"pre": "ernie5"` (wired under `BASALT_MODEL_ERNIE55` like joyai under deepseek41).
- `tests/program/tokenizer_parity.py` gains digit-focused corpus cases: 1-to-8-digit runs, 509/510/511 and
  1020/1021/1022/1530-digit runs (the chunk boundaries), a 600+700 run around a word, repeated 9-digit
  groups, Arabic-Indic and fullwidth digit runs, and a 2000-digit tail after a letter. These run for every
  model's parity test, not just ERNIE's.

## Verification

- Parity harness: golden ids from the Python reference tokenizer (`tools/tokenizer.py`, itself verified
  against HF tokenizers in the converter iteration) over the parity corpus; the C++ tokenizer must match
  every id, on the **real ERNIE-5.5-Flash-Preview vocabulary** (tokenizer.json fetched from HF; vocab
  201,216, merges 199,757, specials mapped to the GGUF token types): **7,069 cases, 0 mismatches**. The
  fetched tokenizer.json also re-confirms the transcribed patterns verbatim, including the Oniguruma
  `{3}+` grouping.
- The tiny synthetic pack's vocab is byte-incomplete by design, so parity does not run against it (BPE
  legitimately fails there); the tiny pack stays the fixture for the pack/ref/kernel tests.
- Regression: `ernie55_contract_test`, `pack_test`, `ref_test` (with oracle), HCA `kernel_test`, MLA
  `kernel_test_mla`, tokenizer synthetic checks all pass; converter suite 121 passed. All CPU; the CMake
  build with nvcc is still unverified here.

Honest status: tokenizer splitting is done and verified; the BPE merge machinery is the repo's existing,
already-tested one. Still no end-to-end forward, no serve dialect, no GPU-executed kernel, no tokens.

## Next gate

The serve dialect (chat template + tool-call format for ERNIE 5.5, from the tokenizer_config chat template
and the Base card), then the remaining math moves to kernels: the compressor, rope/norm helpers, VHA, and
the absorbed projections.
