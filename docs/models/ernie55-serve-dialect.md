# ERNIE 5.5 Flash Preview: serve dialect (chat template + tool-call format)

Iteration 9, 2026-12-01. The serving dialect is in: prompts render through ERNIE's own encoder and replies
parse into reasoning, content and invoke/parameter tool calls - the Python side of serving, matching the
`ernie55` adapter's declarations on the C++ side.

## What landed

- `serve/models/ernie55_encoding.py` - the reference renderer, vendored unmodified from the model repo's
  `encoding_ernie.py` (Apache-2.0, Baidu; license in THIRD_PARTY_LICENSES). The Preview's tokenizer_config
  ships no chat template; this file **is** the dialect spec (m200k v2p1 / chatv2p3), as
  `deepseek41_encoding.py` is for DeepSeek.
- `serve/models/ernie55.py` - the dialect:
  - `ErnieTemplate`: renders messages with the encoder. `reasoning_effort` maps the server's levels onto
    the encoder's low/medium/high ("high" and "max" are its "high"; a numeric effort is refused - the
    encoder has no scale). `enable_thinking: false` drops the `reasoning_effort=` line and renders the
    empty `<ernie:think></ernie:think>` prefix. `preserve_thinking: false` strips historical thinking.
  - `ErnieParser`: incremental reply parser in the shape of `DeepseekParser` - reasoning to
    `</ernie:think>`, content, then `<ernie:tool_call>` blocks of `<invoke name="N">` elements.
  - `Ernie55` registered in `dialect_for("ernie55")`: stop texts `<|ernie:im_end|>` and `<|ERNIE_MASK|>`
    (the two eos ids, per the reference parser), image placeholder `<|image@placeholder|>`.
- `src/models/ernie55/adapter.cpp` - the C++ declarations that were stubbed "until the dialect lands":
  `tool_form()` (call/invoke/parameter for the tool grammar), `pretokenizer()` (wired to `pretok_ernie5`),
  `token_names()` (eos, turn, image/video pads, `assistant`).
- `serve/tests/test_ernie55_dialect.py` - 24 tests: golden renders against literals produced by the
  reference encoder (system/tools/effort/history), the parser (schema-typed arguments, parallel calls,
  splits at every offset, truncation), and the dialect registration.

## The wire format, for reference

A prompt is `<|ERNIE_MASK|><|ernie:im_start|>system` with `<ernie:system_setting>` (system message),
`<ernie:global_setting>` (`reasoning_effort=low|medium|high`, `parallel_tool_calls=True` when tools) and
`<ernie:tool_list>` (JSON, sorted keys), closed by `<|ernie:im_end|>`; then turns; then
`<|ernie:im_start|>assistant\n<ernie:think>`. A reply is reasoning, `</ernie:think>`, content, optionally
`<ernie:tool_call>\n<invoke name="N"><parameter name="P">value</parameter></invoke>\n</ernie:tool_call>`,
ended by `<|ernie:im_end|>`.

**Parameter values carry no type marker.** The reference parser resolves them against the tool's schema and
refuses what the schema does not pick (`argument_mode="schema"`). Serving cannot fail a stream that way, so
`ErnieParser` resolves each value against the schema and keeps the raw string when the schema fits both
readings or neither - exactly the reference parser's `argument_mode="raw"` fallback. Unknown tools (not in
the request) also keep raw strings.

## Deviations from the reference, deliberately

- The shared frontend rewrites system messages after the first into user messages
  (`_late_system_to_user`) before any dialect sees them; the reference template renders them as
  `<|ernie:im_start|>system`. An edge case (mid-conversation system turns), inherited by every dialect.
- Streaming tool arguments are emitted one JSON fragment per parameter at its close, not per token: the
  value's type is only decidable at `</parameter>`.

## Test status

- `python3 -m unittest serve.tests.test_ernie55_dialect` - 24 tests, pass.
- `python3 -m unittest serve.tests.test_deepseek41_dialect` - still green (the shared parser skeleton is
  untouched).
- The vendored encoder is byte-identical to the model repo's `encoding_ernie.py` apart from the provenance
  header; golden renders in the test were generated from that original.
- C++ adapter compiles (`g++ -std=c++17 -fsyntax-only`); it still cannot load a pack (the runtime is the
  kernel work), so the new declarations are exercised only through unit coverage once serving exists.
- End-to-end serving is not testable here (no GPU, no converted full pack): first real-prompt run is on
  Ash's box after the runtime lands.
