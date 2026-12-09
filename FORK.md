# azjhf-dev/basalt: loop-transformer (looped adapter) fork

Upstream: https://github.com/jesdga95/basalt (MIT), pinned.

- Pin: upstream main commit `116020ea5` ("qwen4exp: raise video frame metadata cap (#1840)"), the base of upstream PR #1845.
- Not yet on v0.7.2 (`c696074a`, released 2026-12-09). Rebasing onto it conflicts in 14 qwen4exp files; that is stage 2 (see Plan).

## Why this fork exists

Looped (recurrent-depth) Qwen4-35B-A3B: `--loop-adapter PATH` and `--loop-passes N` run the trained core layers 1 to 3 times per token.
Adapter: https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B (`ckpt_best_alesha_v3`, tensor SHA256 `cd1328a223cf9e8b30da5f44c8b051d909de5a1e7e6abf6f1cc3fb963c968494`).
Reported eval (sliderforthewin v2.2): accuracy tied with the base, about 46 to 49 percent fewer thinking tokens. Decode cost per extra pass is roughly 34 to 44 percent at T=3 (ninfer-all PR #634 numbers).

## What is reused, not rewritten

The single commit on top of the pin is a squashed import (the GitHub token here is repo-scope only and cannot push workflow files, so `.github/workflows` is omitted) of the 17 commits of upstream PR #1845 (https://github.com/jesdga95/basalt/pull/1845) by boernerpascal, head `boernerpascal/basalt@33088c5bd549a777c13e2b4aa4857ec578672e8f`, per-commit authorship is in the commit message and in the PR above. It is open, labelled `rebase-needed`, and not merged upstream. Earlier work: #1203 (Flash-Next loop, closed unmerged), #1439 (replaced by #1845).
Shared code lives in `src/model/loop/` and `include/basalt/model/loop/`. Qwen4 hooks are in `src/models/qwen4exp/`.

## Plan

1. Pin and publish #1845 as-is on a clean base (this branch). Done when this file exists.
2. Merge onto v0.7.2: resolve the 14 conflicted qwen4exp files, keep greedy identity with no adapter and one pass.
3. Build and run the tests on a CUDA 13 / sm_120 box: `loop_kernels_parity`, `loop_schedule_test`, `loop_checkpoint_test`, `qwen4exp_loop_session_test`, `dec_commit_parity_loop`, then `tools/greedy_identity.py` and `tools/batch_identity.py`.
4. Measure on the 5090 (and 5060 Ti): decode and prefill at T=1/2/3, tokens-to-answer on reasoning prompts, adapter vs base.
5. Upstream watch: check #1845 and v0.7.x releases about every 2 days. If the author rebases or upstream merges, drop our conflict work and lift the pointers.

Status: nothing in this fork has been built or run by us.
