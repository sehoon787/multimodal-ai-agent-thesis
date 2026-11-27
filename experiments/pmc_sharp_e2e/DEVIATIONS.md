# Deviations from PREREG.md (v1.2)

## D1 — Llama-3.2-3B generated on Colab CUDA instead of local MPS (2026-11-25, before any Llama output)

- PREREG sec. 3 fixes generation to fp16 on Apple-M1 MPS for both backbones.
- Reason:
  - Under machine saturation, local MPS generation ran at roughly 2.3-25 s per call (Qwen3.5-0.8B), depending on load.
  - The machine rebooted at about 10:07 KST while Llama-3.2-3B (fp16, ~6.4 GB) was loading on MPS. Swap was at ~19 of 20 GB, so memory exhaustion is suspected. That run wrote no rows.
  - The user authorized Colab ("필요하면 colab 활용해도 돼").
- What changes:
  - The llama3b arm is generated on a Colab GPU (CUDA, fp16, greedy, transformers 5.14.1, max_new_tokens 128). An L4 was planned; a **T4** was the GPU actually assigned (see "GPU actually used" below).
  - It uses the same bundle of experiment code, prompts, N-best inputs and SHARP functions, through `colab/launch.sh`.
  - The thesis's own SHARP generations also ran on Colab CUDA via `vab_colab_batch.generate`.
  - Before any arm output, the driver re-runs the PREREG 7.3 equivalence check on CUDA (local runner vs `vab_colab_batch.generate`, 10 prompts, byte-identical required).
- What does not change: Qwen3.5-0.8B stays on MPS (its generation finished before this deviation). Gates, prompts, scoring, sample and analysis plan are unchanged.
- Device exclusivity for the arm (procedural rule, fixed before any llama3b row exists):
  - Once any llama3b row has been produced on Colab, the arm is Colab-only. A lost runtime is resumed on Colab (`--resume-from`), however long the wait for a GPU.
  - If a switch to local MPS is ever made after that, every Colab llama3b row is quarantined first: `gen_colab/llama3b_*/` and anything already copied into `gen/llama3b/`.
  - Any switch is recorded as a new entry D2, with the attempt log. D1 is never deleted.
  - Rows carry no device field, so this rule, the separate `gen_colab/` run directories and their `environment.json` are what keep the arm single-device.
  - Before the Colab rows are installed, `gen/llama3b/` must be empty.
- Allocation as planned: one L4 assign with `--minutes 240`, so that a single assign can finish the arm. This plan was superseded by the browser adoption of a T4 below. GPU assigns have returned HTTP 503 since 18:38 on 2026-11-25 (CPU assign works), so attempts are spaced at least 20 min apart under the account's shared lock.
- GPU actually used (19:36-19:39 KST, before any llama3b row):
  - Every CLI GPU assign (L4, A100, H100) returned HTTP 503, while the CPU assign worked.
  - The Colab web UI, asked for L4, answered "선택한 GPU 유형을 사용할 수 없습니다. 현재 T4에 연결되어 있습니다". The cause is that premium GPUs were unavailable to the account, not an authentication or account block.
  - The llama3b arm therefore runs on a Colab **T4** (16 GB, fp16; no bf16 is used anywhere).
- How the T4 runtime was obtained:
  - The browser runtime was adopted through acl2027's browser bridge, run from a local copy (`/Volumes/Barracuda/pmc_sharp_e2e/ops/colab_safety_copy/`).
  - The copy has exactly two changes (COPY_NOTE.txt): the per-assignment rate bound is 3 CU/h instead of 2, and the accelerator is configurable instead of fixed to L4.
  - Guards: local and remote guards armed, deadline 240 min.
  - Session `pmc-browser-llama3b-20261125-193710`; adoption record in `gen_colab/browser_llama3b_t4_20261125-193710/`.
- Consequence for interpretation:
  - Within-arm 2x2 comparisons are unaffected.
  - Any comparison across arms now differs in device as well as in model.
  - Latency and token-cost figures for llama3b are Colab-T4 wall-clock figures, not M1 figures, and are reported separately.

## Record-keeping notes (no number affected; logged after the final review)

- **PREREG v1.2 timing.** PREREG.md was last edited at 00:33:18 KST on 2026-11-25. The edit added the 1-best convention.
  - The 10 equivalence-check generations (results/gate_generation_equivalence.json, 00:20:29) had already run by then, so "before any generation" in the v1.2 header is imprecise.
  - Those 10 generations used N prompts and R text-oracle prompts, which do not depend on the 1-best convention.
  - The first R prompt-A generation (07:13) came after the edit.
- **Smoke inspection timing.**
  - results/smoke_report.md was written at 07:28:05, and the full qwen35_08b run started at 07:28:44.
  - The orchestrator read the smoke report in that interval (R items in full, N items as a digest). The "07:30" in progress.txt is approximate.
  - Nothing in the smoke outputs led to a change of prompts, gates, code or analysis.
