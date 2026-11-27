# Addendum to PREREG v1.2 — Qwen3.5-9B arm (2026-11-25)

Status: written before any `qwen35_9b` output exists. Independent review (momus): OKAY at 2026-11-25 23:49 KST,
no blocking issue; its note on the config citation is applied below.
Device list extended at 2026-11-26 00:20 KST, still before any 9B output: a Colab G4 (RTX PRO 6000, 96 GB) is
allowed besides L4 and A100, because premium stock is intermittent and G4 has opened most often
(acl2027 report). fp16 throughout; the GPU actually used is recorded in environment.json.

## Why and when

The user asked for a larger backbone. This arm was added after the `qwen35_08b` and `llama3b`
results had been seen, so it is an extension of the PREREG v1.2 scope (sec. 0 excluded
Qwen3.5-9B), not part of the original pre-registration. It is reported as such.

## What is added

- Arm `qwen35_9b` = `Qwen/Qwen3.5-9B`, a thesis chapter-4 backbone, with `enable_thinking=False`
  as in the thesis. fp16, greedy, `max_new_tokens=128`, generated on a Colab L4, A100 or G4 through
  `colab/launch.sh` with the same bundle. No quantization; no T4 (it cannot hold fp16 9B).
- PRIMARY for `qwen35_9b` = A2 prompt + plain gate (A1 off). This is the thesis's adopted no-call
  configuration for 9B: `icassp2027/current/sharp_slu/docs/DEV_FROZEN_CONFIG.json`,
  `bfcl_irrelevance.qwen35_9b` (decline_option true, decline_aware false, m1_guard false), the
  dev-re-derived confirmation of `DEV_FREEZE_LIST.md` D4 (which that list flags as post hoc). It
  keeps the PREREG v1.2 rule that PRIMARY is the thesis's adopted configuration for the backbone.
- Sensitivities for this arm, all scored from the same generations (B is generated for the
  plain-gate escalation set, as in v1.2): A2 + A1 (in place of S1, which equals PRIMARY here) and
  S2 = PRIMARY + M1 guard.

- Implementation: add the `qwen35_9b` key (repo `Qwen/Qwen3.5-9B`) to the arm maps in
  `e2e/config.py` and `colab/driver.py`; SHARP's `vab_colab_batch.MODELS` already lists it with
  thinking off.

## What does not change

Data (R 1,000, N 239), prompts, tools, retrieval and indexes, metrics, hypotheses H1-H4 and their
predictions (H2: small or null gain), statistics and the Holm family, reference rows, gates
(the generation-path equivalence check runs on CUDA for `qwen35_9b`; smoke before the full run),
and integrity rules.

## Device rule

The arm is Colab-only from its first row (the DEVIATIONS D1 device-exclusivity rule). A lost
runtime resumes on Colab with `--resume-from`. Cross-arm comparisons differ in device as well as
model, and this arm's latency is reported for its own device only.
