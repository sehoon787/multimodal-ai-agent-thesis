# SHARP on spoken BFCL v3 live: external check (PREREG_SBL v1.1; v1.0 written 2026-11-26)

Status: written before any test-item text is synthesized, decoded or sent to a model. Independent review (momus): v1.0 REJECT (2026-11-26) on one blocking issue, a gold-function leak in the escalation prompt. v1.1 fixes it and applies the three non-blocking notes:
- gold-free records for every SHARP function (sec. 4, gate 2);
- rule order (sec. 1);
- the cl-stage placeholder (sec. 4);
- espeak-ng pinning and OOV logging (sec. 2).

Review of v1.1: OKAY (momus, 2026-11-26 08:52 KST), no blocking issue; the diff against v1.0 contains exactly the stated changes.
Deviations after the review go to `DEVIATIONS_SBL.md` with date and reason.

## 0. Question and claim boundary

SHARP repairs the arguments of a spoken tool call. It runs a gate over the ASR 5-best; when the first call fails a schema, grounding or consensus check, it re-queries the model once. Its development and evaluation data are:
- VoiceAgentBench (SHARP's VAB track);
- Audio2Tool tiers 1-2;
- ServiceNow `BFCL_v3_audio`, the five non-live BFCL v3 categories.

The 2026 BFCL Audio release is not downloadable. Every public spoken tool-calling set is therefore already SHARP data. The earlier attempts are recorded in `../sharp_a2t/README.md`.

This experiment builds a new spoken test set from the BFCL v3 **live** categories, which are user-contributed queries. SHARP never used them. `results/sharp_history_check.md` records the commands and outputs that show this:
- no live category name appears in the SHARP code, results, docs or paper, or in the thesis;
- no live_simple question text equals any string in SHARP's BFCL gold files;
- the few overlaps in the other live categories are excluded by rule (f) below.

Question: does SHARP, frozen as it is, improve whole-call accuracy and reduce false calls on spoken queries it never saw?

Claim boundary:
- All models and all SHARP settings are frozen.
- The speech is synthetic: one open TTS, eight voices, clean, no added noise.
- The items are English and come from the same benchmark family (BFCL), though not from SHARP's items.
- No claim about human speech or other languages is made.

## 1. Data and eligibility

Source: gorilla commit `791f7aca0f174da17edd40d795daad4254970db9` (2025-06-05), files `berkeley-function-call-leaderboard/data/BFCL_v3_live_{simple,multiple,irrelevance}.json` and their `possible_answer` files. Licence Apache-2.0. The facts are in `results/data_card.md`, produced by `bfcl_live/data_card.py`.

Eligibility is decided from the text alone. The rules (a)-(d) are implemented in `bfcl_live/data_card.py`, which is frozen at this version; its sha256 is recorded when the manifests are written. Eligible ids: `results/eligible_{simple,multiple,irrelevance}.json`.
- (a) Exactly one user message, with no system message and no earlier assistant message.
- (b) English. At least 95% of letters are ASCII, and `langdetect` (seeded, `DetectorFactory.seed = 0`) returns `en`.
- (c) Between 3 and 60 words.
- (d) No code-like content: backticks, braces, URLs or JSON.
- (e) live_simple and live_multiple: a possible answer with exactly one gold call.
- (f) Overlap exclusion: the normalized final user text (lowercase, whitespace collapsed) equals no string in SHARP's BFCL gold files (`sharp_slu/results/sources/bfcl/*_gold.json`).

Eligible counts after rules (a)-(e): live_simple 207 of 258; live_multiple 967 of 1,053; live_irrelevance 603 of 882.

Rules (e) and (f) are applied before any draw. `results/eligible_*.json` are regenerated to the (a)-(f) pool, with the (f) exclusions counted, and every sample below is drawn from that pool.

Samples:
- live_simple: every eligible item (primary).
- live_multiple: 500 items. The eligible ids, sorted, are shuffled with `numpy.random.default_rng(20261211).permutation` and the first 500 taken.
- live_irrelevance: 500 items, drawn the same way with seed 20261212.

Manifest: `results/manifest_<category>.jsonl` (item id, text, voice) is written by `bfcl_live/sample.py` before synthesis.

## 2. Speech synthesis

- TTS: Kokoro-82M (`hexgrad/Kokoro-82M`, code and weights Apache-2.0), weights revision `f3ff3571791e39611d31c381e3a41a3af07b4987`, Python packages `kokoro==0.9.4`, `misaki==0.9.4`, `torch==2.15.0`, on the local CPU.
- Voices: eight English voices chosen by a fixed rule from the revision's VOICES.md: for each of American female, American male, British female and British male, the two voices with the best overall grade, ties broken alphabetically. The voices are listed below; their voice-file sha256s are in `results/tts_feasibility.md`, and all eight passed a byte-identical check in two processes. In index order 0-7 they are: `af_heart` (A), `af_bella` (A-), `am_fenrir` (C+), `am_michael` (C+), `bf_emma` (B-), `bf_isabella` (C), `bm_fable` (C), `bm_george` (C). This is group order af, am, bf, bm, and within each group by grade then name; am had a three-way C+ tie, broken alphabetically.
- Voice per item: `numpy.random.default_rng(20261213).integers(0, 8)`, drawn once per item in the order live_simple, live_multiple, live_irrelevance, each in manifest order.
- Text: the final user message verbatim. Kokoro's own text front-end handles numbers and abbreviations.
- Settings: speed 1.0; `torch.manual_seed(0)` before each utterance; 24 kHz, 16-bit, mono wav.
- OOV fallback: misaki falls back to espeak-ng for words it does not know. espeak-ng is installed and its version recorded in the synthesis meta before any test item is synthesized. The number of tokens that took the fallback is logged per item and reported per category.
- Gate T: two separate processes re-synthesize three seeded items per voice (24 items, `default_rng(20261214)`) byte-identically.

## 3. ASR

- openai-whisper `small.en` with SHARP's frozen decode config (`sharp_slu/src/experiments/vab.py` VAB_DECODE_CONFIG): CPU, beam 5, temperature 0, fp16 off, no timestamps, language en, task transcribe, 5-best scored by log_softmax(sum_logprob). The audio is loaded by `whisper.load_audio` (ffmpeg, 16 kHz).
- Output: one SHARP N-best file per utterance (`utt_id, task, path, candidates[{text, logp_asr, avg_logprob, rank}]`), produced locally. The 1-best is rank 1.
- Gate A: 20 utterances drawn with `default_rng(20261215)` are re-decoded byte-identically.
- The 1-best WER against the source text is reported per category, with SHARP's normalizer.

## 4. Records, prompts and conditions

- Records: each item becomes a SHARP BFCL record, built the way SHARP's `prepare_bfcl` builds them. Functions keep their BFCL JSON exactly as given; no type rewriting. The gold is the BFCL possible answer.
- **Gold isolation.** Every SHARP function that runs before scoring (prompt A builder, gate, escalation-prompt builder, M1 guard) receives a copy of the record with `expected_tool_call` and any other gold field removed. Only the scorer reads the gold.
  - Reason: `vab.build_escalation_prompt` shows only the gold function's signature when the record carries a gold call (`vab.py` 982-983), which would tell B the right function on live_multiple.
- Generation: the thesis experiment's path, `vab_colab_batch.generate` in fp16, greedy, `max_new_tokens=128`, `enable_thinking=False` for Qwen3.5. It runs on Colab CUDA through the pmc_sharp_e2e launcher's prompt-generation stage in two passes: pass 1 is A and the oracle; pass 2 is B. That stage's file contract needs ten string `candidate_ids` per row and a boolean `requery_eligible`. SBL rows carry the placeholder `["0","1",...,"9"]`, which is never read, and `requery_eligible: false`, so the stage's turn-2 re-query never runs.
- Conditions:
  - **A**: `vab.build_bfcl_prompt(record, 1-best)`.
  - **SHARP**: SHARP's frozen configuration from `sharp_slu/docs/DEV_FROZEN_CONFIG.json`, by category:

    | Category | Frozen task config | qwen35_08b | llama3b | qwen35_9b |
    |---|---|---|---|---|
    | live_simple, live_multiple | `bfcl_simple` | decline_option on, M1 guard on | decline_option on, M1 guard on | both off |
    | live_irrelevance | `bfcl_irrelevance` | decline_aware on, decline_option off, M1 guard off | decline_aware on, decline_option off, M1 guard off | decline_option on, decline_aware off, M1 guard off |

    - Gate: `vab.should_escalate(vab.parse_tool_call(A), record, five N-best texts, fuzzy=True, decline_aware=<config>)`.
    - Escalation prompt: `vab.build_escalation_prompt(gold-free record, five N-best texts, A's call, decline_option=<config>)`. Its function block therefore lists every offered function.
    - The final call follows `bfcl_stage3._effective_b`: B when the gate escalated and, with the M1 guard on, B passes `vab.m1_accept`; otherwise A.
    - live_multiple applies the `bfcl_simple` configuration, which was selected on single-function items. That transfer is part of what is tested.
  - **Text oracle** (reference only): prompt A with the source text.

## 5. Metrics

- live_simple and live_multiple: **whole-call accuracy**. The final output passes SHARP's port of the official BFCL AST checker (`vab_official.bfcl_ast_check`) against the possible answer. This is the criterion SHARP reports on BFCL.
- live_irrelevance: **false-call rate**. The final output emits a call (`vab_official.bfcl_emits_call`); lower is better.
- Diagnostics:
  - escalation rate and guard rejections;
  - repairs (A wrong, final right) and harms (A right, final wrong);
  - "A right at risk": escalations whose A output was already correct;
  - no-call rate on simple and multiple.
- Cost: calls per item, prompt and completion tokens. Wall-clock is volatile and reported per device only.

## 6. Hypotheses and analysis

- All statistics are computed over items:
  - paired bootstrap: 2,000 draws, seed 0, 95% percentile CI;
  - exact two-sided McNemar on paired binary outcomes.
- Holm-Bonferroni (alpha .05) over the three backbones of H1 only.
- Predictions are written now. They follow SHARP's own held-out results on BFCL simple (whole-call +.03, .00, +.04 for 0.8B, 3B, 9B) and its dev false-call rates on BFCL irrelevance (0.8B .633 to .633, 3B .217 to .217, 9B .483 to .217).

Hypotheses:
- **H1 (primary)**, live_simple, per backbone: accuracy(SHARP) − accuracy(A). Prediction: positive for qwen35_08b and qwen35_9b, near zero for llama3b. With n ≈ 207, a gain smaller than about 4 points may not reach significance. A null is reported as a null.
- **H2 (pre-declared, outside Holm)**, live_irrelevance, per backbone: false-call rate(SHARP) − false-call rate(A). Prediction: a decrease for qwen35_9b; no change for qwen35_08b and llama3b, whose frozen configuration left their dev rate unchanged.
- **H3 (pre-declared, outside Holm)**, live_multiple, per backbone: accuracy(SHARP) − accuracy(A). Prediction: the same sign as H1.

Also reported:
- the ASR gap, accuracy(oracle) − accuracy(A);
- the share of that gap SHARP recovers, descriptive;
- escalation rate per backbone and category, set beside SHARP's dev escalation rate on BFCL simple.

## 7. Gates before the main run

1. Gate T (TTS determinism) and gate A (ASR determinism).
2. Prompt gate: in every pass-1 and pass-2 prompt, the function block equals its record's full functions list; no prompt contains the gold call; and no prompt was built from a record that still carried a gold field. It is written as `gate_prompts_<arm>.json` with pass and prompts_sha256, which the launcher checks.
3. Generation-path equivalence on CUDA per device type: 10 prompts, local runner versus `vab_colab_batch.generate`, byte-identical.
4. Smoke: the first 20 unique prompts per backbone and pass, inspected for format only, before the full run.

## 8. Devices

- TTS and ASR run locally on CPU.
- Generation runs on Colab CUDA, fp16, on L4, G4 or A100. qwen35_9b does not run on T4.
- A resumed run keeps its GPU type.
- The launch lock, guards, keep-alive, start-cell resend and runtime-release procedures of the thesis experiment apply. The HF token never appears in a Colab cell, the bundle, or any log.

## 9. Integrity

- One scoring run of frozen generations. No prompt edits after seeing outputs.
- Every reported number comes from `results/sbl_results.json`, written by the scorer.
- Null results are reported as null.
