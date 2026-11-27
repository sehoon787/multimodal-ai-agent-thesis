# PMC x SHARP closed-loop (2-turn) agent — pre-registration (PREREG_CL v1.2; v1.0 written 2026-11-25)

Status: written before any turn-2 generation and before any turn-2 prompt is run. Independent
review (momus): OKAY on v1.0 at 2026-11-25 23:49 KST, no blocking issue.
v1.1 (2026-11-25 23:49 KST, still before any generation): the three non-blocking review notes applied (H4' labeled
as a stratum, a type-literal parse diagnostic for H2', 9B config citation in ADDENDUM_9B.md); the
NONE rule made word-bounded; gate 2 worded to check the tool output (the request line carries the
transcript by design); the turn-2 strings frozen to `e2e/turn2.py` (sha256 prefix 90550ea369ec0111).
v1.2 (2026-11-26 00:46 KST, before any turn-2 generation): smoke defined as the first 20 unique
prompts; the small backbones may run on any of T4/L4/G4/A100; a resumed run keeps its GPU type;
G4 allowed for 9B (ADDENDUM_9B.md). Deviations after the review go to `DEVIATIONS.md` with date and
reason.
Companion documents: `PREREG.md` v1.2 (turn 1, unchanged) and `ADDENDUM_9B.md` (9B arm).

## 0. Question and claim boundary

When the agent sees its retrieval results and must issue a follow-up tool call, do PMC (index
build) and SHARP (turn-1 argument repair, plus a turn-2 membership gate) change the accuracy of
that follow-up call? If PMC changes it, is the change carried by the evidence pool (gold image in
the top-10) or also by selection given the pool?

Claim boundary. Every LLM here is frozen, so this experiment cannot show that a model's reasoning
ability changes, and no report may say so. The strongest admissible claim is about grounded
selection accuracy: whether the same LLM selects the requested image more often when its retrieval
evidence or its turn-1 argument is better. Scope: the pairing, ASR and indexes of PREREG v1.2
sec. 0, one captioner (sec. 3.1), three backbones (`qwen35_08b`, `llama3b`, `qwen35_9b`), one run.

## 1. Pipeline

```
turn 1 (frozen generations: PREREG v1.2 runs, ADDENDUM_9B run) -> final call of condition A or B
  -> frozen top-100 ranking of that call's query (vanilla@norerank | pmc_primary@norerank)
  -> tool output = top-10 as text (sec. 3) -> turn-2 prompt (sec. 4) -> turn-2 output
  -> [condition B only: membership gate -> at most one re-query] -> final turn-2 action
```
An item whose final turn-1 call is not an executed `search_images` call has no turn 2 and scores
0 on Select@10.

## 2. Data and backbones

- R set: the 1,000 items of `results/manifest_R.jsonl` (PREREG v1.2 sec. 2), unchanged.
- N set: not part of the primary analysis (diagnostic only, sec. 6).
- Backbones: `qwen35_08b`, `llama3b` (turn 1 frozen) and `qwen35_9b` (turn 1 per `ADDENDUM_9B.md`).

## 3. Tool output shown in turn 2

- The cell's frozen top-10 in rank order, as a JSON list of objects `{"image_id": <COCO image id
  as a decimal string>, "description": <captioner description>}`. No similarity score, no rank
  field, no index name.

### 3.1 Captioner (fixed now)

- Model `Salesforce/blip-image-captioning-large` (Hugging Face; the resolved revision is recorded
  in `results/cl/descriptions_meta.json` at download).
- Unconditional captioning (no text prompt), greedy (`num_beams=1`, `do_sample=False`),
  `max_new_tokens=30`, processor defaults, images = the 5,000 MSCOCO val2014 files of the
  Karpathy test split loaded as RGB. Run once, locally; one description per image, used for gold
  and non-gold images alike.
- Why: showing the gold image's spoken caption turns selection into string matching, and the
  gold image's other human captions are paraphrases from the same annotation process (kept as
  sensitivity C4).
- Gates: (a) determinism — 20 images drawn with `numpy.random.default_rng(20261126)` re-captioned
  byte-identically; (b) leakage audit — no R item's description equals its spoken caption under
  `vab.norm`, and the mean token overlap with the spoken caption is reported for gold versus
  non-gold candidates.

## 4. Turn-2 prompt, actions and conditions

- One user turn through the chat template, same generation path as PREREG v1.2 (fp16, greedy,
  `max_new_tokens=128`, `enable_thinking=False` for Qwen3.5). The prompt holds: the BFCL-style
  system text used in turn 1; the function JSON of the single tool `select_image(image_id:
  string)`, described as "Show the user the image from the search results that matches their
  request."; the user's request exactly as given in turn 1 (1-best transcript with carrier); the
  turn-1 call as issued (function name and query string); the tool output (sec. 3); and the
  instruction to call `select_image` with the `image_id` of the result that best matches the
  request, or to respond with `NONE` if no result matches.
- Parsing (`vab.parse_tool_call` on the raw output):
  - SELECT(id): parses to `select_image` with a string `image_id` that, after `strip()`, is one of
    the 10 listed ids;
  - NONE: no call parses and the stripped output matches `NONE\b` case-insensitively ("None."
    and "none of these" count, "nonexistent" does not);
  - INVALID: anything else (unparseable, another function, an id not in the list).
- Exact strings: the system-text fill, the `Previous tool call:` and `Tool output:` lines, the
  instruction and the re-query notice are those of `e2e/turn2.py` (sha256 prefix 90550ea369ec0111), frozen
  from v1.1 on.
- Condition A: the turn-2 output is final.
- Condition B: turn 1 = the arm's turn-1 PRIMARY SHARP configuration (`qwen35_08b`, `llama3b`:
  A2 + A1; `qwen35_9b`: A2 + plain gate, per `ADDENDUM_9B.md`). Turn 2 adds a membership gate:
  if the outcome is INVALID, one re-query repeats the turn-2 prompt, shows the previous output,
  and states that `image_id` must be one of the listed ids or the answer must be `NONE`; the
  re-query output is final and parsed the same way.
- Why only membership: SHARP's grounding and consensus gates test spoken values; `image_id` is
  never spoken, so only the schema-legality check carries over to turn 2. SHARP reaches turn 2
  otherwise only through the turn-1 query.

## 5. Metrics (R set, per backbone and cell)

Cells: (Van,A), (PMC,A), (Van,B), (PMC,B); Van = `vanilla@norerank`, PMC = `pmc_primary@norerank`
(PREREG v1.2 sec. 4).
- Select@10 (PRIMARY): the final turn-2 action is SELECT(gold image id).
- Pool term: gold in the cell's top-10 (= E2E@10 of PREREG v1.2).
- Conditional selection: Select@10 among items whose gold is in the cell's top-10.
  Identity reported per cell: Select@10 = pool term x conditional selection.
- Correct decline: NONE among items whose gold is not in the top-10. False decline: NONE among
  items whose gold is in the top-10.
- Final INVALID rate; in B, re-query rate and re-query outcomes.
- Rank-1 baseline (no LLM): gold at rank 1 (= E2E@1). LLM gain = Select@10 - E2E@1.
- Cost: turn-2 LLM calls per item, prompt and completion tokens (volatile wall-clock reported
  per device only).

## 6. Hypotheses and analysis (per backbone)

Paired bootstrap over items (2,000 draws, seed 0, percentile 95% CI, same index matrix as the
v1.2 scorer); exact two-sided McNemar on paired binary outcomes; Holm-Bonferroni (alpha .05) over
{H1'_A, H2'_Van, H4'} per backbone. Predictions are written now.
- H1' PMC effect on Select@10, agent A: (PMC,A) - (Van,A). Prediction: positive, roughly the
  pool-term gain times the conditional selection rate.
- H2' SHARP effect on Select@10, Vanilla: (Van,B) - (Van,A). Prediction: no significant effect
  (turn-1 SHARP had no E2E@10 effect and the membership gate should fire rarely); a small positive
  value is possible on `qwen35_08b`.
- H3' interaction, CI only: (PMC,B) - (PMC,A) - (Van,B) + (Van,A). A CI containing 0 is reported
  as "no interaction detected", never as proof of additivity.
- H4' selection given evidence, agent A: over items whose gold is in the top-10 under BOTH
  indexes, Select(PMC,A) - Select(Van,A), paired. Prediction: no significant difference (PMC
  changes the pool, not the selection). H4' estimates the effect within the stratum of items whose
  gold is retrieved under both indexes; that stratum depends on the treatment and the gold's list
  position still differs between indexes, so it is reported under that label, and C1
  (position-controlled) and C2 (all items, gold forced into the pool) are reported beside it as the
  all-item selection-given-evidence results.
- Reported outside the Holm family: H1' agent-B row; H2' PMC row; combined (PMC,B) - (Van,A);
  the LLM-gain difference [Select@10 - E2E@1](PMC,A) - [Select@10 - E2E@1](Van,A) with its CI.
- Diagnostic for H2' (no test): the share of condition-A INVALID outcomes that name select_image
  with an id that is in the list but given as an integer literal or positionally, so that a
  non-null H2' can be split into this type-literal repair and other repairs.
- Diagnostic (no test): on the N set, items whose turn-1 call was a false `search_images` call
  are given turn 2 in condition A for both indexes; the share answering NONE is reported.

## 7. Pre-declared controls and sensitivities (outside the Holm family)

- C1 shuffled order: agent A, both indexes. One permutation of the ten list positions is drawn
  per item with `numpy.random.default_rng(20261126)`, sequentially in the item order of
  `manifest_R.jsonl`, and applied to that item's top-10 under both indexes. Report Select@10,
  conditional selection, and the share of selections at list position 1, primary versus shuffled.
- C2 oracle pool: agent A, both indexes. One position in [0, 10) is drawn per item with
  `numpy.random.default_rng(20261127)`, sequentially in manifest order (drawn for every item,
  used or not). Where the gold is absent from a cell's top-10, the gold replaces the entry at that
  position; where it is present, the primary prompt is reused. Report Select@10 under C2 for Van
  versus PMC (paired): a second selection-given-evidence test over all items.
- C3 random-direction index (retrieval only, no LLM): same build as PMC with `g` replaced by a
  random direction of the same norm (`numpy.random.default_rng(42)`); report E2E@1, E2E@10 and ANN
  fidelity for the agent-A queries. Tests whether any database shift helps.
- C4 human-caption descriptions (`llama3b`, agent A, both indexes): each image's description is
  its first Karpathy caption (by `sentid`) that is not the spoken caption of the item.
- For `qwen35_9b`, turn-1 B with A2 + A1 is scored as a sensitivity (ADDENDUM_9B.md).

## 8. Gates before the main run

1. Captioner determinism and leakage audit (sec. 3.1).
2. Prompt checks: every candidate list equals the frozen top-10 of its cell (or its declared
   variant), and no candidate description equals or contains (under `vab.norm`) the spoken gold
   caption. The request line necessarily carries the 1-best transcript, so the leak checked is the
   tool output.
3. Generation-path equivalence on CUDA per device type: 10 turn-2 prompts, the local runner
   versus `vab_colab_batch.generate`, byte-identical.
4. Smoke: the first 20 unique turn-2 prompts per backbone and their re-queries, inspected for
   format only (no metric computed) before the full run.

## 9. Devices

Turn-2 generations run on Colab CUDA in fp16: T4, L4, G4 or A100 for `qwen35_08b` and `llama3b`
(whichever is assigned first; the CLI path cannot allocate a T4), L4, A100 or G4
(RTX PRO 6000, 96 GB; added before any generation, see ADDENDUM_9B.md) for `qwen35_9b`; no
quantization. A cl run resumed after a lost runtime must use the same GPU type; otherwise that arm's
turn-2 stage restarts from empty. Turn-1 generations are frozen inputs (`qwen35_08b`: Apple M1 MPS;
`llama3b`: Colab T4; `qwen35_9b`: per `ADDENDUM_9B.md`). The launch lock, guards, keep-alive,
resume-skip and runtime-release procedures used for the v1.2 runs apply.

## 10. Integrity

One scoring run of the frozen generations; no prompt edits after seeing turn-2 outputs (smoke
inspection is format-only); every reported number comes from `results/cl/cl_results.json`
written by the scorer; null results are reported as null.
