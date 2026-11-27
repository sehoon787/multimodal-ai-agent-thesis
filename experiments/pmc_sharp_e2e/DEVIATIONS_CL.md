# Deviations from PREREG_CL.md (v1.2)

PREREG_CL.md names `DEVIATIONS.md` as the log for its deviations. They are kept in this separate file instead, because the turn-1 report lists every `## ` heading of `DEVIATIONS.md` as a deviation from PREREG.md v1.2. Keeping them apart keeps that report scoped to the turn-1 protocol. The file was moved at 2026-11-26 02:17 KST, before any turn-2 generation; the text is unchanged.

## CL-D1 — Gate 2 enforced by exclusion: one R item leaves every turn-2 analysis (2026-11-26 02:12 KST, before any turn-2 generation)

- PREREG_CL sec. 8 gate 2 requires that no candidate description equals or contains (`vab.norm`) the spoken gold caption.
  - The first prompt build (02:02-02:06 KST) failed it, with 3 / 5 / 3 violations for qwen35_08b / llama3b / qwen35_9b.
  - The candidate lists themselves had 0 violations.
  - Reports: `results/cl/_pre_gate2_backup/gate_prompts_<arm>.json`.
- Cause: item `r495183_518499` has the spoken caption "a woman riding a bike down the street".
  - The frozen captioner describes its gold image as "there is a woman riding a bike down the street", which contains the spoken caption.
  - A full scan over the 1,000 R items and all 5,000 images found no other gold image whose description equals or contains its item's spoken caption.
  - The same scan found no non-gold description that equals or contains any spoken caption.
- What changes:
  - Rule: an R item is excluded from every turn-2 analysis of every backbone (the four cells, C1, C2 and C4) if its gold-image description equals or contains its spoken caption (`vab.norm`). The rule selects {`r495183_518499`}.
  - Descriptions are not edited, so the captioner output and `e2e/turn2.py` stay frozen.
  - The prompt builder drops the excluded rows after all seeded draws. C1 permutations and C2 positions are still drawn for all 1,000 items in manifest order. Gate 2 is then re-run on the remaining prompts.
  - The excluded sets and the scan are recorded in `results/cl/gate2_exclusions.json`.
- Consequences:
  - The turn-2 analyses use 999 R items.
  - Every PREREG v1.2 quantity used in them is recomputed on the same 999 items. These are the pool term (= E2E@10), the rank-1 baseline (= E2E@1) and therefore the LLM gain. Each can differ from the 1,000-item turn-1 value by that one item.
  - The smoke set (first 20 unique prompts per backbone, sec. 8 gate 4) is taken after the exclusion.
  - The rule depends only on the item (its gold image and spoken caption), not on backbone, index or condition, so pairing, the Holm family and the H4' stratum are unchanged.

## CL-D2 — C4 (human captions, llama3b): six more items leave C4 only (2026-11-26 02:12 KST, before any turn-2 generation)

- Cause: the C4 rule (sec. 7) takes the first Karpathy caption by sentid that is not the item's spoken caption, and it is implemented by sentence identity.
  - MSCOCO repeats some captions across images, so another image's first caption can be textually identical to the spoken caption.
  - Example: image 440871's first caption "A man flying through the air while riding a snowboard." equals the spoken caption of `r41077_549891` (image 41077).
  - In the first llama3b build this put the spoken caption, attached to a wrong image, into 2 C4 prompts.
- What changes:
  - Rule: an R item is excluded from C4 (both indexes) if the C4 rule yields, for any of the 5,000 images, a description that equals or contains its spoken caption (`vab.norm`). The rule is set per item and does not depend on which candidates an index surfaces.
  - The scan finds 8 such (item, image) pairs over 6 items:
    - `r41077_549891` (3 images)
    - `r337139_557172`
    - `r366630_345242`
    - `r441453_649864` (its own gold image)
    - `r453622_223029`
    - `r575389_517773`
  - The exclusion is recorded in `results/cl/gate2_exclusions.json`.
  - C4 runs on the 993 items left after CL-D1 and CL-D2.
- Consequence: C4 is a sensitivity outside the Holm family, and it stays paired between the two indexes.

Review: momus returned OKAY on CL-D1 and CL-D2 (2026-11-26 02:07 KST, no blocking issue). Its two notes are applied above: the C4 rule is set at item level, and the v1.2 references are recomputed on the same items, with the smoke set taken after exclusion.

## Record-keeping note (no prompt affected)

- The prompt builder selected the qwen35_9b condition-B call through the configuration name S1.
- After the per-arm gate naming (`e2e/policy.py` `gate_of_config`; qwen35_9b PRIMARY = plain gate), S1 denotes the A1 gate for that arm.
- The builder now selects PRIMARY (A2 + plain gate), as PREREG_CL sec. 4 states.
- On the R set the two configurations give the same final turn-1 call for all 1,000 items, so no 9B prompt changes.

## Scorer notes before the scoring run (2026-11-26 04:35 KST; no turn-2 result scored yet)

Both points were found by the independent verifier's protocol audit and fixed in `e2e/score_cl.py` before its single official run.

- **H2' type-literal diagnostic (sec. 6).**
  - Sec. 6 counts in-list ids given "as an integer literal or positionally".
  - The first scorer version counted integer literals only, so a positional string id such as `select_image("1448")` was missed.
  - It now follows the sec. 6 wording.
- **Correct decline (sec. 5).**
  - Read as: NONE among the items that were shown a list without the gold.
  - Items with no turn 2 saw no list, because their final turn-1 call was not an executed search. They are outside this denominator, as they already are for the INVALID rate.
  - They still count in Select@10 and the pool term (sec. 1).

## CL-D3: Control C3 computed after the first scoring run, and turn-2 wall-clock added (2026-11-26 06:15 KST)

- **What happened.**
  - The first scorer version left out the pre-registered control C3 (sec. 7: random-direction index, retrieval only, no LLM). The 05:55 scoring run therefore had no C3.
  - The architect review found the omission.
  - C3 uses no turn-2 output, so computing it now changes nothing already scored.
- **C3, computed exactly as sec. 7 fixes it:**
  - Direction: a draw `numpy.random.default_rng(42).standard_normal(512)`, normalized to unit length, then scaled to the norm of the pmc_primary gap (0.8242509365, `results/indexes_meta.json`). Sec. 7 leaves the draw implicit; it is fixed here.
  - Database: `normalize(DB + alpha * direction)` with alpha = 1.
  - Build: the same IVF build as the other indexes (nlist 71, seed 42), as a separate index file. The three existing indexes and the turn-1 rankings are not touched.
  - Reported in `cl_results.json`, under `arms.<arm>.controls.C3`, on the same 999 items:
    - E2E@1 and E2E@10 at norerank for each backbone's agent-A queries. An item with no executed call scores 0, as in the pool term.
    - ANN fidelity: the mean over executed items of |index top-100 ∩ exact top-100| / 100, PREREG v1.2's metric.
    - The vanilla and pmc_primary values for the same items, shown beside them.
  - Descriptive only, outside the Holm family.
- **Cost block.**
  - Sec. 5 asks for volatile wall-clock per device. The cost block now adds the GPU name, the per-call wall-clock (mean and median of the rows' `sec`), and the count of outputs that hit the 128-token cap.
  - No pre-registered number depends on these figures.
- **Second scoring run.**
  - `score_cl` runs once more to add these blocks.
  - Every value of the 05:55 run must stay identical, apart from `generated_at`, provenance, code hashes and the added keys. The diff is recorded in progress.

### CL-D3 outcome (recorded 2026-11-26 17:49 KST, after the run)

The second scoring run at 06:19 KST changed nothing that was already there. Against the 05:55 output:
- 0 values were removed.
- 3 values changed: `generated_at` and the code hashes of `score_cl.py` and `report_cl.py`.
- 133 values were added: `controls.C3`, `cost_run` and their provenance inputs.

The independent recompute (`results/cl/_independent/compare.md`) then reproduced all 2,130 compared values. Two `ann_fidelity` leaves agree to 1e-16 (floating-point rounding).

A re-run on the final code differs from the 06:19 file (sha 75824130) only in `generated_at`.
