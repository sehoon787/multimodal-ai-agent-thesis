# Deviations from PREREG_SBL.md (v1.1)

## Clarifications before any test item is processed (2026-11-26 09:00 KST)

These clarify the wording of v1.1 for implementation. None of them changes a rule, a sample, a condition, a metric or a hypothesis. They were written before any test-item text was synthesized, decoded or sent to a model.

- **"The 1-best is rank 1"** (sec. 3) means the top-ranked candidate. SHARP's N-best files number candidates from 0, so the 1-best is the candidate with `rank` 0. The files keep SHARP's format unchanged, including its extra `raw_score` and `token_spans` fields, because SHARP's gate reads them.
- **"SHARP's normalizer" for WER** (sec. 3): SHARP has no WER function. WER is computed as a word-level edit distance after `vab.norm`. Numerals are not expanded, so "22" against "twenty two" counts as errors. WER is descriptive only and enters no test.
- **Manifest schema** (sec. 1): `results/manifest_<category>.jsonl` rows are `{id, category, text, voice_index, voice}`. `voice_index` is the 0-7 index of sec. 2 and `voice` is its name.
- **Gate draws** (secs 2-3): "the union of manifests" is the concatenation live_simple, live_multiple, live_irrelevance, each in manifest order.
  - Gate T draws three items per voice, in voice-index order, from one `default_rng(20261214)` using `choice` without replacement.
  - Gate A draws 20 items from the union with `default_rng(20261215)` the same way.
- **Weights pinning** (sec. 2): kokoro's `KPipeline` takes no revision argument. The pinned snapshot `f3ff3571...` is therefore required locally, and synthesis runs with `HF_HUB_OFFLINE=1`. The spaCy `en_core_web_sm` version used by kokoro's text front-end is recorded in the synthesis meta beside the kokoro, misaki, torch and espeak-ng versions.

## Implementation findings before any test item is processed (2026-11-26 09:06 KST)

- **espeak-ng source.** misaki's bundled espeak-ng data (`espeakng_loader`) lacks `phontab`, so its fallback never initialised, and kokoro silently dropped words outside misaki's lexicon.
  - Synthesis now uses Homebrew espeak-ng 1.52.0 for the fallback that sec. 2 requires. It stops with an error if the fallback is inactive.
  - The version, library path and data path go into the synthesis meta.
  - Side effect: `brew install` ran Homebrew's automatic cleanup, which removed outdated kegs of protobuf (33.2), tcl-tk (9.0.3) and unbound (1.24.2).
- **Seed placement.** In one process, the first synthesis of a text differed from later ones, because the first g2p pass moved the torch random stream.
  - "`torch.manual_seed(0)` before each utterance" is now done after g2p and right before the acoustic model.
  - Output no longer depends on order or process (checked in several orders and fresh processes).
  - Gate T also compares its two processes against the wavs the main run wrote.

## Builder decisions before any prompt is built (2026-11-26 09:12 KST)

- **Gate 2, "no gold call".** SHARP's B prompt quotes A's own call by design, and when A was right that call equals the gold. Gate 2 therefore checks for the gold call everywhere except A's quoted call line, and pins the function block by its own check.
- **Gold-free copy.** It also drops `query` (the source text). SHARP's prompt, gate and guard functions never read it, and the outputs were identical with and without it in tests.
- **Manifest order.**
  - live_simple: ids sorted.
  - live_multiple and live_irrelevance: the order of their seeded permutation.
  - Voice assignment follows this order (sec. 2).
- **Pass 2 scope.**
  - B is generated only for items the configured gate escalates.
  - SHARP's own runs generated B for the larger plain-gate set, but `bfcl_stage3._effective_b` never uses B outside the configured set. Final calls are therefore identical, with fewer GPU calls.
- **live_simple B-prompt format (refinement of sec. 4 "Gold isolation").**
  - With a fully gold-free record, `vab.build_escalation_prompt` renders a one-element function list instead of the bare signature SHARP showed in its own BFCL simple runs. That would change SHARP's frozen B prompt on the primary category.
  - For live_simple only, the record passed to the escalation-prompt builder therefore carries a synthetic call that names the single *offered* function, taken from `record["functions"]` and never from the gold, with no arguments. SHARP then renders the same bare signature as in its own runs.
  - No information is added, because the function is the only one offered.
  - live_multiple keeps the full gold-free list, so the leak fix stands.
  - live_irrelevance keeps the list. This matches SHARP's own irrelevance B prompts, which had no gold.
  - Gate and guard always run on the plain gold-free record.
  - Fidelity check: replaying SHARP's 296 BFCL simple escalation prompts must match byte for byte.
  - momus OKAY (2026-11-26 09:22 KST), on one condition: the build asserts that every live_simple record offers exactly one function, and fails otherwise.

## Scorer interpretations before any output exists (2026-11-26 09:42 KST)

- **"No call"** (sec. 5 diagnostics) means that no call parses from the final output, by SHARP's own convention (`bfcl_stage3` / `vab_official`).
- **The ASR gap and the recovered share** (sec. 6) are computed for live_simple and live_multiple only. Sec. 6 states them in accuracy terms, and live_irrelevance has no accuracy.

## Record-keeping: smoke inspection timing (2026-11-26 11:10 KST)

- Gate 4 asks for the smoke outputs to be inspected for format before the full run.
- The launcher's automated smoke validation did run before its automatic GO: llama3b pass 1, 11:09:12, 20 rows, 0 empty outputs. Its action summary uses the turn-2 `select_image` parser, so every SBL output reads "INVALID" there, which says nothing about SBL's format.
- The manual check that the outputs are BFCL call strings, such as `[get_current_weather(location='Yosemite National Park, CA', unit='celsius')]`, came about one minute after GO.
- Nothing was changed. For the remaining arms and passes, the format check is the same automated row and empty-output validation plus a manual look at the smoke file, recorded in progress.

## Clarifications before the scoring run (2026-11-26 16:01 KST; no SBL number scored yet)

- **Escalation comparator** (sec. 6, descriptive only). Each category's escalation rate is set beside SHARP's development escalation rate for the task and frozen configuration it uses:
  - live_simple and live_multiple: BFCL simple;
  - live_irrelevance: BFCL irrelevance.
  The sec. 6 wording "on BFCL simple" was written with the primary category in mind.
- **Bootstrap.** Items are taken in sorted-id order. The resampling index matrix is `numpy.random.default_rng(0).integers(0, n, size=(2000, n))`, shared by every comparison on the same n items, with a 2.5/97.5 percentile interval. This is the convention of the thesis experiments (`bfcl_live/stats.py`, copied from pmc_sharp_e2e).
- **Observation, no change.** Two pairs of BFCL items have identical text and functions in two categories but opposite gold:
  - `live_simple_29-7-2` = `live_irrelevance_118-7-8`;
  - `live_multiple_262-125-1` = `live_irrelevance_565-173-0`.
  Each pair shares one A and one ORACLE generation, so at most one item per pair can be right under A or ORACLE. Both items stay in the analysis, as sampled (no pre-registered exclusion applies). The report states the pairs.
