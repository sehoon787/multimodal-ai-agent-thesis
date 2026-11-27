# Harm/Fix Mechanism Analysis (2026-07-30)

User-ordered analysis, entirely offline (zero GPU calls), from cached completions and
transcripts only. Every break/fix instance across six harmed/not-significant (ns) cases and
twelve improved cases was reclassified into mechanistic categories by re-parsing and re-scoring
the raw cached model outputs. Reproduce with `scripts/_analysis_harm_fix.py` and
`scripts/_analysis_mini_tests.py` (scratch scripts, not part of the staging pipeline, kept for
audit).

## Part 1(a) — Harmed / not-significant cases

| case | fix/break (net) | break categories | fix categories |
|---|---|---|---|
| llama3b BFCL simple (V1→A2) | 6/11 (−5, −0.0125 ns) | value_replaced_correct→wrong: 5; format_corruption (B unparseable): 6 | unparseable_rescued: 1; asr_loss_recovered: 1; other: 4 |
| qwen35_08b BFCL simple (A→A2) | 7/16 (−9, −0.0225 ns) | **function_swapped_wrong: 14**; format_corruption: 2 | unparseable_rescued: 4; asr_loss_recovered: 1; other: 2 |
| qwen35_9b BFCL simple **A2-cost** (V1-B→A2-B, same escalated set) | 0/5 (−5, −0.0125) | value_changed_wrong: 2; function_swapped: 3 | none |
| qwen35_08b A1-cost (A1 gate narrows escalated set vs A2) | 3/16 (−13, −0.0325 CI excl 0) | same 16 breaks as A2, unaffected by A1 | asr_loss_recovered: 1; other: 2 (4 of A2's own fixes lost — those utts no longer escalate under A1) |
| VAB medium.en (A→B) | 7/4 (+3, +0.0075 ns) | value_replaced_wrong: 4 | asr_loss_recovered: 1; other: 6 |
| SLURP qwen35_9b-500 (+0.0041 "saturated") | 12/1 (+11) | 1 untyped break | 12 fixes, but only 42/500 utterances change prediction at all (route=RETRY fires on 421/500 without changing the answer) |

**Correction made during this analysis**: the "9B simple A2-cost (-0.0125)" figure is **V1-B vs
A2-B on the identical escalated set**, i.e. what the decline-option TEXT costs relative to the
plain V1 prompt — NOT A-vs-A2-B (that comparison is a net +11 win, 15 fix/4 break, matching the
historical adopted +0.04 delta). Verified: 5 net flips / 400 = exactly −0.0125.

## Part 1(b) — Improved cases

| case | fix/break (net) | dominant fix mechanism |
|---|---|---|
| VAB qwen35_9b small.en | 15/1 | asr_loss_recovered: 6; reasoned correction (not verbatim): 5 |
| VAB gemma4_12b | 15/1 | asr_loss_recovered: 7; not-verbatim: 4 |
| VAB gemma4_e4b | 32/8 | not-verbatim: 20; present-in-top1-too: 5; asr_loss_recovered: 4 |
| VAB qwen35_08b (structural rescue) | 13/0 | **unparseable_rescued_to_valid_call: 12/13** |
| BFCL qwen35_9b simple (V1) | 15/4 | asr_loss_recovered: 5; not-verbatim: 4; unparseable_rescued: 3 |
| BFCL gemma4_e4b simple | 34/6 | not-verbatim: 21; asr_loss_recovered: 3 |
| BFCL qwen35_9b irrelevance | 68/3 | **decline_correctly_held_restored: 68/68 (100%)** |
| BFCL gemma4_e4b irrelevance | 30/3 | decline_correctly_held_restored: 30/30 (100%) |
| A2T qwen35_9b B1' | 36/16 | **canonical_code_mapped_via_injected_vocab: 30/36** |
| A2T qwen35_08b B1' | 62/0 | unparseable_rescued: 56/62 |
| A2T llama3b B1' | 39/14 | canonical_code_mapped: 30/39 |
| A2T gemma4_e4b B1' | 44/13 | canonical_code_mapped: 35/44 |

## Part 2 — Causal synthesis (one falsifiable sentence each)

**Harms**
1. **llama3b simple**: the A2 prompt corrupts llama3b's own output FORMAT more often than it
   fixes content (6/11 breaks are B-unparseable vs A-parseable) — a marginal parser given an
   extra, differently-shaped instruction is more likely to break its own syntax than use the
   added evidence.
2. **0.8B simple**: 14/16 breaks are function swaps, not format corruption — 0.8B's baseline
   structural weakness (0.113 VAB parse rate) means a second decision point multiplies its
   chance of picking the wrong tool entirely.
3. **9B simple A2-cost**: adding the decline-exit text to an already-correct V1 completion
   flips 5/400 utterances (2 value, 3 function) with zero recoveries — the decline text is
   pure downside on do-call queries where there was no decline-relevant signal to begin with.
4. **0.8B A1-cost**: A1's gate removes 4 of A2's own accidental fixes (by no longer escalating
   those utterances) without touching any of the 16 function-swap breaks — A1 repairs
   restraint, not do-call accuracy, and costs a little of the latter as a side effect.
5. **VAB medium.en**: only 3 of small.en's 15 fixes reproduce on medium.en's own escalated set
   (204/219 shared uids), and medium.en's own fix/break ratio (7/4) is simply weaker than
   small.en's (15/1) on a partially different composition — the smaller delta is a
   which-utterances-escalate artifact, not a WER-driven ceiling.
6. **SLURP 9B saturated**: the harness only changes the final prediction on 42/500 utterances
   — the gain is small because there is little headroom left to recover at this backbone
   strength.

**Wins**
7. Across every winning VAB/BFCL-simple arm, "value corrected but not verbatim in any
   transcript" is the largest fix bucket — the gain comes more from the adjudicator reasoning
   holistically over the N-best evidence than from simple substring lookup.
8. BFCL irrelevance wins are ENTIRELY (100%) "decline correctly held/restored" — the A2
   prompt's explicit permission to output NONE is taken correctly on almost every
   previously-manufactured-call utterance.
9. A2T wins are dominated by "canonical code mapped via injected vocab" — the B1' injection
   does exactly what it was designed to do.
10. Both structural-rescue arms (qwen35_08b on VAB and A2T) show "unparseable rescued to valid
    call" as 85-95% of fixes — the harness repairs FORMAT independent of whether the first
    attempt's content was assessable at all.

## Part 3 — Offline mini-tests

**M1 — Edit-acceptance guard** (accept B only if it parses + passes `vab.schema_violations`,
else keep A):
- llama3b simple: net −5 → net **+1**
- qwen35_08b simple: net −9 → net **+7** (all 16 breaks eliminated)
- qwen35_9b (canonical V1 completions): unaffected on simple (340/400 both ways); the guard
  DOES move 9B's V1 **irrelevance** number (0.7750 → 0.7417) but that is the V1 discovery
  record, not the adopted config, and is never auto-applied to it.

Adopted 2026-07-30 as the default scoring rule for new arms (`--m1-guard` in
`scripts/bfcl_stage3.py`), pre-registered in `results/bfcl/prereg_expansion_arms.json` before
gemma4_12b's condition-B outputs were scored. **Prospective validation on gemma4_12b (first
data not yet seen when the prereg was written)**: simple whole-call **identical** with/without
guard (0.79→0.835 both ways, 20 fix/2 break both ways — literally zero utterances caught by the
guard); irrelevance identical point estimate (−0.0333) with a marginally narrower CI. Prediction
confirmed: no-op on a clean strong adjudicator.

Combining M1 with the A1 capacity-adaptive gate on the weak arms' irrelevance axis:
llama3b A=0.229167→B=0.229167 (delta exactly 0); qwen35_08b A=0.583333→B=0.5875 (delta
−0.004, CI touches 0) — both effectively neutralized.

**M2 — Uncertainty-gated decline on 9B** (decline_aware=True over the A2-prompt completions):
simple whole-call 0.8375→0.8300 (worse), irrelevance 0.2167→0.2125 (marginal). **Rejected** —
independently reproduces the historically-recorded "A1+A2" figures in progress.txt exactly
(simple delta −0.0200, irrelevance 0.2125), confirming this is not new territory: 9B's plain A2
gate is already the local optimum.

**M3 — medium.en vs small.en escalated-slice diff**: 204/219 (small) and 204/218 (medium) uids
shared. Of small.en's 15 fixes, only 3 reproduce on medium.en. Composition/effectiveness
difference on a largely-overlapping escalated set, not a WER story (small.en/medium.en WER
differ by only 0.0011) and not simply "fewer recoverable-loss utterances" in medium.en's set.
Open note, no design change.

## Ranked improvement list

| # | idea | expected gain | cost | GPU? | tuning-vs-prereg risk |
|---|---|---|---|---|---|
| 1 | **M1 edit-acceptance guard — ADOPTED** | llama3b simple flips positive; 0.8B simple −0.0225 ns → **+0.0175 CI excl 0**; 9B/gemma4_12b unaffected (prospectively confirmed) | zero — pure rescoring | offline only | LOW — objective validity check |
| 2 | capacity-adaptive A1 gate (already adopted, extends to gemma4_12b too — see below) | established + newly confirmed on 12B | done | offline | low |
| 3 | M2 decline-aware gate for 9B | negative/none — **rejected** | zero | offline | n/a |
| 4 | investigate medium.en's weaker per-fix efficacy | unknown, exploratory | moderate | offline | low |
| 5 | same-function-name guard extension | speculative, likely small (untested) | low | offline | low |
| 6 | grounding-based value-plausibility check for residual value-swap breaks | speculative | moderate | offline to prototype | medium |

## Addendum — gemma4_12b needs A1 too

Discovered while running the M1 prospective test: gemma4_12b's plain A2 gate **hurts**
irrelevance restraint (false-call 0.1375 → 0.1708, Δ −0.0333, CI excludes 0) — unlike
gemma4_e4b and qwen35_9b, which both improve under the plain gate. The A1 gate repairs it
(0.1375 → 0.1292, Δ +0.0083, CI touches 0 — no longer significantly harmful). This is the
capacity-adaptive rule doing exactly what it's for: checked per arm, not assumed from model
size or family. gemma4_12b joins llama3b/qwen35_08b on the "needs A1" side despite being a
much stronger model on every other axis measured so far.
