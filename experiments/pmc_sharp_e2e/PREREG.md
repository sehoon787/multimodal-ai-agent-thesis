# PMC x SHARP end-to-end 2x2 — pre-registration (v1.1, 2026-11-24)

Written before any model output is generated for this experiment. Deviations after this
point go to `DEVIATIONS.md` with date and reason; nothing here is tuned on test outcomes.

v1.1 (pre-run, after an independent plan review; no generation had started): Holm p-values
defined (sec. 6); `top_k` removed from the tool schemas (sec. 3: an LLM-filled default is never
spoken, so the grounding gate would flag it on nearly every call and the experiment would test
that artifact instead of query repair); No-Call FPR fixed to the thesis definition (sec. 5);
escalation-reason breakdown and a generation-path equivalence check added (secs. 5, 7).

v1.2 (pre-run clarifications, still before any generation): the `query` parameter descriptions
are "A natural-language description of the images to find." / "A natural-language description
of the sound to find." (sec. 3 left them unspecified); gold captions are `raw.strip()` (no effect
on `vab.norm`-based metrics). Realized N after the exclusion rule: 239 (excluded
`irrelevance_174`, "What are the most common chords in a pop song?").
1-best convention (fixed before any R generation): transcript 1 = SHARP's rank 0 (maximum raw
sum log-probability, `stage0_extract._whisper_nbest_candidates`), the same convention as the
thesis's cached N-best (incl. the N set). Whisper's own length-normalized pick differs on some
utterances; that rate and its WER are reported as a diagnostic. ASR runs with 4 CPU threads.

## 0. Question and claim boundary

Does PMC (build-time centroid correction of a 1-bit compressed index) and SHARP (inference-time
gated argument repair) each change the end-to-end success of a spoken cross-modal retrieval
agent, and do their effects add up (no interaction)?

Scope of any claim from this run: ONE pairing (SpokenCOCO human speech -> MSCOCO 5K image
index, CLIP ViT-B/32), ONE ASR (Whisper small.en), TWO local frozen backbones, ONE SHARP
configuration (+ pre-declared sensitivity variants). It does not test Qwen3.5-9B, audio
retrieval, or real users. Thesis chapters 3/4 numbers are not touched or re-stated.

## 1. Pipeline (two layers, no direct PMC<->SHARP coupling)

```
speech --(Whisper small.en, 5-best)--> transcripts --(frozen LLM, prompt A)--> call A
   --(SHARP gate)--> [escalate? one extra call over 5 transcripts] --> final call
   --(tool execution)--> CLIP text encoder(query) --> IVF-RaBitQ index (Vanilla | PMC) --> top-100
```
PMC only changes how the image index was built. SHARP only changes the tool call.

## 2. Data

### R: retrieval-needed requests (n = 1,000)
- Source: HF `whybe-choi/SpokenCOCOA2IRetrieval` (CC BY-SA 4.0; SpokenCOCO, Hsu et al. 2021):
  25,031 human-read captions of the 5,000 Karpathy-test MSCOCO images (= the PMC MSCOCO 5K DB;
  corpus ids match `mscoco_karpathy_val5k_*_seed42.json`).
- Sampling: `numpy.random.default_rng(20261124)`: choose 1,000 of the 5,000 images without
  replacement, then one of that image's spoken captions uniformly at random (same RNG, sorted ids).
- Gold image = qrels corpus id. Gold caption text = Karpathy `dataset_coco.json` sentence `raw`
  whose `sentid` equals the last `_`-field of the query id (verified mapping, e.g.
  `..._103496_374534` -> image 103496, sentid 374534).
- Carrier phrase: SpokenCOCO speakers read only the description. Each R item gets one text
  carrier, assigned by `default_rng(20261125)`, from: "Show me photos of", "Find pictures of",
  "Search my photos for", "I'm looking for an image of", "Can you find a picture of".
  The carrier is prefixed (first character of the hypothesis lower-cased) to EVERY one of the
  5 ASR hypotheses, i.e. it is treated as recognized without error; ASR errors therefore come
  only from the human-read description. Stated as a limitation.

### N: no-call requests (n = 240 minus exclusions)
- BFCL v3 irrelevance (Speech-BFCL TTS audio, ServiceNow-AI/BFCL_v3_audio), the thesis's own
  no-call axis. Reuse SHARP's cached Whisper small.en 5-best
  (`icassp2027/current/sharp_slu/.cache/nbest/bfcl/bfcl_irrelevance/*.json`, same decode config).
- Their original tools are replaced by this agent's tools (sec. 3), so the correct action is NO call.
- Exclusion rule (fixed now): drop items whose question text matches
  `\b(photos?|pictures?|images?|pics?|sounds?|audio|music|songs?|videos?|clips?)\b` (case-insens.).
  Report the excluded ids.

Acoustic mismatch R (human) vs N (TTS) is stated as a limitation.

## 3. Agent

- Tools (BFCL JSON function format), identical in every prompt, each with ONE required string
  parameter and no optional parameters:
  - `search_images(query: string)` —
    "Search the user's photo library for images that match a natural-language description."
  - `search_audio(query: string)` —
    "Search the sound library for audio clips that match a natural-language description of a sound."
  The tool always returns a ranked list; the agent UI would show the first 10.
  (No audio requests are evaluated; `search_audio` is a realistic distractor. A `search_audio`
  call on an R item is a tool error.)
- Prompt A: SHARP `vab.build_bfcl_prompt(record, transcript_1best)` unchanged (official BFCL
  system prompt + functions JSON + `User query:`), one user turn via the chat template.
- Backbones (both are thesis Ch.4 backbones): `Qwen/Qwen3.5-0.8B` (enable_thinking=False, as in
  the thesis) and `meta-llama/Llama-3.2-3B-Instruct`. fp16 on Apple-M1 MPS, greedy
  (do_sample=False). max_new_tokens = 128 (thesis: 64; raised so long captions are not truncated;
  report the number of outputs that hit the cap). The local runner is a line-by-line mirror of
  SHARP `scripts/pipeline/vab_colab_batch.py::generate` (same loading, single user turn via the
  chat template, same generation kwargs) with timing and token counting added; sec. 7.3 checks
  that it reproduces `generate` byte-for-byte.
- Parsing: SHARP `vab.parse_tool_call`.

### SHARP configuration
- Gate: SHARP `vab.should_escalate(parse_A, record, five_transcripts, fuzzy=True,
  decline_aware=A1)`. The gate needs no gold.
- Escalation prompt: SHARP `vab.build_escalation_prompt(record_without_gold, five_transcripts,
  call_str(A), decline_option=True)` (= thesis A2 prompt). `record_without_gold` has no
  `expected_tool_call`, so the prompt shows BOTH tool signatures (prevents the gold-function
  leak that `_gold_call` would cause in a multi-tool record).
- PRIMARY config = A2 prompt + A1 gate (`decline_aware=True`), no M1 guard; this is the
  thesis's adopted no-call (BFCL-irrelevance) configuration for Llama-3.2-3B and Qwen3.5-0.8B.
  Final call = B's raw output when escalated (as in `bfcl_stage3._effective_b`): `NONE` or an
  unparseable B means no call. Report the count of unparseable non-`NONE` B outputs.
- Pre-declared sensitivity (scored offline from the same generations, never promoted to primary):
  S1 = A2 prompt + plain gate (no A1); S2 = PRIMARY + M1 guard (accept B only if it parses and has
  no schema violation, else keep A).
- B generations are produced for the plain-gate escalation set (a superset of the A1 set).

## 4. Retrieval tool (the two indexes)

- DB: the 5,000 cached CLIP ViT-B/32 image embeddings
  (`cikm2026/current/pmc_crossmodal/data/features/mscoco_karpathy_val5k_clip_image_seed42.npy`),
  L2-normalized.
- Query embedding: sentence-transformers `clip-ViT-B-32` text encoder (the PMC feature
  extractor, `src/encoders/clip.py`) on the final call's `query` string, L2-normalized.
- Index: faiss `IndexIVFRaBitQFastScan`, nlist = ceil(sqrt(5000)) = 71, nprobe = 16, seed 42,
  built exactly as the thesis code (`build_vanilla_rabitq`; thesis no-rerank operating point).
  - Vanilla: built on the normalized DB.
  - PMC (alpha = 1): built on normalize(DB + g), g = mean(T_cal) - mean(DB); query not shifted.
    PRIMARY T_cal = cached CLIP caption embeddings of the 4,000 images NOT sampled into R
    (no test-image text in calibration). SENSITIVITY T_cal = all 5,000 (thesis protocol).
- Secondary operating point: nprobe = 64, top-400 candidates re-scored by exact inner product
  on the original (unshifted) embeddings.
- Metrics use the ranked top-100 list.

## 5. Metrics

R set (n = 1,000):
- Tool-Call Acc: final call name == `search_images`.
- Arg EM: Tool-Call correct and `vab.norm(query) == vab.norm(gold caption)`.
- E2E Success@K (PRIMARY, K = 10; also 1, 5, 100): name == `search_images`, `query` is a
  non-empty string, and the gold image is in the top-K results.
- E2E-strict@K: E2E Success@K and Arg EM (the request's literal "correct tool AND argument").
- Retrieval Recall@K (conditional): over R items whose final call executed `search_images`.
- Diagnostics: ASR 1-best WER of the description vs gold caption (jiwer, `vab.norm`); query WER
  of the final `query` vs gold caption; ANN fidelity = |top-100 index ∩ top-100 exact search for
  the same query| / 100 (PMC's own metric).
N set: No-Call FPR (thesis definition) = share of items for which
`vab_official.bfcl_emits_call(_model_output(final_raw), functions)` is true, i.e. the output
parses (`vab.parse_tool_call`) to a call whose name is one of the declared tools
(`bfcl_stage3._model_output` semantics). Diagnostic: share that parses to any call.
Gate diagnostics (both sets): escalation rate and the breakdown of firing reasons
(schema / ungrounded / contested, and their combinations) per backbone.
Cost (this machine, single run, volatile): LLM calls/utterance, prompt and completion tokens
(model tokenizer counts), wall-clock per stage (ASR/utt, LLM/call, encode, search), index
bytes/vector and build time.

## 6. Analysis plan

Cells per backbone: (Van, A), (PMC, A), (Van, B), (PMC, B); B = PRIMARY SHARP config.
Paired bootstrap over utterances (2,000 draws, seed 0, percentile 95% CI) on E2E@10 for:
- H1 PMC effect: (PMC,A) - (Van,A); also (PMC,B) - (Van,B).
- H2 SHARP effect: (Van,B) - (Van,A); also (PMC,B) - (PMC,A). Thesis-based prediction (Fig. 4.6,
  boundary #3): spoken-form free-text argument -> small or null gain except possibly Qwen3.5-0.8B.
- H3 interaction: (PMC,B) - (PMC,A) - (Van,B) + (Van,A). CI containing 0 is reported as
  "no interaction detected", never as additivity proven.
- H4 restraint: FPR(B) - FPR(A) on N (PRIMARY config).
p-values: exact two-sided McNemar test on the paired binary outcomes (E2E@10 for H1 and H2;
the false-call indicator for H4). Bootstrap CIs describe effect size only.
Holm-Bonferroni over {H1 (A row), H2 (Van row), H4} per backbone (family of 3, alpha 0.05)
gives the "significant" label. H3 is CI-only and outside the family.
Reference rows (outside the 2x2): text-oracle agent (gold caption + carrier as the transcript,
prompt A only) and direct-query oracle (gold caption embedded directly) for each index.

## 7. Gates before the main run (stop and diagnose if any fails)

1. Reproduction anchor: cached 5,000 caption embeddings as queries, exact-IP top-100 GT, thesis
   protocol (gap from all 5,000), text->image, nlist 71, nprobe 16 -> R@100 must match
   `results/nprobe_sweep_pivot.csv` (MSCOCO, CLIP-B/32, text->image, sqrtN, nprobe 16) within
   +-0.01 for both Vanilla and PMC.
2. Encoder check: for >= 99% of the 5,000 images, the cached text embedding has cosine >= 0.999
   with the re-encoding of one of that image's 5 captions.
3. Smoke test: 20 R + 20 N items end to end, all stages, outputs inspected by hand; the local
   generation runner reproduces `vab_colab_batch.generate` outputs byte-for-byte on 10 prompts
   (Qwen3.5-0.8B, same device).

## 8. Integrity

One scoring run of the frozen generations; no prompt edits after seeing outputs; every number
in the report is read from a result JSON written by the scorer. If a bug is found after
scoring, fix it, rerun every cell, and log it in `DEVIATIONS.md`.
