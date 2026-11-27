# Implementation brief — PMC x SHARP end-to-end 2x2

Companion to `PREREG.md` (the contract). This file says HOW; PREREG says WHAT. If they
disagree, PREREG wins and the disagreement is a bug to report.

## Hard constraints
- Do NOT edit anything under `paper/`, `scripts/`, `results/` (repository root),
  the PMC repository or the SHARP repository (read/import only). All new code lives in
  `experiments/pmc_sharp_e2e/`; large artifacts live in `/Volumes/Barracuda/pmc_sharp_e2e/`.
- No git commits. No AI attribution anywhere.
- No fabricated numbers: every reported number comes from a JSON written by the scorer.
- Reuse the thesis code by import, never by copy-and-edit:
  - SHARP: `sys.path.insert(0, <SHARP_ROOT>)` then `from src.experiments import vab`;
    Whisper N-best helpers from `<SHARP_ROOT>/scripts/pipeline/stage0_extract.py`
    (`_load_whisper`, `_ensure_whisper_beam_capture`, `_whisper_nbest_candidates`), imported as a module.
  - PMC: `<PMC_ROOT>` = `cikm2026/current/pmc_crossmodal`; use `src.core.pmc` (`compute_gap`,
    `shift_db_vectors`) and the same index builder the thesis sweep uses
    (`src.core.index_wrappers.build_vanilla_rabitq`, `src.core.metrics.compute_ground_truth`,
    `src.utils.l2_normalize`; usage pattern in `scripts/eval/49_nlist_faiss_band_seed42.py`
    `eval_one_nlist`, constants SEED 42 / TOP_K 100 / PMC_ALPHA 1.0).
    Beware: both repos have a top-level package named `src` — load them in separate processes or
    via `importlib` with explicit file paths so they never shadow each other.
- Python: `~/.cache/pmc_sharp_e2e_venv/bin/python` (3.12; torch 2.13.0 MPS, transformers 5.14.1,
  faiss-cpu 1.13.2, openai-whisper 20250625, sentence-transformers 6.3.0, jiwer 4.0.0, pyarrow).
- Env for every run: `HF_HOME=/Volumes/Barracuda/pmc_sharp_e2e/hf_home`,
  `HF_TOKEN=$(cat ~/.cache/huggingface/token)`. Models are pre-downloaded there; Whisper small.en
  is in `~/.cache/whisper`.
- Every long stage is resume-safe (skip finished items), logs progress every 25 items with
  elapsed seconds, and records per-item wall-clock.

## Layout
```
experiments/pmc_sharp_e2e/
  PREREG.md  IMPLEMENTATION_BRIEF.md  DEVIATIONS.md (only if needed)  README.md
  e2e/config.py      paths (env-overridable), seeds, carriers, constants
  e2e/sample.py      R/N manifests; R wavs from SpokenCOCO parquet (16 kHz)
  e2e/asr.py         Whisper small.en 5-best for R (CPU, frozen VAB_DECODE_CONFIG)
  e2e/retrieval.py   encoder check, reproduction anchor, Vanilla/PMC indexes, search, oracles
  e2e/agent.py       records + tools, prompt A, generation, gate, escalation prompts, B
  e2e/score.py       metrics, 2x2 cells, sensitivity configs, bootstrap, Holm, cost
  tests/             CPU-only unit tests on synthetic fixtures (no models, no network)
  results/           manifests, gate reports, result JSON/CSV, report.md
```
Data root: `/Volumes/Barracuda/pmc_sharp_e2e/` (`data/spokencoco/{qrels.parquet,queries/*.parquet}`,
`wav/R/`, `nbest/R/`, `gen/<arm>/*.jsonl`, `logs/`).

## Inputs (verified paths)
- SpokenCOCO: `/Volumes/Barracuda/pmc_sharp_e2e/data/spokencoco/qrels.parquet` (query-id,
  corpus-id) and `queries/test-0000{0..6}-of-00007.parquet` (id, audio{bytes,...}).
  Query id format `<speaker>-<hit>_<cocoid>_<sentid>`; corpus id = 12-digit zero-padded cocoid.
- Karpathy captions: `cikm2026/current/pmc_crossmodal/data/raw/mscoco_karpathy/karpathy/dataset_coco.json`
  (images[].cocoid, split=="test", sentences[].sentid/raw).
- PMC features: `cikm2026/current/pmc_crossmodal/data/features/mscoco_karpathy_val5k_clip_{image,text}_seed42.{npy,json}`
  (5000 x 512, unnormalized; the json is the cocoid order).
- Thesis anchor numbers: `cikm2026/current/pmc_crossmodal/results/nprobe_sweep_pivot.csv`
  (MSCOCO, CLIP-B/32, text->image, sqrtN, nlist 71, nprobe 16).
- BFCL irrelevance: gold `icassp2027/current/sharp_slu/results/sources/bfcl/bfcl_irrelevance_gold.json`
  (id, query), N-best `icassp2027/current/sharp_slu/.cache/nbest/bfcl/bfcl_irrelevance/<id>.json`.

## Stage order and parallelism
1. `sample.py` (needs only qrels + dataset_coco.json + parquets for the wavs).
2. In parallel: `asr.py` on R (CPU, ~1 h) | `retrieval.py` gates (anchor, encoder check) and
   index builds | `agent.py` prompt-A generation for N and for the text-oracle R rows (MPS).
3. Smoke test (PREREG sec. 7.3) on 20 R + 20 N with Qwen3.5-0.8B before any full run.
4. Full generation per backbone: A on R and N, then escalation prompts, then B.
5. `score.py` once, after all generations exist; then `report.md` from the result JSON only.

## Generation details
- Mirror `scripts/pipeline/vab_colab_batch.py::generate`: `AutoTokenizer`, `AutoModelForCausalLM`
  (fp16, `device_map="mps"`), `apply_chat_template([{"role":"user","content":prompt}],
  add_generation_prompt=True, enable_thinking=False for Qwen3.5)`, greedy, `max_new_tokens=128`,
  `pad_token_id=eos`. Record prompt tokens, completion tokens, hit-the-cap flag, seconds.
- JSONL row: `{uid, phase: "A"|"A_textoracle"|"B", prompt_hash, model_id, output, n_prompt_tok,
  n_gen_tok, hit_cap, sec}`. One file per (arm, phase).
- Equivalence check (PREREG 7.3): on 10 prompts, the local runner's outputs equal
  `vab_colab_batch.generate(prompts, key, path, max_new_tokens=128)` run with
  `SHARP_SLU_DEVICE=mps` byte-for-byte (`key` in {"qwen35_08b", "llama3b"}).
- Tool schemas: `search_images(query: string)` and `search_audio(query: string)`, `required:
  ["query"]`, no other parameters (PREREG v1.1).
- No-Call FPR: `vab_official.bfcl_emits_call(_model_output(raw), functions)` with
  `_model_output(raw) = [{p["name"]: p["args"]}] if (p := vab.parse_tool_call(raw)) else None`
  (copy of `bfcl_stage3._model_output`); diagnostic = any parseable call.

## Unit tests that must exist and pass
- carrier prefixing applies to all 5 hypotheses and lower-cases only the first character;
- `record_without_gold` yields an escalation prompt that lists BOTH tools and never the gold;
- gate wiring equals `vab.should_escalate` on hand-made cases (grounded, ungrounded, contested,
  decline with A1 on/off);
- effective-call rules for PRIMARY / S1 / S2 (NONE, unparseable B, schema-violating B);
- metric functions (E2E@K, strict, FPR) and the paired bootstrap on toy arrays.
