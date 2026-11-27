# PMC x SHARP end-to-end 2x2

Tests whether a PMC-corrected retrieval stage and a SHARP-gated agent stage combine in a
spoken-request pipeline (Whisper small.en N-best, SpokenCOCO "R" requests and BFCL-irrelevance "N"
no-call requests, three LLM arms: `qwen35_08b`, `llama3b`, and `qwen35_9b` added after the first two
results were seen, see `ADDENDUM_9B.md`). A second experiment on the same data, the closed loop (turn 2:
the agent sees the tool's top-10 captions and picks one), is `PREREG_CL.md`. The contract for turn 1
(hypotheses, sampling, metrics, analysis plan) is `PREREG.md` (v1.2); `IMPLEMENTATION_BRIEF.md` says how
it is built; deviations are in `DEVIATIONS.md` (turn 1) and `DEVIATIONS_CL.md` (turn 2). If this file and
a PREREG disagree, the PREREG wins. See "Documents" below for the full list.

## Environment

| Item | Value |
|------|-------|
| Python | `~/.cache/pmc_sharp_e2e_venv/bin/python` (3.12; torch 2.13.0 MPS, transformers 5.14.1, faiss-cpu 1.13.2, openai-whisper 20250625, sentence-transformers 6.3.0, jiwer 4.0.0, pyarrow) |
| `HF_HOME` | `/Volumes/Barracuda/pmc_sharp_e2e/hf_home` (models pre-downloaded; runs use `HF_HUB_OFFLINE=1`) |
| Whisper | `small.en` in `~/.cache/whisper` |
| Colab CLI | 0.8.0 at `~/.cache/acl2027-colab080`; it must be selected by `COLAB=$HOME/.cache/acl2027-colab080/bin/colab` and `COLAB_PY=$HOME/.cache/acl2027-colab080/bin/python`. The built-in default in `colab/colab_calls.py:34` (and the 0.8.0 toolbundle named in `colab/README.md`) is `/tmp/toolbundle-colab-cli080-20261121/bin`, which no longer exists, so a launch without `COLAB`/`COLAB_PY` stops at preflight. |
| HF token | `~/.cache/huggingface/token` (needed for gated `llama3b`). Never print or commit it. |

Other dependencies not in the table:

- `PMC_ROOT` (`e2e/config.py:30`): the code was written for the private research monorepo, where its default
  resolved to `cikm2026/current/pmc_crossmodal`. In this repository that default does not exist, so set
  `PMC_ROOT` (and `SHARP_ROOT`) explicitly to checkouts of the companion repositories; `src/` and
  `results/` (including the nprobe-sweep CSV that `gate-anchor` reads) must sit directly under `PMC_ROOT`.
  Checked against a fresh clone of the public PMC repository (the first three points differ from the default
  layout `e2e/config.py` assumes):
  - `nprobe_sweep_pivot.csv` is at `results/sources/`, not `results/`; set `PMC_NPROBE_SWEEP_CSV`.
  - `data/features/` is a plain directory (not a symlink) holding only `.gitkeep`: the four `mscoco_karpathy_val5k_clip_*_seed42` `.npy`/`.json`
    feature and id files are not in the clone; set `PMC_IMAGE_FEATURES`, `PMC_IMAGE_IDS_JSON`, `PMC_TEXT_FEATURES`, `PMC_TEXT_IDS_JSON`.
  - `data/raw/` is absent, so the Karpathy `dataset_coco.json` is missing; set `KARPATHY_JSON`.
  - Other overrides `e2e/config.py` reads: `THESIS_EXP_ROOT`, `DATA_ROOT`, `SHARP_ROOT`, `PMC_ROOT`, `RESULTS_DIR`, `SPOKENCOCO_DIR`, `QRELS`,
    `WAV_R_DIR`, `NBEST_R_DIR`, `GEN_DIR`, `LOG_DIR`, `HF_HOME`, `FFMPEG`, `BFCL_IRRELEVANCE_GOLD`, `BFCL_IRRELEVANCE_NBEST_DIR`.
  - `src/` sits directly under the clone root. The PMC modules
  this experiment imports (`pmc.py`, `index_wrappers.py`, `utils.py`) and the feature files are
  byte-identical in `current/` and `final/`; `metrics.py`, `core/__init__.py` and `io/bigann.py`
  differ, but the functions used here are the same (audit finding 16; not re-checked by this edit).
- `DATA_ROOT/pydeps` (`e2e/retrieval.py:95,133-138`, override with `PYDEPS_DIR`): when Pillow is not
  importable, the retrieval stage appends this directory (a Pillow wheel on the data volume) to
  `sys.path`. It is a hidden dependency of every encoder step (`gate-encoder`, `rank`, `oracle`, `c3`).
- Python packages: the pinned versions of the venv above are listed in `requirements-local.txt`
  in this folder.

Run every command from the experiment root (this folder). Set up the shell once:

```bash
PY=~/.cache/pmc_sharp_e2e_venv/bin/python
export HF_HOME=/Volumes/Barracuda/pmc_sharp_e2e/hf_home HF_HUB_OFFLINE=1 SHARP_SLU_DEVICE=mps
export HF_TOKEN="$(cat ~/.cache/huggingface/token)"
```

## Where things live

- Code, small results: this folder. `results/` holds the manifests, gate JSONs, `e2e_results.json`,
  per-utterance CSVs, `report.md`.
- Large artifacts: `/Volumes/Barracuda/pmc_sharp_e2e/`
  - `data/spokencoco`: source audio shards and captions
  - `wav/R`, `nbest/R`: 16 kHz wavs and Whisper 5-best JSON for the R set
  - `indexes`: persisted retrieval indexes
  - `gen/<arm>`: installed generation rows; `gen_colab/`: Colab run directories
  - `logs/`, `ops/` (`run_arm.sh`, `colab_attempts.sh`, `colab_safety_copy/`)
- Imported read-only from the companion repos (never edited), located by `SHARP_ROOT` (incl. the cached
  BFCL N-best) and `PMC_ROOT`. Both ship a top-level
  `src` package, so they are loaded in separate processes.

## Run order

Every step is resume-safe (completed items are skipped).

1. Sample (R and N manifests, R wavs; no arguments):
   ```bash
   $PY -m e2e.sample
   ```
2. ASR (R set):
   ```bash
   OMP_NUM_THREADS=4 $PY -m e2e.asr extract
   $PY -m e2e.asr wer
   ```
3. Retrieval gates, indexes, oracle:
   ```bash
   $PY -m e2e.retrieval gate-encoder
   $PY -m e2e.retrieval gate-anchor
   $PY -m e2e.retrieval build
   $PY -m e2e.retrieval oracle
   ```
4. Agent, per arm (`qwen35_08b` or `llama3b`; `qwen35_9b` is Colab-only, see "The qwen35_9b arm"):
   ```bash
   $PY -m e2e.agent equivalence --arm qwen35_08b      # PREREG 7.3 runner-equivalence gate
   /Volumes/Barracuda/pmc_sharp_e2e/ops/run_arm.sh qwen35_08b <log> 20   # smoke (limit 20)
   /Volumes/Barracuda/pmc_sharp_e2e/ops/run_arm.sh qwen35_08b <log>      # full
   ```
   `run_arm.sh` runs, in order: `gen-A --set R`, `gen-A --set N`, `gen-textoracle`, `gate --set R`,
   `gate --set N`, `gen-B --set R`, `gen-B --set N`, each with `--arm <arm>`.

   Colab (used for `llama3b`, see D1): build the bundle, then launch.
   ```bash
   export COLAB=$HOME/.cache/acl2027-colab080/bin/colab COLAB_PY=$HOME/.cache/acl2027-colab080/bin/python
   colab/build_bundle.sh                                    # a stale bundle is refused
   colab/launch.sh --arm llama3b --gpu L4 --minutes 240     # allocates a runtime; --dry-run checks only
   colab/launch.sh --arm llama3b --adopt <bridge dir>       # browser runtime, no allocation
   ```
   Browser adoption (when CLI GPU assigns return HTTP 503; details in `colab/README.md`):
   1. `python browser_bridge.py prepare --output <fresh dir> --session <name> --family llama --minutes N`
      (the copy in `ops/colab_safety_copy/`).
   2. Run `<dir>/browser-first-cell.py` as the first cell of a GPU notebook in the browser.
   3. Wait for `<dir>/browser-adoption.json` (status ADOPTED).
   4. Run `colab/launch.sh --arm llama3b --adopt <dir>`.
   5. The launcher pulls and validates rows, then releases the runtime. After a lost runtime, resume
      with `--resume-from /Volumes/Barracuda/pmc_sharp_e2e/gen_colab/<dir>`. `gen/llama3b/` must be
      empty before the Colab rows are installed (D1).
5. Collect the queries that need ranking:
   ```bash
   $PY -m e2e.score collect --arms qwen35_08b llama3b
   ```
6. Rank them, in a separate process from the agent and the scorer (appends to `results/rankings.jsonl`):
   ```bash
   $PY -m e2e.retrieval rank --in results/queries_to_rank.jsonl
   ```
7. Score:
   ```bash
   $PY -m e2e.score score --arms qwen35_08b llama3b
   ```
   Writes `results/e2e_results.json` and the `per_utt_{R,N}_<arm>.csv` files.
8. Report:
   ```bash
   $PY -m e2e.report --in results/e2e_results.json --out results/report.md
   ```

## The qwen35_9b arm (`ADDENDUM_9B.md`)

Added after the `qwen35_08b` and `llama3b` results were seen, so it is a post hoc extension of PREREG
v1.2 and reported as such. `Qwen/Qwen3.5-9B`, fp16, greedy, `enable_thinking=False`, generated on Colab
only (L4, A100 or G4; no local run; no T4). PRIMARY = prompt A2 + plain gate
(`config.PRIMARY_BY_ARM["qwen35_9b"] == "plain"`), S1 = A2 + A1, S2 = PRIMARY + M1 guard. Run order:

```bash
colab/launch.sh --arm qwen35_9b --gpu A100 --minutes 240          # turn-1 generation, as for llama3b
$PY -m e2e.retrieval rank-missing --arm qwen35_9b                 # queries rankings.jsonl lacks -> results/cl/rankings_cl.jsonl
$PY -m e2e.score score --arms qwen35_08b llama3b qwen35_9b        # step 7 with the third arm
$PY -m e2e.report --in results/e2e_results.json --out results/report.md
```

`e2e.score score` reads both `results/rankings.jsonl` and `results/cl/rankings_cl.jsonl`.
Which GPU the recorded 9B run used is in `gen/qwen35_9b/environment.json` on the data volume
(`preflight.gpu_name`); not restated here.

## Turn 2: the closed loop (`PREREG_CL.md`, `DEVIATIONS_CL.md`)

Needs the turn-1 generations and rankings of all three arms. Resume-safe like turn 1. Gate 2 exclusions
(`results/cl/gate2_exclusions.json`) are CL-D1 and CL-D2.

1. Frozen captioner (BLIP, PREREG_CL 3.1) and its gates (each its own process; `leakage` loads SHARP):
   ```bash
   $PY -m e2e.captions run                  # results/cl/descriptions.jsonl (5,000 images)
   $PY -m e2e.captions determinism          # gate_caption_determinism.json
   $PY -m e2e.captions leakage              # gate_leakage.json
   ```
2. Materialize the turn-2 prompts and the prompt gates, per arm (no model is run; ranks missing
   queries through `python -m e2e.retrieval rank` in a subprocess):
   ```bash
   $PY -m e2e.turn2_prompts build --arm qwen35_08b    # also llama3b, qwen35_9b
   ```
   Writes `results/cl/prompts_turn2_<arm>.jsonl`, `gate_prompts_<arm>.json`, `prompt_counts.json`.
3. Turn-2 generation on Colab (T2, then T2R re-queries), per arm; the launcher refuses prompts whose gate
   is not a pass (details in `colab/README.md`, "Turn 2 of the closed loop"):
   ```bash
   colab/build_bundle.sh
   colab/launch.sh --arm llama3b --stage cl --dry-run
   colab/launch.sh --arm llama3b --stage cl
   ```
   The launcher prints the install command; rows go to `/Volumes/Barracuda/pmc_sharp_e2e/gen/cl/<arm>/{T2,T2R}.jsonl`.
4. Control C3 (random-direction index, retrieval only; DEVIATIONS_CL CL-D3):
   ```bash
   $PY -m e2e.retrieval c3                  # results/cl/c3_meta.json, rankings_c3.jsonl (runs e2e.c3_texts itself)
   ```
5. Score and report:
   ```bash
   $PY -m e2e.score_cl score                # all three arms -> results/cl/cl_results.json
   $PY -m e2e.report_cl                     # -> results/cl/report_cl.md
   ```
6. Independent recompute: a separate script that re-derives the turn-2 results and the `qwen35_9b`
   turn-1 hypothesis rows from the raw files and compares them leaf by leaf with the scorer JSONs
   (it imports only `e2e.turn2` and SHARP's `vab`, not the scorers). It writes next to itself:
   ```bash
   PYTHONPATH=$PWD $PY results/cl/_independent/recompute.py run        # -> results/cl/_independent/recompute.json
   PYTHONPATH=$PWD $PY results/cl/_independent/recompute.py compare    # -> results/cl/_independent/compare.md
   ```
   The recorded `compare.md` has MISMATCH 0 over the three turn-2 arms and the turn-1 `qwen35_9b` rows
   (its Summary table). The shipped `results/` files, this script and `compare.md` are committed.

## Documents

| file | what it is |
|---|---|
| `PREREG.md` | turn-1 contract (v1.2): hypotheses, sampling, metrics, analysis plan, gates |
| `ADDENDUM_9B.md` | post hoc addition of the `qwen35_9b` arm (written before any 9B output) |
| `PREREG_CL.md` | turn-2 (closed-loop) contract (v1.2; v1.0 written 2026-11-25) |
| `DEVIATIONS.md` | deviations from `PREREG.md` (D1: llama3b on Colab CUDA) |
| `DEVIATIONS_CL.md` | deviations from `PREREG_CL.md` (CL-D1 to CL-D3, scorer notes) |
| `IMPLEMENTATION_BRIEF.md` | how turn 1 was built (written first; it predates turn 2, the 9B arm and most of `e2e/`) |
| `colab/README.md` | the Colab generation package |

## Tests

Three separate pytest invocations, because one process may load only one of the two thesis repos
(both define a top-level `src`):

```bash
$PY -m pytest -q tests/common   # neither repo (SHARP-loading checks run in subprocesses)
$PY -m pytest -q tests/pmc      # loads PMC
$PY -m pytest -q tests/sharp    # loads SHARP
```

Most tests use synthetic fixtures and need no GPU or network, but not all of them are self-contained:
`tests/common/test_bridges.py` imports the sibling SHARP and PMC repos (`config.SHARP_ROOT`,
`config.PMC_ROOT`); `tests/common/test_colab_bundle.py` and `tests/common/test_colab_cl.py` read SHARP's
`src/` through `config.SHARP_ROOT`; `tests/common/test_colab_keepalive.py:406-408` runs the 0.8.0
toolbundle interpreter under `/tmp` and skips itself when it is absent (it is absent now: 1 skip in
`tests/common`). No test, as far as read here, needs the external volume; not verified exhaustively.
The three groups cannot be collected in one process (`e2e.SrcConflictError`).

## Known deviations (`DEVIATIONS.md`)

- D1: `llama3b` is generated on Colab CUDA instead of local MPS (local run crashed under memory
  pressure). It ran on a T4 obtained through the browser bridge after CLI GPU assigns returned 503,
  so cross-arm comparisons differ in device as well as model.

## Thesis mapping

Matches Table A.4 (`tab:app-repro-thesisexp`, the thesis manuscript, not included in this repository).
Scorers are under `e2e/`, results under `results/`. Table numbers are those of the thesis manuscript.

| thesis element | label | scorer / report module | result file and key | recompute |
|---|---|---|---|---|
| Table 5.2 (a) turn 1 | `tab:disc-agent` | `score.py` | `e2e_results.json`: `arms.<arm>.hypotheses` | `cl/_independent/recompute.py` rechecks only `qwen35_9b` turn 1 (`compare.md`, "turn-1 qwen35_9b") |
| Table 5.2 (b) turn 2 | `tab:disc-agent` | `score_cl.py` | `cl/cl_results.json`: `arms.<arm>.cells`, `.hypotheses` | `recompute.py` (3 arms) -> `cl/_independent/compare.md` |
| B.10 turn-1 cells | `tab:app-agent-cells` | `score.py`, `report.py` | `e2e_results.json`: `arms.*.hypotheses.cells`, `arms.*.R.configs`, `arms.*.R.text_oracle` | 9B arm only |
| B.11 turn-1 sensitivity | `tab:app-agent-sens` | `score.py`, `report.py` | `e2e_results.json`: `arms.*.hypotheses.comparisons`, `arms.*.sensitivity.{S1,S2,pmc_thesiscal,rerank}` | 9B arm only |
| B.12 turn-1 tool calls, cost | `tab:app-agent-tool` | `score.py`, `report.py` | `e2e_results.json`: `arms.*.R.configs`, `arms.*.N.configs`, `arms.*.gate`, `arms.*.cost` | 9B arm only |
| B.13 turn-2 decomposition | `tab:app-agent-t2` | `score_cl.py`, `report_cl.py` | `cl/cl_results.json`: `arms.*.cells`, `arms.*.diagnostics` | `compare.md` |
| B.14 turn-2 controls | `tab:app-agent-ctrl` | `score_cl.py`, `report_cl.py` | `cl/cl_results.json`: `arms.*.controls.{C1,C2,C3,C4}`; C3 share = `report_cl.py::c3_share` | `compare.md`; C3 inputs `cl/c3_meta.json`, `cl/rankings_c3.jsonl` |

Rendered reports: `results/report.md` (turn 1), `results/cl/report_cl.md` (turn 2). The key paths are the
ones named in the `% src:` comments of `appendix_b_tables.tex`, `ch5_discussion.tex`; Table 5.2's own key
paths are coarse here and not re-derived. Plans and deviations (Table A.4 row "실험 계획·이탈 기록"):
`PREREG.md`, `ADDENDUM_9B.md`, `PREREG_CL.md`, `DEVIATIONS.md`, `DEVIATIONS_CL.md`. "9B arm only" in the
recompute column: `compare.md` recomputes turn 1 of `qwen35_9b` only (its Summary table), not of the
other two arms.

## Frozen files

The code is frozen: its SHA-256 is recorded in result JSONs and in Colab `environment.json` files, so
changing a byte means re-scoring or re-generating before the code can be called the same. Do not edit,
move, rename or delete these. Classes follow section 3.1 of
a code-structure audit kept in the private research vault (not included); hashes were re-checked there on
2026-11-27 and match current files, except where noted.

| class | files | where the hash is recorded |
|---|---|---|
| (iii) decides a generation row or its inputs | `e2e/{__init__,config,policy,sharp_bridge,agent}.py` | `agent_code_sha256` in `bundle_manifest` of the Colab `environment.json` files (`gen/{llama3b,qwen35_9b}/`, `gen/cl/<arm>/`), and in the bundle `/Volumes/Barracuda/pmc_sharp_e2e/colab/MANIFEST.txt` |
| (iii) inputs, rankings, captions, turn-2 prompts | `e2e/{sample,asr,retrieval,retrieval_core,pmc_bridge,captions,turn2_prompts,turn2}.py` | covered by `experiment_code_sha256` (below); their outputs are hashed in `inputs_sha256` of the result JSONs |
| (iii) Colab generation | `colab/{driver,pmc_driver_core,cl_gen}.py` | `driver_sha256`, `core_sha256` in the same `environment.json` files; `experiment_code_sha256` |
| (ii) scorers and reports | `e2e/{score,score_inputs,score_stats,score_retrieval_cost,score_cl,report,report_cl,retrieval_c3,c3_texts}.py` | `provenance.code_sha256` of `results/e2e_results.json` (score, score_inputs, score_stats, score_retrieval_cost, policy, agent, config) and of `results/cl/cl_results.json` (score_cl, report_cl, score_stats, turn2, config); first 12 hex digits also in `results/report.md` section 8 and `results/cl/report_cl.md` "Provenance". `retrieval_c3.py`, `c3_texts.py` are class (ii) per the audit; no recorded hash of them was located here |
| (ii) independent recompute | `results/cl/_independent/recompute.py` | `code_sha256` in `results/cl/_independent/recompute.json`; path in `compare.md` |
| (ii) turn-1 Colab code | `colab/_pre_cl_backup/{driver,pmc_driver_core}.py` | `driver_sha256` `a8a0ad68...`, `core_sha256` `570c7bec...` in `gen/{llama3b,qwen35_9b}/environment.json` |
| (ii) records | `DEVIATIONS.md` (hash in `results/report.md`) | `results/report.md` ("`DEVIATIONS.md` (sha256 d43d968e459d)") |
| (i) nothing recorded | `colab/{launcher,launch_plan,colab_calls,keepalive,list_endpoints,bundle_tools,validate_gen}.py`, `colab/*.sh`, the READMEs, `IMPLEMENTATION_BRIEF.md`, `tests/**` | none |

- **`colab/_pre_cl_backup/`** is not a stale copy. Its `driver.py` and `pmc_driver_core.py` are the only
  copy of the Colab code that generated turn 1 for `llama3b` and `qwen35_9b`: their SHA-256 equal the
  values in those two `gen/*/environment.json`, while the current `colab/driver.py` (`357e81aa...`) and
  `colab/pmc_driver_core.py` (`59f2ea7b...`) are the ones the turn-2 generations record. The other files
  there, and `SHA256SUMS`, are the pre-turn-2 snapshot of the whole `colab/` folder.
- **Bound to the SBL experiment.** `e2e/**` and `colab/{driver,pmc_driver_core,cl_gen}.py` are the
  `experiment_code_sha256` group of the Colab bundle (`GROUPS["experiment_code"]`, `colab/bundle_tools.py:181-185`). The six
  generation `environment.json` files of `sharp_bfcl_live` record that digest, and its
  `sbl_results.json` hashes those files. Editing `e2e/**` therefore also invalidates the recorded
  provenance of `sharp_bfcl_live`, not only this experiment's.
- Turn-2 generation records `experiment_code_sha256` `b1fe5955...`, which differs from the current
  bundle MANIFEST value (`2ed2376d...`); `agent_code`, driver and core are equal. No per-run MANIFEST
  was kept, so which file changed in between is not established. The recorded turn-1 `llama3b`
  `agent_code_sha256` (`2d7aa6dd...`) also differs from the current `3f3fd0d5...`; `qwen35_9b` turn 1
  equals it. The `qwen35_08b` turn-1 rows were generated locally on MPS; its `environment.json` was
  written after the run and holds no code hash.
- The PREREG, ADDENDUM and DEVIATIONS files other than `DEVIATIONS.md` carry no recorded hash but are
  append-only records.

## Not committed

The shipped `results/` files are committed. Not included are the large artifacts that lived on
`/Volumes/Barracuda/pmc_sharp_e2e/` (wavs, N-best, indexes, `gen*`, logs, HF cache, Colab bundle);
they are regenerated by the steps above.
