# multimodal-ai-agent-thesis

Reproduction package for the master's thesis

- 교차 모달 정렬 및 선택적 복구를 통한 멀티모달 AI 에이전트 설계
- *Design of Multimodal AI Agents via Cross-Modal Alignment and Selective Repair*

Se Hun Kim, Korea University, 2027.

This repository holds the scripts, the cited result files and the two experiments that were added for the thesis. The manuscript itself is not included.

## Companion repositories

The two method chapters have their own repositories. This repository does not contain their code. The PMC repository is public; the SHARP repository is private until its review ends.

| thesis chapter | repository |
|---|---|
| Chapter 3: PMC (cross-modal alignment) | https://github.com/sehoon787/PMC |
| Chapter 4: SHARP (selective repair) | https://github.com/sehoon787/SHARP (release pending) |

## Which folder backs which thesis part

| thesis part | folder |
|---|---|
| Section 5.2, integrated evaluation (PMC x SHARP, 2x2, closed loop, 9B addendum) | `experiments/pmc_sharp_e2e/` |
| Section 4.5.5, held-out evaluation (SHARP on spoken BFCL v3 live) | `experiments/sharp_bfcl_live/` |
| Appendix A, reproduction of tables and figures | `scripts/` and `results/` |

`results/snapshot/` holds the cited numbers of chapters 3 and 4 (copied from the two companion repositories; `results/snapshot/MANIFEST.tsv` records each file's SHA-256 and the table or figure that cites it; a few files have two rows, where the later row records post-freeze drift of the original in the companion repository, and the shipped file is the row whose hash matches). Its path columns name locations in the author's private research repository, not in this one.

## Quick start

```bash
python3 -m pip install matplotlib==3.10.9 numpy   # only for the figure scripts; the committed figures/*.pdf were made with 3.10.9 (other versions differ byte-wise)
python3 scripts/reproduce_tables.py          # recompute the 17 numeric tables from results/snapshot (no external repo needed)
python3 scripts/reproduce_all.py             # the same, through the runner
```

Expected: `PASS=763  MISMATCH=0  SKIP(C군)=2` at the end of `reproduce_tables.py`.

Figures and the number audit read local checkouts of the companion repositories (`SHARP_ROOT` needs access to the SHARP checkout, which is not yet released):

```bash
export PMC_ROOT=/path/to/PMC
export SHARP_ROOT=/path/to/SHARP
python3 scripts/make_ch3_figures.py          # needs PMC_ROOT
python3 scripts/make_ch4_figures.py          # needs SHARP_ROOT
python3 scripts/make_ch2_figure.py           # no external input
python3 scripts/reproduce_all.py --full      # tables + figures + audit (the audit needs paper/chapters/*.tex, not included)
```

Without `PMC_ROOT` / `SHARP_ROOT` these scripts stop with a message that says which variable is missing. Figures are written to `figures/` (override with `THESIS_FIGURES_OUT`). `figures/` holds the six reference PDFs the three `make_*` scripts write. `reproduce_all.py --full` regenerates each script's figures in a temporary directory and compares them byte-for-byte with `figures/` (MATCH / DIFFERS); running a `make_*` script directly overwrites `figures/`, and `git diff` then shows any difference.

Experiment test suites (details and run order in each experiment's README). Two caveats, both verified: some tests call `git rev-parse HEAD`, so run them inside a git checkout; and `tests/common/test_colab_bundle.py::test_the_unpacked_bundle_builds_the_same_prompts_as_the_working_tree` strips `SHARP_ROOT` from the environment and relies on the monorepo default (`<parent of this repo>/icassp2027/current/sharp_slu`), so it fails in this standalone layout (458 of 459 pass in `tests/common`) unless that path exists.

```bash
PY=~/.cache/pmc_sharp_e2e_venv/bin/python     # any venv with the packages in experiments/pmc_sharp_e2e/requirements-local.txt
export PMC_ROOT=/path/to/PMC SHARP_ROOT=/path/to/SHARP
cd experiments/pmc_sharp_e2e
$PY -m pytest -q tests/common; $PY -m pytest -q tests/pmc; $PY -m pytest -q tests/sharp   # separate runs: one process may load only one of PMC / SHARP
cd ../sharp_bfcl_live
$PY -B -m pytest -q -p no:cacheprovider -c pytest.ini --rootdir=. tests
```

The independent recompute scripts under `experiments/*/results/**/_independent/` read raw inputs (manifests, rankings, generation rows) that are not shipped, and write next to themselves, so they cannot be run from this package alone.

## Environment variables

| variable | meaning | used by |
|---|---|---|
| `PMC_ROOT` | checkout of the PMC repository | figure script ch3, number audit, `pmc_sharp_e2e` |
| `SHARP_ROOT` | checkout of the SHARP repository | figure script ch4, number audit, `pmc_sharp_e2e`, `sharp_bfcl_live` (`sharp_bridge.py`) |
| `DATA_ROOT` | data volume of `pmc_sharp_e2e` (default `/Volumes/Barracuda/pmc_sharp_e2e`) | `pmc_sharp_e2e` |
| `THESIS_FIGURES_OUT` | output folder of the figure scripts | `scripts/make_ch*_figure*.py` |

## Frozen files and hard-coded paths

Files whose SHA-256 is recorded in result JSONs, `SHA256SUMS` or the snapshot manifest are kept byte-identical to the research repository, because a changed byte would mean the cited result no longer matches its code. This covers every `.py`, the pre-registrations and `DEVIATIONS*.md` under `experiments/`, the result JSONs and `results/snapshot/`. They therefore keep the author's original paths:

- `experiments/sharp_bfcl_live/bfcl_live/common.py` and `data_card.py` fix the data root to `/Volumes/Barracuda/sharp_bfcl_live`; `speech_bridge.py`, `asr.py` and `synth.py` name home-directory paths or venvs of the author. Edit a copy if you rerun them.
- `experiments/pmc_sharp_e2e/colab/colab_calls.py` (and the `_pre_cl_backup` copy) names a local safety-script directory of the author's monorepo.
- `e2e_results.json`, `cl_results.json`, `sbl_results.json`, `recompute.json` and the `compare.md` files record absolute input paths of the author's machine inside their provenance blocks.
- `experiments/sharp_bfcl_live/PREREG_SBL.md` cites a folder (`../sharp_a2t/`) that is not part of this repository.

## What is not included

- Model outputs, generation rows, rankings and prompts (only the result files the thesis cites are kept).
- Audio (SpokenCOCO shards, synthesized BFCL speech, wavs), Whisper N-best files and retrieval indexes. They live on external storage; the experiments read them from `DATA_ROOT` or the hard-coded roots above, so the pipelines cannot be rerun end to end from this repository alone.
- The thesis manuscript (LaTeX), template and presentation.
- Model weights and API/Colab credentials.

## Licence

The code is released under the MIT licence (`LICENSE`). The licence covers the code only. The datasets and models used keep their own licences: SpokenCOCO CC BY-SA 4.0, BFCL Apache-2.0, BLIP BSD-3-Clause, Kokoro Apache-2.0.
