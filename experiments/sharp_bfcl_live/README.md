# sharp_bfcl_live: SHARP on spoken BFCL v3 live (held-out evaluation)

Status: finished and scored (one scoring run, 2026-11-26). Thesis: sec. 4.5.5 and appendix B.2.7.
The contract is `PREREG_SBL.md` (v1.1); later decisions are in `DEVIATIONS_SBL.md`; corrections after scoring are in `NOTES_POST_SCORING.md` (append-only). If this file and `PREREG_SBL.md` disagree, `PREREG_SBL.md` wins.

The code under `bfcl_live/`, the results and the tests are frozen. This README only describes them.

Layout:
- `bfcl_live/`: the pipeline modules (`data_card`, `sample`, `synth`, `asr`, `records`, `prompts`, `prompt_gate`, `final`, `score`, `stats`, `report`, plus `common`, `conditions`, `sharp_bridge`, `speech_bridge`).
- `results/`: manifests, gate JSONs, records, prompts, final calls, `sbl_results.json`, `report_sbl.md`, `_independent/` (recompute).
- `tests/`, `pytest.ini`: CPU tests.
- Not in this folder: wavs, N-best files, generations and model weights (external data root below).

This folder is committed. Under `results/`, only the files the thesis cites are tracked (listed by path in the root `.gitignore`); the rest stays git-ignored by `**/results/*`.

## Environments

Three local venvs under `~/.cache/`. Package lists were captured on 2026-11-27, after the runs (the versions used at run time are in the result JSONs and `environment.json` files).

| venv | used for | package list |
|---|---|---|
| `~/.cache/sharp_bfcl_live_venv` | `data_card` (it holds `langdetect`; the only venv that does) | `requirements-datacard.txt` |
| `~/.cache/sharp_bfcl_live_tts_venv` | `synth` (kokoro 0.9.4, misaki, torch) | `requirements-tts.txt` |
| `~/.cache/pmc_sharp_e2e_venv` | `asr` (`bfcl_live/asr.py:3` names it) and the tests | `../pmc_sharp_e2e/requirements-local.txt` |

Which venv ran `sample`, `records`, `prompts`, `final`, `score`, `report` and `recompute.py` is not recorded in the code or the notes. Not verified. The tests, which import all of `bfcl_live`, pass under `pmc_sharp_e2e_venv`; `sharp_bfcl_live_venv` has no pytest and no numpy.

`data_card.py` imports `langdetect` inside a `try`: without it, it runs on without a warning and sets `HAVE_LD = False`, which excludes every ASCII item as "langdetect != en". Run it in `sharp_bfcl_live_venv`.

## External data root

`/Volumes/Barracuda/sharp_bfcl_live/` (`bfcl_live/common.py:13`, `DATA_ROOT`). Folders the pipeline reads or writes:

| folder | content |
|---|---|
| `data/` | BFCL v3 and v4 live files, `LICENSE`, `PROVENANCE.json`, HF API dump (input of `data_card`) |
| `wav/<category>/` | synthesized 24 kHz wavs (`synth`) |
| `nbest/<category>/` | SHARP N-best files (`asr`) |
| `gen/pass{1,2}/<arm>/` | `T2.jsonl` and `environment.json` of each Colab generation run (read by `score`) |
| `hf_home/` | `HF_HOME` for Kokoro (`synth.py` sets `HF_HOME` and `HF_HUB_OFFLINE=1`) |

The volume also holds other folders (`repo`, `gate_root`, `pkgcopy`, `smoke_nontest`, `tts_spike`, `pipeline.log`) that no step below needs, as far as this README knows.

SHARP itself is read from the companion SHARP repository, located by `SHARP_ROOT` (see "Hard-coded paths").

## Run order

Run every command from this folder. `PY_*` stands for the interpreter of the venv named in the step. Each step writes into `results/` or the data root; the gates are part of their steps. Subcommands below exist in the module code (`argparse`); none was run while writing this README.

| # | step | command | venv |
|---|---|---|---|
| 1 | data card, eligible pools (a)-(d) | `PY_DATACARD -m bfcl_live.data_card` | `sharp_bfcl_live_venv` |
| 2 | sample, manifests | `PY -m bfcl_live.sample` | not recorded (see above) |
| 3 | synthesis, then gate T | `PY_TTS -m bfcl_live.synth run --manifest results/manifest_<category>.jsonl` (per category), then `PY_TTS -m bfcl_live.synth determinism` | `sharp_bfcl_live_tts_venv` |
| 4 | ASR N-best, then gate A | `PY_ASR -m bfcl_live.asr run --category <category>` (per category), then `PY_ASR -m bfcl_live.asr determinism`; `PY_ASR -m bfcl_live.asr wer` for the WER file | `pmc_sharp_e2e_venv` |
| 5 | records | `PY -m bfcl_live.records build` | not recorded |
| 6 | prompts, pass 1 (A and oracle, plus a gate report per arm) | `PY -m bfcl_live.prompts pass1` | not recorded |
| 7 | generation, pass 1, per arm (Colab GPU) | from `../pmc_sharp_e2e`: `colab/launch.sh --arm <arm> --stage cl --prompts <this folder>/results/prompts/pass1/prompts.jsonl` | `pmc_sharp_e2e_venv` (launcher) |
| 8 | prompts, pass 2 (B), per arm | `PY -m bfcl_live.prompts pass2 --arm <arm> --pass1-out <pass-1 T2.jsonl>` | not recorded |
| 9 | generation, pass 2, per arm (Colab GPU) | as step 7, with `--prompts <this folder>/results/prompts/pass2/prompts_<arm>.jsonl` | as step 7 |
| 10 | final calls, per arm | `PY -m bfcl_live.final --arm <arm> --pass1-out <pass-1 T2.jsonl> --pass2-out <pass-2 T2.jsonl>` | not recorded |
| 11 | score | `PY -m bfcl_live.score` | not recorded |
| 12 | report | `PY -m bfcl_live.report` | not recorded |
| 13 | independent recompute | `python -I -B results/_independent/recompute.py --arms qwen35_08b llama3b` (phase 1; the script's docstring gives this form), then `python -I -B results/_independent/recompute.py --compare results/sbl_results.json` (phase 2, all arms; the docstring writes the path as `../sbl_results.json`, relative to `results/_independent/`; the `results/sbl_results.json` form from this folder is not verified) | not recorded |

Arms: `qwen35_08b`, `llama3b`, `qwen35_9b`. Categories: `simple`, `multiple`, `irrelevance`.

Notes on the steps:
- **Order constraint (audit finding 18).** `sample.py` reads `results/eligible_<category>.json` (the rule (a)-(d) pools written by `data_card.py`) and, as its last action, rewrites the same files in place to the (a)-(f) pools. The same file name therefore holds different content before and after step 2 (see `NOTES_POST_SCORING.md` sec. 2). `sample.py` refuses to start when a manifest or `sample_provenance.json` already exists; to sample again, regenerate the eligible files with `data_card.py` first.
- **Colab launcher (steps 7 and 9).** The GPU generation is not done in this folder. It uses the `--stage cl` path of the `pmc_sharp_e2e` launcher (`colab/launcher.py`; `PREREG_SBL.md` sec. 4), which needs the prompt file's `gate_prompts_<arm>.json` beside it, with the file's sha256. Its results land in `OUT_ROOT/<arm>_cl_<timestamp>/.../gen/cl/<arm>/{T2,T2R}.jsonl` (`OUT_ROOT` = `/Volumes/Barracuda/pmc_sharp_e2e/gen_colab`) and the launcher installs nothing itself. `score.py` reads `<data root>/gen/pass{1,2}/<arm>/T2.jsonl` and `environment.json`. How the files were copied there is not scripted in this folder. Not verified. The launcher's own rules (GPU only for training, watchdog, runtime release) are in `../pmc_sharp_e2e/README.md` and `../pmc_sharp_e2e/colab/README.md`.
- `synth` and `asr` also have internal subcommands (`_synth_subset`, `_decode`) that the gates call in fresh processes; do not run them by hand.
- `prompts pass1/pass2` and `final` accept `--results-dir`, `--nbest-root` and other overrides (see each module's `argparse`).
- `report.py` renders `report_sbl.md` from `sbl_results.json` only and imports no SHARP code.

## Tests

```
~/.cache/pmc_sharp_e2e_venv/bin/python -B -m pytest -q -p no:cacheprovider \
    -c <this folder>/pytest.ini --rootdir=<this folder> <this folder>/tests
```

Result recorded on 2026-11-27: 94 passed, 1 skipped (`test_speech.py:115`, a real-model test that needs `SBL_REAL_MODELS=1`). `test_records.py` reads the external volume (`/Volumes/Barracuda/sharp_bfcl_live/repo/...`) and skips when it is not mounted.

## Thesis mapping

| thesis element | code | results file and key path | independent check |
|---|---|---|---|
| Table 4.3 (`tab:sharp-external`), numbers in sec. 4.5.5 | `bfcl_live/score.py` (scoring, `stats.py`), `bfcl_live/report.py` | `results/sbl_results.json`: `arms.<arm>.categories.<simple\|multiple\|irrelevance>.conditions.{A,SHARP}.rate`; `hypotheses.H1.by_arm.<arm>.{diff,ci,ci_excludes_zero,p_mcnemar,p_holm,holm_reject}`; `hypotheses.{H2,H3}.by_arm.<arm>.{diff,ci,ci_excludes_zero,p_mcnemar}` (Holm applies to H1 only) | `results/_independent/recompute.py` (script), `recompute.json`, `compare.md` |
| Table B.9 (`tab:app-sharp-external`), numbers in appendix B.2.7 | same | `arms.<arm>.categories.*.diagnostics.{escalation.rate,guard_rejections.rate,repairs,harms,a_right_at_risk.rate}`, `.cost.SHARP.calls_per_item`, `.conditions.ORACLE.rate`, `.asr_gap.recovered_share`; `arms.<arm>.runs.{pass1,pass2}` (devices, tokens) | same |
| Counts, voices, fallback, gates, WER in B.2.7 | `sample.py`, `synth.py`, `asr.py` | `results/sample_provenance.json`, `synthesis_meta_<category>.json`, `gate_tts_determinism.json`, `gate_asr_determinism.json`, `asr_wer.json` | not covered by recompute |
| Report text | `bfcl_live/report.py` | `results/report_sbl.md` (read from `sbl_results.json` only) | none |

The provenance of every thesis number is also in the manuscript's `% src:` comments (not included in this repository). The scorer's own provenance is `sbl_results.json` `provenance.{inputs_sha256,code_sha256}`.

## Frozen files

Source: sec. 3.1 of the code-structure audit (a private research-vault note, not included), "bound by what" grades.

| grade | files | recorded where |
|---|---|---|
| (iii) touches generation or the sample | `bfcl_live/{prompts,records,conditions,sharp_bridge}.py` | `sbl_results.json` `provenance.code_sha256` |
| | `bfcl_live/data_card.py` | `results/sample_provenance.json` `data_card_py.sha256` (`631c0c3e...`) |
| | `bfcl_live/{sample,synth,asr,speech_bridge,common}.py` | no hash recorded |
| (ii) hash or path recorded | `bfcl_live/{score,stats,report,final,prompt_gate}.py` | `sbl_results.json` `provenance.code_sha256` (`score.py` `CODE_FILES`) |
| | `results/_independent/recompute.py` | `recompute.json` `script_sha256` |
| | `DEVIATIONS_SBL.md` | `sbl_results.json` `provenance.inputs_sha256` (`b3c68728...`) |
| | `PREREG_SBL.md` | `recompute.json` only |
| (i) no record | `tests/**`, `pytest.ini` | none |

Notes:
- `NOTES_POST_SCORING.md` and `results/data_card.md` carry no recorded hash (see its sec. 5). `NOTES_POST_SCORING.md` is append-only.
- Binding to `pmc_sharp_e2e`: all six generation runs ran from the `pmc_sharp_e2e` Colab bundle. Each `<data root>/gen/pass{1,2}/<arm>/environment.json` records the bundle digests (`bundle_manifest.experiment_code_sha256`, `agent_code_sha256`, `sharp_code_sha256`; `driver_sha256`, `core_sha256`), and `sbl_results.json` records the sha256 of those `environment.json` files as inputs. The experiment-code digest covers all of `../pmc_sharp_e2e/e2e/**` and `colab/{driver,pmc_driver_core,cl_gen}.py` (`colab/bundle_tools.py`). A one-byte change in `pmc_sharp_e2e/e2e/**` therefore breaks the match between those records and the current code for both experiments.
- The local-MPS `qwen35_08b` run of the sibling experiment has no code hash at generation time; this does not apply to SBL, whose generations all came from the Colab bundle.

## Hard-coded paths and loaders

Stated as they are; no code was changed (audit findings 7 and 8).
- The data root `/Volumes/Barracuda/sharp_bfcl_live` is defined twice, in `bfcl_live/common.py:13` and `bfcl_live/data_card.py:6`, with no override. `results/_independent/recompute.py:44` and `tests/test_records.py:17` carry their own copy.
- `bfcl_live/speech_bridge.py:8` fixes SHARP's location to an absolute path under the user's home directory (`SHARP_ROOT`).
- `bfcl_live/sharp_bridge.py` derives `SHARP_ROOT` from the folder layout and honours the environment variable `SHARP_ROOT`.
- Two SHARP loaders therefore exist. `sharp_bridge.py` registers SHARP's `src` package by file path, writes no `.pyc` and leaves `sys.path` as it found it (used by `sample`, `prompts`, `final`, `prompt_gate`, `score`, `conditions`). `speech_bridge.py` (used by `asr.py`) inserts three SHARP paths at the front of `sys.path` permanently, does not suppress `.pyc`, and ignores the `SHARP_ROOT` variable. Run `asr` with `python -B` so no bytecode is written into SHARP. No write into SHARP was observed.
