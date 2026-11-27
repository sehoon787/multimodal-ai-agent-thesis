# Notes after the scoring run (2026-11-26, after 18:39:47 KST)

These notes come from the architect review of the finished experiment (APPROVE, no blocking issue). No result, rule, sample or code changed.

`DEVIATIONS_SBL.md` and `data_card.md` are left as they are, because `sbl_results.json` records their sha256 among its inputs. Each correction therefore lives here instead.

## 1. Duplicate cross-category pairs

The 16:01 entry of `DEVIATIONS_SBL.md` says "The report states the pairs". `report_sbl.md` cites that entry's heading but does not list the pairs. They are:
- `live_simple_29-7-2` = `live_irrelevance_118-7-8`
- `live_multiple_262-125-1` = `live_irrelevance_565-173-0`

The two items in a pair have identical text and functions but opposite gold. Both items stay in the analysis.

## 2. Eligible counts in data_card.md

Lines 81 and 157 of `data_card.md` describe the pools after rules (a)-(e): 967 live_multiple and 603 live_irrelevance ids. The `results/eligible_*.json` files now hold the pools after rules (a)-(f): 966 and 597. Every sample was drawn from the (a)-(f) pools. `sample_provenance.json` records the sha256 of both versions.

## 3. Devices per pass

The devices come from the Runs tables in `report_sbl.md`:

| backbone | pass 1 | pass 2 |
|---|---|---|
| qwen35_08b | L4 | RTX PRO 6000 Blackwell (G4) |
| llama3b | L4 | L4 |
| qwen35_9b | A100-SXM4-40GB | L4 |

PREREG sec. 8 allows any of L4, G4 or A100 for each run. Pass 2 is a new run, not a resumed one: it has its own prompts sha and its own 10/10 equivalence check. No deviation entry is needed.

## 4. Smoke format check (gate 4)

In all six runs the launcher's automated smoke validation passed before its automatic GO. The GOs were at 11:09:12, 11:47:19, 12:24:51, 13:01:40, 13:16:25 and 17:58:58.

The manual look at the smoke outputs came at most one minute after each GO, not before it. The 11:10 entry records this for the first run only, and it applies to all six.

## 5. Correction to the header note: which hashes `sbl_results.json` records

The note at line 5 says that `sbl_results.json` records the sha256 of both `DEVIATIONS_SBL.md` and `data_card.md` among its inputs. Only the first is true. Re-checked on 2026-11-27 with `shasum -a 256` and `grep -rl` over `results/`:
- `DEVIATIONS_SBL.md` has sha256 `b3c6872865bbab52577d80c8c49ee1d4e3dd5b79a27a8905c9bc3e21e382aeaf`. It is recorded in `results/sbl_results.json` under `provenance.inputs_sha256`; it also appears in `report_sbl.md` and in `results/_independent/`.
- `results/data_card.md` has sha256 `39612ac8b6ca8709be6c045d689964b40095e096f20d566a7df27f7f78efe850`. That value appears in no file under `results/`, so `data_card.md` is not hash-bound by any result file. The file that was hash-recorded for the data card step is `bfcl_live/data_card.py` (sha256 `631c0c3ede6a2c5e40cecc9a5c7df140e53c6e8f550586d4a52a3043f4668abb`, in `results/sample_provenance.json`).

The reason that line 5 gives for leaving the two files as they are, a recorded sha256, therefore holds for `DEVIATIONS_SBL.md` only.

No result, rule, sample or code changed.
