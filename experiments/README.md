# experiments/: index

Experiment code, pre-registrations and results behind thesis sections 4.5.5 and 5.2. Each folder is self-contained; start from its entry document.

| folder | thesis | status | entry document |
|---|---|---|---|
| `pmc_sharp_e2e/` | sec. 5.2, appendix B.3.1-B.3.2 | finished: PMC x SHARP end-to-end 2x2 (turn 1, closed-loop turn 2, 9B addendum); code, tests and results frozen | `pmc_sharp_e2e/README.md` (contract: `PREREG.md`, `PREREG_CL.md`) |
| `sharp_bfcl_live/` | sec. 4.5.5, appendix B.2.7 | finished and scored: SHARP on spoken BFCL v3 live, held-out evaluation; code, tests and results frozen | `sharp_bfcl_live/README.md` (contract: `PREREG_SBL.md`) |

Notes on this copy:
- It is a curated export of the private research repository. Only the result files the thesis cites are included; rankings, prompts, locks, backups and other intermediate files stay with the author.
- `sharp_bfcl_live/PREREG_SBL.md` line 19 cites `../sharp_a2t/README.md`. That folder (a closed, abandoned attempt that never ran ASR, sampling or generation) is not part of this repository. The pre-registrations and `DEVIATIONS*.md` files are frozen contracts and are kept unedited.
- Large data is outside the repository: `/Volumes/Barracuda/pmc_sharp_e2e/` and `/Volumes/Barracuda/sharp_bfcl_live/` in the author's setup. `pmc_sharp_e2e` reads its data root from `DATA_ROOT`; `sharp_bfcl_live` hard-codes `/Volumes/Barracuda/sharp_bfcl_live` (see its README, "Hard-coded paths").
- Several files carry home-directory or monorepo paths because their SHA-256 is recorded in result JSONs or bundle manifests. They are listed in the top-level README and must not be edited.

Environments: the package lists of the local venvs are `pmc_sharp_e2e/requirements-local.txt`, `sharp_bfcl_live/requirements-datacard.txt` and `sharp_bfcl_live/requirements-tts.txt`.
