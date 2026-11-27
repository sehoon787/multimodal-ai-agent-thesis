# GRAF 5-Seed Results (ACC / Weighted-F1 / Macro-F1)

> **Rebuild:** `/Users/sehunkim/Desktop/proj/my-research/.venv/bin/python3 icassp2027/current/graf/scripts/compile_metrics.py`  
> Re-run as more `fill_*.log` / prediction JSONs land. Metrics are recomputed exactly from archived per-seed prediction JSONs with sklearn (`accuracy_score`, `f1_score` average=`weighted`/`macro`), joined to gold labels from `current/graf/data/tclmap/*/test.tsv`; where JSONs are absent, values are parsed from the verifier `sklearn ACC/WF1/macroF1` log lines. std is population (ddof=0), matching the run SUMMARY tables.

### Protocol (test N, classes)

| Dataset | Test N | Classes | Notes |
|---|---|---|---|
| MELD-DA | 1998 | 12 | dialogue-act tags; rich text = text+reason |
| MIntRec1 | 445 | 20 | intent recognition |
| MIntRec2 | 2033 | 30 | intent recognition (in-scope test rows, oos=0) |
| MUStARD | 356 | 2 | binary sarcasm |
| IEMOCAP-DA | 1884 | 12 | dialogue-act; **NO reason / NO visual channel** — text+audio (+context) only |

Cells marked *pending* have no completed run yet. `*(n=k)*` flags fewer than 5 seeds.

### Pending / in-progress configs

- **IEMOCAP-DA / +reason** (T+A+R) — fill run empty/incomplete
- **IEMOCAP-DA / +context+reason** (T+A+ctx+R) — fill run not started
- **MUStARD / base/+audio/+visual (reason)** (T+R variants) — reason-side fill runs pending

## Accuracy

| Dataset | Config | Modality | Accuracy (mean±std) |
|---|---|---|---|
| MELD-DA | text+reason | T+R | 57.32±0.44 |
| MELD-DA | +audio | T+R+A | 58.23±0.29 |
| MELD-DA | +visual (no audio) | T+R+V | 57.14±0.29 |
| MELD-DA | +wavelet | T+R+Wav | 58.24±0.35 |
| MELD-DA | trimodal (T+R+A+V) | T+R+A+V | 58.95±0.25 |
| MIntRec1 | text+reason | T+R | 76.40±0.93 |
| MIntRec1 | +audio | T+R+A | 75.96±1.12 |
| MIntRec1 | +visual (no audio) | T+R+V | 77.12±1.35 |
| MIntRec1 | +wavelet | T+R+Wav | 74.74±1.83 |
| MIntRec1 | trimodal (T+R+A+V) | T+R+A+V | 76.81±1.01 |
| MIntRec2 | text+reason | T+R | 62.77±0.45 |
| MIntRec2 | +audio | T+R+A | 63.46±0.59 |
| MIntRec2 | +visual (no audio) | T+R+V | 64.11±0.58 |
| MIntRec2 | trimodal (T+R+A+V) | T+R+A+V | 64.87±0.43 |
| MUStARD | text+audio | T+A (no reason) | 59.66±2.53 |
| MUStARD | +audio+visual | T+A+V (no reason) | 63.99±4.36 |
| MUStARD | trimodal / full | T+R+A+V | 71.80±3.00 |
| IEMOCAP-DA | text+audio (no reason) | T+A | 73.33±0.75 |
| IEMOCAP-DA | +context | T+A+ctx | 71.66±0.60 |

## Weighted-F1

| Dataset | Config | Modality | Weighted-F1 (mean±std) |
|---|---|---|---|
| MELD-DA | text+reason | T+R | 57.06±0.35 |
| MELD-DA | +audio | T+R+A | 57.91±0.27 |
| MELD-DA | +visual (no audio) | T+R+V | 56.76±0.59 |
| MELD-DA | +wavelet | T+R+Wav | 57.82±0.41 |
| MELD-DA | trimodal (T+R+A+V) | T+R+A+V | 58.74±0.32 |
| MIntRec1 | text+reason | T+R | 76.15±1.10 |
| MIntRec1 | +audio | T+R+A | 75.64±1.07 |
| MIntRec1 | +visual (no audio) | T+R+V | 76.90±1.26 |
| MIntRec1 | +wavelet | T+R+Wav | 74.06±1.58 |
| MIntRec1 | trimodal (T+R+A+V) | T+R+A+V | 76.55±0.98 |
| MIntRec2 | text+reason | T+R | 62.80±0.47 |
| MIntRec2 | +audio | T+R+A | 63.20±0.61 |
| MIntRec2 | +visual (no audio) | T+R+V | 64.14±0.56 |
| MIntRec2 | trimodal (T+R+A+V) | T+R+A+V | 64.55±0.37 |
| MUStARD | text+audio | T+A (no reason) | 59.27±2.72 |
| MUStARD | +audio+visual | T+A+V (no reason) | 62.04±6.00 |
| MUStARD | trimodal / full | T+R+A+V | 71.62±3.30 |
| IEMOCAP-DA | text+audio (no reason) | T+A | 73.27±0.80 |
| IEMOCAP-DA | +context | T+A+ctx | 71.57±0.72 |

## Macro-F1

| Dataset | Config | Modality | Macro-F1 (mean±std) |
|---|---|---|---|
| MELD-DA | text+reason | T+R | 51.75±0.56 |
| MELD-DA | +audio | T+R+A | 52.54±0.38 |
| MELD-DA | +visual (no audio) | T+R+V | 50.63±1.02 |
| MELD-DA | +wavelet | T+R+Wav | 51.99±0.95 |
| MELD-DA | trimodal (T+R+A+V) | T+R+A+V | 51.86±0.46 |
| MIntRec1 | text+reason | T+R | 73.87±1.29 |
| MIntRec1 | +audio | T+R+A | 73.82±1.42 |
| MIntRec1 | +visual (no audio) | T+R+V | 74.54±1.47 |
| MIntRec1 | +wavelet | T+R+Wav | 71.12±1.24 |
| MIntRec1 | trimodal (T+R+A+V) | T+R+A+V | 74.14±1.28 |
| MIntRec2 | text+reason | T+R | 59.51±0.32 |
| MIntRec2 | +audio | T+R+A | 59.43±0.54 |
| MIntRec2 | +visual (no audio) | T+R+V | 60.84±0.55 |
| MIntRec2 | trimodal (T+R+A+V) | T+R+A+V | 60.73±0.48 |
| MUStARD | text+audio | T+A (no reason) | 59.49±2.57 |
| MUStARD | +audio+visual | T+A+V (no reason) | 62.88±5.45 |
| MUStARD | trimodal / full | T+R+A+V | 71.63±3.03 |
| IEMOCAP-DA | text+audio (no reason) | T+A | 70.09±0.53 |
| IEMOCAP-DA | +context | T+A+ctx | 68.36±0.59 |

