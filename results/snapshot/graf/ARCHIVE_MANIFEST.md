---
date: 2026-07-15
project: GRAF (Gated Reasoning-Audio Fusion)
status: CLOSED
reason: gate mechanism proven non-adaptive; class-level routing not a meaningful lever
---

# Archive: GRAF — Gated Reasoning-Audio Fusion

## Status: CLOSED (2026-07-15)

Confidence-gated multimodal SLU over RoBERTa-base with frozen-LLM CoT reasoning,
WavLM audio, and CLIP visual branches. Gate formula: `g = 0.1 + 0.9 * sigmoid(gate_mlp(...))`.

## Headline Results (all fairness-verified, 5-seed)

| Dataset    | Condition        | WF1          | Note                          |
|------------|-----------------|--------------|-------------------------------|
| MIntRec2.0 | text+reason     | 62.80 ± 0.53 | efficient-regime SOTA         |
| MIntRec2.0 | trimodal        | 64.55        | > Qwen2-VL-7B SFT (63.51)    |
| MIntRec1   | trimodal        | 76.15 ± 1.10 | ties MVCL-DAF++ 76.18         |
| MELD-DA    | trimodal        | 58.74 ± 0.32 | below WDMIR (IJCAI 2025) 62.16 WF1; note: SDIF-DA does not evaluate MELD-DA and its "DA" = Data Augmentation, not Dialogue Act — the "63.19" figure previously cited here does not appear in any verified source (corrected 2026-07-15) |
| IEMOCAP-DA | text+reason+aud | 75.31        | —                             |

## Gate Diagnosis (reason for closure)

1. **Gate collapse**: g_audio ≈ 0.999, g_reason ≈ 0.999 constant across all samples/classes.
2. **λ_nec sweep (BCE supervision)**: gate collapses to floor (0.10) instead of becoming adaptive.
   WF1 unchanged (64.76 → 64.61, Δ = −0.15).
3. **Oracle-gate sweep (MELD, 2026-07-06)**: adaptive 58.74 vs fixed g=1.0 58.17 (Δ = 0.57, not a lever).
4. **Per-class oracle**: +0.08 (MIntRec2), +2.33 (MELD), +2.98 (MIntRec1), +0.43 (IEMOCAP).
5. **Per-sample oracle ceiling**: +8–9pp across all datasets — but unreachable by current gate.
6. **Correlation**: text_f1 vs tri_f1 r = 0.91 — encoder dominates, not the gate.
7. **Text-weak vs text-strong group t-test**: p > 0.10 on all datasets — class difficulty does not
   predict whether multimodal helps.

**Conclusion**: gate is not a lever. The encoder is the primary driver of per-class performance.
Class-conditional gating is statistically insignificant. Per-sample routing has a large ceiling
(8–9pp) but the sigmoid gate_mlp cannot learn it from CE loss alone, and BCE supervision causes
floor collapse rather than adaptive behavior.

## Key Files

- `src/graf/` — model, gate, branches, train loop, data loader
- `config/` — dataset configs + modality presets (incl. nec_gate_01..10)
- `scripts/run_nec_sweep.py` — λ_nec sweep driver
- `scripts/regime_table.py` — 2×2 regime diagnostic
- `docs/METHODOLOGY_v4.md` — final methodology (C→A arc, necessity-supervised gating)
- `docs/METHODOLOGY_v3.md` — previous encoder-centric methodology
- `docs/RESEARCH_NOTES_2026-07-04.md` — full experiment log
- `results/seeds/` — all per-seed test JSONs + gatestats
- `results/regime/` — PN-clean regime data
- `paper/` — ICASSP 2027 draft (incomplete)
- `reproduce.py` — reproduction entry point
- `CHANGELOG.md` — full research history

## Reproduce

```bash
cd icassp2027/archive/2026-07-15-graf-gated-reasoning-fusion/
python reproduce.py config/mintrec2.yaml --modalities config/modalities/trimodal_robust.yaml --seed 0
```

## Kill List (approaches proven negative, do not revisit)

- FPG-lite (verbalize prosody as text): p=0.033, falsified
- VIB denoising: −1.73 WF1 (>3σ negative)
- Label-desc contrastive: within 1σ noise
- Wavelet-DWT descriptor: does not beat WavLM mean-pool
- Face-AU CLIP crop (MELD): −0.71 vs scene-CLIP
- BCE gate supervision (λ_nec): floor collapse, not adaptive
