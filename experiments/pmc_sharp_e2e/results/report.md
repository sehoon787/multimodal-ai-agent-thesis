# PMC x SHARP end-to-end 2x2: results

Rendered from `e2e_results.json` only. Primary metric E2E@10 on the R set; contract: PREREG.md. Arms: `llama3b`, `qwen35_08b`, `qwen35_9b`.

## 1. Data

- R set (retrieval-needed requests, human speech): n = 1000 (PREREG: 1000).
- N set (no-call requests, BFCL irrelevance, TTS audio): n = 239, after excluding 1 of 240 items whose question matches `\b(photos?|pictures?|images?|pics?|sounds?|audio|music|songs?|videos?|clips?)\b`.
  - excluded `irrelevance_174`: "What are the most common chords in a pop song?" (matched: song)
- Backbone `llama3b`: meta-llama/Llama-3.2-3B-Instruct.
- Backbone `qwen35_08b`: Qwen/Qwen3.5-0.8B.
- Backbone `qwen35_9b`: Qwen/Qwen3.5-9B.

## 2. ASR (Whisper small.en, 5-best, R set)

WER of the human-read description against the gold caption, vab.norm on reference and hypotheses (n = 1000). The carrier phrase is not decoded, so these figures exclude it.

| ASR output | corpus WER | mean per-utterance WER | edits / reference words |
|---|---:|---:|---:|
| 1-best (rank 0) | 0.0577 | 0.0580 | 599 / 10373 |
| 5-best oracle | 0.0322 | 0.0320 | 334 / 10373 |
| Whisper's own pick | 0.0574 | 0.0575 | 595 / 10373 |

- Whisper's own pick differs from rank 0 on 28 utterances.
- Distinct hypotheses per utterance (by `vab.norm`): mean 2.279; count of utterances with 1 distinct: 140, 2 distinct: 544, 3 distinct: 230, 4 distinct: 69, 5 distinct: 17.
- ASR wall-clock: mean 9.185 s per utterance (single run, CPU).

## 3. Results per backbone

### 3.1 llama3b (meta-llama/Llama-3.2-3B-Instruct)

#### E2E@10 in the 2x2 (95% bootstrap CI, successes/n)

| agent | Vanilla (vanilla@norerank) | PMC (pmc_primary@norerank) |
|---|---:|---:|
| A (prompt A only) | 0.4240 [0.3940, 0.4550] (424/1000) | 0.5000 [0.4690, 0.5310] (500/1000) |
| B (PRIMARY) | 0.4270 [0.3970, 0.4580] (427/1000) | 0.5000 [0.4690, 0.5320] (500/1000) |

#### Hypotheses (E2E@10 on R, false-call indicator on N)

Paired bootstrap percentile 95% CI over items; b/c = discordant pairs (first-only / second-only); exact two-sided McNemar p. Holm-Bonferroni (alpha 0.05) over H1_A, H2_Van, H4; the other rows are outside the family (no Holm p).

| hypothesis | difference | 95% CI | b/c | McNemar p | Holm p | significant |
|---|---:|---:|---:|---:|---:|---:|
| H1 PMC effect, agent A: (PMC,A) - (Van,A) | +0.0760 | [+0.0490, +0.1030] | 134/58 | <0.0001 | <0.0001 | yes |
| H1 PMC effect, agent B: (PMC,B) - (Van,B) | +0.0730 | [+0.0460, +0.1000] | 130/57 | <0.0001 | - | - |
| H2 SHARP effect, Vanilla: (Van,B) - (Van,A) | +0.0030 | [-0.0030, +0.0090] | 6/3 | 0.5078 | 1.0000 | no |
| H2 SHARP effect, PMC: (PMC,B) - (PMC,A) | +0.0000 | [-0.0050, +0.0050] | 3/3 | 1.0000 | - | - |
| H3 interaction: (PMC,B) - (PMC,A) - (Van,B) + (Van,A) | -0.0030 | [-0.0110, +0.0050] | - | - | - | - |
| H4 restraint on N: FPR(B) - FPR(A) | +0.0000 | [+0.0000, +0.0000] | 0/0 | 1.0000 | 1.0000 | no |
| Combined: (PMC,B) - (Van,A) | +0.0760 | [+0.0490, +0.1030] | 134/58 | <0.0001 | - | - |

- p-values: exact two-sided McNemar test on the paired binary outcomes (E2E@10 for H1 and H2; the false-call indicator for H4). Bootstrap CIs describe effect size only.
- H2: Thesis-based prediction (Fig. 4.6, boundary #3): spoken-form free-text argument -> small or null gain except possibly Qwen3.5-0.8B.
- H3: CI containing 0 is reported as "no interaction detected", never as additivity proven.
- H3 in this run: the CI [-0.0110, +0.0050] contains 0: "no interaction detected".

#### Tool call and argument metrics, per config

| config | Tool-Call Acc | Arg EM | executed | query WER (corpus) | query WER (mean) | FPR (N) | any-call (N) |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 1.0000 | 0.2880 | 1000/1000 | 0.1692 | 0.1707 | 0.2259 | 0.2259 |
| PRIMARY | 1.0000 | 0.2740 | 1000/1000 | 0.1659 | 0.1680 | 0.2259 | 0.2259 |
| S1 | 1.0000 | 0.2740 | 1000/1000 | 0.1659 | 0.1680 | 0.8577 | 0.8577 |
| S2 | 1.0000 | 0.2740 | 1000/1000 | 0.1659 | 0.1680 | 0.2259 | 0.2259 |

#### Retrieval metrics, primary operating points (no-rerank)

| config | index@op | E2E@1 | E2E@5 | E2E@10 | E2E@100 | E2E-strict@10 | Recall@10 (executed) | ANN fidelity |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A | vanilla@norerank | 0.1360 | 0.3090 | 0.4240 | 0.8140 | 0.1340 | 0.4240 | 0.5672 |
| PRIMARY | vanilla@norerank | 0.1370 | 0.3140 | 0.4270 | 0.8190 | 0.1260 | 0.4270 | 0.5679 |
| S1 | vanilla@norerank | 0.1370 | 0.3140 | 0.4270 | 0.8190 | 0.1260 | 0.4270 | 0.5679 |
| S2 | vanilla@norerank | 0.1370 | 0.3140 | 0.4270 | 0.8190 | 0.1260 | 0.4270 | 0.5679 |
| A | pmc_primary@norerank | 0.1880 | 0.3880 | 0.5000 | 0.8360 | 0.1660 | 0.5000 | 0.6154 |
| PRIMARY | pmc_primary@norerank | 0.1880 | 0.3920 | 0.5000 | 0.8440 | 0.1580 | 0.5000 | 0.6170 |
| S1 | pmc_primary@norerank | 0.1880 | 0.3920 | 0.5000 | 0.8440 | 0.1580 | 0.5000 | 0.6170 |
| S2 | pmc_primary@norerank | 0.1880 | 0.3920 | 0.5000 | 0.8440 | 0.1580 | 0.5000 | 0.6170 |

#### Reference row: text-oracle agent (gold caption + carrier as the transcript, prompt A)

Tool-Call Acc 1.0000, Arg EM 0.4440, executed 1000/1000.

| config | index@op | E2E@1 | E2E@5 | E2E@10 | E2E@100 | E2E-strict@10 | Recall@10 (executed) | ANN fidelity |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| text oracle | vanilla@norerank | 0.1490 | 0.3260 | 0.4500 | 0.8370 | 0.2180 | 0.4500 | 0.5754 |
| text oracle | vanilla@rerank | 0.2970 | 0.5710 | 0.6730 | 0.9210 | 0.3200 | 0.6730 | 0.8147 |
| text oracle | pmc_primary@norerank | 0.1990 | 0.4120 | 0.5170 | 0.8610 | 0.2570 | 0.5170 | 0.6251 |
| text oracle | pmc_primary@rerank | 0.3010 | 0.5780 | 0.6830 | 0.9450 | 0.3220 | 0.6830 | 0.9038 |
| text oracle | pmc_thesiscal@norerank | 0.1930 | 0.4090 | 0.5140 | 0.8630 | 0.2540 | 0.5140 | 0.6244 |
| text oracle | pmc_thesiscal@rerank | 0.3020 | 0.5790 | 0.6840 | 0.9470 | 0.3240 | 0.6840 | 0.9035 |

#### Retrieval metrics, remaining operating points

| config | index@op | E2E@1 | E2E@5 | E2E@10 | E2E@100 | E2E-strict@10 | Recall@10 (executed) | ANN fidelity |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A | vanilla@rerank | 0.2740 | 0.5370 | 0.6410 | 0.9020 | 0.2100 | 0.6410 | 0.8055 |
| PRIMARY | vanilla@rerank | 0.2750 | 0.5360 | 0.6460 | 0.9050 | 0.2030 | 0.6460 | 0.8060 |
| S1 | vanilla@rerank | 0.2750 | 0.5360 | 0.6460 | 0.9050 | 0.2030 | 0.6460 | 0.8060 |
| S2 | vanilla@rerank | 0.2750 | 0.5360 | 0.6460 | 0.9050 | 0.2030 | 0.6460 | 0.8060 |
| A | pmc_primary@rerank | 0.2760 | 0.5480 | 0.6520 | 0.9370 | 0.2140 | 0.6520 | 0.8976 |
| PRIMARY | pmc_primary@rerank | 0.2770 | 0.5480 | 0.6580 | 0.9410 | 0.2070 | 0.6580 | 0.8984 |
| S1 | pmc_primary@rerank | 0.2770 | 0.5480 | 0.6580 | 0.9410 | 0.2070 | 0.6580 | 0.8984 |
| S2 | pmc_primary@rerank | 0.2770 | 0.5480 | 0.6580 | 0.9410 | 0.2070 | 0.6580 | 0.8984 |
| A | pmc_thesiscal@norerank | 0.1840 | 0.3820 | 0.4950 | 0.8400 | 0.1660 | 0.4950 | 0.6150 |
| PRIMARY | pmc_thesiscal@norerank | 0.1850 | 0.3860 | 0.4930 | 0.8470 | 0.1580 | 0.4930 | 0.6168 |
| S1 | pmc_thesiscal@norerank | 0.1850 | 0.3860 | 0.4930 | 0.8470 | 0.1580 | 0.4930 | 0.6168 |
| S2 | pmc_thesiscal@norerank | 0.1850 | 0.3860 | 0.4930 | 0.8470 | 0.1580 | 0.4930 | 0.6168 |
| A | pmc_thesiscal@rerank | 0.2760 | 0.5480 | 0.6520 | 0.9370 | 0.2150 | 0.6520 | 0.8972 |
| PRIMARY | pmc_thesiscal@rerank | 0.2770 | 0.5480 | 0.6580 | 0.9420 | 0.2080 | 0.6580 | 0.8979 |
| S1 | pmc_thesiscal@rerank | 0.2770 | 0.5480 | 0.6580 | 0.9420 | 0.2080 | 0.6580 | 0.8979 |
| S2 | pmc_thesiscal@rerank | 0.2770 | 0.5480 | 0.6580 | 0.9420 | 0.2080 | 0.6580 | 0.8979 |

#### Sensitivity (pre-declared; same paired comparisons, outside the Holm family)

**S1**: B = S1, Van = vanilla@norerank, PMC = pmc_primary@norerank; E2E@10 cells: van_A 0.4240, pmc_A 0.5000, van_B 0.4270, pmc_B 0.5000.

| comparison | difference | 95% CI | b/c | McNemar p |
|---|---:|---:|---:|---:|
| H1 PMC effect, agent A: (PMC,A) - (Van,A) | +0.0760 | [+0.0490, +0.1030] | 134/58 | <0.0001 |
| H1 PMC effect, agent B: (PMC,B) - (Van,B) | +0.0730 | [+0.0460, +0.1000] | 130/57 | <0.0001 |
| H2 SHARP effect, Vanilla: (Van,B) - (Van,A) | +0.0030 | [-0.0030, +0.0090] | 6/3 | 0.5078 |
| H2 SHARP effect, PMC: (PMC,B) - (PMC,A) | +0.0000 | [-0.0050, +0.0050] | 3/3 | 1.0000 |
| H3 interaction: (PMC,B) - (PMC,A) - (Van,B) + (Van,A) | -0.0030 | [-0.0110, +0.0050] | - | - |
| H4 restraint on N: FPR(B) - FPR(A) | +0.6318 | [+0.5690, +0.6946] | 151/0 | <0.0001 |
| Combined: (PMC,B) - (Van,A) | +0.0760 | [+0.0490, +0.1030] | 134/58 | <0.0001 |

**S2**: B = S2, Van = vanilla@norerank, PMC = pmc_primary@norerank; E2E@10 cells: van_A 0.4240, pmc_A 0.5000, van_B 0.4270, pmc_B 0.5000.

| comparison | difference | 95% CI | b/c | McNemar p |
|---|---:|---:|---:|---:|
| H1 PMC effect, agent A: (PMC,A) - (Van,A) | +0.0760 | [+0.0490, +0.1030] | 134/58 | <0.0001 |
| H1 PMC effect, agent B: (PMC,B) - (Van,B) | +0.0730 | [+0.0460, +0.1000] | 130/57 | <0.0001 |
| H2 SHARP effect, Vanilla: (Van,B) - (Van,A) | +0.0030 | [-0.0030, +0.0090] | 6/3 | 0.5078 |
| H2 SHARP effect, PMC: (PMC,B) - (PMC,A) | +0.0000 | [-0.0050, +0.0050] | 3/3 | 1.0000 |
| H3 interaction: (PMC,B) - (PMC,A) - (Van,B) + (Van,A) | -0.0030 | [-0.0110, +0.0050] | - | - |
| H4 restraint on N: FPR(B) - FPR(A) | +0.0000 | [+0.0000, +0.0000] | 0/0 | 1.0000 |
| Combined: (PMC,B) - (Van,A) | +0.0760 | [+0.0490, +0.1030] | 134/58 | <0.0001 |

**pmc_thesiscal**: B = PRIMARY, Van = vanilla@norerank, PMC = pmc_thesiscal@norerank; E2E@10 cells: van_A 0.4240, pmc_A 0.4950, van_B 0.4270, pmc_B 0.4930.

| comparison | difference | 95% CI | b/c | McNemar p |
|---|---:|---:|---:|---:|
| H1 PMC effect, agent A: (PMC,A) - (Van,A) | +0.0710 | [+0.0440, +0.0980] | 131/60 | <0.0001 |
| H1 PMC effect, agent B: (PMC,B) - (Van,B) | +0.0660 | [+0.0390, +0.0930] | 127/61 | <0.0001 |
| H2 SHARP effect, Vanilla: (Van,B) - (Van,A) | +0.0030 | [-0.0030, +0.0090] | 6/3 | 0.5078 |
| H2 SHARP effect, PMC: (PMC,B) - (PMC,A) | -0.0020 | [-0.0080, +0.0030] | 3/5 | 0.7266 |
| H3 interaction: (PMC,B) - (PMC,A) - (Van,B) + (Van,A) | -0.0050 | [-0.0130, +0.0030] | - | - |
| H4 restraint on N: FPR(B) - FPR(A) | +0.0000 | [+0.0000, +0.0000] | 0/0 | 1.0000 |
| Combined: (PMC,B) - (Van,A) | +0.0690 | [+0.0420, +0.0960] | 131/62 | <0.0001 |

**rerank**: B = PRIMARY, Van = vanilla@rerank, PMC = pmc_primary@rerank; E2E@10 cells: van_A 0.6410, pmc_A 0.6520, van_B 0.6460, pmc_B 0.6580.

| comparison | difference | 95% CI | b/c | McNemar p |
|---|---:|---:|---:|---:|
| H1 PMC effect, agent A: (PMC,A) - (Van,A) | +0.0110 | [+0.0020, +0.0210] | 18/7 | 0.0433 |
| H1 PMC effect, agent B: (PMC,B) - (Van,B) | +0.0120 | [+0.0030, +0.0220] | 18/6 | 0.0227 |
| H2 SHARP effect, Vanilla: (Van,B) - (Van,A) | +0.0050 | [-0.0010, +0.0110] | 7/2 | 0.1797 |
| H2 SHARP effect, PMC: (PMC,B) - (PMC,A) | +0.0060 | [+0.0000, +0.0130] | 8/2 | 0.1094 |
| H3 interaction: (PMC,B) - (PMC,A) - (Van,B) + (Van,A) | +0.0010 | [+0.0000, +0.0030] | - | - |
| H4 restraint on N: FPR(B) - FPR(A) | +0.0000 | [+0.0000, +0.0000] | 0/0 | 1.0000 |
| Combined: (PMC,B) - (Van,A) | +0.0170 | [+0.0060, +0.0280] | 25/8 | 0.0046 |

#### Gate diagnostics

Firing signals of the escalated items (schema / ungrounded / contested and their combinations) and what the escalation call returned.

| set | gate | escalated | rate | schema | ungrounded | contested | schema+ungrounded | schema+contested | ungrounded+contested | schema+ungrounded+contested | B parses | B = NONE | B unparseable, not NONE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R | plain gate | 830/1000 | 0.8300 | 0 | 325 | 505 | 0 | 0 | 0 | 0 | 830 | 0 | 0 |
| R | A1 gate (decline-aware) | 830/1000 | 0.8300 | 0 | 325 | 505 | 0 | 0 | 0 | 0 | 830 | 0 | 0 |
| N | plain gate | 225/239 | 0.9414 | 185 | 30 | 10 | 0 | 0 | 0 | 0 | 191 | 26 | 8 |
| N | A1 gate (decline-aware) | 40/239 | 0.1674 | 0 | 30 | 10 | 0 | 0 | 0 | 0 | 40 | 0 | 0 |

Generations that hit the max_new_tokens cap:

| phase | rows | hit the cap |
|---|---:|---:|
| A_R | 1000 | 1 |
| A_N | 239 | 0 |
| A_textoracle_R | 1000 | 1 |
| B_R | 830 | 0 |
| B_N | 225 | 6 |

#### Cost per utterance

Machine: Colab Tesla T4, CUDA fp16 (LLM), Apple M1 CPU (ASR); single-run wall-clock figures on this machine; volatile, not a benchmark. The B call counts whenever the config's gate escalated, also where S2 then discards its output.

| set | config | LLM calls | prompt tokens | completion tokens | LLM s |
|---|---|---:|---:|---:|---:|
| R | A | 1.000 | 415.295 | 16.838 | 0.842 |
| R | PRIMARY | 1.830 | 753.098 | 31.233 | 1.568 |
| R | S1 | 1.830 | 753.098 | 31.233 | 1.568 |
| R | S2 | 1.830 | 753.098 | 31.233 | 1.568 |
| N | A | 1.000 | 411.096 | 4.598 | 0.392 |
| N | PRIMARY | 1.167 | 473.950 | 7.134 | 0.523 |
| N | S1 | 1.941 | 766.105 | 27.745 | 1.505 |
| N | S2 | 1.167 | 473.950 | 7.134 | 0.523 |

- ASR (R set): mean 9.185 s per utterance.

### 3.2 qwen35_08b (Qwen/Qwen3.5-0.8B)

#### E2E@10 in the 2x2 (95% bootstrap CI, successes/n)

| agent | Vanilla (vanilla@norerank) | PMC (pmc_primary@norerank) |
|---|---:|---:|
| A (prompt A only) | 0.4110 [0.3800, 0.4430] (411/1000) | 0.4830 [0.4500, 0.5140] (483/1000) |
| B (PRIMARY) | 0.4180 [0.3890, 0.4480] (418/1000) | 0.4820 [0.4500, 0.5140] (482/1000) |

#### Hypotheses (E2E@10 on R, false-call indicator on N)

Paired bootstrap percentile 95% CI over items; b/c = discordant pairs (first-only / second-only); exact two-sided McNemar p. Holm-Bonferroni (alpha 0.05) over H1_A, H2_Van, H4; the other rows are outside the family (no Holm p).

| hypothesis | difference | 95% CI | b/c | McNemar p | Holm p | significant |
|---|---:|---:|---:|---:|---:|---:|
| H1 PMC effect, agent A: (PMC,A) - (Van,A) | +0.0720 | [+0.0450, +0.1000] | 134/62 | <0.0001 | <0.0001 | yes |
| H1 PMC effect, agent B: (PMC,B) - (Van,B) | +0.0640 | [+0.0360, +0.0910] | 131/67 | <0.0001 | - | - |
| H2 SHARP effect, Vanilla: (Van,B) - (Van,A) | +0.0070 | [-0.0050, +0.0190] | 21/14 | 0.3105 | 0.6210 | no |
| H2 SHARP effect, PMC: (PMC,B) - (PMC,A) | -0.0010 | [-0.0090, +0.0080] | 9/10 | 1.0000 | - | - |
| H3 interaction: (PMC,B) - (PMC,A) - (Van,B) + (Van,A) | -0.0080 | [-0.0210, +0.0050] | - | - | - | - |
| H4 restraint on N: FPR(B) - FPR(A) | +0.0084 | [+0.0000, +0.0209] | 2/0 | 0.5000 | 0.6210 | no |
| Combined: (PMC,B) - (Van,A) | +0.0710 | [+0.0430, +0.0980] | 135/64 | <0.0001 | - | - |

- p-values: exact two-sided McNemar test on the paired binary outcomes (E2E@10 for H1 and H2; the false-call indicator for H4). Bootstrap CIs describe effect size only.
- H2: Thesis-based prediction (Fig. 4.6, boundary #3): spoken-form free-text argument -> small or null gain except possibly Qwen3.5-0.8B.
- H3: CI containing 0 is reported as "no interaction detected", never as additivity proven.
- H3 in this run: the CI [-0.0210, +0.0050] contains 0: "no interaction detected".

#### Tool call and argument metrics, per config

| config | Tool-Call Acc | Arg EM | executed | query WER (corpus) | query WER (mean) | FPR (N) | any-call (N) |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 0.9960 | 0.0640 | 996/1000 | 0.2960 | 0.2933 | 0.7950 | 0.8117 |
| PRIMARY | 0.9940 | 0.0900 | 994/1000 | 0.2391 | 0.2361 | 0.8033 | 0.8117 |
| S1 | 0.9950 | 0.0900 | 995/1000 | 0.2397 | 0.2369 | 0.9079 | 1.0000 |
| S2 | 0.9960 | 0.0900 | 996/1000 | 0.2397 | 0.2366 | 0.8033 | 0.8117 |

#### Retrieval metrics, primary operating points (no-rerank)

| config | index@op | E2E@1 | E2E@5 | E2E@10 | E2E@100 | E2E-strict@10 | Recall@10 (executed) | ANN fidelity |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A | vanilla@norerank | 0.1380 | 0.3060 | 0.4110 | 0.8040 | 0.0310 | 0.4127 | 0.5639 |
| PRIMARY | vanilla@norerank | 0.1400 | 0.3010 | 0.4180 | 0.8080 | 0.0430 | 0.4205 | 0.5655 |
| S1 | vanilla@norerank | 0.1400 | 0.3010 | 0.4180 | 0.8090 | 0.0430 | 0.4201 | 0.5651 |
| S2 | vanilla@norerank | 0.1400 | 0.3010 | 0.4180 | 0.8100 | 0.0430 | 0.4197 | 0.5656 |
| A | pmc_primary@norerank | 0.1830 | 0.3850 | 0.4830 | 0.8240 | 0.0390 | 0.4849 | 0.6130 |
| PRIMARY | pmc_primary@norerank | 0.1820 | 0.3850 | 0.4820 | 0.8340 | 0.0560 | 0.4849 | 0.6154 |
| S1 | pmc_primary@norerank | 0.1830 | 0.3860 | 0.4830 | 0.8350 | 0.0560 | 0.4854 | 0.6152 |
| S2 | pmc_primary@norerank | 0.1820 | 0.3850 | 0.4820 | 0.8350 | 0.0560 | 0.4839 | 0.6154 |

#### Reference row: text-oracle agent (gold caption + carrier as the transcript, prompt A)

Tool-Call Acc 0.9980, Arg EM 0.1010, executed 998/1000.

| config | index@op | E2E@1 | E2E@5 | E2E@10 | E2E@100 | E2E-strict@10 | Recall@10 (executed) | ANN fidelity |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| text oracle | vanilla@norerank | 0.1390 | 0.3260 | 0.4340 | 0.8240 | 0.0530 | 0.4349 | 0.5702 |
| text oracle | vanilla@rerank | 0.2820 | 0.5470 | 0.6570 | 0.9200 | 0.0740 | 0.6583 | 0.8086 |
| text oracle | pmc_primary@norerank | 0.1910 | 0.4020 | 0.5030 | 0.8470 | 0.0650 | 0.5040 | 0.6218 |
| text oracle | pmc_primary@rerank | 0.2820 | 0.5550 | 0.6650 | 0.9390 | 0.0740 | 0.6663 | 0.9006 |
| text oracle | pmc_thesiscal@norerank | 0.1950 | 0.3970 | 0.5030 | 0.8540 | 0.0610 | 0.5040 | 0.6193 |
| text oracle | pmc_thesiscal@rerank | 0.2820 | 0.5550 | 0.6650 | 0.9400 | 0.0740 | 0.6663 | 0.8998 |

#### Retrieval metrics, remaining operating points

| config | index@op | E2E@1 | E2E@5 | E2E@10 | E2E@100 | E2E-strict@10 | Recall@10 (executed) | ANN fidelity |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A | vanilla@rerank | 0.2700 | 0.5250 | 0.6300 | 0.9020 | 0.0460 | 0.6325 | 0.8006 |
| PRIMARY | vanilla@rerank | 0.2680 | 0.5320 | 0.6310 | 0.8980 | 0.0640 | 0.6348 | 0.8011 |
| S1 | vanilla@rerank | 0.2690 | 0.5330 | 0.6320 | 0.8990 | 0.0640 | 0.6352 | 0.8007 |
| S2 | vanilla@rerank | 0.2680 | 0.5320 | 0.6310 | 0.9000 | 0.0640 | 0.6335 | 0.8013 |
| A | pmc_primary@rerank | 0.2700 | 0.5340 | 0.6380 | 0.9230 | 0.0460 | 0.6406 | 0.8950 |
| PRIMARY | pmc_primary@rerank | 0.2700 | 0.5380 | 0.6360 | 0.9260 | 0.0660 | 0.6398 | 0.8968 |
| S1 | pmc_primary@rerank | 0.2710 | 0.5390 | 0.6370 | 0.9270 | 0.0660 | 0.6402 | 0.8966 |
| S2 | pmc_primary@rerank | 0.2700 | 0.5380 | 0.6360 | 0.9280 | 0.0660 | 0.6386 | 0.8968 |
| A | pmc_thesiscal@norerank | 0.1880 | 0.3790 | 0.4830 | 0.8320 | 0.0370 | 0.4849 | 0.6115 |
| PRIMARY | pmc_thesiscal@norerank | 0.1870 | 0.3820 | 0.4840 | 0.8400 | 0.0550 | 0.4869 | 0.6142 |
| S1 | pmc_thesiscal@norerank | 0.1880 | 0.3830 | 0.4850 | 0.8410 | 0.0550 | 0.4874 | 0.6139 |
| S2 | pmc_thesiscal@norerank | 0.1870 | 0.3820 | 0.4840 | 0.8410 | 0.0550 | 0.4859 | 0.6142 |
| A | pmc_thesiscal@rerank | 0.2700 | 0.5330 | 0.6370 | 0.9230 | 0.0460 | 0.6396 | 0.8942 |
| PRIMARY | pmc_thesiscal@rerank | 0.2700 | 0.5380 | 0.6370 | 0.9260 | 0.0660 | 0.6408 | 0.8961 |
| S1 | pmc_thesiscal@rerank | 0.2710 | 0.5390 | 0.6380 | 0.9270 | 0.0660 | 0.6412 | 0.8960 |
| S2 | pmc_thesiscal@rerank | 0.2700 | 0.5380 | 0.6370 | 0.9280 | 0.0660 | 0.6396 | 0.8961 |

#### Sensitivity (pre-declared; same paired comparisons, outside the Holm family)

**S1**: B = S1, Van = vanilla@norerank, PMC = pmc_primary@norerank; E2E@10 cells: van_A 0.4110, pmc_A 0.4830, van_B 0.4180, pmc_B 0.4830.

| comparison | difference | 95% CI | b/c | McNemar p |
|---|---:|---:|---:|---:|
| H1 PMC effect, agent A: (PMC,A) - (Van,A) | +0.0720 | [+0.0450, +0.1000] | 134/62 | <0.0001 |
| H1 PMC effect, agent B: (PMC,B) - (Van,B) | +0.0650 | [+0.0370, +0.0920] | 132/67 | <0.0001 |
| H2 SHARP effect, Vanilla: (Van,B) - (Van,A) | +0.0070 | [-0.0050, +0.0190] | 21/14 | 0.3105 |
| H2 SHARP effect, PMC: (PMC,B) - (PMC,A) | +0.0000 | [-0.0090, +0.0090] | 10/10 | 1.0000 |
| H3 interaction: (PMC,B) - (PMC,A) - (Van,B) + (Van,A) | -0.0070 | [-0.0200, +0.0060] | - | - |
| H4 restraint on N: FPR(B) - FPR(A) | +0.1130 | [+0.0753, +0.1548] | 27/0 | <0.0001 |
| Combined: (PMC,B) - (Van,A) | +0.0720 | [+0.0440, +0.1000] | 136/64 | <0.0001 |

**S2**: B = S2, Van = vanilla@norerank, PMC = pmc_primary@norerank; E2E@10 cells: van_A 0.4110, pmc_A 0.4830, van_B 0.4180, pmc_B 0.4820.

| comparison | difference | 95% CI | b/c | McNemar p |
|---|---:|---:|---:|---:|
| H1 PMC effect, agent A: (PMC,A) - (Van,A) | +0.0720 | [+0.0450, +0.1000] | 134/62 | <0.0001 |
| H1 PMC effect, agent B: (PMC,B) - (Van,B) | +0.0640 | [+0.0360, +0.0910] | 131/67 | <0.0001 |
| H2 SHARP effect, Vanilla: (Van,B) - (Van,A) | +0.0070 | [-0.0050, +0.0190] | 21/14 | 0.3105 |
| H2 SHARP effect, PMC: (PMC,B) - (PMC,A) | -0.0010 | [-0.0090, +0.0080] | 9/10 | 1.0000 |
| H3 interaction: (PMC,B) - (PMC,A) - (Van,B) + (Van,A) | -0.0080 | [-0.0210, +0.0050] | - | - |
| H4 restraint on N: FPR(B) - FPR(A) | +0.0084 | [+0.0000, +0.0209] | 2/0 | 0.5000 |
| Combined: (PMC,B) - (Van,A) | +0.0710 | [+0.0430, +0.0980] | 135/64 | <0.0001 |

**pmc_thesiscal**: B = PRIMARY, Van = vanilla@norerank, PMC = pmc_thesiscal@norerank; E2E@10 cells: van_A 0.4110, pmc_A 0.4830, van_B 0.4180, pmc_B 0.4840.

| comparison | difference | 95% CI | b/c | McNemar p |
|---|---:|---:|---:|---:|
| H1 PMC effect, agent A: (PMC,A) - (Van,A) | +0.0720 | [+0.0450, +0.0990] | 130/58 | <0.0001 |
| H1 PMC effect, agent B: (PMC,B) - (Van,B) | +0.0660 | [+0.0390, +0.0920] | 128/62 | <0.0001 |
| H2 SHARP effect, Vanilla: (Van,B) - (Van,A) | +0.0070 | [-0.0050, +0.0190] | 21/14 | 0.3105 |
| H2 SHARP effect, PMC: (PMC,B) - (PMC,A) | +0.0010 | [-0.0090, +0.0110] | 13/12 | 1.0000 |
| H3 interaction: (PMC,B) - (PMC,A) - (Van,B) + (Van,A) | -0.0060 | [-0.0190, +0.0070] | - | - |
| H4 restraint on N: FPR(B) - FPR(A) | +0.0084 | [+0.0000, +0.0209] | 2/0 | 0.5000 |
| Combined: (PMC,B) - (Van,A) | +0.0730 | [+0.0450, +0.1000] | 134/61 | <0.0001 |

**rerank**: B = PRIMARY, Van = vanilla@rerank, PMC = pmc_primary@rerank; E2E@10 cells: van_A 0.6300, pmc_A 0.6380, van_B 0.6310, pmc_B 0.6360.

| comparison | difference | 95% CI | b/c | McNemar p |
|---|---:|---:|---:|---:|
| H1 PMC effect, agent A: (PMC,A) - (Van,A) | +0.0080 | [+0.0000, +0.0160] | 13/5 | 0.0963 |
| H1 PMC effect, agent B: (PMC,B) - (Van,B) | +0.0050 | [-0.0030, +0.0130] | 11/6 | 0.3323 |
| H2 SHARP effect, Vanilla: (Van,B) - (Van,A) | +0.0010 | [-0.0090, +0.0120] | 14/13 | 1.0000 |
| H2 SHARP effect, PMC: (PMC,B) - (PMC,A) | -0.0020 | [-0.0120, +0.0080] | 13/15 | 0.8506 |
| H3 interaction: (PMC,B) - (PMC,A) - (Van,B) + (Van,A) | -0.0030 | [-0.0080, +0.0020] | - | - |
| H4 restraint on N: FPR(B) - FPR(A) | +0.0084 | [+0.0000, +0.0209] | 2/0 | 0.5000 |
| Combined: (PMC,B) - (Van,A) | +0.0060 | [-0.0070, +0.0190] | 25/19 | 0.4514 |

#### Gate diagnostics

Firing signals of the escalated items (schema / ungrounded / contested and their combinations) and what the escalation call returned.

| set | gate | escalated | rate | schema | ungrounded | contested | schema+ungrounded | schema+contested | ungrounded+contested | schema+ungrounded+contested | B parses | B = NONE | B unparseable, not NONE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R | plain gate | 831/1000 | 0.8310 | 4 | 568 | 259 | 0 | 0 | 0 | 0 | 829 | 0 | 2 |
| R | A1 gate (decline-aware) | 827/1000 | 0.8270 | 0 | 568 | 259 | 0 | 0 | 0 | 0 | 825 | 0 | 2 |
| N | plain gate | 182/239 | 0.7615 | 47 | 103 | 30 | 1 | 1 | 0 | 0 | 182 | 0 | 0 |
| N | A1 gate (decline-aware) | 137/239 | 0.5732 | 2 | 103 | 30 | 1 | 1 | 0 | 0 | 137 | 0 | 0 |

Generations that hit the max_new_tokens cap:

| phase | rows | hit the cap |
|---|---:|---:|
| A_R | 1000 | 2 |
| A_N | 239 | 8 |
| A_textoracle_R | 1000 | 1 |
| B_R | 831 | 0 |
| B_N | 182 | 0 |

#### Cost per utterance

Machine: Apple M1 16 GB, MPS fp16 (LLM), Apple M1 CPU (ASR); single-run wall-clock figures on this machine; volatile, not a benchmark. The B call counts whenever the config's gate escalated, also where S2 then discards its output.

| set | config | LLM calls | prompt tokens | completion tokens | LLM s |
|---|---|---:|---:|---:|---:|
| R | A | 1.000 | 400.283 | 17.929 | 3.287 |
| R | PRIMARY | 1.827 | 724.204 | 32.863 | 5.207 |
| R | S1 | 1.831 | 725.707 | 32.968 | 5.217 |
| R | S2 | 1.827 | 724.204 | 32.863 | 5.207 |
| N | A | 1.000 | 396.452 | 22.305 | 4.168 |
| N | PRIMARY | 1.573 | 607.845 | 30.996 | 5.732 |
| N | S1 | 1.762 | 680.485 | 34.385 | 6.253 |
| N | S2 | 1.573 | 607.845 | 30.996 | 5.732 |

- ASR (R set): mean 9.185 s per utterance.

### 3.3 qwen35_9b (Qwen/Qwen3.5-9B)

**Post-hoc extension (ADDENDUM_9B.md).** This arm was added after the `qwen35_08b` and `llama3b` results had been seen; it is not part of the PREREG v1.2 scope. PRIMARY = A2 prompt + plain gate (A1 off), the thesis's adopted no-call configuration for this backbone. In this arm S1 = A2 + A1 gate and S2 = PRIMARY + M1 guard; every config is scored from the same B generations (the plain-gate escalation set). Generated on Colab NVIDIA L4, CUDA fp16 (LLM), Apple M1 CPU (ASR); its latency is comparable to its own device only.

#### E2E@10 in the 2x2 (95% bootstrap CI, successes/n)

| agent | Vanilla (vanilla@norerank) | PMC (pmc_primary@norerank) |
|---|---:|---:|
| A (prompt A only) | 0.4230 [0.3920, 0.4540] (423/1000) | 0.4950 [0.4640, 0.5260] (495/1000) |
| B (PRIMARY) | 0.4350 [0.4050, 0.4670] (435/1000) | 0.4970 [0.4650, 0.5280] (497/1000) |

#### Hypotheses (E2E@10 on R, false-call indicator on N)

Paired bootstrap percentile 95% CI over items; b/c = discordant pairs (first-only / second-only); exact two-sided McNemar p. Holm-Bonferroni (alpha 0.05) over H1_A, H2_Van, H4; the other rows are outside the family (no Holm p).

| hypothesis | difference | 95% CI | b/c | McNemar p | Holm p | significant |
|---|---:|---:|---:|---:|---:|---:|
| H1 PMC effect, agent A: (PMC,A) - (Van,A) | +0.0720 | [+0.0450, +0.0980] | 134/62 | <0.0001 | <0.0001 | yes |
| H1 PMC effect, agent B: (PMC,B) - (Van,B) | +0.0620 | [+0.0350, +0.0880] | 127/65 | <0.0001 | - | - |
| H2 SHARP effect, Vanilla: (Van,B) - (Van,A) | +0.0120 | [+0.0030, +0.0220] | 17/5 | 0.0169 | 0.0169 | yes |
| H2 SHARP effect, PMC: (PMC,B) - (PMC,A) | +0.0020 | [-0.0060, +0.0100] | 10/8 | 0.8145 | - | - |
| H3 interaction: (PMC,B) - (PMC,A) - (Van,B) + (Van,A) | -0.0100 | [-0.0220, +0.0010] | - | - | - | - |
| H4 restraint on N: FPR(B) - FPR(A) | -0.4226 | [-0.4854, -0.3640] | 0/101 | <0.0001 | <0.0001 | yes |
| Combined: (PMC,B) - (Van,A) | +0.0740 | [+0.0480, +0.1010] | 137/63 | <0.0001 | - | - |

- p-values: exact two-sided McNemar test on the paired binary outcomes (E2E@10 for H1 and H2; the false-call indicator for H4). Bootstrap CIs describe effect size only.
- H2: Thesis-based prediction (Fig. 4.6, boundary #3): spoken-form free-text argument -> small or null gain except possibly Qwen3.5-0.8B.
- H3: CI containing 0 is reported as "no interaction detected", never as additivity proven.
- H3 in this run: the CI [-0.0220, +0.0010] contains 0: "no interaction detected".

#### Tool call and argument metrics, per config

| config | Tool-Call Acc | Arg EM | executed | query WER (corpus) | query WER (mean) | FPR (N) | any-call (N) |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 1.0000 | 0.2940 | 1000/1000 | 0.1304 | 0.1311 | 0.6318 | 0.6318 |
| PRIMARY | 0.9970 | 0.2730 | 997/1000 | 0.1378 | 0.1389 | 0.2092 | 0.2092 |
| S1 | 0.9970 | 0.2730 | 997/1000 | 0.1378 | 0.1389 | 0.2092 | 0.2092 |
| S2 | 1.0000 | 0.2740 | 1000/1000 | 0.1380 | 0.1390 | 0.6318 | 0.6318 |

#### Retrieval metrics, primary operating points (no-rerank)

| config | index@op | E2E@1 | E2E@5 | E2E@10 | E2E@100 | E2E-strict@10 | Recall@10 (executed) | ANN fidelity |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A | vanilla@norerank | 0.1430 | 0.3120 | 0.4230 | 0.8270 | 0.1210 | 0.4230 | 0.5685 |
| PRIMARY | vanilla@norerank | 0.1430 | 0.3150 | 0.4350 | 0.8390 | 0.1180 | 0.4363 | 0.5709 |
| S1 | vanilla@norerank | 0.1430 | 0.3150 | 0.4350 | 0.8390 | 0.1180 | 0.4363 | 0.5709 |
| S2 | vanilla@norerank | 0.1430 | 0.3150 | 0.4360 | 0.8400 | 0.1180 | 0.4360 | 0.5710 |
| A | pmc_primary@norerank | 0.1940 | 0.3970 | 0.4950 | 0.8420 | 0.1500 | 0.4950 | 0.6173 |
| PRIMARY | pmc_primary@norerank | 0.1940 | 0.4020 | 0.4970 | 0.8470 | 0.1410 | 0.4985 | 0.6217 |
| S1 | pmc_primary@norerank | 0.1940 | 0.4020 | 0.4970 | 0.8470 | 0.1410 | 0.4985 | 0.6217 |
| S2 | pmc_primary@norerank | 0.1940 | 0.4030 | 0.4980 | 0.8490 | 0.1410 | 0.4980 | 0.6212 |

#### Reference row: text-oracle agent (gold caption + carrier as the transcript, prompt A)

Tool-Call Acc 1.0000, Arg EM 0.4250, executed 1000/1000.

| config | index@op | E2E@1 | E2E@5 | E2E@10 | E2E@100 | E2E-strict@10 | Recall@10 (executed) | ANN fidelity |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| text oracle | vanilla@norerank | 0.1530 | 0.3270 | 0.4460 | 0.8490 | 0.1850 | 0.4460 | 0.5757 |
| text oracle | vanilla@rerank | 0.2990 | 0.5680 | 0.6690 | 0.9250 | 0.2800 | 0.6690 | 0.8139 |
| text oracle | pmc_primary@norerank | 0.2010 | 0.4260 | 0.5260 | 0.8610 | 0.2180 | 0.5260 | 0.6261 |
| text oracle | pmc_primary@rerank | 0.2990 | 0.5740 | 0.6770 | 0.9490 | 0.2840 | 0.6770 | 0.9049 |
| text oracle | pmc_thesiscal@norerank | 0.1970 | 0.4170 | 0.5290 | 0.8670 | 0.2140 | 0.5290 | 0.6244 |
| text oracle | pmc_thesiscal@rerank | 0.3010 | 0.5780 | 0.6810 | 0.9530 | 0.2880 | 0.6810 | 0.9041 |

#### Retrieval metrics, remaining operating points

| config | index@op | E2E@1 | E2E@5 | E2E@10 | E2E@100 | E2E-strict@10 | Recall@10 (executed) | ANN fidelity |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A | vanilla@rerank | 0.2750 | 0.5390 | 0.6400 | 0.9040 | 0.1960 | 0.6400 | 0.8060 |
| PRIMARY | vanilla@rerank | 0.2820 | 0.5510 | 0.6530 | 0.9100 | 0.1840 | 0.6550 | 0.8081 |
| S1 | vanilla@rerank | 0.2820 | 0.5510 | 0.6530 | 0.9100 | 0.1840 | 0.6550 | 0.8081 |
| S2 | vanilla@rerank | 0.2820 | 0.5510 | 0.6540 | 0.9120 | 0.1840 | 0.6540 | 0.8080 |
| A | pmc_primary@rerank | 0.2760 | 0.5510 | 0.6530 | 0.9390 | 0.2030 | 0.6530 | 0.8994 |
| PRIMARY | pmc_primary@rerank | 0.2840 | 0.5610 | 0.6640 | 0.9460 | 0.1920 | 0.6660 | 0.9022 |
| S1 | pmc_primary@rerank | 0.2840 | 0.5610 | 0.6640 | 0.9460 | 0.1920 | 0.6660 | 0.9022 |
| S2 | pmc_primary@rerank | 0.2840 | 0.5610 | 0.6650 | 0.9480 | 0.1920 | 0.6650 | 0.9017 |
| A | pmc_thesiscal@norerank | 0.1900 | 0.3910 | 0.4970 | 0.8460 | 0.1480 | 0.4970 | 0.6165 |
| PRIMARY | pmc_thesiscal@norerank | 0.1940 | 0.3970 | 0.5010 | 0.8530 | 0.1420 | 0.5025 | 0.6208 |
| S1 | pmc_thesiscal@norerank | 0.1940 | 0.3970 | 0.5010 | 0.8530 | 0.1420 | 0.5025 | 0.6208 |
| S2 | pmc_thesiscal@norerank | 0.1940 | 0.3980 | 0.5020 | 0.8550 | 0.1420 | 0.5020 | 0.6203 |
| A | pmc_thesiscal@rerank | 0.2760 | 0.5510 | 0.6530 | 0.9390 | 0.2040 | 0.6530 | 0.8987 |
| PRIMARY | pmc_thesiscal@rerank | 0.2840 | 0.5620 | 0.6650 | 0.9470 | 0.1930 | 0.6670 | 0.9015 |
| S1 | pmc_thesiscal@rerank | 0.2840 | 0.5620 | 0.6650 | 0.9470 | 0.1930 | 0.6670 | 0.9015 |
| S2 | pmc_thesiscal@rerank | 0.2840 | 0.5620 | 0.6660 | 0.9490 | 0.1930 | 0.6660 | 0.9009 |

#### Sensitivity (pre-declared; same paired comparisons, outside the Holm family)

**S1** (A2 + A1 gate): B = S1, Van = vanilla@norerank, PMC = pmc_primary@norerank; E2E@10 cells: van_A 0.4230, pmc_A 0.4950, van_B 0.4350, pmc_B 0.4970.

| comparison | difference | 95% CI | b/c | McNemar p |
|---|---:|---:|---:|---:|
| H1 PMC effect, agent A: (PMC,A) - (Van,A) | +0.0720 | [+0.0450, +0.0980] | 134/62 | <0.0001 |
| H1 PMC effect, agent B: (PMC,B) - (Van,B) | +0.0620 | [+0.0350, +0.0880] | 127/65 | <0.0001 |
| H2 SHARP effect, Vanilla: (Van,B) - (Van,A) | +0.0120 | [+0.0030, +0.0220] | 17/5 | 0.0169 |
| H2 SHARP effect, PMC: (PMC,B) - (PMC,A) | +0.0020 | [-0.0060, +0.0100] | 10/8 | 0.8145 |
| H3 interaction: (PMC,B) - (PMC,A) - (Van,B) + (Van,A) | -0.0100 | [-0.0220, +0.0010] | - | - |
| H4 restraint on N: FPR(B) - FPR(A) | -0.4226 | [-0.4854, -0.3640] | 0/101 | <0.0001 |
| Combined: (PMC,B) - (Van,A) | +0.0740 | [+0.0480, +0.1010] | 137/63 | <0.0001 |

**S2**: B = S2, Van = vanilla@norerank, PMC = pmc_primary@norerank; E2E@10 cells: van_A 0.4230, pmc_A 0.4950, van_B 0.4360, pmc_B 0.4980.

| comparison | difference | 95% CI | b/c | McNemar p |
|---|---:|---:|---:|---:|
| H1 PMC effect, agent A: (PMC,A) - (Van,A) | +0.0720 | [+0.0450, +0.0980] | 134/62 | <0.0001 |
| H1 PMC effect, agent B: (PMC,B) - (Van,B) | +0.0620 | [+0.0350, +0.0880] | 127/65 | <0.0001 |
| H2 SHARP effect, Vanilla: (Van,B) - (Van,A) | +0.0130 | [+0.0040, +0.0230] | 17/4 | 0.0072 |
| H2 SHARP effect, PMC: (PMC,B) - (PMC,A) | +0.0030 | [-0.0050, +0.0110] | 10/7 | 0.6291 |
| H3 interaction: (PMC,B) - (PMC,A) - (Van,B) + (Van,A) | -0.0100 | [-0.0220, +0.0010] | - | - |
| H4 restraint on N: FPR(B) - FPR(A) | +0.0000 | [+0.0000, +0.0000] | 0/0 | 1.0000 |
| Combined: (PMC,B) - (Van,A) | +0.0750 | [+0.0490, +0.1010] | 137/62 | <0.0001 |

**pmc_thesiscal**: B = PRIMARY, Van = vanilla@norerank, PMC = pmc_thesiscal@norerank; E2E@10 cells: van_A 0.4230, pmc_A 0.4970, van_B 0.4350, pmc_B 0.5010.

| comparison | difference | 95% CI | b/c | McNemar p |
|---|---:|---:|---:|---:|
| H1 PMC effect, agent A: (PMC,A) - (Van,A) | +0.0740 | [+0.0470, +0.1010] | 133/59 | <0.0001 |
| H1 PMC effect, agent B: (PMC,B) - (Van,B) | +0.0660 | [+0.0380, +0.0920] | 131/65 | <0.0001 |
| H2 SHARP effect, Vanilla: (Van,B) - (Van,A) | +0.0120 | [+0.0030, +0.0220] | 17/5 | 0.0169 |
| H2 SHARP effect, PMC: (PMC,B) - (PMC,A) | +0.0040 | [-0.0040, +0.0120] | 10/6 | 0.4545 |
| H3 interaction: (PMC,B) - (PMC,A) - (Van,B) + (Van,A) | -0.0080 | [-0.0190, +0.0030] | - | - |
| H4 restraint on N: FPR(B) - FPR(A) | -0.4226 | [-0.4854, -0.3640] | 0/101 | <0.0001 |
| Combined: (PMC,B) - (Van,A) | +0.0780 | [+0.0500, +0.1050] | 139/61 | <0.0001 |

**rerank**: B = PRIMARY, Van = vanilla@rerank, PMC = pmc_primary@rerank; E2E@10 cells: van_A 0.6400, pmc_A 0.6530, van_B 0.6530, pmc_B 0.6640.

| comparison | difference | 95% CI | b/c | McNemar p |
|---|---:|---:|---:|---:|
| H1 PMC effect, agent A: (PMC,A) - (Van,A) | +0.0130 | [+0.0040, +0.0220] | 18/5 | 0.0106 |
| H1 PMC effect, agent B: (PMC,B) - (Van,B) | +0.0110 | [+0.0020, +0.0210] | 17/6 | 0.0347 |
| H2 SHARP effect, Vanilla: (Van,B) - (Van,A) | +0.0130 | [+0.0030, +0.0230] | 20/7 | 0.0192 |
| H2 SHARP effect, PMC: (PMC,B) - (PMC,A) | +0.0110 | [+0.0010, +0.0210] | 19/8 | 0.0522 |
| H3 interaction: (PMC,B) - (PMC,A) - (Van,B) + (Van,A) | -0.0020 | [-0.0080, +0.0030] | - | - |
| H4 restraint on N: FPR(B) - FPR(A) | -0.4226 | [-0.4854, -0.3640] | 0/101 | <0.0001 |
| Combined: (PMC,B) - (Van,A) | +0.0240 | [+0.0110, +0.0370] | 35/11 | 0.0005 |

#### Gate diagnostics

Firing signals of the escalated items (schema / ungrounded / contested and their combinations) and what the escalation call returned.

| set | gate | escalated | rate | schema | ungrounded | contested | schema+ungrounded | schema+contested | ungrounded+contested | schema+ungrounded+contested | B parses | B = NONE | B unparseable, not NONE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R | plain gate | 743/1000 | 0.7430 | 0 | 173 | 570 | 0 | 0 | 0 | 0 | 740 | 1 | 2 |
| R | A1 gate (decline-aware) | 743/1000 | 0.7430 | 0 | 173 | 570 | 0 | 0 | 0 | 0 | 740 | 1 | 2 |
| N | plain gate | 194/239 | 0.8117 | 88 | 82 | 24 | 0 | 0 | 0 | 0 | 5 | 189 | 0 |
| N | A1 gate (decline-aware) | 106/239 | 0.4435 | 0 | 82 | 24 | 0 | 0 | 0 | 0 | 5 | 101 | 0 |

Generations that hit the max_new_tokens cap:

| phase | rows | hit the cap |
|---|---:|---:|
| A_R | 1000 | 0 |
| A_N | 239 | 2 |
| A_textoracle_R | 1000 | 0 |
| B_R | 743 | 0 |
| B_N | 194 | 0 |

#### Cost per utterance

Machine: Colab NVIDIA L4, CUDA fp16 (LLM), Apple M1 CPU (ASR); single-run wall-clock figures on this machine; volatile, not a benchmark. The B call counts whenever the config's gate escalated, also where S2 then discards its output.

| set | config | LLM calls | prompt tokens | completion tokens | LLM s |
|---|---|---:|---:|---:|---:|
| R | A | 1.000 | 400.283 | 19.014 | 1.628 |
| R | PRIMARY | 1.743 | 692.268 | 33.420 | 2.850 |
| R | S1 | 1.743 | 692.268 | 33.420 | 2.850 |
| R | S2 | 1.743 | 692.268 | 33.420 | 2.850 |
| N | A | 1.000 | 396.452 | 26.996 | 2.222 |
| N | PRIMARY | 1.812 | 698.636 | 30.464 | 2.675 |
| N | S1 | 1.444 | 560.247 | 28.992 | 2.470 |
| N | S2 | 1.812 | 698.636 | 30.464 | 2.675 |

- ASR (R set): mean 9.185 s per utterance.

## 4. Retrieval cost

Index build figures and per-text wall-clock as written by `e2e.retrieval` (`indexes_meta.json`, `rankings_timing.jsonl`); machine: Apple M1 16 GB, CPU; single-run wall-clock figures on this machine; volatile, not a benchmark.

- Database 5000 x 512, nlist 71, alpha 1.0, seed 42, faiss 1.13.2 on 1 thread(s).
- PMC gap norm: 0.8243 (primary calibration), 0.8244 (thesis protocol); norm of their difference 0.0053, cosine 0.999980.
- Calibration, vanilla: none (normalized database).
- Calibration, pmc_primary: cached text embeddings of the images NOT in manifest_R (cocoid match).
- Calibration, pmc_thesiscal: cached text embeddings of all 5,000 images (thesis protocol).

| index | vectors | calibration texts | gap norm | file bytes | file bytes / vector | code bytes / vector | build s |
|---|---:|---:|---:|---:|---:|---:|---:|
| vanilla | 5000 | 0 | n/a | 611782 | 122.356 | 72 | 0.106 |
| pmc_primary | 5000 | 4000 | 0.8243 | 613830 | 122.766 | 72 | 0.141 |
| pmc_thesiscal | 5000 | 5000 | 0.8244 | 615878 | 123.176 | 72 | 0.109 |

Per-query wall-clock over the 4207 texts that were scored (every executed query of every arm and config, the text oracle, the gold captions), in milliseconds; the median is robust to the first call's warm-up.

| stage | texts | mean ms | median ms |
|---|---:|---:|---:|
| encode (CLIP text encoder) | 4207 | 167.200 | 31.044 |
| exact | 4207 | 14.913 | 1.285 |
| vanilla@norerank | 4207 | 2.730 | 0.252 |
| vanilla@rerank | 4207 | 2.451 | 0.764 |
| pmc_primary@norerank | 4207 | 0.979 | 0.193 |
| pmc_primary@rerank | 4207 | 2.126 | 0.753 |
| pmc_thesiscal@norerank | 4207 | 0.842 | 0.191 |
| pmc_thesiscal@rerank | 4207 | 1.940 | 0.744 |

## 5. Reference row: direct-query oracle

The gold caption of each of the 1000 R items embedded as the query itself (no agent, no ASR): every item executes, so E2E@K equals Recall@K (K = 1, 5, 10, 100; primary K = 10).

| index@op | E2E@1 = Recall@1 | E2E@5 = Recall@5 | E2E@10 = Recall@10 | E2E@100 = Recall@100 | ANN fidelity |
|---|---:|---:|---:|---:|---:|
| vanilla@norerank | 0.1570 | 0.3310 | 0.4580 | 0.8510 | 0.5759 |
| vanilla@rerank | 0.2940 | 0.5610 | 0.6820 | 0.9250 | 0.8142 |
| pmc_primary@norerank | 0.2070 | 0.4210 | 0.5190 | 0.8630 | 0.6249 |
| pmc_primary@rerank | 0.2960 | 0.5620 | 0.6920 | 0.9510 | 0.9046 |
| pmc_thesiscal@norerank | 0.2010 | 0.4060 | 0.5280 | 0.8670 | 0.6246 |
| pmc_thesiscal@rerank | 0.2970 | 0.5660 | 0.6950 | 0.9520 | 0.9043 |

## 6. Limitations

- **carrier construct (PREREG sec. 2).** The carrier is prefixed (first character of the hypothesis lower-cased) to EVERY one of the 5 ASR hypotheses, i.e. it is treated as recognized without error; ASR errors therefore come only from the human-read description. Stated as a limitation.
- **human (R) vs TTS (N) acoustics (PREREG sec. 2).** Acoustic mismatch R (human) vs N (TTS) is stated as a limitation.
- **scope: one pairing, one ASR, two local backbones (PREREG sec. 0).** Scope of any claim from this run: ONE pairing (SpokenCOCO human speech -> MSCOCO 5K image index, CLIP ViT-B/32), ONE ASR (Whisper small.en), TWO local frozen backbones, ONE SHARP configuration (+ pre-declared sensitivity variants). It does not test Qwen3.5-9B, audio retrieval, or real users.
- **single run (PREREG sec. 8).** One scoring run of the frozen generations; no prompt edits after seeing outputs; every number in the report is read from a result JSON written by the scorer.
- **cost figures (PREREG sec. 5).** Cost (this machine, single run, volatile): LLM calls/utterance, prompt and completion tokens (model tokenizer counts), wall-clock per stage (ASR/utt, LLM/call, encode, search), index bytes/vector and build time.

## 7. Deviations from the pre-registration

- D1 — Llama-3.2-3B generated on Colab CUDA instead of local MPS (2026-11-25, before any Llama output)
- Record-keeping notes (no number affected; logged after the final review)

Full text: `DEVIATIONS.md` (sha256 d43d968e459d). Each arm's generation device is in its cost table and in `arms.<arm>.generation_environment`.

## 8. Provenance

- Generated at 2026-11-25T21:29:08+00:00 (schema version 1); git HEAD of the thesis repo `cab1f95795a81e26f55dcf4a846cc060d00d3bfb`.
- Python 3.12.12, numpy 2.5.5, jiwer 4.0.0.
- Bootstrap: percentile 2.5/97.5 of the mean over BOOT_DRAWS resamples; indices = numpy.random.default_rng(BOOT_SEED).integers(0, n, (BOOT_DRAWS, n)), shared by every comparison on n items.
- 1272 input files hashed (sha256 in e2e_results.json).
- Code sha256 (first 12): `score.py` fff370001be5, `score_inputs.py` 24fb078a8849, `score_stats.py` 782e5bf3a91d, `score_retrieval_cost.py` 47164a90782b, `policy.py` 633d319fe085, `agent.py` 6973bd6a7984, `config.py` 82bc48fc88d1.
