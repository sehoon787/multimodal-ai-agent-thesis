# SHARP on spoken BFCL v3 live: results

Rendered from `sbl_results.json` only (schema 1, generated 2026-11-26T09:39:47+00:00). Contract: PREREG_SBL.md v1.1 secs 5-6; deviations: `DEVIATIONS_SBL.md` (sha256 b3c6872865bb), cited by heading at the end.

Claim boundary (PREREG_SBL sec. 0): all models and all SHARP settings are frozen; the speech is synthetic (one open TTS, eight voices, clean, no added noise); the items are English and come from the same benchmark family (BFCL), though not from SHARP's items; no claim about human speech or other languages is made.

Items: live_simple n = 207, live_multiple n = 500, live_irrelevance n = 500. Paired bootstrap over items: 2000 draws, seed 0, percentiles 2.5 and 97.5; exact two-sided McNemar. No call: nothing parses: bfcl_stage3._model_output(output) is None.

## Hypotheses: SHARP - A per backbone

### H1 (primary; Holm over the three backbones): live_simple whole-call accuracy

| backbone | n | SHARP - A [95% CI] | b/c | McNemar p | Holm p | reject | prediction |
|---|---:|---:|---:|---:|---:|---:|---:|
| `qwen35_08b` | 207 | +0.0242 [-0.0001, +0.0531] | 7/2 | 0.1797 | 0.3594 | no | positive |
| `llama3b` | 207 | -0.0048 [-0.0435, +0.0338] | 8/9 | 1.0000 | 1.0000 | no | near zero |
| `qwen35_9b` | 207 | +0.0483 [+0.0097, +0.0871] | 14/4 | 0.0309 | 0.0927 | no | positive |

### H2 (pre-declared, outside Holm): live_irrelevance false-call rate (lower is better)

| backbone | n | SHARP - A [95% CI] | b/c | McNemar p | prediction |
|---|---:|---:|---:|---:|---:|
| `qwen35_08b` | 500 | -0.0040 [-0.0140, +0.0060] | 2/4 | 0.6875 | no change |
| `llama3b` | 500 | -0.0060 [-0.0140, +0.0000] | 0/3 | 0.2500 | no change |
| `qwen35_9b` | 500 | -0.1620 [-0.1960, -0.1280] | 4/85 | <0.0001 | decrease |

### H3 (pre-declared, outside Holm): live_multiple whole-call accuracy

| backbone | n | SHARP - A [95% CI] | b/c | McNemar p | prediction |
|---|---:|---:|---:|---:|---:|
| `qwen35_08b` | 500 | +0.0360 [+0.0180, +0.0540] | 19/1 | <0.0001 | same sign as H1 |
| `llama3b` | 500 | +0.0020 [-0.0160, +0.0200] | 11/10 | 1.0000 | same sign as H1 |
| `qwen35_9b` | 500 | +0.0480 [+0.0260, +0.0720] | 31/7 | 0.0001 | same sign as H1 |

b = items where SHARP has the metric's event and A does not, c = the reverse. Holm alpha 0.05.

## `qwen35_08b`

### live_simple: whole-call accuracy, n = 207; SHARP config `bfcl_simple`, decline_option, m1_guard on

| condition | rate [95% CI] (events/n) | no call |
|---|---:|---:|
| A | 0.3188 [0.2560, 0.3816] (66/207) | 0.3333 (69/207) |
| SHARP | 0.3430 [0.2802, 0.4106] (71/207) | 0.3092 (64/207) |
| ORACLE | 0.4348 [0.3671, 0.5024] (90/207) | 0.3043 (63/207) |

ASR gap ORACLE - A: +0.1159 [+0.0676, +0.1643]; in items, ORACLE - A = 24 and SHARP - A = 5; share of the gap SHARP recovers (descriptive): 0.2083.

| escalation | SHARP dev escalation | guard rejections | repairs | harms | A right at risk | gate reasons (schema/ungrounded/contested) |
|---|---:|---:|---:|---:|---:|---:|
| 0.8599 (178/207) | 0.7200 (`bfcl_simple`, n 200) | 0.4719 (84/178) | 7 | 2 | 0.2584 (46/178) | 87/89/36 |

| condition | calls per item | prompt tokens | completion tokens |
|---|---:|---:|---:|
| A | 1.000 | 95411 | 8253 |
| SHARP | 1.860 | 184705 | 14361 |
| ORACLE | 1.000 | 95684 | 7891 |

### live_multiple: whole-call accuracy, n = 500; SHARP config `bfcl_simple`, decline_option, m1_guard on

| condition | rate [95% CI] (events/n) | no call |
|---|---:|---:|
| A | 0.2500 [0.2140, 0.2900] (125/500) | 0.4300 (215/500) |
| SHARP | 0.2860 [0.2500, 0.3280] (143/500) | 0.1920 (96/500) |
| ORACLE | 0.3380 [0.2980, 0.3800] (169/500) | 0.4200 (210/500) |

ASR gap ORACLE - A: +0.0880 [+0.0580, +0.1180]; in items, ORACLE - A = 44 and SHARP - A = 18; share of the gap SHARP recovers (descriptive): 0.4091.

| escalation | SHARP dev escalation | guard rejections | repairs | harms | A right at risk | gate reasons (schema/ungrounded/contested) |
|---|---:|---:|---:|---:|---:|---:|
| 0.9340 (467/500) | 0.7200 (`bfcl_simple`, n 200) | 0.2591 (121/467) | 19 | 1 | 0.2163 (101/467) | 236/215/83 |

| condition | calls per item | prompt tokens | completion tokens |
|---|---:|---:|---:|
| A | 1.000 | 593794 | 18339 |
| SHARP | 1.934 | 1172326 | 35411 |
| ORACLE | 1.000 | 594302 | 18085 |

### live_irrelevance: false-call rate (lower is better), n = 500; SHARP config `bfcl_irrelevance`, decline_aware on

| condition | rate [95% CI] (events/n) |
|---|---:|
| A | 0.3660 [0.3260, 0.4080] (183/500) |
| SHARP | 0.3620 [0.3220, 0.4040] (181/500) |
| ORACLE | 0.3840 [0.3420, 0.4240] (192/500) |

| escalation | SHARP dev escalation | guard rejections | repairs | harms | A right at risk | gate reasons (schema/ungrounded/contested) |
|---|---:|---:|---:|---:|---:|---:|
| 0.4900 (245/500) | 0.7083 (`bfcl_irrelevance`, n 120) | - | 4 | 2 | 0.2816 (69/245) | 79/205/28 |

| condition | calls per item | prompt tokens | completion tokens |
|---|---:|---:|---:|
| A | 1.000 | 412609 | 25397 |
| SHARP | 1.490 | 570025 | 33208 |
| ORACLE | 1.000 | 412728 | 27431 |

### Runs

| pass | device | generations | prompt tokens | completion tokens | cap hits | s/generation mean | median |
|---|---:|---:|---:|---:|---:|---:|---:|
| pass1 | NVIDIA L4 | 2189 | 1999086 | 96703 | 151 | 2.278 | 1.796 |
| pass2 | NVIDIA RTX PRO 6000 Blackwell Server Edition | 890 | 825242 | 30991 | 9 | 0.542 | 0.477 |

Wall-clock is volatile, per device; one run per pass.

## `llama3b`

### live_simple: whole-call accuracy, n = 207; SHARP config `bfcl_simple`, decline_option, m1_guard on

| condition | rate [95% CI] (events/n) | no call |
|---|---:|---:|
| A | 0.5072 [0.4396, 0.5749] (105/207) | 0.0531 (11/207) |
| SHARP | 0.5024 [0.4348, 0.5700] (104/207) | 0.0193 (4/207) |
| ORACLE | 0.7295 [0.6715, 0.7923] (151/207) | 0.0242 (5/207) |

ASR gap ORACLE - A: +0.2222 [+0.1643, +0.2850]; in items, ORACLE - A = 46 and SHARP - A = -1; share of the gap SHARP recovers (descriptive): -0.0217.

| escalation | SHARP dev escalation | guard rejections | repairs | harms | A right at risk | gate reasons (schema/ungrounded/contested) |
|---|---:|---:|---:|---:|---:|---:|
| 0.7633 (158/207) | 0.5450 (`bfcl_simple`, n 200) | 0.0506 (8/158) | 8 | 9 | 0.4304 (68/158) | 16/103/65 |

| condition | calls per item | prompt tokens | completion tokens |
|---|---:|---:|---:|
| A | 1.000 | 98064 | 4706 |
| SHARP | 1.763 | 179002 | 9376 |
| ORACLE | 1.000 | 98339 | 4804 |

### live_multiple: whole-call accuracy, n = 500; SHARP config `bfcl_simple`, decline_option, m1_guard on

| condition | rate [95% CI] (events/n) | no call |
|---|---:|---:|
| A | 0.5060 [0.4620, 0.5480] (253/500) | 0.0080 (4/500) |
| SHARP | 0.5080 [0.4640, 0.5500] (254/500) | 0.0040 (2/500) |
| ORACLE | 0.6960 [0.6560, 0.7340] (348/500) | 0.0080 (4/500) |

ASR gap ORACLE - A: +0.1900 [+0.1560, +0.2260]; in items, ORACLE - A = 95 and SHARP - A = 1; share of the gap SHARP recovers (descriptive): 0.0105.

| escalation | SHARP dev escalation | guard rejections | repairs | harms | A right at risk | gate reasons (schema/ungrounded/contested) |
|---|---:|---:|---:|---:|---:|---:|
| 0.8220 (411/500) | 0.5450 (`bfcl_simple`, n 200) | 0.0852 (35/411) | 11 | 10 | 0.4404 (181/411) | 36/306/176 |

| condition | calls per item | prompt tokens | completion tokens |
|---|---:|---:|---:|
| A | 1.000 | 595669 | 13235 |
| SHARP | 1.822 | 1110053 | 24617 |
| ORACLE | 1.000 | 596148 | 13074 |

### live_irrelevance: false-call rate (lower is better), n = 500; SHARP config `bfcl_irrelevance`, decline_aware on

| condition | rate [95% CI] (events/n) |
|---|---:|
| A | 0.5120 [0.4680, 0.5560] (256/500) |
| SHARP | 0.5060 [0.4620, 0.5500] (253/500) |
| ORACLE | 0.5640 [0.5200, 0.6060] (282/500) |

| escalation | SHARP dev escalation | guard rejections | repairs | harms | A right at risk | gate reasons (schema/ungrounded/contested) |
|---|---:|---:|---:|---:|---:|---:|
| 0.5000 (250/500) | 0.1667 (`bfcl_irrelevance`, n 120) | - | 3 | 0 | 0.0120 (3/250) | 40/230/21 |

| condition | calls per item | prompt tokens | completion tokens |
|---|---:|---:|---:|
| A | 1.000 | 417935 | 9405 |
| SHARP | 1.500 | 666437 | 17968 |
| ORACLE | 1.000 | 418052 | 10525 |

### Runs

| pass | device | generations | prompt tokens | completion tokens | cap hits | s/generation mean | median |
|---|---:|---:|---:|---:|---:|---:|---:|
| pass1 | NVIDIA L4 | 2189 | 2016911 | 51288 | 9 | 0.885 | 0.800 |
| pass2 | NVIDIA L4 | 819 | 843824 | 24615 | 2 | 1.092 | 0.956 |

Wall-clock is volatile, per device; one run per pass.

## `qwen35_9b`

### live_simple: whole-call accuracy, n = 207; SHARP config `bfcl_simple`, all knobs off

| condition | rate [95% CI] (events/n) | no call |
|---|---:|---:|
| A | 0.5556 [0.4879, 0.6232] (115/207) | 0.0725 (15/207) |
| SHARP | 0.6039 [0.5362, 0.6667] (125/207) | 0.0048 (1/207) |
| ORACLE | 0.7778 [0.7198, 0.8309] (161/207) | 0.0531 (11/207) |

ASR gap ORACLE - A: +0.2222 [+0.1594, +0.2899]; in items, ORACLE - A = 46 and SHARP - A = 10; share of the gap SHARP recovers (descriptive): 0.2174.

| escalation | SHARP dev escalation | guard rejections | repairs | harms | A right at risk | gate reasons (schema/ungrounded/contested) |
|---|---:|---:|---:|---:|---:|---:|
| 0.7826 (162/207) | 0.5950 (`bfcl_simple`, n 200) | - | 14 | 4 | 0.4938 (80/162) | 29/104/62 |

| condition | calls per item | prompt tokens | completion tokens |
|---|---:|---:|---:|
| A | 1.000 | 95411 | 5814 |
| SHARP | 1.783 | 174164 | 10544 |
| ORACLE | 1.000 | 95684 | 5808 |

### live_multiple: whole-call accuracy, n = 500; SHARP config `bfcl_simple`, all knobs off

| condition | rate [95% CI] (events/n) | no call |
|---|---:|---:|
| A | 0.5700 [0.5280, 0.6120] (285/500) | 0.0300 (15/500) |
| SHARP | 0.6180 [0.5740, 0.6620] (309/500) | 0.0060 (3/500) |
| ORACLE | 0.7580 [0.7219, 0.7940] (379/500) | 0.0220 (11/500) |

ASR gap ORACLE - A: +0.1880 [+0.1500, +0.2260]; in items, ORACLE - A = 94 and SHARP - A = 24; share of the gap SHARP recovers (descriptive): 0.2553.

| escalation | SHARP dev escalation | guard rejections | repairs | harms | A right at risk | gate reasons (schema/ungrounded/contested) |
|---|---:|---:|---:|---:|---:|---:|
| 0.8240 (412/500) | 0.5950 (`bfcl_simple`, n 200) | - | 31 | 7 | 0.5170 (213/412) | 31/300/176 |

| condition | calls per item | prompt tokens | completion tokens |
|---|---:|---:|---:|
| A | 1.000 | 593794 | 15311 |
| SHARP | 1.824 | 1104575 | 28136 |
| ORACLE | 1.000 | 594302 | 15350 |

### live_irrelevance: false-call rate (lower is better), n = 500; SHARP config `bfcl_irrelevance`, decline_option on

| condition | rate [95% CI] (events/n) |
|---|---:|
| A | 0.5460 [0.5040, 0.5900] (273/500) |
| SHARP | 0.3840 [0.3420, 0.4260] (192/500) |
| ORACLE | 0.5420 [0.4980, 0.5860] (271/500) |

| escalation | SHARP dev escalation | guard rejections | repairs | harms | A right at risk | gate reasons (schema/ungrounded/contested) |
|---|---:|---:|---:|---:|---:|---:|
| 0.9660 (483/500) | 0.9667 (`bfcl_irrelevance`, n 120) | - | 85 | 4 | 0.4700 (227/483) | 249/264/36 |

| condition | calls per item | prompt tokens | completion tokens |
|---|---:|---:|---:|
| A | 1.000 | 412609 | 18973 |
| SHARP | 1.966 | 811676 | 26296 |
| ORACLE | 1.000 | 412728 | 19229 |

### Runs

| pass | device | generations | prompt tokens | completion tokens | cap hits | s/generation mean | median |
|---|---:|---:|---:|---:|---:|---:|---:|
| pass1 | NVIDIA A100-SXM4-40GB | 2189 | 1999086 | 73353 | 23 | 2.439 | 2.101 |
| pass2 | NVIDIA L4 | 1057 | 988601 | 24878 | 0 | 2.186 | 2.108 |

Wall-clock is volatile, per device; one run per pass.

## Deviations cited

- DEVIATIONS_SBL.md: "Clarifications before any test item is processed (2026-11-26 09:00 KST)"
- DEVIATIONS_SBL.md: "Implementation findings before any test item is processed (2026-11-26 09:06 KST)"
- DEVIATIONS_SBL.md: "Builder decisions before any prompt is built (2026-11-26 09:12 KST)"
- DEVIATIONS_SBL.md: "Scorer interpretations before any output exists (2026-11-26 09:42 KST)"
- DEVIATIONS_SBL.md: "Record-keeping: smoke inspection timing (2026-11-26 11:10 KST)"
- DEVIATIONS_SBL.md: "Clarifications before the scoring run (2026-11-26 16:01 KST; no SBL number scored yet)"

## Provenance

- 27 input files hashed (sha256 in sbl_results.json).
- Code sha256 (first 12): score.py 066bf955781f, stats.py dd7e1ea115b2, report.py 17c6d5746ab7, final.py f6133adeae9a, prompts.py 9532920a38aa, prompt_gate.py 7e8446d19cbc, records.py 911565a462bb, conditions.py b890b8ccff15, sharp_bridge.py dea5a0069865.
