# PMC x SHARP closed-loop (2-turn) agent: results

Rendered from `cl_results.json` only (schema 1, generated 2026-11-25T21:29:04+00:00). Primary metric Select@10 on the R manifest (1000 items); contract: PREREG_CL.md. Arms: `qwen35_08b`, `llama3b`, `qwen35_9b`.

Item sets: primary cells, C1 and C2 use the R items left after the gate-2 exclusions (DEVIATIONS_CL.md CL-D1, CL-D2): `qwen35_08b` n = 999, C4 n = 993; `llama3b` n = 999, C4 n = 993; `qwen35_9b` n = 999, C4 n = 993; excluded items are absent, not scored 0.

Claim boundary: every language model here is frozen; the results concern grounded selection accuracy of the same model under different retrieval evidence or turn-1 arguments, not a change in the model.

## `qwen35_08b`

#### Select@10 per cell

| cell | Select@10 [95% CI] (successes/n) |
|---|---:|
| R|Van|A | 0.1882 [0.1642, 0.2112] (188/999) |
| R|PMC|A | 0.2212 [0.1952, 0.2472] (221/999) |
| R|Van|B | 0.1922 [0.1682, 0.2162] (192/999) |
| R|PMC|B | 0.2242 [0.1992, 0.2492] (224/999) |

#### Holm family (alpha 0.05)

| comparison | n | diff [95% CI] | b/c | McNemar p | Holm p |
|---|---:|---:|---:|---:|---:|
| H1' PMC effect, agent A: (PMC,A) - (Van,A) | 999 | +0.0330 [+0.0090, +0.0561] | 90/57 | 0.0081 | 0.0243 |
| H2' SHARP effect, Vanilla: (Van,B) - (Van,A) | 999 | +0.0040 [-0.0050, +0.0140] | 14/10 | 0.5413 | 0.8036 |
| H4' both-retrieved stratum (gold in top-10 under both indexes): Select(PMC,A) - Select(Van,A) | 349 | +0.0258 [-0.0287, +0.0774] | 50/41 | 0.4018 | 0.8036 |

#### Outside the Holm family

| comparison | n | diff [95% CI] | b/c | McNemar p | Holm p |
|---|---:|---:|---:|---:|---:|
| H1' PMC effect, agent B: (PMC,B) - (Van,B) | 999 | +0.0320 [+0.0080, +0.0561] | 92/60 | 0.0117 | - |
| H2' SHARP effect, PMC: (PMC,B) - (PMC,A) | 999 | +0.0030 [-0.0070, +0.0140] | 16/13 | 0.7111 | - |
| Combined: (PMC,B) - (Van,A) | 999 | +0.0360 [+0.0120, +0.0591] | 93/57 | 0.0041 | - |

- H3' interaction (CI only): -0.0010 [-0.0140, +0.0120], no interaction detected.
- LLM-gain difference [Select@10 - E2E@1](PMC,A) - (Van,A): -0.0120 [-0.0400, +0.0170].

#### Decomposition per cell

Correct decline: NONE among items shown a list without the gold.

| cell | n | Select@10 | pool | conditional | pool x cond. | correct decline | false decline | INVALID | E2E@1 | LLM gain | re-query rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R|Van|A | 999 | 0.1882 | 0.4114 | 0.4574 | 0.1882 | 0.2192 | 0.1387 | 0.0020 | 0.1381 | +0.0501 | - |
| R|PMC|A | 999 | 0.2212 | 0.4835 | 0.4576 | 0.2212 | 0.2266 | 0.1077 | 0.0010 | 0.1832 | +0.0380 | - |
| R|Van|B | 999 | 0.1922 | 0.4174 | 0.4604 | 0.1922 | 0.2118 | 0.1295 | 0.0020 | 0.1401 | +0.0521 | 0.0020 |
| R|PMC|B | 999 | 0.2242 | 0.4825 | 0.4647 | 0.2242 | 0.2074 | 0.1037 | 0.0000 | 0.1822 | +0.0420 | 0.0000 |

#### Re-query outcomes (condition B)

| cell | SELECT gold | SELECT other | NONE | INVALID |
|---|---:|---:|---:|---:|
| R|Van|B | 0 | 0 | 0 | 2 |
| R|PMC|B | 0 | 0 | 0 | 0 |

#### Controls (outside the Holm family)

| cell | Select@10 | conditional | share at list position 1 |
|---|---:|---:|---:|
| R|PMC|A|C1 | 0.1782 | 0.3685 | 0.2857 |
| R|Van|A|C1 | 0.1642 | 0.3990 | 0.3002 |
| R|PMC|A|C2 | 0.3644 | 0.3658 | 0.3995 |
| R|Van|A|C2 | 0.3514 | 0.3528 | 0.3701 |
| R|Van|A (primary) | 0.1882 | 0.4574 | 0.4146 |
| R|PMC|A (primary) | 0.2212 | 0.4576 | 0.4431 |

- C2, (PMC,A) - (Van,A) over all items: +0.0130 [-0.0150, +0.0410], McNemar p 0.4043 (b/c 110/97).

#### Diagnostics (no test)

| condition-A INVALID outputs naming select_image with an in-list id given as an integer literal or positional | share |
|---|---:|
| R|Van|A | 0.0000 (0/2) |
| R|PMC|A | 0.0000 (0/1) |
| pooled | 0.0000 (0/3) |

| N set, false search_images call, turn 2 in A: answered NONE | share |
|---|---:|
| N|PMC|A | 0.9105 (173/190) |
| N|Van|A | 0.9053 (172/190) |

#### C3 random-direction index (retrieval only, outside the Holm family)

C3 tests whether any database shift helps (PREREG_CL sec. 7); agent-A queries, 999 items, 995 with an executed call.

| index | E2E@1 [95% CI] | E2E@10 [95% CI] | ANN fidelity |
|---|---:|---:|---:|
| randdir@norerank | 0.1271 [0.1061, 0.1482] (127/999) | 0.4354 [0.4044, 0.4665] (435/999) | 0.5891 |
| vanilla@norerank | 0.1381 [0.1181, 0.1592] (138/999) | 0.4114 [0.3804, 0.4425] (411/999) | 0.5640 |
| pmc_primary@norerank | 0.1832 [0.1582, 0.2072] (183/999) | 0.4835 [0.4525, 0.5145] (483/999) | 0.6131 |

Relative to vanilla, randdir changes E2E@10 by +24 and E2E@1 by -11 items (of 999), against +72 and +45 for pmc_primary; a database shift of the same norm in a random direction gives 33.3% of PMC's E2E@10 gain and none of its E2E@1 gain.
H1' compares the two indexes as built; C3 shows how much of an index-level gain a same-norm shift in a random direction already gives.

#### Cost (turn-2 calls)

| cell | calls per item | prompt tokens | completion tokens |
|---|---:|---:|---:|
| N|PMC|A | 1.000 | 127440 | 1946 |
| N|Van|A | 1.000 | 127400 | 1892 |
| R|PMC|A | 0.996 | 674230 | 13898 |
| R|PMC|A|C1 | 0.996 | 674230 | 14456 |
| R|PMC|A|C2 | 0.996 | 674314 | 14382 |
| R|PMC|B | 0.994 | 673359 | 14069 |
| R|Van|A | 0.996 | 674675 | 14412 |
| R|Van|A|C1 | 0.996 | 674675 | 14127 |
| R|Van|A|C2 | 0.996 | 674623 | 14872 |
| R|Van|B | 0.996 | 675405 | 14444 |

| device | wall-clock s/call mean | median | calls timed | T2 cap hits | T2R cap hits |
|---|---:|---:|---:|---:|---:|
| NVIDIA L4 | 0.861 | 0.935 | 6106 | 8 | 1 |

Wall-clock is volatile, per device; single run.

## `llama3b`

#### Select@10 per cell

| cell | Select@10 [95% CI] (successes/n) |
|---|---:|
| R|Van|A | 0.1702 [0.1471, 0.1932] (170/999) |
| R|PMC|A | 0.2032 [0.1782, 0.2283] (203/999) |
| R|Van|B | 0.1752 [0.1512, 0.1972] (175/999) |
| R|PMC|B | 0.2022 [0.1772, 0.2262] (202/999) |

#### Holm family (alpha 0.05)

| comparison | n | diff [95% CI] | b/c | McNemar p | Holm p |
|---|---:|---:|---:|---:|---:|
| H1' PMC effect, agent A: (PMC,A) - (Van,A) | 999 | +0.0330 [+0.0070, +0.0591] | 100/67 | 0.0130 | 0.0391 |
| H2' SHARP effect, Vanilla: (Van,B) - (Van,A) | 999 | +0.0050 [+0.0000, +0.0110] | 7/2 | 0.1797 | 0.3594 |
| H4' both-retrieved stratum (gold in top-10 under both indexes): Select(PMC,A) - Select(Van,A) | 366 | -0.0082 [-0.0628, +0.0437] | 51/54 | 0.8454 | 0.8454 |

#### Outside the Holm family

| comparison | n | diff [95% CI] | b/c | McNemar p | Holm p |
|---|---:|---:|---:|---:|---:|
| H1' PMC effect, agent B: (PMC,B) - (Van,B) | 999 | +0.0270 [+0.0010, +0.0521] | 98/71 | 0.0452 | - |
| H2' SHARP effect, PMC: (PMC,B) - (PMC,A) | 999 | -0.0010 [-0.0070, +0.0050] | 4/5 | 1.0000 | - |
| Combined: (PMC,B) - (Van,A) | 999 | +0.0320 [+0.0070, +0.0571] | 101/69 | 0.0172 | - |

- H3' interaction (CI only): -0.0060 [-0.0140, +0.0010], no interaction detected.
- LLM-gain difference [Select@10 - E2E@1](PMC,A) - (Van,A): -0.0190 [-0.0521, +0.0140].

#### Decomposition per cell

Correct decline: NONE among items shown a list without the gold.

| cell | n | Select@10 | pool | conditional | pool x cond. | correct decline | false decline | INVALID | E2E@1 | LLM gain | re-query rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R|Van|A | 999 | 0.1702 | 0.4234 | 0.4019 | 0.1702 | 0.0000 | 0.0000 | 0.0130 | 0.1361 | +0.0340 | - |
| R|PMC|A | 999 | 0.2032 | 0.5005 | 0.4060 | 0.2032 | 0.0000 | 0.0000 | 0.0160 | 0.1882 | +0.0150 | - |
| R|Van|B | 999 | 0.1752 | 0.4274 | 0.4098 | 0.1752 | 0.0000 | 0.0000 | 0.0150 | 0.1371 | +0.0380 | 0.0150 |
| R|PMC|B | 999 | 0.2022 | 0.5005 | 0.4040 | 0.2022 | 0.0000 | 0.0000 | 0.0180 | 0.1882 | +0.0140 | 0.0180 |

#### Re-query outcomes (condition B)

| cell | SELECT gold | SELECT other | NONE | INVALID |
|---|---:|---:|---:|---:|
| R|Van|B | 0 | 0 | 0 | 15 |
| R|PMC|B | 0 | 0 | 0 | 18 |

#### Controls (outside the Holm family)

| cell | Select@10 | conditional | share at list position 1 |
|---|---:|---:|---:|
| R|PMC|A|C1 | 0.1892 | 0.3780 | 0.1310 |
| R|Van|A|C1 | 0.1782 | 0.4208 | 0.1264 |
| R|PMC|A|C2 | 0.3413 | 0.3413 | 0.2146 |
| R|Van|A|C2 | 0.3423 | 0.3423 | 0.1744 |
| R|PMC|A|C4 | 0.2075 | 0.4145 | 0.1852 |
| R|Van|A|C4 | 0.1762 | 0.4157 | 0.1746 |
| R|Van|A (primary) | 0.1702 | 0.4019 | 0.1846 |
| R|PMC|A (primary) | 0.2032 | 0.4060 | 0.2197 |

- C2, (PMC,A) - (Van,A) over all items: -0.0010 [-0.0300, +0.0290], McNemar p 1.0000 (b/c 118/119).
- C4, (PMC,A) - (Van,A) over all items: +0.0312 [+0.0050, +0.0584], McNemar p 0.0207 (b/c 100/69).

#### Diagnostics (no test)

| condition-A INVALID outputs naming select_image with an in-list id given as an integer literal or positional | share |
|---|---:|
| R|Van|A | 0.9231 (12/13) |
| R|PMC|A | 1.0000 (16/16) |
| pooled | 0.9655 (28/29) |

| N set, false search_images call, turn 2 in A: answered NONE | share |
|---|---:|
| N|PMC|A | 0.0000 (0/53) |
| N|Van|A | 0.0000 (0/53) |

#### C3 random-direction index (retrieval only, outside the Holm family)

C3 tests whether any database shift helps (PREREG_CL sec. 7); agent-A queries, 999 items, 999 with an executed call.

| index | E2E@1 [95% CI] | E2E@10 [95% CI] | ANN fidelity |
|---|---:|---:|---:|
| randdir@norerank | 0.1351 [0.1141, 0.1562] (135/999) | 0.4575 [0.4254, 0.4875] (457/999) | 0.5922 |
| vanilla@norerank | 0.1361 [0.1151, 0.1582] (136/999) | 0.4234 [0.3924, 0.4545] (423/999) | 0.5673 |
| pmc_primary@norerank | 0.1882 [0.1642, 0.2122] (188/999) | 0.5005 [0.4695, 0.5315] (500/999) | 0.6154 |

Relative to vanilla, randdir changes E2E@10 by +34 and E2E@1 by -1 items (of 999), against +77 and +52 for pmc_primary; a database shift of the same norm in a random direction gives 44.2% of PMC's E2E@10 gain and none of its E2E@1 gain.
H1' compares the two indexes as built; C3 shows how much of an index-level gain a same-norm shift in a random direction already gives.

#### Cost (turn-2 calls)

| cell | calls per item | prompt tokens | completion tokens |
|---|---:|---:|---:|
| N|PMC|A | 1.000 | 34208 | 530 |
| N|Van|A | 1.000 | 34126 | 530 |
| R|PMC|A | 1.000 | 652823 | 9990 |
| R|PMC|A|C1 | 1.000 | 652823 | 9990 |
| R|PMC|A|C2 | 1.000 | 652903 | 9990 |
| R|PMC|A|C4 | 1.000 | 643050 | 9929 |
| R|PMC|B | 1.018 | 665296 | 10242 |
| R|Van|A | 1.000 | 653388 | 9989 |
| R|Van|A|C1 | 1.000 | 653388 | 10035 |
| R|Van|A|C2 | 1.000 | 653464 | 9989 |
| R|Van|A|C4 | 1.000 | 643179 | 9930 |
| R|Van|B | 1.015 | 663792 | 10139 |

| device | wall-clock s/call mean | median | calls timed | T2 cap hits | T2R cap hits |
|---|---:|---:|---:|---:|---:|
| NVIDIA RTX PRO 6000 Blackwell Server Edition | 0.104 | 0.104 | 7350 | 0 | 0 |

Wall-clock is volatile, per device; single run.

## `qwen35_9b`

#### Select@10 per cell

| cell | Select@10 [95% CI] (successes/n) |
|---|---:|
| R|Van|A | 0.2122 [0.1872, 0.2372] (212/999) |
| R|PMC|A | 0.2352 [0.2082, 0.2613] (235/999) |
| R|Van|B | 0.2212 [0.1962, 0.2472] (221/999) |
| R|PMC|B | 0.2352 [0.2082, 0.2613] (235/999) |

#### Holm family (alpha 0.05)

| comparison | n | diff [95% CI] | b/c | McNemar p | Holm p |
|---|---:|---:|---:|---:|---:|
| H1' PMC effect, agent A: (PMC,A) - (Van,A) | 999 | +0.0230 [-0.0010, +0.0480] | 85/62 | 0.0692 | 0.1907 |
| H2' SHARP effect, Vanilla: (Van,B) - (Van,A) | 999 | +0.0090 [+0.0010, +0.0180] | 14/5 | 0.0636 | 0.1907 |
| H4' both-retrieved stratum (gold in top-10 under both indexes): Select(PMC,A) - Select(Van,A) | 361 | -0.0360 [-0.0776, +0.0028] | 24/37 | 0.1237 | 0.1907 |

#### Outside the Holm family

| comparison | n | diff [95% CI] | b/c | McNemar p | Holm p |
|---|---:|---:|---:|---:|---:|
| H1' PMC effect, agent B: (PMC,B) - (Van,B) | 999 | +0.0140 [-0.0100, +0.0390] | 84/70 | 0.2948 | - |
| H2' SHARP effect, PMC: (PMC,B) - (PMC,A) | 999 | +0.0000 [-0.0080, +0.0080] | 9/9 | 1.0000 | - |
| Combined: (PMC,B) - (Van,A) | 999 | +0.0230 [-0.0020, +0.0471] | 88/65 | 0.0750 | - |

- H3' interaction (CI only): -0.0090 [-0.0210, +0.0030], no interaction detected.
- LLM-gain difference [Select@10 - E2E@1](PMC,A) - (Van,A): -0.0280 [-0.0591, +0.0050].

#### Decomposition per cell

Correct decline: NONE among items shown a list without the gold.

| cell | n | Select@10 | pool | conditional | pool x cond. | correct decline | false decline | INVALID | E2E@1 | LLM gain | re-query rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R|Van|A | 999 | 0.2122 | 0.4224 | 0.5024 | 0.2122 | 0.2201 | 0.1209 | 0.0000 | 0.1431 | +0.0691 | - |
| R|PMC|A | 999 | 0.2352 | 0.4955 | 0.4747 | 0.2352 | 0.1865 | 0.1172 | 0.0000 | 0.1942 | +0.0410 | - |
| R|Van|B | 999 | 0.2212 | 0.4344 | 0.5092 | 0.2212 | 0.2206 | 0.1152 | 0.0000 | 0.1431 | +0.0781 | 0.0000 |
| R|PMC|B | 999 | 0.2352 | 0.4975 | 0.4728 | 0.2352 | 0.1824 | 0.1167 | 0.0000 | 0.1942 | +0.0410 | 0.0000 |

#### Re-query outcomes (condition B)

| cell | SELECT gold | SELECT other | NONE | INVALID |
|---|---:|---:|---:|---:|
| R|Van|B | 0 | 0 | 0 | 0 |
| R|PMC|B | 0 | 0 | 0 | 0 |

#### Controls (outside the Holm family)

| cell | Select@10 | conditional | share at list position 1 |
|---|---:|---:|---:|
| R|PMC|A|C1 | 0.2382 | 0.4808 | 0.1178 |
| R|Van|A|C1 | 0.2132 | 0.5047 | 0.0954 |
| R|PMC|A|C2 | 0.4144 | 0.4144 | 0.2234 |
| R|Van|A|C2 | 0.4484 | 0.4484 | 0.1821 |
| R|Van|A (primary) | 0.2122 | 0.5024 | 0.1961 |
| R|PMC|A (primary) | 0.2352 | 0.4747 | 0.2314 |

- C2, (PMC,A) - (Van,A) over all items: -0.0340 [-0.0611, -0.0070], McNemar p 0.0137 (b/c 73/107).

#### Diagnostics (no test)

| condition-A INVALID outputs naming select_image with an in-list id given as an integer literal or positional | share |
|---|---:|
| R|Van|A | n/a (0/0) |
| R|PMC|A | n/a (0/0) |
| pooled | n/a (0/0) |

| N set, false search_images call, turn 2 in A: answered NONE | share |
|---|---:|
| N|PMC|A | 0.7800 (117/150) |
| N|Van|A | 0.7800 (117/150) |

#### C3 random-direction index (retrieval only, outside the Holm family)

C3 tests whether any database shift helps (PREREG_CL sec. 7); agent-A queries, 999 items, 999 with an executed call.

| index | E2E@1 [95% CI] | E2E@10 [95% CI] | ANN fidelity |
|---|---:|---:|---:|
| randdir@norerank | 0.1351 [0.1141, 0.1562] (135/999) | 0.4635 [0.4324, 0.4945] (463/999) | 0.5941 |
| vanilla@norerank | 0.1431 [0.1221, 0.1652] (143/999) | 0.4224 [0.3914, 0.4535] (422/999) | 0.5686 |
| pmc_primary@norerank | 0.1942 [0.1692, 0.2182] (194/999) | 0.4955 [0.4635, 0.5265] (495/999) | 0.6174 |

Relative to vanilla, randdir changes E2E@10 by +41 and E2E@1 by -8 items (of 999), against +73 and +51 for pmc_primary; a database shift of the same norm in a random direction gives 56.2% of PMC's E2E@10 gain and none of its E2E@1 gain.
H1' compares the two indexes as built; C3 shows how much of an index-level gain a same-norm shift in a random direction already gives.

#### Cost (turn-2 calls)

| cell | calls per item | prompt tokens | completion tokens |
|---|---:|---:|---:|
| N|PMC|A | 1.000 | 100676 | 989 |
| N|Van|A | 1.000 | 100640 | 988 |
| R|PMC|A | 1.000 | 678467 | 14055 |
| R|PMC|A|C1 | 1.000 | 678467 | 14082 |
| R|PMC|A|C2 | 1.000 | 678495 | 14482 |
| R|PMC|B | 0.997 | 676790 | 14074 |
| R|Van|A | 1.000 | 678893 | 13751 |
| R|Van|A|C1 | 1.000 | 678893 | 13571 |
| R|Van|A|C2 | 1.000 | 678926 | 14527 |
| R|Van|B | 0.997 | 677115 | 13734 |

| device | wall-clock s/call mean | median | calls timed | T2 cap hits | T2R cap hits |
|---|---:|---:|---:|---:|---:|
| NVIDIA L4 | 1.289 | 1.456 | 5763 | 0 | 0 |

Wall-clock is volatile, per device; single run.

## Provenance

- 18 input files hashed (sha256 in cl_results.json).
- Gate-2 exclusions (sha256 882daa24f41d): all = r495183_518499; C4 additionally = r337139_557172, r366630_345242, r41077_549891, r441453_649864, r453622_223029, r575389_517773.
- Code sha256 (first 12): score_cl.py 58a382b35bc3, report_cl.py c4e0dd729c07, score_stats.py 782e5bf3a91d, turn2.py 90550ea369ec, config.py 82bc48fc88d1.
