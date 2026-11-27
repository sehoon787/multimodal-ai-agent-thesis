# SHARP history check: BFCL live items (run 2026-11-26 08:38:25 KST)

Question: did SHARP (icassp2027/current/sharp_slu, sharp_slu_release) or the thesis ever use a BFCL live item or category? Every command and its full output are below.

## `grep -r -l -i -E 'live_simple|live_multiple|live_irrelevance|live_parallel|live_relevance|BFCL_v3_live|BFCL_v4_live|bfcl_live' icassp2027/current/sharp_slu` (excluding .git and caches)
```
(no match)
```

## `grep -r -l -i -E 'live_simple|live_multiple|live_irrelevance|live_parallel|live_relevance|BFCL_v3_live|BFCL_v4_live|bfcl_live' icassp2027/current/sharp_slu_release` (excluding .git and caches)
```
(no match)
```

## `grep -r -l -i -E 'live_simple|live_multiple|live_irrelevance|live_parallel|live_relevance|BFCL_v3_live|BFCL_v4_live|bfcl_live' thesis/paper` (excluding .git and caches)
```
(no match)
```

## `grep -r -l -i -E 'live_simple|live_multiple|live_irrelevance|live_parallel|live_relevance|BFCL_v3_live|BFCL_v4_live|bfcl_live' thesis/experiments/pmc_sharp_e2e` (excluding .git and caches)
```
(no match)
```

## Matching lines in the files found under sharp_slu
```
```

## ServiceNow-AI/BFCL_v3_audio configurations (HF API dump saved by the data step)
```
sha: bce0c5dd23971bacd49112427ae4ab90d0a02ab0
configs/files: ['.gitattributes', 'BFCL_v3_irrelevance', 'BFCL_v3_irrelevance/test-00000-of-00001.parquet', 'BFCL_v3_multiple', 'BFCL_v3_multiple/test-00000-of-00001.parquet', 'BFCL_v3_parallel', 'BFCL_v3_parallel/test-00000-of-00001.parquet', 'BFCL_v3_parallel_multiple', 'BFCL_v3_parallel_multiple/test-00000-of-00001.parquet', 'BFCL_v3_simple', 'BFCL_v3_simple/test-00000-of-00001.parquet', 'README.md', 'mt-bench_audio']
contains "live": False
```

## Content check: BFCL v3 live question texts vs SHARP's BFCL gold question texts
```
SHARP BFCL gold files: 5 | distinct strings: 11150
live_simple: live questions 258 | exact (normalized) matches in SHARP BFCL gold: 0 []
live_multiple: live questions 1053 | exact (normalized) matches in SHARP BFCL gold: 1 ['find out the rewards for playing fortnite on playstation platform with different missions and trophies']
live_irrelevance: live questions 882 | exact (normalized) matches in SHARP BFCL gold: 11 ['e', 'air', 'retrieve the average house price in california']
```
