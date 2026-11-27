# BFCL live data card

All numbers below are produced by `bfcl_live/data_card.py` from the files listed here.

## Provenance

- Repo: https://github.com/ShishirPatil/gorilla (subdir `berkeley-function-call-leaderboard`)
- Download date: 2026-11-26
- **v3** commit `791f7aca0f174da17edd40d795daad4254970db9` (2025-06-05); path prefix `berkeley-function-call-leaderboard/data/`; parent of c15b2a1 (2025-06-09, PyPI packagerize) which moved files; last commit holding BFCL_v3_live_* names
- **v4** commit `6ea57973c7a6097fd7c5915698c54c17c5b1b6c8` (2026-03-23); path prefix `berkeley-function-call-leaderboard/bfcl_eval/data/`; repo HEAD at download
- v3 files used for the card: `BFCL_v3_live_{simple,multiple,parallel,parallel_multiple,irrelevance,relevance}.json` under `<prefix>/` and `possible_answer/BFCL_v3_live_{simple,multiple,parallel,parallel_multiple}.json`.
- The repo's v3 live names no longer exist at HEAD (renamed to `BFCL_v4_live_*` under `bfcl_eval/data/`); v3 files were taken from the last commit that still has the v3 names. Both are stored under `/Volumes/Barracuda/sharp_bfcl_live/data/{v3,v4}/`.
- `BFCL_v3_live_relevance.json` has no possible_answer file in either version (relevance items have no gold call).
- License (LICENSE at v4 commit, first lines verbatim): "Apache License Version 2.0, January 2004"
- Language detection: ASCII heuristic (>=95% of alphabetic chars ASCII) and `langdetect` (seed 0): available.
- Code-like patterns: backtick, `{`/`}`, URL (`http(s)://`, `www.`), JSON key (`"k":`).

## v3 vs v4 live files

- simple: v3 n=258, v4 n=258, identical=False, ids+questions identical=False
- multiple: v3 n=1053, v4 n=1053, identical=False, ids+questions identical=False
- parallel: v3 n=16, v4 n=16, identical=True, ids+questions identical=True
- parallel_multiple: v3 n=24, v4 n=24, identical=True, ids+questions identical=True
- irrelevance: v3 n=882, v4 n=884, identical=False, ids+questions identical=False
- relevance: v3 n=18, v4 n=16, identical=False, ids+questions identical=False

## Overlap with ServiceNow-AI/BFCL_v3_audio

- HF API dump (dataset sha `bce0c5dd23971bacd49112427ae4ab90d0a02ab0`) configs: BFCL_v3_irrelevance, BFCL_v3_multiple, BFCL_v3_parallel, BFCL_v3_parallel_multiple, BFCL_v3_simple
- Files: .gitattributes, BFCL_v3_irrelevance/test-00000-of-00001.parquet, BFCL_v3_multiple/test-00000-of-00001.parquet, BFCL_v3_parallel/test-00000-of-00001.parquet, BFCL_v3_parallel_multiple/test-00000-of-00001.parquet, BFCL_v3_simple/test-00000-of-00001.parquet, README.md
- Any config/file with 'live' in its name: False
- Items are not matched by id/text (audio set has no live category and its example counts for irrelevance (240) differ from live_irrelevance); overlap by content is unconfirmed beyond the absence of a live config.

## live_simple

- Items: 258; possible answers: 258
- Item fields: ['function', 'id', 'question']; message fields: ['content', 'role']
- Answer fields: ['ground_truth', 'id']; `ground_truth` = list of calls, each `{func: {arg: [accepted values]}}` ("" in list = arg optional)
- Message roles over all items: system: 11, user: 258
- Turn lists per item (`len(question)`): 1: 258
- User messages per item: 1: 258; items with system msg: 11; items with assistant msg before final user msg: 0
- Final user message language: ASCII-heuristic pass 246/258; langdetect en 238/258; both 235/258; langdetect top: [('en', 238), ('fr', 3), ('th', 3), ('de', 2), ('zh-cn', 2), ('ko', 2)]
- Final user message words: min 1 / median 16.0 / p95 45 / max 212
- Code-like final user messages: 13/258 (by pattern, overlapping: backtick: 2, brace: 3, json_kv: 2, url: 9)
- Offered functions per item: min 1 / median 1.0 / p95 1 / max 1 (counts: 1: 258)
- Gold calls per item: 1: 258; items without answer: 0
- Args per gold call (n=258): min 0 / median 2.0 / p95 7 / max 10
- Value types in possible answers (leaf values and containers): NoneType: 43, bool: 48, dict: 21, float: 50, int: 119, list: 150, str: 859; args with "" (optional) option: 208
- **Text-only filter** (single user turn, no prior assistant or system msg, English = ASCII heuristic AND langdetect en, 3-60 words, no code-like): **pass 207/258**
  - Offered functions per passing item: min 1 / median 1 / p95 1 / max 1 (counts: 1: 207)
  - Eligible ids written to results/eligible_simple.json (207)
  - Excluded, first failing reason: >60 words: 9, ascii but langdetect != en: 10, code-like: 10, has system msg: 11, non-ASCII (heuristic): 11
  - Excluded, independent counts (overlapping): <3 words: 6, >60 words: 9, ascii but langdetect != en: 11, code-like: 13, has system msg: 11, non-ASCII (heuristic): 12

### Example (shortest item by JSON length, verbatim)

```json
{"id": "live_simple_247-129-0", "question": [[{"role": "user", "content": "Give me the application version."}]], "function": [{"name": "version_api.VersionApi.get_version", "description": "Retrieves the current version information of the application, including its name and version number.", "parameters": {"type": "dict", "required": [], "properties": {}}}]}
```
```json
{"id": "live_simple_247-129-0", "ground_truth": [{"version_api.VersionApi.get_version": {}}]}
```

## live_multiple

- Items: 1053; possible answers: 1053
- Item fields: ['function', 'id', 'question']; message fields: ['content', 'role']
- Answer fields: ['ground_truth', 'id']; `ground_truth` = list of calls, each `{func: {arg: [accepted values]}}` ("" in list = arg optional)
- Message roles over all items: system: 37, user: 1053
- Turn lists per item (`len(question)`): 1: 1053
- User messages per item: 1: 1053; items with system msg: 37; items with assistant msg before final user msg: 0
- Final user message language: ASCII-heuristic pass 1038/1053; langdetect en 1021/1053; both 1018/1053; langdetect top: [('en', 1021), ('id', 5), ('no', 4), ('ko', 4), ('da', 3), ('af', 3)]
- Final user message words: min 1 / median 16 / p95 34 / max 757
- Code-like final user messages: 11/1053 (by pattern, overlapping: backtick: 1, brace: 1, json_kv: 1, url: 10)
- Offered functions per item: min 2 / median 4 / p95 7 / max 37 (counts: 10: 14, 2: 224, 26: 1, 3: 302, 37: 1, 4: 176, 5: 195, 6: 78, 7: 33, 8: 18, 9: 11)
- Gold calls per item: 1: 1053; items without answer: 0
- Args per gold call (n=1053): min 0 / median 3 / p95 6 / max 21
- Value types in possible answers (leaf values and containers): NoneType: 331, bool: 580, dict: 15, float: 102, int: 390, list: 105, str: 4166; args with "" (optional) option: 1506
- **Text-only filter** (single user turn, no prior assistant or system msg, English = ASCII heuristic AND langdetect en, 3-60 words, no code-like): **pass 967/1053**
  - Offered functions per passing item: min 2 / median 3 / p95 7 / max 37 (counts: 10: 13, 2: 196, 26: 1, 3: 291, 37: 1, 4: 157, 5: 176, 6: 72, 7: 33, 8: 17, 9: 10)
  - Eligible ids written to results/eligible_multiple.json (967)
  - Excluded, first failing reason: <3 words: 1, >60 words: 7, ascii but langdetect != en: 18, code-like: 9, has system msg: 37, non-ASCII (heuristic): 14
  - Excluded, independent counts (overlapping): <3 words: 9, >60 words: 7, ascii but langdetect != en: 20, code-like: 11, has system msg: 37, non-ASCII (heuristic): 15

### Example (shortest item by JSON length, verbatim)

```json
{"id": "live_multiple_36-12-0", "question": [[{"role": "user", "content": "can you create todo for \"go for shopping at 9 pm\""}]], "function": [{"name": "todo_add", "description": "Adds a new item to the to-do list with the specified content.", "parameters": {"type": "dict", "required": ["content"], "properties": {"content": {"type": "string", "description": "The text content of the to-do item to be added."}}}}, {"name": "todo_delete", "description": "Deletes a todo item from the list based on the specified content.", "parameters": {"type": "dict", "required": ["content"], "properties": {"content": {"type": "string", "description": "The text content of the todo item to be identified and deleted."}}}}]}
```
```json
{"id": "live_multiple_36-12-0", "ground_truth": [{"todo_add": {"content": ["go for shopping at 9 pm"]}}]}
```

## live_parallel

- Items: 16; possible answers: 16
- Item fields: ['function', 'id', 'question']; message fields: ['content', 'role']
- Answer fields: ['ground_truth', 'id']; `ground_truth` = list of calls, each `{func: {arg: [accepted values]}}` ("" in list = arg optional)
- Message roles over all items: system: 1, user: 16
- Turn lists per item (`len(question)`): 1: 16
- User messages per item: 1: 16; items with system msg: 1; items with assistant msg before final user msg: 0
- Final user message language: ASCII-heuristic pass 15/16; langdetect en 14/16; both 14/16; langdetect top: [('en', 14), ('zh-cn', 1), ('es', 1)]
- Final user message words: min 1 / median 15.0 / p95 42 / max 67
- Code-like final user messages: 0/16 (by pattern, overlapping: )
- Offered functions per item: min 1 / median 1.0 / p95 2 / max 2 (counts: 1: 14, 2: 2)
- Gold calls per item: 2: 13, 3: 1, 4: 1, 6: 1; items without answer: 0
- Args per gold call (n=39): min 1 / median 2 / p95 4 / max 6
- Value types in possible answers (leaf values and containers): float: 10, int: 6, str: 132; args with "" (optional) option: 32

### Example (shortest item by JSON length, verbatim)

```json
{"id": "live_parallel_0-0-0", "question": [[{"role": "user", "content": "请问北京的当前天气状况如何？还有，上海的天气情况是怎样的？"}]], "function": [{"name": "get_current_weather", "description": "Retrieves the current weather conditions for a specified city and state.", "parameters": {"type": "dict", "required": ["location"], "properties": {"location": {"type": "string", "description": "The location for which to get the weather, in the format of 'City, State', such as 'San Francisco, CA' if State for the city exists. 'City, Country' if State for the city doesn't exist."}, "unit": {"type": "string", "description": "The unit of temperature for the weather report.", "enum": ["celsius", "fahrenheit"], "default": "fahrenheit"}}}}]}
```
```json
{"id": "live_parallel_0-0-0", "ground_truth": [{"get_current_weather": {"location": ["Beijing, China"], "unit": ["", "fahrenheit"]}}, {"get_current_weather": {"location": ["Shanghai, China"], "unit": ["", "fahrenheit"]}}]}
```

## live_parallel_multiple

- Items: 24; possible answers: 24
- Item fields: ['function', 'id', 'question']; message fields: ['content', 'role']
- Answer fields: ['ground_truth', 'id']; `ground_truth` = list of calls, each `{func: {arg: [accepted values]}}` ("" in list = arg optional)
- Message roles over all items: user: 24
- Turn lists per item (`len(question)`): 1: 24
- User messages per item: 1: 24; items with system msg: 0; items with assistant msg before final user msg: 0
- Final user message language: ASCII-heuristic pass 22/24; langdetect en 22/24; both 22/24; langdetect top: [('en', 22), ('zh-cn', 1), ('ko', 1)]
- Final user message words: min 1 / median 22.5 / p95 73 / max 77
- Code-like final user messages: 0/24 (by pattern, overlapping: )
- Offered functions per item: min 2 / median 4.0 / p95 8 / max 9 (counts: 2: 9, 3: 2, 4: 3, 5: 6, 6: 2, 8: 1, 9: 1)
- Gold calls per item: 2: 20, 3: 2, 4: 1, 5: 1; items without answer: 0
- Args per gold call (n=55): min 1 / median 3 / p95 4 / max 6
- Value types in possible answers (leaf values and containers): NoneType: 3, bool: 15, dict: 1, float: 5, int: 17, list: 5, str: 168; args with "" (optional) option: 52

### Example (shortest item by JSON length, verbatim)

```json
{"id": "live_parallel_multiple_16-14-0", "question": [[{"role": "user", "content": "What's the area of a square with a side of size 5 cm and what is the weather in Queenstown Singapore?"}]], "function": [{"name": "get_current_weather", "description": "Retrieves the current weather conditions for a specified location, such as 'San Francisco, CA'.", "parameters": {"type": "dict", "required": ["location"], "properties": {"location": {"type": "string", "description": "The location for which to get the weather, in the format of 'City, State (abbr)' or 'City, Country', such as 'San Francisco, CA', 'Paris, France', or 'New York, NY'."}, "unit": {"type": "string", "description": "The unit of measurement for temperature values.", "enum": ["celsius", "fahrenheit"], "default": "fahrenheit"}}}}, {"name": "get_area_of_square", "description": "Calculate the area of a square by squaring the length of one of its sides.", "parameters": {"type": "dict", "required": ["size"], "properties": {"size": {"type": "float", "description": "The length of one side of the square in units."}}}}]}
```
```json
{"id": "live_parallel_multiple_16-14-0", "ground_truth": [{"get_area_of_square": {"size": [5.0]}}, {"get_current_weather": {"location": ["Queenstown, Singapore"], "unit": ["", "fahrenheit"]}}]}
```

## live_irrelevance

- Items: 882; possible answers: none (file absent)
- Item fields: ['function', 'id', 'question']; message fields: ['content', 'role']
- Message roles over all items: assistant: 11, system: 42, user: 903
- Turn lists per item (`len(question)`): 1: 882
- User messages per item: 1: 873, 12: 1, 2: 6, 3: 2; items with system msg: 42; items with assistant msg before final user msg: 8
- Final user message language: ASCII-heuristic pass 832/882; langdetect en 697/882; both 692/882; langdetect top: [('en', 697), ('id', 18), ('nl', 13), ('ko', 11), ('zh-cn', 9), ('so', 9)]
- Final user message words: min 1 / median 8.0 / p95 47 / max 1260
- Code-like final user messages: 29/882 (by pattern, overlapping: backtick: 1, brace: 16, json_kv: 10, url: 12)
- Offered functions per item: min 0 / median 1.0 / p95 6 / max 37 (counts: 0: 4, 1: 508, 10: 5, 12: 2, 2: 90, 3: 62, 37: 1, 4: 71, 5: 75, 6: 40, 7: 17, 8: 6, 9: 1)
- **Text-only filter** (single user turn, no prior assistant or system msg, English = ASCII heuristic AND langdetect en, 3-60 words, no code-like): **pass 603/882**
  - Offered functions per passing item: min 0 / median 1 / p95 6 / max 12 (counts: 0: 3, 1: 348, 10: 3, 12: 1, 2: 57, 3: 48, 4: 49, 5: 53, 6: 23, 7: 11, 8: 6, 9: 1)
  - Eligible ids written to results/eligible_irrelevance.json (603)
  - Excluded, first failing reason: <3 words: 16, >60 words: 26, ascii but langdetect != en: 128, code-like: 13, has system msg: 41, non-ASCII (heuristic): 46, not single user msg / prior assistant msg: 9
  - Excluded, independent counts (overlapping): <3 words: 113, >60 words: 29, ascii but langdetect != en: 140, code-like: 29, has system msg: 42, non-ASCII (heuristic): 50, not single user msg / prior assistant msg: 9

### Example (shortest item by JSON length, verbatim)

```json
{"id": "live_irrelevance_123-9-3", "question": [[{"role": "user", "content": "\ntemp=\"hello=good=\"\nplease write code to use .split() to split it into [\"hello\", \"good=\"]\n"}]], "function": []}
```

## live_relevance

- Items: 18; possible answers: none (file absent)
- Item fields: ['function', 'id', 'question']; message fields: ['content', 'role']
- Message roles over all items: system: 1, user: 18
- Turn lists per item (`len(question)`): 1: 18
- User messages per item: 1: 18; items with system msg: 1; items with assistant msg before final user msg: 0
- Final user message language: ASCII-heuristic pass 18/18; langdetect en 18/18; both 18/18; langdetect top: [('en', 18)]
- Final user message words: min 6 / median 17.5 / p95 167 / max 167
- Code-like final user messages: 0/18 (by pattern, overlapping: )
- Offered functions per item: min 1 / median 3.0 / p95 5 / max 5 (counts: 1: 5, 2: 3, 3: 4, 4: 3, 5: 3)

### Example (shortest item by JSON length, verbatim)

```json
{"id": "live_relevance_3-3-0", "question": [[{"role": "user", "content": "Could you tell me the current temperature in New York, using its latitude and longitude coordinates?"}]], "function": [{"name": "open_meteo_api.fetch_weather_data", "description": "Fetches the current temperature from the Open-Meteo API for a specified location using latitude and longitude coordinates.", "parameters": {"type": "dict", "required": ["coordinates"], "properties": {"coordinates": {"type": "tuple", "description": "A tuple containing the latitude and longitude of the location for which the weather data is requested. Latitude and longitude should be in decimal degrees.", "items": {"type": "float"}}, "units": {"type": "string", "description": "The unit system in which the temperature will be returned.", "enum": ["Celsius", "Fahrenheit", "Kelvin"], "default": "Celsius"}}}}]}
```
