# TTS feasibility spike (5 fixed sentences only; M1 CPU, 4 torch threads)

RECOMMENDATION: Kokoro-82M. Byte-identical across separate processes, Apache-2.0 code AND weights, 54 voices, RTF ~0.3.
Outputs/scripts: /Volumes/Barracuda/sharp_bfcl_live/tts_spike/ (scripts/, kokoro_*, say_*, piper_*). Venvs: ~/.cache/sharp_bfcl_live_tts_venv (kokoro), ~/.cache/sharp_bfcl_live_tts_venv_piper (piper; separate to keep deps clean).

1. Kokoro-82M: INSTALL OK (py3.12, pip: kokoro 0.9.4, misaki 0.9.4, torch 2.15.0, spacy 3.8.18; en_core_web_sm auto-downloaded on first run). No espeak-ng installed and none needed for these 5 sentences.
   - Licence: code `LICENSE` Apache License 2.0 (https://github.com/hexgrad/kokoro/blob/main/LICENSE; misaki same). Weights: HF card metadata `license: apache-2.0`; README: "With Apache-licensed weights, Kokoro can be deployed anywhere from production environments to personal projects." (https://huggingface.co/hexgrad/Kokoro-82M). Training data is stated as permissive/public-domain/Apache-MIT-CC BY (README table).
   - Voices: 54 voice files total (all languages); American+British English per HF file list: af_ 11 (alloy aoede bella heart jessica kore nicole nova river sarah sky), am_ 9 (adam echo eric fenrir liam michael onyx puck santa), bf_ (alice emma isabella lily), bm_ (daniel fable george lewis). Prefix = accent (a US / b GB) + gender (f/m). Only af_heart, am_adam, bm_george were actually run.
   - Speed: RTF 0.27-0.31 (af_heart, 2 runs), 0.29 (bm_george), 0.42 (am_adam; first-use/loading noise). Sample rate 24000 Hz, I wrote PCM_16.
   - Determinism: af_heart, 2 separate processes, torch.manual_seed(0): 5/5 wav byte-identical (cmp). Not re-tested for other voices or across machines/torch versions.
   - Whisper small.en WER (case/punct-stripped, no number normalisation): af_heart 0.160, bm_george 0.080, am_adam 0.120. All errors are formatting only ("4" for four, "7.30 pm", "US$250"); no word-level mishearings. Number normalisation is needed before computing real WER.
2. Piper: INSTALL OK (pip piper-tts 1.8.0, onnxruntime 1.32.0). Voices en_US-lessac-medium, en_GB-alan-medium downloaded from rhasspy/piper-voices (40 English models: ~31 en_US, ~9 en_GB voice dirs; many multi-speaker).
   - Licence CAVEAT: the maintained pip package is GPL-3.0-or-later (PyPI license field; repo OHF-voice/piper1-gpl). The old MIT rhasspy/piper is archived (not tested). Voice licences are per-dataset: lessac model card links the Lessac Blizzard 2013 licence (form-gated, not a clean open licence); alan card says "License: See URL" (mimic3-voices). Not verified verbatim beyond that.
   - Speed: RTF 0.28 (lessac), 0.38 (alan). Sample rate 22050 Hz.
   - Determinism: FAILED. lessac, 2 processes: all 5 wavs differ, sample counts differ (e.g. 69632 vs 67584), so no sample-wise diff is defined (stochastic duration/noise in VITS; seed control not attempted).
   - WER: lessac 0.160 (dropped "Set", "Find" mishear), alan 0.080.
3. macOS `say`: WORKS, no install. Licence: Apple system voices, EULA-bound, not open (not fetched/verbatim). 43 en_ entries in `say -v '?'` incl. novelty voices (Albert, Bells...), en_US/GB/AU/IN/IE accents (Samantha, Daniel, Karen, Moira, Aman...); no clean gender labels in output.
   - Speed: ~1 s wall per sentence incl. process start (RTF not measured precisely). Output set to 22050 Hz LEI16 WAV.
   - Determinism: Samantha, 2 runs, 5/5 byte-identical. Could change with macOS updates.
   - WER: Samantha 0.140 (misheard "250" as "to US$150"), Daniel 0.120.

Conclusion: Kokoro is the only candidate that meets all of open code+weights licence, many distinct voices, determinism and good intelligibility. Caveats: determinism observed only for one voice, one machine; pin kokoro/misaki/torch versions and re-run the gate on every voice used in the experiment. WER sample is n=5 sentences, a rough check only.

## Follow-up: 8-voice selection (Kokoro rev f3ff3571791e39611d31c381e3a41a3af07b4987)

VOICES.md was not in the local snapshot; fetched at the pinned revision (saved as /Volumes/Barracuda/sharp_bfcl_live/tts_spike/VOICES_f3ff357.md). Verbatim rows (af_heart row is bold-formatted with empty quality/duration cells in the source):

```
| ---- | ------ | -------------- | ----------------- | ------------- | ------ |
| **af\_heart** | 🚺❤️ | | | **A** | `0ab5709b` |
| af_alloy | 🚺 | B | MM minutes | C | `6d877149` |
| af_aoede | 🚺 | B | H hours | C+ | `c03bd1a4` |
| af_bella | 🚺🔥 | **A** | **HH hours** | **A-** | `8cb64e02` |
| af_jessica | 🚺 | C | MM minutes | D | `cdfdccb8` |
| af_kore | 🚺 | B | H hours | C+ | `8bfbc512` |
| af_nicole | 🚺🎧 | B | **HH hours** | B- | `c5561808` |
| af_nova | 🚺 | B | MM minutes | C | `e0233676` |
| af_river | 🚺 | C | MM minutes | D | `e149459b` |
| af_sarah | 🚺 | B | H hours | C+ | `49bd364e` |
| af_sky | 🚺 | B | _M minutes_ 🤏 | C- | `c799548a` |
| am_adam | 🚹 | D | H hours | F+ | `ced7e284` |
| am_echo | 🚹 | C | MM minutes | D | `8bcfdc85` |
| am_eric | 🚹 | C | MM minutes | D | `ada66f0e` |
| am_fenrir | 🚹 | B | H hours | C+ | `98e507ec` |
| am_liam | 🚹 | C | MM minutes | D | `c8255075` |
| am_michael | 🚹 | B | H hours | C+ | `9a443b79` |
| am_onyx | 🚹 | C | MM minutes | D | `e8452be1` |
| am_puck | 🚹 | B | H hours | C+ | `dd1d8973` |
| am_santa | 🚹 | C | _M minutes_ 🤏 | D- | `7f2f7582` |
| Name | Traits | Target Quality | Training Duration | Overall Grade | SHA256 |
| ---- | ------ | -------------- | ----------------- | ------------- | ------ |
| bf_alice | 🚺 | C | MM minutes | D | `d292651b` |
| bf_emma | 🚺 | B | **HH hours** | B- | `d0a423de` |
| bf_isabella | 🚺 | B | MM minutes | C | `cdd4c370` |
| bf_lily | 🚺 | C | MM minutes | D | `6e09c2e4` |
| bm_daniel | 🚹 | C | MM minutes | D | `fc3fce4e` |
| bm_fable | 🚹 | B | MM minutes | C | `d44935f3` |
| bm_george | 🚹 | B | MM minutes | C | `f1bc8122` |
| bm_lewis | 🚹 | C | H hours | D+ | `b5204750` |
```

Rule: per group, top-2 overall grade; ordering A > A- > B- > C+ > C > C- > D+ > D > D- > F+ (signed grades treated as distinct); ties alphabetical.
Selected: af_heart (A), af_bella (A-); am_fenrir (C+), am_michael (C+) [3-way tie fenrir/michael/puck at C+, alphabetical]; bf_emma (B-), bf_isabella (C); bm_fable (C), bm_george (C) [tie with fable/george only; daniel D, lewis D+].

Gate: 5 sentences x 2 separate processes, torch.manual_seed(0), speed=1.0 (explicit), per-voice cmp of all 5 wavs; WER = Whisper small.en, no number normalisation (formatting errors like '4' vs 'four' inflate it). voice sha256 = of .pt at pinned revision (first 8 hex match VOICES.md).

```
af_heart byte_identical=yes sha256=0ab5709b8ffab19bfd849cd11d98f75b60af7733253ad0d67b12382a102cb4ff
af_bella byte_identical=yes sha256=8cb64e02fcc8de0327a8e13817e49c76c945ecf0052ceac97d3081480e8e48d6
am_fenrir byte_identical=yes sha256=98e507eca1db08230ae3b6232d59c10aec9630022d19accac4f5d12fcec3c37a
am_michael byte_identical=yes sha256=9a443b79a4b22489a5b0ab7c651a0bcd1a30bef675c28333f06971abbd47bd37
bf_emma byte_identical=yes sha256=d0a423deabf4a52b4f49318c51742c54e21bb89bbbe9a12141e7758ddb5da701
bf_isabella byte_identical=yes sha256=cdd4c37003805104d1d08fb1e05855c8fb2c68de24ca6e71f264a30aaa59eefd
bm_fable byte_identical=yes sha256=d44935f3135257a9064df99f007fc1342ff1aa767552b4a4fa4c3b2e6e59079c
bm_george byte_identical=yes sha256=f1bc812213dc59774769e5c80004b13eeb79bd78130b11b2d7f934542dab811b

g8_af_bella_r1 WER(raw-norm)=0.080
g8_af_heart_r1 WER(raw-norm)=0.160
g8_am_fenrir_r1 WER(raw-norm)=0.120
g8_am_michael_r1 WER(raw-norm)=0.160
g8_bf_emma_r1 WER(raw-norm)=0.100
g8_bf_isabella_r1 WER(raw-norm)=0.120
g8_bm_fable_r1 WER(raw-norm)=0.120
g8_bm_george_r1 WER(raw-norm)=0.080
```
