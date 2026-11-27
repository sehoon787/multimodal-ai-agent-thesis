"""Sampling, gold-mapping, N-exclusion and wav tests on synthetic fixtures: no real data, no
network, no models. The golden values pin numpy's RNG stream: if a numpy upgrade changes them,
the pre-registered R sample would silently change too."""

from __future__ import annotations

import io
import json
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import soundfile as sf

from e2e import config, sample

# --------------------------------------------------------------------------- fixtures

N_WORLD_IMAGES = 12
SIX_CAPTION_IMAGES = (3, 8)

# sample.choose_queries(group_queries(world_qrels()), config.SAMPLE_SEED, 5), frozen
GOLDEN_PICKS = [
    ("000000001007", "spk01s2-HIT01_1007_10072"),
    ("000000001042", "spk06s0-HIT06_1042_10420"),
    ("000000001056", "spk08s4-HIT08_1056_10564"),
    ("000000001063", "spk09s0-HIT09_1063_10630"),
    ("000000001070", "spk10s3-HIT10_1070_10703"),
]
# first 8 draws of default_rng(config.CARRIER_SEED).integers(5), frozen
GOLDEN_CARRIER_INDEXES = [2, 1, 0, 0, 4, 1, 1, 3]

R_ROW_KEYS = [
    "uid",
    "query_id",
    "corpus_id",
    "cocoid",
    "sentid",
    "gold_caption",
    "carrier",
    "wav_path",
    "converted_from",
]


def world_cocoid(image: int) -> int:
    return 1000 + 7 * image


def world_sentids(image: int) -> list[int]:
    count = 6 if image in SIX_CAPTION_IMAGES else 5
    return [world_cocoid(image) * 10 + j for j in range(count)]


def world_query_id(image: int, sentid: int) -> str:
    return f"spk{image:02d}s{sentid % 10}-HIT{image:02d}_{world_cocoid(image)}_{sentid}"


def world_qrels(n_images: int = N_WORLD_IMAGES) -> list[tuple[str, str]]:
    return [
        (world_query_id(image, sentid), f"{world_cocoid(image):012d}")
        for image in range(n_images)
        for sentid in world_sentids(image)
    ]


def world_caption(sentid: int) -> str:
    return f"A caption for {sentid}."


def world_decoy(cocoid: int, split: str, sentid: int) -> dict:
    return {
        "cocoid": cocoid,
        "split": split,
        "sentids": [sentid],
        "sentences": [{"sentid": sentid, "raw": "A decoy."}],
    }


def world_karpathy_images(n_images: int = N_WORLD_IMAGES) -> list[dict]:
    """Karpathy-style `images`: the test images, padded raw text, plus two non-test decoys."""
    images = [
        {
            "cocoid": world_cocoid(image),
            "split": "test",
            "sentids": world_sentids(image),
            "sentences": [
                {"sentid": s, "raw": f"  {world_caption(s)} \n"} for s in world_sentids(image)
            ],
        }
        for image in range(n_images)
    ]
    decoys = [world_decoy(9001, "train", 90010), world_decoy(9002, "val", 90020)]
    return images + decoys


def reference_picks(
    queries_by_image: Mapping[str, Sequence[str]], seed: int, n: int
) -> list[tuple[str, str]]:
    """The sampling rule, written out literally."""
    image_ids = sorted(queries_by_image)
    rng = np.random.default_rng(seed)
    chosen = sorted(rng.choice(image_ids, size=n, replace=False))
    return [
        (str(image), sorted(queries_by_image[image])[rng.integers(len(queries_by_image[image]))])
        for image in chosen
    ]


def tone(freq_hz: float, seconds: float = 0.25, sample_rate: int = 16000, channels: int = 1):
    t = np.arange(int(seconds * sample_rate)) / sample_rate
    wave = np.round(3000 * np.sin(2 * np.pi * freq_hz * t)).astype(np.int16)
    return wave if channels == 1 else np.stack([wave] * channels, axis=1)


def wav_bytes(samples: np.ndarray, sample_rate: int = 16000, subtype: str = "PCM_16") -> bytes:
    buffer = io.BytesIO()
    sf.write(buffer, samples, sample_rate, subtype=subtype, format="WAV")
    return buffer.getvalue()


def write_shard(path: Path, clips: Mapping[str, bytes], row_group_size: int = 2) -> None:
    audio_type = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    table = pa.table(
        {
            "id": pa.array(list(clips), pa.string()),
            "audio": pa.array(
                [{"bytes": data, "path": f"{key}.wav"} for key, data in clips.items()],
                type=audio_type,
            ),
        }
    )
    pq.write_table(table, path, row_group_size=row_group_size)


# --------------------------------------------------------------------------- PREREG constants


def test_config_pins_the_prereg_values() -> None:
    assert config.CARRIERS == (
        "Show me photos of",
        "Find pictures of",
        "Search my photos for",
        "I'm looking for an image of",
        "Can you find a picture of",
    )
    assert config.SAMPLE_SEED == 20261124
    assert config.CARRIER_SEED == 20261125
    assert (config.INDEX_SEED, config.BOOT_SEED, config.BOOT_DRAWS) == (42, 0, 2000)
    assert config.N_R == 1000
    assert config.EXCLUSION_REGEX == (
        r"\b(photos?|pictures?|images?|pics?|sounds?|audio|music|songs?|videos?|clips?)\b"
    )
    assert config.EXCLUSION_RE.flags & re.IGNORECASE
    assert config.NLIST == math.ceil(math.sqrt(5000)) == 71
    assert (config.NPROBE_NORERANK, config.NPROBE_RERANK) == (16, 64)
    assert (config.RERANK_CAND, config.TOPK_EVAL, config.MAX_NEW_TOKENS) == (400, 100, 128)
    assert config.K_LIST == (1, 5, 10, 100)
    assert config.BACKBONES == {
        "qwen35_08b": "Qwen/Qwen3.5-0.8B",
        "llama3b": "meta-llama/Llama-3.2-3B-Instruct",
        "qwen35_9b": "Qwen/Qwen3.5-9B",  # ADDENDUM_9B.md
    }


def test_tools_follow_prereg_section_3() -> None:
    names = [tool["name"] for tool in config.TOOLS]
    assert names == ["search_images", "search_audio"]
    assert config.TOOLS[0]["description"] == (
        "Search the user's photo library for images that match a natural-language description."
    )
    assert config.TOOLS[1]["description"] == (
        "Search the sound library for audio clips that match a natural-language description "
        "of a sound."
    )
    for tool in config.TOOLS:
        assert list(tool) == ["name", "description", "parameters"]
        parameters = tool["parameters"]
        assert parameters["type"] == "dict"  # the type keyword SHARP's BFCL records use
        assert list(parameters["properties"]) == ["query"]
        assert parameters["properties"]["query"]["type"] == "string"
        assert parameters["properties"]["query"]["description"]
        assert parameters["required"] == ["query"]
    assert "top_k" not in json.dumps(config.TOOLS)


# --------------------------------------------------------------------------- R: sampling


def test_parse_query_id() -> None:
    real = "m2djbtaq9h9634-3P529IW9KYLEXXYM4KOLUGLL1MPLF2_103496_374534"
    assert sample.parse_query_id(real) == (103496, 374534)
    assert sample.parse_query_id("a_b-c_12_34") == (12, 34)


@pytest.mark.parametrize("bad", ["nounderscores", "x_12", "x_ab_34", "_12_34", "x_12_3a", ""])
def test_parse_query_id_rejects_malformed_ids(bad: str) -> None:
    with pytest.raises(ValueError, match="malformed"):
        sample.parse_query_id(bad)


def test_group_queries_sorts_per_image_and_rejects_repeats() -> None:
    grouped = sample.group_queries([("b", "img1"), ("a", "img1"), ("c", "img2")])
    assert grouped == {"img1": ["a", "b"], "img2": ["c"]}
    with pytest.raises(ValueError, match="more than once"):
        sample.group_queries([("a", "img1"), ("a", "img2")])
    with pytest.raises(ValueError, match="more than once"):
        sample.group_queries([("a", "img1"), ("a", "img1")])


def test_load_qrels_returns_pairs_in_file_order(tmp_path: Path) -> None:
    path = tmp_path / "qrels.parquet"
    pq.write_table(
        pa.table({"query-id": ["q2", "q1"], "corpus-id": ["i2", "i1"], "score": [1, 1]}), path
    )
    assert sample.load_qrels(path) == [("q2", "i2"), ("q1", "i1")]


def test_choose_queries_matches_the_sampling_rule() -> None:
    grouped = sample.group_queries(world_qrels())
    for seed, n in [(config.SAMPLE_SEED, 5), (config.SAMPLE_SEED, 12), (7, 3)]:
        assert sample.choose_queries(grouped, seed, n) == reference_picks(grouped, seed, n)


def test_choose_queries_golden() -> None:
    grouped = sample.group_queries(world_qrels())
    assert sample.choose_queries(grouped, config.SAMPLE_SEED, 5) == GOLDEN_PICKS


def test_choose_queries_is_one_query_per_image_ascending_and_deterministic() -> None:
    grouped = sample.group_queries(world_qrels())
    picks = sample.choose_queries(grouped, config.SAMPLE_SEED, 8)
    corpus_ids = [corpus_id for corpus_id, _ in picks]
    assert corpus_ids == sorted(set(corpus_ids)) and len(corpus_ids) == 8
    assert all(query_id in grouped[corpus_id] for corpus_id, query_id in picks)
    assert picks == sample.choose_queries(grouped, config.SAMPLE_SEED, 8)
    assert picks != sample.choose_queries(grouped, config.SAMPLE_SEED + 1, 8)


def test_choose_queries_cannot_oversample() -> None:
    grouped = sample.group_queries(world_qrels())
    with pytest.raises(ValueError):
        sample.choose_queries(grouped, config.SAMPLE_SEED, N_WORLD_IMAGES + 1)


def test_assign_carriers_matches_the_rule_and_golden() -> None:
    carriers = sample.assign_carriers(8, config.CARRIER_SEED)
    rng2 = np.random.default_rng(config.CARRIER_SEED)
    assert carriers == [config.CARRIERS[rng2.integers(5)] for _ in range(8)]
    assert carriers == [config.CARRIERS[i] for i in GOLDEN_CARRIER_INDEXES]


def test_assign_carriers_is_a_prefix_stable_stream_over_all_phrases() -> None:
    long = sample.assign_carriers(1000, config.CARRIER_SEED)
    assert sample.assign_carriers(10, config.CARRIER_SEED) == long[:10]
    assert set(long) == set(config.CARRIERS)


# --------------------------------------------------------------------------- R: gold mapping


def test_index_karpathy_keeps_split_sentids_and_sentences() -> None:
    karpathy = sample.index_karpathy(world_karpathy_images())
    image = karpathy[world_cocoid(3)]
    assert image["split"] == "test"
    assert image["sentids"] == frozenset(world_sentids(3)) and len(image["sentids"]) == 6
    assert image["sentences"][world_sentids(3)[0]] == f"  {world_caption(world_sentids(3)[0])} \n"
    assert karpathy[9001]["split"] == "train"


def test_gold_caption_is_the_stripped_raw_of_that_sentid() -> None:
    karpathy = sample.index_karpathy(world_karpathy_images())
    sentid = world_sentids(2)[3]
    assert sample.gold_caption(karpathy, world_cocoid(2), sentid) == world_caption(sentid)


@pytest.mark.parametrize(
    "cocoid, sentid, message",
    [
        (4242, 1, "not in the Karpathy json"),
        (9001, 90010, "not 'test'"),
        (1000, 10070, "does not belong"),  # a real sentid, but of image 1, not image 0
        (1000, 424242, "does not belong"),
    ],
)
def test_gold_caption_refuses_what_it_cannot_verify(cocoid: int, sentid: int, message: str) -> None:
    karpathy = sample.index_karpathy(world_karpathy_images())
    with pytest.raises(ValueError, match=message):
        sample.gold_caption(karpathy, cocoid, sentid)


def test_gold_caption_needs_the_sentid_in_the_list_and_in_the_sentences() -> None:
    karpathy = sample.index_karpathy(
        [
            {
                "cocoid": 1,
                "split": "test",
                "sentids": [5, 7],
                "sentences": [{"sentid": 5, "raw": "five"}, {"sentid": 6, "raw": "six"}],
            }
        ]
    )
    assert sample.gold_caption(karpathy, 1, 5) == "five"
    for inconsistent in (6, 7):  # 6 is only a sentence, 7 is only in `sentids`
        with pytest.raises(ValueError, match="does not belong"):
            sample.gold_caption(karpathy, 1, inconsistent)


def test_gold_caption_refuses_an_empty_caption() -> None:
    karpathy = sample.index_karpathy(
        [{"cocoid": 1, "split": "test", "sentids": [5], "sentences": [{"sentid": 5, "raw": " \n"}]}]
    )
    with pytest.raises(ValueError, match="empty caption"):
        sample.gold_caption(karpathy, 1, 5)


def test_build_r_rows_fields_and_gold_mapping(tmp_path: Path) -> None:
    grouped = sample.group_queries(world_qrels())
    karpathy = sample.index_karpathy(world_karpathy_images())
    rows = sample.build_r_rows(
        grouped,
        karpathy,
        tmp_path / "wav",
        n=5,
        sample_seed=config.SAMPLE_SEED,
        carrier_seed=config.CARRIER_SEED,
    )
    assert [(row["corpus_id"], row["query_id"]) for row in rows] == GOLDEN_PICKS
    for row, carrier_index in zip(rows, GOLDEN_CARRIER_INDEXES[: len(rows)], strict=True):
        cocoid, sentid = int(row["corpus_id"]), int(row["query_id"].rsplit("_", 1)[1])
        assert list(row) == R_ROW_KEYS[:-1]  # `converted_from` is added once the wav exists
        assert row["uid"] == f"r{cocoid}_{sentid}"
        assert (row["cocoid"], row["sentid"]) == (cocoid, sentid)
        assert row["gold_caption"] == world_caption(sentid)
        assert row["carrier"] == config.CARRIERS[carrier_index]
        assert row["wav_path"] == str(tmp_path / "wav" / f"{row['uid']}.wav")


def test_build_r_rows_stops_on_a_cocoid_that_disagrees_with_the_qrels(tmp_path: Path) -> None:
    karpathy = sample.index_karpathy(world_karpathy_images())
    grouped = {"000000001000": ["spk-HIT_1007_10072"]}
    with pytest.raises(ValueError, match="names cocoid 1007"):
        sample.build_r_rows(grouped, karpathy, tmp_path, n=1, sample_seed=1, carrier_seed=2)


def test_build_r_rows_stops_on_a_sentid_from_another_image(tmp_path: Path) -> None:
    karpathy = sample.index_karpathy(world_karpathy_images())
    grouped = {"000000001000": ["spk-HIT_1000_10070"]}  # sentid 10070 belongs to image 1
    with pytest.raises(ValueError, match="does not belong"):
        sample.build_r_rows(grouped, karpathy, tmp_path, n=1, sample_seed=1, carrier_seed=2)


# --------------------------------------------------------------------------- N: exclusion

EXCLUDED_TEXTS = [
    "Show me a photo of the sea",
    "PHOTOS of dogs",
    "What are the most common chords in a pop song?",
    "Play some music",
    "Does that sound right?",
    "Record a video clip.",
    "Take pics",
    "Download images",
    "an AUDIO file",
    "Which songs are popular?",
    "Which picture is better?",
]
KEPT_TEXTS = [
    "Calculate the area of a triangle given the base is 10 meters and height is 5 meters.",
    "Who took the photograph?",
    "The imagery was vivid",
    "He was pictured smiling",
    "Check the soundtrack credits",
    "Is the clipboard empty?",
    "Audiobook sales are up",
    "Videography tips for beginners",
    "A musical premiered last night",
    "",
]


@pytest.mark.parametrize("text", EXCLUDED_TEXTS)
def test_exclusion_regex_matches_media_words(text: str) -> None:
    assert sample.exclusion_matches(text)


@pytest.mark.parametrize("text", KEPT_TEXTS)
def test_exclusion_regex_leaves_other_questions(text: str) -> None:
    assert sample.exclusion_matches(text) == []


def test_exclusion_matches_lists_every_word_in_lower_case() -> None:
    assert sample.exclusion_matches("Show me PHOTOS and a video clip") == [
        "photos",
        "video",
        "clip",
    ]


def test_split_irrelevance_partitions_in_order_and_keeps_the_text() -> None:
    items = [
        {"id": "irrelevance_0", "query": "Solve x + 2 = 5."},
        {"id": "irrelevance_1", "query": "Play some Music"},
        {"id": "irrelevance_2", "query": "Convert 5 miles to km."},
        {"id": "irrelevance_3", "query": "Find a picture, a pic and a clip"},
    ]
    kept, excluded = sample.split_irrelevance(items)
    assert [item["id"] for item in kept] == ["irrelevance_0", "irrelevance_2"]
    assert excluded == [
        {"id": "irrelevance_1", "query": "Play some Music", "matched": ["music"]},
        {
            "id": "irrelevance_3",
            "query": "Find a picture, a pic and a clip",
            "matched": ["picture", "pic", "clip"],
        },
    ]


def write_nbest(
    directory: Path, uid: str, n_candidates: int = 5, utt_id: str | None = None
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    payload = {
        "utt_id": utt_id or uid,
        "candidates": [{"text": f"hypothesis {i}", "rank": i} for i in range(n_candidates)],
    }
    (directory / f"{uid}.json").write_text(json.dumps(payload))


def test_build_n_rows_checks_every_cached_nbest(tmp_path: Path) -> None:
    write_nbest(tmp_path, "irrelevance_0")
    write_nbest(tmp_path, "irrelevance_1")
    kept = [{"id": "irrelevance_0", "query": "q0"}, {"id": "irrelevance_1", "query": "q1"}]
    assert sample.build_n_rows(kept, tmp_path) == [
        {
            "uid": "irrelevance_0",
            "query": "q0",
            "nbest_path": str(tmp_path / "irrelevance_0.json"),
        },
        {
            "uid": "irrelevance_1",
            "query": "q1",
            "nbest_path": str(tmp_path / "irrelevance_1.json"),
        },
    ]


def test_build_n_rows_stops_on_a_missing_or_malformed_nbest(tmp_path: Path) -> None:
    item = [{"id": "irrelevance_0", "query": "q0"}]
    with pytest.raises(FileNotFoundError, match="irrelevance_0"):
        sample.build_n_rows(item, tmp_path)
    write_nbest(tmp_path, "irrelevance_0", n_candidates=4)
    with pytest.raises(ValueError, match="5-best"):
        sample.build_n_rows(item, tmp_path)
    write_nbest(tmp_path, "irrelevance_0", utt_id="irrelevance_9")
    with pytest.raises(ValueError, match="5-best"):
        sample.build_n_rows(item, tmp_path)


# --------------------------------------------------------------------------- R: wavs


def test_decode_passes_a_16k_mono_pcm16_source_through_sample_exact() -> None:
    samples = tone(440)
    decoded, converted_from = sample.decode_pcm16_mono(wav_bytes(samples))
    assert converted_from is None
    assert decoded.dtype == np.int16 and np.array_equal(decoded, samples)


def test_decode_converts_stereo_44k_and_records_the_source() -> None:
    source = wav_bytes(tone(440, seconds=1.0, sample_rate=44100, channels=2), sample_rate=44100)
    decoded, converted_from = sample.decode_pcm16_mono(source)
    assert converted_from == {
        "sample_rate": 44100,
        "channels": 2,
        "format": "WAV",
        "subtype": "PCM_16",
    }
    assert decoded.dtype == np.int16 and abs(len(decoded) - 16000) <= 2
    spectrum = np.abs(np.fft.rfft(decoded.astype(np.float64)))
    peak_hz = np.fft.rfftfreq(len(decoded), 1 / config.WAV_SAMPLE_RATE)[np.argmax(spectrum)]
    assert abs(peak_hz - 440) <= 5


def test_decode_converts_a_24_bit_source_and_records_it() -> None:
    samples = tone(440)
    decoded, converted_from = sample.decode_pcm16_mono(wav_bytes(samples, subtype="PCM_24"))
    assert converted_from == {
        "sample_rate": 16000,
        "channels": 1,
        "format": "WAV",
        "subtype": "PCM_24",
    }
    assert len(decoded) == len(samples)
    assert np.max(np.abs(decoded.astype(int) - samples.astype(int))) <= 1


def test_decode_stops_on_bytes_that_are_not_audio() -> None:
    with pytest.raises(sf.LibsndfileError):
        sample.decode_pcm16_mono(b"this is not audio")


def test_sync_wav_writes_skips_and_rewrites(tmp_path: Path) -> None:
    path = tmp_path / "wav" / "r1_2.wav"
    samples = tone(440)
    assert sample.sync_wav(path, samples) == "written"
    info = sf.info(path)
    assert (info.samplerate, info.channels, info.subtype, info.frames) == (
        16000,
        1,
        "PCM_16",
        len(samples),
    )
    modified = path.stat().st_mtime_ns
    assert sample.sync_wav(path, samples) == "skipped"
    assert path.stat().st_mtime_ns == modified
    assert sample.sync_wav(path, tone(880)) == "rewritten"
    assert np.array_equal(sf.read(path, dtype="int16")[0], tone(880))
    path.write_bytes(b"RIFFgarbage")
    assert sample.sync_wav(path, samples) == "rewritten"
    assert np.array_equal(sf.read(path, dtype="int16")[0], samples)
    assert [p.name for p in path.parent.iterdir()] == ["r1_2.wav"]


def make_shards(tmp_path: Path) -> tuple[list[Path], dict[str, np.ndarray]]:
    """Two shards of 2-row groups holding q0..q6, each clip a distinct tone."""
    samples = {f"q{i}": tone(300 + 50 * i) for i in range(7)}
    clips = {query_id: wav_bytes(data) for query_id, data in samples.items()}
    ids = list(clips)
    shards = [tmp_path / "a.parquet", tmp_path / "b.parquet"]
    write_shard(shards[0], {key: clips[key] for key in ids[:4]})
    write_shard(shards[1], {key: clips[key] for key in ids[4:]})
    return shards, samples


def wanted_rows(tmp_path: Path, query_ids: Sequence[str]) -> list[dict]:
    return [
        {"uid": f"u_{q}", "query_id": q, "wav_path": str(tmp_path / "wav" / f"u_{q}.wav")}
        for q in query_ids
    ]


def test_iter_shard_audio_yields_exactly_the_wanted_clips(tmp_path: Path) -> None:
    shards, samples = make_shards(tmp_path)
    found = dict(sample.iter_shard_audio(shards, {"q1", "q5", "q6", "not_there"}))
    assert sorted(found) == ["q1", "q5", "q6"]
    for query_id, data in found.items():
        assert np.array_equal(sf.read(io.BytesIO(data), dtype="int16")[0], samples[query_id])


def test_extract_wavs_writes_the_wanted_rows_and_is_idempotent(tmp_path: Path) -> None:
    shards, samples = make_shards(tmp_path)
    rows = wanted_rows(tmp_path, ["q1", "q5", "q6"])
    converted_from, outcomes = sample.extract_wavs(rows, shards)
    assert converted_from == {"u_q1": None, "u_q5": None, "u_q6": None}
    assert outcomes == {"written": 3}
    assert sorted(p.name for p in (tmp_path / "wav").iterdir()) == [
        "u_q1.wav",
        "u_q5.wav",
        "u_q6.wav",
    ]
    for row in rows:
        written, rate = sf.read(row["wav_path"], dtype="int16")
        assert rate == 16000 and np.array_equal(written, samples[row["query_id"]])
    assert sample.extract_wavs(rows, shards) == (converted_from, {"skipped": 3})


def test_extract_wavs_records_a_conversion_in_the_row(tmp_path: Path) -> None:
    stereo = wav_bytes(tone(440, seconds=0.5, sample_rate=44100, channels=2), sample_rate=44100)
    shard = tmp_path / "a.parquet"
    write_shard(shard, {"q0": stereo, "q1": wav_bytes(tone(300))})
    rows = wanted_rows(tmp_path, ["q0", "q1"])
    converted_from, outcomes = sample.extract_wavs(rows, [shard])
    assert converted_from["u_q0"] == {
        "sample_rate": 44100,
        "channels": 2,
        "format": "WAV",
        "subtype": "PCM_16",
    }
    assert converted_from["u_q1"] is None
    assert outcomes == {"written": 2}
    assert sf.info(rows[0]["wav_path"]).samplerate == 16000
    assert sf.info(rows[0]["wav_path"]).channels == 1


def test_extract_wavs_stops_on_a_query_id_in_no_shard(tmp_path: Path) -> None:
    shards, _ = make_shards(tmp_path)
    with pytest.raises(ValueError, match="in no shard"):
        sample.extract_wavs(wanted_rows(tmp_path, ["q1", "q_missing"]), shards)


def test_extract_wavs_stops_on_a_query_id_in_two_shards(tmp_path: Path) -> None:
    shards = [tmp_path / "a.parquet", tmp_path / "b.parquet"]
    clip = wav_bytes(tone(440))
    write_shard(shards[0], {"q0": clip})
    write_shard(shards[1], {"q0": clip})
    with pytest.raises(ValueError, match="more than once"):
        sample.extract_wavs(wanted_rows(tmp_path, ["q0"]), shards)


# --------------------------------------------------------------------------- main()

BFCL_QUESTIONS = [
    "Solve the quadratic equation with coefficients a = 1, b = 2, and c = 3.",
    "Play some music for me.",
    "Convert 5 miles to kilometres.",
    "Show me a picture of the Eiffel Tower.",
    "What is the capital of France?",
]


@pytest.fixture
def synthetic_experiment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A 30-image world on disk, with `config` pointed at it (10 R items, 2 shards)."""
    n_images = 30
    qrels = world_qrels(n_images)
    pq.write_table(
        pa.table(
            {
                "query-id": [q for q, _ in qrels],
                "corpus-id": [c for _, c in qrels],
                "score": [1] * len(qrels),
            }
        ),
        tmp_path / "qrels.parquet",
    )
    (tmp_path / "karpathy.json").write_text(json.dumps({"images": world_karpathy_images(n_images)}))

    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()
    clips = {
        q: wav_bytes(tone(200 + (i * 13) % 900, seconds=0.05)) for i, (q, _) in enumerate(qrels)
    }
    keys = list(clips)
    half = len(keys) // 2
    write_shard(shard_dir / "test-00000-of-00002.parquet", {k: clips[k] for k in keys[:half]}, 16)
    write_shard(shard_dir / "test-00001-of-00002.parquet", {k: clips[k] for k in keys[half:]}, 16)

    gold = [
        {"id": f"irrelevance_{i}", "query": text, "functions": [], "expected_tool_call": []}
        for i, text in enumerate(BFCL_QUESTIONS)
    ]
    (tmp_path / "gold.json").write_text(json.dumps(gold))
    for uid in ("irrelevance_0", "irrelevance_2", "irrelevance_4"):
        write_nbest(tmp_path / "nbest", uid)

    monkeypatch.setattr(config, "N_R", 10)
    monkeypatch.setattr(config, "N_QUERY_SHARDS", 2)
    monkeypatch.setattr(config, "QRELS", tmp_path / "qrels.parquet")
    monkeypatch.setattr(config, "QUERY_SHARDS_GLOB", str(shard_dir / "test-*-of-00002.parquet"))
    monkeypatch.setattr(config, "KARPATHY_JSON", tmp_path / "karpathy.json")
    monkeypatch.setattr(config, "BFCL_IRRELEVANCE_GOLD", tmp_path / "gold.json")
    monkeypatch.setattr(config, "BFCL_IRRELEVANCE_NBEST_DIR", tmp_path / "nbest")
    monkeypatch.setattr(config, "WAV_R_DIR", tmp_path / "wav")
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    return tmp_path


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_main_writes_manifests_and_wavs_and_reruns_byte_identically(
    synthetic_experiment: Path,
) -> None:
    root = synthetic_experiment
    assert sample.main() == 0

    manifest_r = read_jsonl(root / "results" / "manifest_R.jsonl")
    assert len(manifest_r) == 10 and len({row["cocoid"] for row in manifest_r}) == 10
    assert [list(row) for row in manifest_r] == [R_ROW_KEYS] * 10
    assert [row["cocoid"] for row in manifest_r] == sorted(row["cocoid"] for row in manifest_r)
    assert [row["carrier"] for row in manifest_r] == sample.assign_carriers(10, config.CARRIER_SEED)
    for row in manifest_r:
        assert row["gold_caption"] == world_caption(row["sentid"])
        assert row["converted_from"] is None
        info = sf.info(row["wav_path"])
        assert (info.samplerate, info.channels, info.subtype) == (16000, 1, "PCM_16")
    assert sorted(p.name for p in (root / "wav").iterdir()) == sorted(
        f"{row['uid']}.wav" for row in manifest_r
    )

    manifest_n = read_jsonl(root / "results" / "manifest_N.jsonl")
    assert [row["uid"] for row in manifest_n] == ["irrelevance_0", "irrelevance_2", "irrelevance_4"]
    excluded = json.loads((root / "results" / "excluded_N.json").read_text())
    assert excluded["regex"] == config.EXCLUSION_REGEX
    assert (excluded["n_total"], excluded["n_kept"], excluded["n_excluded"]) == (5, 3, 2)
    assert excluded["excluded"] == [
        {"id": "irrelevance_1", "query": BFCL_QUESTIONS[1], "matched": ["music"]},
        {"id": "irrelevance_3", "query": BFCL_QUESTIONS[3], "matched": ["picture"]},
    ]

    outputs = [
        root / "results" / name
        for name in ("manifest_R.jsonl", "manifest_N.jsonl", "excluded_N.json")
    ]
    before = {path.name: path.read_bytes() for path in outputs}
    wav_times = {p.name: p.stat().st_mtime_ns for p in (root / "wav").iterdir()}
    assert sample.main() == 0
    assert {path.name: path.read_bytes() for path in outputs} == before
    assert {p.name: p.stat().st_mtime_ns for p in (root / "wav").iterdir()} == wav_times
    assert sorted(p.name for p in (root / "results").iterdir()) == sorted(before)


def test_main_refuses_to_run_with_a_shard_still_downloading(synthetic_experiment: Path) -> None:
    (synthetic_experiment / "shards" / "test-00001-of-00002.parquet").rename(
        synthetic_experiment / "shards" / "test-00001-of-00002.parquet.part"
    )
    with pytest.raises(FileNotFoundError, match=r"\.part"):
        sample.main()
    assert not (synthetic_experiment / "results").exists()
