"""sample.py: rules (e) and (f), the PREREG draws and voices, and the manifest step end to end."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from toys import TIMER, sha256, write_jsonl

from bfcl_live import common as C
from bfcl_live import sample
from bfcl_live.sharp_bridge import BFCL_GOLD_DIR

PREREG_VOICES = ["af_heart", "af_bella", "am_fenrir", "am_michael", "bf_emma", "bf_isabella", "bm_fable", "bm_george"]


def test_voice_list_and_seeds_are_the_prereg_ones() -> None:
    assert list(C.VOICES) == PREREG_VOICES
    assert C.CATEGORIES == ("simple", "multiple", "irrelevance")
    assert (sample.SAMPLE_SEEDS, sample.VOICE_SEED, sample.SAMPLE_N) == (
        {"multiple": 20261211, "irrelevance": 20261212}, 20261213, 500)


def test_gold_strings_are_normalized_string_values(tmp_path: Path) -> None:
    gold = tmp_path / "x_gold.json"
    gold.write_text(json.dumps([{"query": "Find  the AREA\tof a circle ", "nested": {"keyonly": [1, "Two Words"]}}]))
    assert sample.gold_strings([gold]) == {"find the area of a circle", "two words"}
    assert sample.normalize("  Mixed   CASE\ntext ") == "mixed case text"


def test_gold_strings_reproduce_the_history_check_count() -> None:
    """results/sharp_history_check.md: 'SHARP BFCL gold files: 5 | distinct strings: 11150'."""
    files = sorted(BFCL_GOLD_DIR.glob("*_gold.json"))
    assert len(files) == 5
    assert len(sample.gold_strings(files)) == 11150


def test_rules_e_then_f_with_counted_exclusions() -> None:
    ids = ["m3", "m1", "m2", "m4"]
    texts = {"m1": "Find the area of a circle", "m2": "find  the AREA of a circle", "m3": "find the area of a circle!",
             "m4": "find the area of a circle"}
    answers = {"m1": {"ground_truth": [{"f": {}}]}, "m2": {"ground_truth": [{"f": {}}]},
               "m3": {"ground_truth": [{"f": {}}]}, "m4": {"ground_truth": [{"f": {}}, {"g": {}}]}}
    pool, excluded = sample.apply_rules("multiple", ids, texts, answers, {"find the area of a circle"})
    assert pool == ["m3"]  # punctuation is not normalized away: a near miss stays
    assert excluded == [
        {"id": "m1", "rule": "f", "text_normalized": "find the area of a circle"},
        {"id": "m2", "rule": "f", "text_normalized": "find the area of a circle"},
        {"id": "m4", "rule": "e"},  # e is checked first, so m4 counts under e only
    ]
    pool, excluded = sample.apply_rules("irrelevance", ["i1"], {"i1": "tell me a joke"}, {}, set())
    assert (pool, excluded) == (["i1"], [])  # rule (e) is for simple and multiple only


def test_draw_is_the_sorted_pool_permuted_with_the_prereg_seed() -> None:
    pool = [f"live_multiple_{i}-0-0" for i in range(700)]
    drawn = sample.draw("multiple", list(reversed(pool)))
    ids = sorted(pool)
    by_index = [ids[i] for i in np.random.default_rng(20261211).permutation(len(ids))[:500]]
    assert drawn == by_index  # .permutation(ids) and .permutation(len(ids)) give the same sample
    assert drawn == sample.draw("multiple", pool) and len(set(drawn)) == 500
    assert sample.draw("irrelevance", pool) != drawn  # its own seed, 20261212
    assert sample.draw("simple", ["b", "a", "c"]) == ["a", "b", "c"]
    with pytest.raises(ValueError):
        sample.draw("irrelevance", pool[:499])


def test_voices_are_drawn_once_per_item_in_category_then_manifest_order() -> None:
    samples = {"simple": ["s1", "s2", "s3"], "multiple": ["m1", "m2", "m3", "m4"], "irrelevance": ["i1", "i2"]}
    rng = np.random.default_rng(20261213)
    expected = [int(rng.integers(0, 8)) for _ in range(9)]
    voices = sample.assign_voices(samples)
    assert voices["simple"] + voices["multiple"] + voices["irrelevance"] == expected
    assert list(voices) == ["simple", "multiple", "irrelevance"]


def live_items(category: str, n: int) -> list[dict]:
    return [{"id": f"live_{category}_{k}-0-0",
             "question": [[{"role": "user", "content": f"Please run {category} task number {k} today"}]],
             "function": [TIMER]} for k in range(n)]


def make_inputs(root: Path) -> tuple[Path, Path, Path]:
    """A synthetic data dir, results dir with (a)-(d) eligible files, and a SHARP gold dir."""
    data, results, gold_dir = root / "data", root / "results", root / "gold"
    sizes = {"simple": 6, "multiple": 503, "irrelevance": 502}
    for category, n in sizes.items():
        items = live_items(category, n)
        write_jsonl(data / "v3" / f"BFCL_v3_live_{category}.json", items)
        if category != "irrelevance":
            answers = [{"id": it["id"], "ground_truth": [{"set_timer": {"minutes": [5]}}]} for it in items]
            answers[1] = {**answers[1], "ground_truth": []}  # item 1 fails rule (e)
            write_jsonl(data / "v3" / "possible_answer" / f"BFCL_v3_live_{category}.json", answers)
        results.mkdir(parents=True, exist_ok=True)
        (results / f"eligible_{category}.json").write_text(json.dumps(sorted(it["id"] for it in items), indent=0))
    gold_dir.mkdir()
    gold = [{"query": "PLEASE RUN simple task number 2   today"},
            {"query": "please run irrelevance task number 7 today"}]
    (gold_dir / "bfcl_simple_gold.json").write_text(json.dumps(gold))
    return data, results, gold_dir


def test_sample_step_end_to_end(tmp_path: Path) -> None:
    data, results, gold_dir = make_inputs(tmp_path)
    before = {c: sha256(results / f"eligible_{c}.json") for c in C.CATEGORIES}
    argv = ["--results-dir", str(results), "--data-dir", str(data), "--sharp-gold-dir", str(gold_dir)]
    assert sample.main(argv) == 0

    provenance = json.loads((results / sample.PROVENANCE).read_text())
    simple = provenance["categories"]["simple"]
    assert simple["excluded"] == [{"id": "live_simple_1-0-0", "rule": "e"},
                                  {"id": "live_simple_2-0-0", "rule": "f",
                                   "text_normalized": "please run simple task number 2 today"}]
    assert provenance["categories"]["irrelevance"]["n_excluded"] == {"e": 0, "f": 1}
    assert provenance["categories"]["multiple"]["n_excluded"] == {"e": 1, "f": 0}
    rows = {c: C.read_jsonl(results / f"manifest_{c}.jsonl") for c in C.CATEGORIES}
    assert [len(rows[c]) for c in C.CATEGORIES] == [4, 500, 500]
    assert [r["id"] for r in rows["simple"]] == ["live_simple_0-0-0", "live_simple_3-0-0", "live_simple_4-0-0",
                                                 "live_simple_5-0-0"]
    assert set(rows["simple"][0]) == {"id", "category", "text", "voice_index", "voice"}
    every = rows["simple"] + rows["multiple"] + rows["irrelevance"]
    assert all(C.VOICES[r["voice_index"]] == r["voice"] for r in every)
    assert rows["simple"][0]["text"] == "Please run simple task number 0 today"
    pool = json.loads((results / "eligible_multiple.json").read_text())
    assert [r["id"] for r in rows["multiple"]] == sample.draw("multiple", pool)
    voices = sample.assign_voices({c: [r["id"] for r in rows[c]] for c in C.CATEGORIES})
    assert [r["voice_index"] for r in every] == voices["simple"] + voices["multiple"] + voices["irrelevance"]

    for c in C.CATEGORIES:  # the provenance binds the inputs as read and the files as written
        entry = provenance["categories"][c]
        assert entry["eligible_a_to_d"]["sha256"] == before[c]
        assert entry["eligible_a_to_f"]["sha256"] == sha256(results / f"eligible_{c}.json")
        assert entry["manifest"]["sha256"] == sha256(results / f"manifest_{c}.jsonl")
    assert "live_simple_2-0-0" not in json.loads((results / "eligible_simple.json").read_text())
    assert provenance["data_card_py"]["sha256"] == sha256(Path(sample.data_card.__file__))
    assert sample.main(argv) == 2  # write-once
