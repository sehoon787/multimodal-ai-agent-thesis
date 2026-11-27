"""Pure helpers of e2e.captions on synthetic data: no model, no network."""

from __future__ import annotations

import json

import numpy as np
import pytest

from e2e import captions


def norm(text: str) -> str:
    return " ".join("".join(c if c.isalnum() else " " for c in text.lower()).split())


def test_load_ordered_cocoids_keeps_order_and_rejects_repeats(tmp_path):
    path = tmp_path / "ids.json"
    path.write_text(json.dumps([42, 7, 100]))
    assert captions.load_ordered_cocoids(path) == [42, 7, 100]
    path.write_text(json.dumps([1, 1]))
    with pytest.raises(ValueError):
        captions.load_ordered_cocoids(path)


def test_resume_skips_done_and_ignores_torn_tail(tmp_path):
    path = tmp_path / "d.jsonl"
    path.write_bytes(captions.serialize_rows([{"cocoid": 5, "description": "a"}]) + b'{"cocoid": 9, "descr')
    done = captions.read_descriptions(path)
    assert done == {5: "a"}
    assert captions.pending_cocoids([9, 5, 3], done) == [9, 3]


def test_read_descriptions_missing_file_and_corrupt_middle(tmp_path):
    assert captions.read_descriptions(tmp_path / "none.jsonl") == {}
    path = tmp_path / "d.jsonl"
    path.write_text('{bad\n{"cocoid": 1, "description": "x"}\n{"cocoid": 2, "description": "y"}\n')
    with pytest.raises(json.JSONDecodeError):
        captions.read_descriptions(path)


def test_ordered_rows_follows_order_and_requires_exact_cover():
    rows = captions.ordered_rows([3, 1, 2], {1: "a", 2: "b", 3: "c"})
    assert [r["cocoid"] for r in rows] == [3, 1, 2]
    with pytest.raises(ValueError):
        captions.ordered_rows([1, 2], {1: "a"})
    with pytest.raises(ValueError):
        captions.ordered_rows([1], {1: "a", 2: "b"})


def test_determinism_positions_match_generator_and_are_distinct():
    positions = captions.determinism_positions(5000)
    expected = np.random.default_rng(20261126).choice(5000, 20, replace=False).tolist()
    assert positions == expected
    assert len(set(positions)) == 20


def test_compare_descriptions_is_byte_exact():
    records = captions.compare_descriptions([1, 2], ["a dog", "a cat"], ["a dog", "a cat "])
    assert [r["identical"] for r in records] == [True, False]
    assert records[1]["original"] == "a cat" and records[1]["recaptioned"] == "a cat "


def test_token_jaccard():
    assert captions.token_jaccard(["a", "b"], ["b", "c"]) == pytest.approx(1 / 3)
    assert captions.token_jaccard([], []) == 0.0
    assert captions.token_jaccard(["a", "a"], ["a"]) == 1.0


def test_leakage_items_equality_and_jaccard():
    items = [
        {"uid": "u1", "cocoid": 1, "gold_caption": "A dog runs."},
        {"uid": "u2", "cocoid": 2, "gold_caption": "Two cats sleep"},
    ]
    descriptions = {1: "a dog runs", 2: "cats", 3: "a dog", 4: "birds fly"}
    report = captions.leakage_items(items, descriptions, {"u1": [3, 4], "u2": []}, norm)
    assert report["n_equal_after_norm"] == 1 and report["equal_uids"] == ["u1"]
    assert report["mean_jaccard_gold"] == pytest.approx((1.0 + 1 / 3) / 2)
    # u1 non-gold: (2/3 + 0) / 2 ; u2 has none and is left out
    assert report["mean_jaccard_nongold"] == pytest.approx(1 / 3)
    assert report["n_items_with_nongold"] == 1


def test_random_nongold_excludes_gold_and_is_seeded():
    order = list(range(50))
    a = captions.random_nongold(order, 7, np.random.default_rng(1))
    b = captions.random_nongold(order, 7, np.random.default_rng(1))
    assert a == b and len(set(a)) == 9 and 7 not in a
