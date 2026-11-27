"""Unit tests of e2e.turn2: CPU only, synthetic fixtures, stub parser (no SHARP import)."""

from __future__ import annotations

import json
import re

import pytest

from e2e import turn2

SYSTEM = "SYS\nfunctions:\n{functions}\n"
CANDS = [{"image_id": str(100 + i), "description": f"caption é {i}"} for i in range(10)]


def stub_parse(raw: str):
    m = re.search(r"\[(\w+)\((\w+)=['\"]([^'\"]*)['\"]\)\]", raw)
    return {"name": m[1], "args": {m[2]: m[3]}} if m else None


def parsed(raw: str, ids=None):
    return turn2.parse_turn2(raw, ids or [c["image_id"] for c in CANDS], stub_parse)


def prompt():
    return turn2.build_turn2_prompt(
        "Show me a dog", "search_images", "a dog", CANDS, system_text=SYSTEM
    )


def test_prompt_lists_candidates_in_order_without_gold():
    p = prompt()
    positions = [p.index(f'"image_id": "{c["image_id"]}"') for c in CANDS]
    assert positions == sorted(positions)
    assert all(c["description"] in p for c in CANDS)  # ensure_ascii=False keeps the accent
    assert p.index("Show me a dog") < p.index("search_images") < p.index("Tool output")
    assert p.index("Tool output") < p.index(turn2.INSTRUCTION)
    assert "select_image" in p and "search_audio" not in p and "{functions}" not in p
    assert "gold" not in p and "rank" not in p and "score" not in p
    assert p == prompt()


def test_prompt_ignores_extra_candidate_fields():
    extra = [{**c, "score": 0.9, "rank": 1, "gold": True} for c in CANDS]
    p = turn2.build_turn2_prompt("r", "search_images", "q", extra, system_text=SYSTEM)
    assert "0.9" not in p and "gold" not in p


def test_select_tool_shape():
    tool = turn2.SELECT_IMAGE_TOOL
    assert tool["name"] == "select_image"
    assert tool["parameters"]["required"] == ["image_id"]
    assert list(tool["parameters"]["properties"]) == ["image_id"]
    assert tool["parameters"]["properties"]["image_id"]["type"] == "string"
    json.dumps(tool)


def test_parse_select_in_list():
    assert parsed("[select_image(image_id='103')]") == {"action": "SELECT", "image_id": "103"}
    assert parsed("[select_image(image_id=' 103 ')]")["image_id"] == "103"


@pytest.mark.parametrize(
    "raw",
    [
        "[select_image(image_id='999')]",
        "[search_images(query='103')]",
        "I cannot tell which one",
        "",
    ],
)
def test_parse_invalid(raw):
    assert parsed(raw) == {"action": "INVALID", "image_id": None}


def test_parse_non_string_image_id_is_invalid():
    out = turn2.parse_turn2("x", ["1"], lambda _: {"name": "select_image", "args": {"image_id": 1}})
    assert out["action"] == "INVALID"


@pytest.mark.parametrize("raw", ["NONE", "  none of these ", "None."])
def test_parse_none(raw):
    assert parsed(raw) == {"action": "NONE", "image_id": None}


def test_gate_fires_exactly_on_invalid():
    for action, fires in (("SELECT", False), ("NONE", False), ("INVALID", True)):
        assert turn2.membership_gate({"action": action, "image_id": None}) is fires


def test_requery_prompt():
    p = prompt()
    r = turn2.build_turn2_requery_prompt(p, "[select_image(image_id='999')]")
    assert r.startswith(p) and "[select_image(image_id='999')]" in r
    assert turn2.REQUERY_NOTICE in r


def test_shuffle_deterministic_and_aligned():
    a, b = turn2.shuffle_permutations(5), turn2.shuffle_permutations(5)
    assert a == b and all(sorted(p) == list(range(10)) for p in a)
    assert turn2.shuffle_permutations(8)[:5] == a  # sequential draw: prefix-stable
    assert turn2.shuffle_permutations(5, seed=1) != a
    assert turn2.apply_permutation(CANDS, a[0]) == [CANDS[i] for i in a[0]]


def test_oracle_positions_deterministic_and_aligned():
    a = turn2.oracle_positions(50)
    assert a == turn2.oracle_positions(50) and all(0 <= x < 10 for x in a)
    assert turn2.oracle_positions(80)[:50] == a


def test_oracle_pool_inserts_gold_once():
    gold = {"image_id": "555", "description": "gold desc"}
    out = turn2.oracle_pool(CANDS, gold, 3)
    assert len(out) == 10 and out[3] == gold
    assert [c["image_id"] for c in out].count("555") == 1
    assert out[:3] == CANDS[:3] and out[4:] == CANDS[4:]
    assert CANDS[3]["image_id"] == "103"  # input untouched


def test_oracle_pool_unchanged_when_gold_present():
    gold = {"image_id": "104", "description": "other desc"}
    assert turn2.oracle_pool(CANDS, gold, 0) == CANDS


def test_human_caption_skips_excluded_sentid():
    sents = [
        {"sentid": 9, "raw": "c"},
        {"sentid": 3, "raw": "a"},
        {"sentid": 5, "raw": "b"},
    ]
    assert turn2.human_caption_description(sents, None) == "a"
    assert turn2.human_caption_description(sents, 3) == "b"
    assert turn2.human_caption_description(sents, 7) == "a"
    with pytest.raises(ValueError):
        turn2.human_caption_description(sents[:1], 9)


@pytest.mark.parametrize("raw", ["nonexistent", "NONEXISTENT image"])
def test_none_requires_word_boundary(raw):
    assert parsed(raw) == {"action": "INVALID", "image_id": None}
