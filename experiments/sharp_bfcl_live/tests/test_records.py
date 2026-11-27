"""records.py: fidelity to SHARP's BFCL records, the records file, and gold isolation."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
from toys import MULTIPLE, SIMPLE, TIMER, WEATHER, write_jsonl

from bfcl_live import records
from bfcl_live.data_card import load
from bfcl_live.sharp_bridge import BFCL_GOLD_DIR, vab

FIXTURE = Path(__file__).parent / "fixtures" / "gorilla_v4_nonlive_sample.json"
GORILLA_DATA = Path("/Volumes/Barracuda/sharp_bfcl_live/repo/gorilla/berkeley-function-call-leaderboard/bfcl_eval/data")
GORILLA_FILES = {"simple": "BFCL_v4_simple_python.json", "multiple": "BFCL_v4_multiple.json",
                 "irrelevance": "BFCL_v4_irrelevance.json"}


def sharp_gold(category: str) -> dict:
    rows = json.loads((BFCL_GOLD_DIR / f"bfcl_{category}_gold.json").read_text(encoding="utf-8"))
    return {row["id"]: row for row in rows}


def test_records_equal_sharp_gold_records() -> None:
    """Gorilla JSON of items SHARP also has -> records equal to SHARP's own (prepare_bfcl from the
    BFCL_v3_audio parquet) in key order and content; only `path` (our wav) and the v4 id differ."""
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    checked = 0
    for category, rows in fixture["items"].items():
        gold = sharp_gold(category)
        for row in rows:
            ours = records.build_record(row["item"], row["answer"], category)
            sharp = gold[row["sharp_id"]]
            assert list(ours) == list(sharp)
            assert {**ours, "id": row["sharp_id"], "path": sharp["path"]} == sharp
            assert ours["path"] == f"wav/{category}/{row['item']['id']}.wav"
            checked += 1
    assert checked == 8


@pytest.mark.skipif(not GORILLA_DATA.is_dir(), reason="the gorilla clone on the data volume is not mounted")
def test_every_sharp_bfcl_record_is_reproduced_from_gorilla() -> None:
    """All 840 SHARP simple/multiple/irrelevance records; the only content differences are two
    upstream revisions between ServiceNow's BFCL_v3_audio snapshot and gorilla v4 HEAD."""
    differences = []
    for category, name in GORILLA_FILES.items():
        items = load(GORILLA_DATA / name)
        answers = {a["id"]: a for a in load(GORILLA_DATA / "possible_answer" / name) or []}
        gold = sharp_gold(category)
        assert len(items) == len(gold)
        for item in items:
            sharp = gold[item["id"].replace("simple_python_", "simple_")]
            ours = records.build_record(item, answers.get(item["id"]), category)
            differences += [(sharp["id"], key) for key in ("query", "functions", "expected_tool_call")
                            if ours[key] != sharp[key]]
    assert sorted(differences) == [("irrelevance_7", "functions"), ("simple_363", "expected_tool_call")]


def live_item(uid: str, text: str, functions: list) -> dict:
    return {"id": uid, "question": [[{"role": "user", "content": text}]], "function": functions}


def write_live(data: Path, category: str, items: list, answers: list | None) -> None:
    write_jsonl(data / "v3" / f"BFCL_v3_live_{category}.json", items)
    if answers is not None:
        write_jsonl(data / "v3" / "possible_answer" / f"BFCL_v3_live_{category}.json", answers)


def test_write_records_builds_the_manifest_items(tmp_path: Path) -> None:
    data, results = tmp_path / "data", tmp_path / "results"
    gold = [{"get_weather": {"city": ["Boston"]}}]
    write_live(data, "simple",
               [live_item("live_simple_9-0-0", "Weather in Boston?", [WEATHER]),
                live_item("live_simple_10-1-0", "Weather in Paris?", [WEATHER]),
                live_item("live_simple_11-2-0", "Not in the manifest", [WEATHER])],
               [{"id": f"live_simple_{n}", "ground_truth": gold} for n in ("9-0-0", "10-1-0", "11-2-0")])
    write_live(data, "irrelevance", [live_item("live_irrelevance_0-0-0", "Tell me a joke", [TIMER]),
                                     live_item("live_irrelevance_1-0-1", "Hi there you", [])], None)
    write_jsonl(results / "manifest_simple.jsonl", [
        {"id": "live_simple_9-0-0", "text": "Weather in Boston?"},
        {"id": "live_simple_10-1-0", "text": "Weather in Paris?"}])
    write_jsonl(results / "manifest_irrelevance.jsonl", [
        {"id": "live_irrelevance_1-0-1", "text": "Hi there you"},
        {"id": "live_irrelevance_0-0-0", "text": "Tell me a joke"}])

    simple = json.loads(records.write_records("simple", results, data).read_text(encoding="utf-8"))
    assert [r["id"] for r in simple] == ["live_simple_10-1-0", "live_simple_9-0-0"]  # sorted, like SHARP
    assert simple[1] == {"id": "live_simple_9-0-0", "query": "Weather in Boston?", "functions": [WEATHER],
                         "expected_tool_call": gold, "path": "wav/simple/live_simple_9-0-0.wav"}
    records.write_records("irrelevance", results, data)
    irrelevance = records.load_records("irrelevance", results)
    assert [r["expected_tool_call"] for r in irrelevance.values()] == [[], []]
    assert irrelevance["live_irrelevance_1-0-1"]["functions"] == []


def test_write_records_refuses_rule_e_and_text_mismatch(tmp_path: Path) -> None:
    data, results = tmp_path / "data", tmp_path / "results"
    call = {"get_weather": {"city": ["Boston"]}}
    write_live(data, "multiple", [live_item("live_multiple_0-0-0", "Two calls please now", [WEATHER, TIMER])],
               [{"id": "live_multiple_0-0-0", "ground_truth": [call, call]}])
    write_jsonl(results / "manifest_multiple.jsonl", [{"id": "live_multiple_0-0-0", "text": "Two calls please now"}])
    with pytest.raises(ValueError, match=r"rule \(e\)"):
        records.write_records("multiple", results, data)
    write_live(data, "multiple", [live_item("live_multiple_0-0-0", "Two calls please now", [WEATHER, TIMER])],
               [{"id": "live_multiple_0-0-0", "ground_truth": [call]}])
    write_jsonl(results / "manifest_multiple.jsonl", [{"id": "live_multiple_0-0-0", "text": "another text"}])
    with pytest.raises(ValueError, match="manifest text differs"):
        records.write_records("multiple", results, data)


def test_gold_free_removes_gold_fields_without_touching_the_record() -> None:
    original = copy.deepcopy(MULTIPLE)
    free = records.gold_free(MULTIPLE)
    assert set(free) == {"id", "functions", "path"}
    assert original == MULTIPLE


def test_offered_call_record_names_the_offered_function_never_the_gold() -> None:
    other_gold = {**SIMPLE, "expected_tool_call": [{"not_offered": {"city": ["Oslo"]}}]}
    for source in (SIMPLE, other_gold):
        free = records.gold_free(source)
        shown = records.offered_call_record(free)
        assert shown == {**free, "expected_tool_call": [{"get_weather": {}}]}  # from functions, no arguments
        assert "expected_tool_call" not in free  # the gold-free input is not changed
    with pytest.raises(records.GoldFieldError):
        records.offered_call_record(SIMPLE)  # takes gold-free records only
    with pytest.raises(ValueError, match="exactly one"):
        records.offered_call_record(records.gold_free(MULTIPLE))  # two offered functions


def test_gold_isolation_closes_the_signature_leak() -> None:
    """With the gold, SHARP's escalation prompt shows only the gold function (the PREREG v1.1
    leak); with the gold-free record it shows the full functions list."""
    texts, a_call = ["set a timer for ten minutes"] * 5, "[set_timer(minutes=10)]"
    leaky = vab.build_escalation_prompt(MULTIPLE, texts, a_call)
    isolated = vab.build_escalation_prompt(records.gold_free(MULTIPLE), texts, a_call)
    assert f"\n{json.dumps(TIMER)}\n" in leaky and json.dumps(WEATHER) not in leaky
    assert f"\n{json.dumps([WEATHER, TIMER])}\n" in isolated
    single = vab.build_escalation_prompt(records.gold_free(SIMPLE), texts, a_call)
    assert f"\n{json.dumps([WEATHER])}\n" in single


def test_prompt_a_gate_and_guard_ignore_the_gold() -> None:
    free = records.gold_free(SIMPLE)
    assert vab.build_bfcl_prompt(free, "weather in boston") == vab.build_bfcl_prompt(SIMPLE, "weather in boston")
    texts = ["what is the weather in boston", "what is the weather in austin"] * 2 + ["weather boston"]
    for raw in ("[get_weather(city='Boston')]", "[get_weather(city='Austin')]", "no call", "[set_timer(x=1)]"):
        parsed = vab.parse_tool_call(raw)
        for decline_aware in (False, True):
            assert (vab.should_escalate(parsed, free, texts, fuzzy=True, decline_aware=decline_aware)
                    == vab.should_escalate(parsed, SIMPLE, texts, fuzzy=True, decline_aware=decline_aware))
        assert vab.m1_accept(parsed, free) == vab.m1_accept(parsed, SIMPLE)
