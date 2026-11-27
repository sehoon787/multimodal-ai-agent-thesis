"""prompt_gate.py: PREREG_SBL gate 2 catches a function block that breaks the rule of its prompt
kind (full list; bare signature for live_simple B prompts only, with exactly one offered
function), a gold call anywhere but in A's own first-pass call line, and a gold-carrying record;
and it records the rule every prompt follows."""

from __future__ import annotations

import json

from toys import IRRELEVANT, MULTIPLE, SIMPLE, TIMER, WEATHER, record

from bfcl_live import prompt_gate
from bfcl_live.conditions import BARE_SIGNATURE_CATEGORIES
from bfcl_live.prompts import cell, item_rows
from bfcl_live.records import gold_free, offered_call_record
from bfcl_live.sharp_bridge import vab

TWO_FUNCTION_SIMPLE = record("live_simple_7-7-0", [WEATHER, TIMER], [{"set_timer": {"minutes": [7]}}], "Seven minutes")
RECORDS = {r["id"]: r for r in (SIMPLE, MULTIPLE, IRRELEVANT, TWO_FUNCTION_SIMPLE)}
HANDED = {uid: gold_free(r) for uid, r in RECORDS.items()}
TEXTS = ["what is the weather in boston"] * 5


def category(rec: dict) -> str:
    return rec["id"].split("_")[1]


def a_row(rec: dict, transcript: str) -> dict:
    prompt = vab.build_bfcl_prompt(gold_free(rec), transcript)
    return item_rows(rec["id"], [(cell(category(rec), "A"), prompt)])[0]


def b_row(rec: dict, texts: list[str], a_call: str, *, shown: dict | None = None) -> dict:
    """A B row built as pass 2 builds it, unless `shown` (the record given to the builder) is set."""
    if shown is None:
        shown = offered_call_record(gold_free(rec)) if category(rec) in BARE_SIGNATURE_CATEGORIES else gold_free(rec)
    return item_rows(rec["id"], [(cell(category(rec), "B"), vab.build_escalation_prompt(shown, texts, a_call))])[0]


def gate(rows: list[dict], handed: dict = HANDED) -> dict:
    return prompt_gate.check_rows(rows, RECORDS, handed)


def violations(rows: list[dict], handed: dict = HANDED) -> dict[str, int]:
    result = gate(rows, handed)
    found = {name: check["violations"] for name, check in result["checks"].items()}
    assert result["pass"] is (not any(found.values()) and bool(rows))
    return found


def test_clean_prompts_pass_and_record_their_rule() -> None:
    clean = [SIMPLE, MULTIPLE, IRRELEVANT]
    rows = [a_row(r, "what is the weather in boston") for r in clean]
    rows += [b_row(r, TEXTS, "[get_weather(city='Bostin')]") for r in clean]
    result = gate(rows)
    assert result["pass"] is True
    by_hash = result["checks"]["function_block"]["rule_by_prompt_hash"]
    assert [by_hash[row["prompt_hash"]] for row in rows] == ["full_list"] * 3 + ["bare_signature", "full_list",
                                                                                   "full_list"]
    assert result["checks"]["function_block"]["rule_counts"] == {"full_list": 5, "bare_signature": 1}
    assert prompt_gate.check_rows([], RECORDS, HANDED)["pass"] is False


def test_function_block_must_be_the_full_list() -> None:
    row = a_row(MULTIPLE, "set a timer")
    full = json.dumps([WEATHER, TIMER], ensure_ascii=False)
    for block in (json.dumps([TIMER]), json.dumps([TIMER, WEATHER]), "[not json"):
        broken = {**row, "prompt": row["prompt"].replace(full, block)}
        assert violations([broken])["function_block"] == 1
    assert violations([{**row, "prompt": "Preamble\n" + row["prompt"]}])["function_block"] == 1


def test_bare_signature_only_for_one_function_live_simple_b_prompts() -> None:
    assert violations([b_row(SIMPLE, TEXTS, "[get_weather(city='x')]", shown=gold_free(SIMPLE))])[
        "function_block"] == 1  # live_simple B with the full list: not SHARP's simple format
    assert violations([b_row(MULTIPLE, TEXTS, "[set_timer(minutes=3)]", shown=MULTIPLE)])[
        "function_block"] == 1  # gold-carrying multi-function record: the gold signature only
    assert violations([b_row(TWO_FUNCTION_SIMPLE, TEXTS, "[set_timer(minutes=3)]", shown=TWO_FUNCTION_SIMPLE)])[
        "function_block"] == 1  # a bare signature is accepted only with exactly one offered function
    single = a_row(SIMPLE, "x")
    bare = {**single, "prompt": single["prompt"].replace(json.dumps([WEATHER]), json.dumps(WEATHER))}
    assert violations([bare])["function_block"] == 1  # pass-1 prompts always show the full list
    assert violations([b_row(IRRELEVANT, TEXTS, "NONE", shown=IRRELEVANT)])["function_block"] == 0  # no gold


def test_a_gold_call_in_any_rendering_is_caught() -> None:
    for transcript in ("get_weather(city='Boston')", 'please get_weather( city = "boston, ma" ) now'):
        assert violations([a_row(SIMPLE, transcript)])["gold_call"] == 1
    serialized = json.dumps(SIMPLE["expected_tool_call"][0])
    assert violations([a_row(SIMPLE, f"use {serialized}")])["gold_call"] == 1
    assert violations([a_row(SIMPLE, "get_weather(city='Austin')")])["gold_call"] == 0  # not the gold


def test_first_pass_call_line_is_not_scanned_but_the_nbest_is() -> None:
    right_a = "[set_timer(minutes=10)]"  # A already right: SHARP still shows it to B
    assert violations([b_row(MULTIPLE, ["set a timer for ten minutes"] * 5, right_a)])["gold_call"] == 0
    leaked = ["set a timer for ten minutes"] * 4 + ["set_timer(minutes=10)"]
    assert violations([b_row(MULTIPLE, leaked, "[set_timer(minutes=3)]")])["gold_call"] == 1


def test_records_handed_to_sharp_must_be_gold_free() -> None:
    rows = [a_row(SIMPLE, "what is the weather in boston")]
    assert violations(rows, {**HANDED, SIMPLE["id"]: SIMPLE})["gold_free_records"] == 1
    assert violations(rows, {**HANDED, SIMPLE["id"]: {k: v for k, v in SIMPLE.items() if k != "expected_tool_call"}}
                      )["gold_free_records"] == 1  # the source text is withheld too
    assert violations(rows, {})["gold_free_records"] == 1
