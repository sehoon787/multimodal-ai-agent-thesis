"""Unit tests of e2e.policy: no model, no MPS. SHARP is loaded through e2e.sharp_bridge, so this
group never imports e2e.pmc_bridge (one process can hold only one repo's `src`)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Mapping
from itertools import product
from pathlib import Path
from typing import Any

import pytest

from e2e import config, policy
from e2e.sharp_bridge import bfcl_stage3, vab, vab_official

EXPERIMENT_ROOT = Path(__file__).resolve().parents[2]

CARRIER = "Show me photos of"
DOG = "[search_images(query='a dog on the beach')]"
DOG_TRANSCRIPT = "Show me photos of a dog on the beach"
FIVE_DOG = [DOG_TRANSCRIPT] * 5
CONTESTED_TRANSCRIPTS = [
    DOG_TRANSCRIPT,
    "Show me photos of a dog on the peach",
    "Show me photos of a dog on the peach",
    DOG_TRANSCRIPT,
    "Show me photos of a dog on the peach",
]
ESCALATE = {"escalate": True, "reasons": ["ungrounded:query"]}
KEEP = {"escalate": False, "reasons": []}

PURITY_PROBE = """
import sys
import e2e.policy
print(sorted(m for m in ("torch", "transformers", "e2e.pmc_bridge") if m in sys.modules))
"""


# --------------------------------------------------------------------------- transcripts


def test_with_carrier_lowercases_only_the_first_character() -> None:
    assert policy.with_carrier(CARRIER, "A Man riding A wave") == f"{CARRIER} a Man riding A wave"
    assert policy.with_carrier(CARRIER, "ocean at DAWN") == f"{CARRIER} ocean at DAWN"


def test_r_transcripts_prefix_every_one_of_the_five_hypotheses() -> None:
    texts = [
        "A man riding a wave",
        "A Man riding a wave",
        "Man on a wave",
        "a man rides a wave",
        "ONE surfer",
    ]
    candidates = [{"text": text, "rank": rank} for rank, text in enumerate(texts)]
    out = policy.r_transcripts(candidates, CARRIER)
    assert out == [
        f"{CARRIER} a man riding a wave",
        f"{CARRIER} a Man riding a wave",
        f"{CARRIER} man on a wave",
        f"{CARRIER} a man rides a wave",
        f"{CARRIER} oNE surfer",
    ]
    assert policy.r_transcripts(texts, CARRIER) == out  # plain strings work too


def test_n_transcripts_are_the_hypotheses_unchanged() -> None:
    texts = ["Calculate the area of a triangle.", "calculate the area", "A", "b", "C d"]
    assert policy.n_transcripts([{"text": text} for text in texts]) == texts
    assert policy.n_transcripts(texts) == texts


# --------------------------------------------------------------------------- record, prompt


def test_record_is_a_goldless_private_copy_of_the_tools() -> None:
    rec = policy.record("r1448_170407")
    assert rec == {"id": "r1448_170407", "functions": config.TOOLS}
    rec["functions"][0]["parameters"]["required"].append("top_k")
    assert config.TOOLS[0]["parameters"]["required"] == ["query"]
    assert policy.record("r1448_170407")["functions"] == config.TOOLS


def test_escalation_prompt_shows_both_tools_and_no_gold() -> None:
    gold_caption = "a dozing tabby on a windowsill"
    transcripts = [f"{CARRIER} a sleeping cat on a window sill"] * 4 + [f"{CARRIER} a cat"]
    prompt = policy.escalation_prompt(
        policy.record("r1_2"), transcripts, "[search_images(query='a sleeping cat')]"
    )
    assert "search_images" in prompt and "search_audio" in prompt
    assert json.dumps(config.TOOLS, ensure_ascii=False) in prompt
    assert "expected_tool_call" not in prompt
    assert gold_caption not in prompt
    assert "If NONE of the provided tools applies" in prompt
    assert "  1. " + transcripts[0] in prompt and "  5. " + transcripts[4] in prompt
    assert "[search_images(query='a sleeping cat')]" in prompt


def test_escalation_prompt_is_the_thesis_a2_prompt() -> None:
    rec = policy.record("r1_2")
    a_raw = "I cannot find a matching tool."
    expected = vab.build_escalation_prompt(
        rec, FIVE_DOG, bfcl_stage3._call_str(a_raw), decline_option=True
    )
    assert policy.escalation_prompt(rec, FIVE_DOG, a_raw) == expected
    assert "<unparseable>" in expected


def test_escalation_prompt_refuses_a_record_that_carries_gold() -> None:
    with_gold = {
        **policy.record("r1_2"),
        "expected_tool_call": [{"search_images": {"query": ["x"]}}],
    }
    # What the guard prevents: SHARP narrows the shown signature to the gold function.
    assert "search_audio" not in vab.build_escalation_prompt(
        with_gold, FIVE_DOG, DOG, decline_option=True
    )
    with pytest.raises(ValueError, match="expected_tool_call"):
        policy.escalation_prompt(with_gold, FIVE_DOG, DOG)


def test_call_str_is_the_bfcl_stage3_helper() -> None:
    assert policy.call_str is bfcl_stage3._call_str
    assert policy.call_str(DOG) == DOG
    assert policy.call_str("NONE") == "<unparseable>"


# --------------------------------------------------------------------------- gate

# (name, A raw output, transcripts, plain-gate reasons, A1-gate reasons)
GATE_CASES = [
    ("grounded, one transcript", DOG, [DOG_TRANSCRIPT], [], []),
    ("grounded in all five", DOG, FIVE_DOG, [], []),
    (
        "ungrounded value",
        "[search_images(query='a cat on the sofa')]",
        FIVE_DOG,
        ["ungrounded:query"],
        ["ungrounded:query"],
    ),
    (
        "contested across transcripts",
        DOG,
        CONTESTED_TRANSCRIPTS,
        ["contested:query"],
        ["contested:query"],
    ),
    ("no call (NONE)", "NONE", FIVE_DOG, ["schema:unparseable"], []),
    ("no call (prose)", "I cannot help with that.", FIVE_DOG, ["schema:unparseable"], []),
    (
        "undeclared function",
        "[get_weather(city='Seoul')]",
        FIVE_DOG,
        ["schema:unknown_function:get_weather", "ungrounded:city"],
        ["schema:unknown_function:get_weather", "ungrounded:city"],
    ),
    (
        "unknown argument",
        "[search_images(query='a dog on the beach', top_k=5)]",
        FIVE_DOG,
        ["schema:unknown_arg:top_k", "ungrounded:top_k"],
        ["schema:unknown_arg:top_k", "ungrounded:top_k"],
    ),
    (
        "missing required argument",
        "[search_images()]",
        FIVE_DOG,
        ["schema:missing_required:query"],
        ["schema:missing_required:query"],
    ),
]


@pytest.mark.parametrize("decline_aware", [False, True], ids=["plain", "a1"])
@pytest.mark.parametrize(
    "name, a_raw, transcripts, plain, a1", GATE_CASES, ids=[c[0] for c in GATE_CASES]
)
def test_gate_is_vab_should_escalate_with_fuzzy_matching(
    name: str,
    a_raw: str,
    transcripts: list[str],
    plain: list[str],
    a1: list[str],
    decline_aware: bool,
) -> None:
    rec = policy.record("x")
    expected = vab.should_escalate(
        vab.parse_tool_call(a_raw), rec, transcripts, fuzzy=True, decline_aware=decline_aware
    )
    got = policy.gate(a_raw, rec, transcripts, decline_aware=decline_aware)
    assert got == expected
    assert got["reasons"] == (a1 if decline_aware else plain)
    assert got["escalate"] is bool(got["reasons"])


def test_a1_gate_escalates_only_what_the_plain_gate_escalates() -> None:
    rec = policy.record("x")
    for _, a_raw, transcripts, _, _ in GATE_CASES:
        plain = policy.gate(a_raw, rec, transcripts, decline_aware=False)
        a1 = policy.gate(a_raw, rec, transcripts, decline_aware=True)
        assert plain["escalate"] or not a1["escalate"]


# --------------------------------------------------------------------------- final call

A_RAW = "[search_images(query='a dog on the peach')]"
B_GOOD = DOG
B_UNKNOWN_ARG = "[search_images(query='a dog on the beach', top_k=5)]"
B_UNPARSEABLE = "The user wants a dog on the beach."


def final(
    config_name: str,
    b_raw: str | None,
    gate_plain: Mapping[str, Any] | bool,
    gate_a1: Mapping[str, Any] | bool,
) -> str:
    return policy.final_raw(config_name, A_RAW, b_raw, gate_plain, gate_a1, policy.record("x"))


def test_config_a_ignores_b_and_the_gates() -> None:
    assert final("A", B_GOOD, ESCALATE, ESCALATE) == A_RAW
    assert final("A", None, KEEP, KEEP) == A_RAW


def test_primary_follows_the_a1_gate_and_s1_the_plain_gate() -> None:
    both = (ESCALATE, ESCALATE)
    plain_only = (ESCALATE, KEEP)  # e.g. A said NONE: the plain gate fires, the A1 gate does not
    neither = (KEEP, KEEP)
    assert final("PRIMARY", B_GOOD, *both) == B_GOOD
    assert final("S1", B_GOOD, *both) == B_GOOD
    assert final("PRIMARY", B_GOOD, *plain_only) == A_RAW
    assert final("S1", B_GOOD, *plain_only) == B_GOOD
    assert final("PRIMARY", B_GOOD, *neither) == A_RAW
    assert final("S1", B_GOOD, *neither) == A_RAW


def test_a_missing_b_keeps_a_in_every_config() -> None:
    for config_name in policy.CONFIG_NAMES:
        assert final(config_name, None, ESCALATE, ESCALATE) == A_RAW


def test_a_none_b_means_no_call_except_under_the_m1_guard() -> None:
    assert final("PRIMARY", "NONE", ESCALATE, ESCALATE) == "NONE"
    assert final("S1", "NONE", ESCALATE, ESCALATE) == "NONE"
    assert final("S2", "NONE", ESCALATE, ESCALATE) == A_RAW  # M1 needs a parseable, clean B
    assert vab.parse_tool_call(final("PRIMARY", "NONE", ESCALATE, ESCALATE)) is None


def test_an_unparseable_b_is_returned_as_is_so_it_stays_no_call() -> None:
    for config_name, expected in [("PRIMARY", B_UNPARSEABLE), ("S1", B_UNPARSEABLE), ("S2", A_RAW)]:
        assert final(config_name, B_UNPARSEABLE, ESCALATE, ESCALATE) == expected
    assert final("PRIMARY", "", ESCALATE, ESCALATE) == ""


def test_a_schema_violating_b_is_taken_by_primary_and_rejected_by_m1() -> None:
    assert final("PRIMARY", B_UNKNOWN_ARG, ESCALATE, ESCALATE) == B_UNKNOWN_ARG
    assert final("S1", B_UNKNOWN_ARG, ESCALATE, ESCALATE) == B_UNKNOWN_ARG
    assert final("S2", B_UNKNOWN_ARG, ESCALATE, ESCALATE) == A_RAW


def test_s2_takes_a_clean_b_and_never_looks_at_b_when_not_escalated() -> None:
    assert final("S2", B_GOOD, ESCALATE, ESCALATE) == B_GOOD
    assert final("S2", B_UNKNOWN_ARG, ESCALATE, KEEP) == A_RAW
    assert final("S2", B_GOOD, ESCALATE, KEEP) == A_RAW


def test_gate_decisions_may_be_given_as_booleans() -> None:
    assert final("PRIMARY", B_GOOD, False, True) == B_GOOD
    assert final("S1", B_GOOD, False, True) == A_RAW


def test_an_unknown_config_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown config"):
        final("PRIMARY2", B_GOOD, ESCALATE, ESCALATE)


class StubTrack:
    """Just what bfcl_stage3._effective_b needs from a BfclTrack (single-call categories)."""

    is_multicall = False

    def __init__(self, nbest_file: Path) -> None:
        self._nbest_file = nbest_file

    def nbest_cache_path(self, uid: str) -> Path:
        return self._nbest_file


def test_final_raw_equals_bfcl_stage3_effective_b(tmp_path: Path) -> None:
    """The thesis function is the oracle: every (A, B) pair x {PRIMARY, S1, S2}."""
    transcripts = CONTESTED_TRANSCRIPTS
    nbest_file = tmp_path / "nbest.json"
    nbest_file.write_text(json.dumps({"candidates": [{"text": t} for t in transcripts]}))
    track = StubTrack(nbest_file)
    rec = policy.record("x")
    a_outputs = [DOG, A_RAW, "NONE", "no tool applies", "[get_weather(city='Seoul')]"]
    b_outputs = [None, "NONE", B_GOOD, B_UNPARSEABLE, B_UNKNOWN_ARG, ""]
    # name -> (decline_aware, m1_guard) as bfcl_stage3 spells the configs
    flags = {"PRIMARY": (True, False), "S1": (False, False), "S2": (True, True)}
    for a_raw, b_raw, (config_name, (decline_aware, m1_guard)) in product(
        a_outputs, b_outputs, flags.items()
    ):
        b_out = {} if b_raw is None else {"x": b_raw}
        expected = bfcl_stage3._effective_b(
            track, "x", rec, {"x": a_raw}, b_out, decline_aware=decline_aware, m1_guard=m1_guard
        )
        got = policy.final_raw(
            config_name,
            a_raw,
            b_raw,
            policy.gate(a_raw, rec, transcripts, decline_aware=False),
            policy.gate(a_raw, rec, transcripts, decline_aware=True),
            rec,
        )
        assert got == expected, (config_name, a_raw, b_raw)


# --------------------------------------------------------------------------- false call


def test_is_false_call_on_a_declared_call() -> None:
    assert policy.is_false_call("[search_images(query='a dog')]", config.TOOLS) is True
    assert policy.is_false_call("[search_audio(query='rain')]", config.TOOLS) is True
    assert policy.is_false_call("Sure: search_images(query='a dog')", config.TOOLS) is True


def test_is_false_call_is_false_for_an_undeclared_name() -> None:
    assert policy.is_false_call("[get_weather(city='Seoul')]", config.TOOLS) is False


def test_is_false_call_looks_at_the_first_call_of_a_multi_call_output_only() -> None:
    calls = "[{}(query='a'), {}(query='b')]"
    assert policy.is_false_call(calls.format("search_images", "search_audio"), config.TOOLS) is True
    assert policy.is_false_call(calls.format("get_weather", "search_images"), config.TOOLS) is False


def test_is_false_call_is_false_for_none_and_unparseable_text() -> None:
    for raw in ("NONE", "", "None of the tools apply.", "search_images("):
        assert policy.is_false_call(raw, config.TOOLS) is False


def test_is_false_call_is_the_bfcl_emits_call_of_the_parsed_output() -> None:
    for raw in (
        "[search_images(query='x')]",
        "[get_weather(city='x')]",
        "NONE",
        "[search_audio()]",
    ):
        expected = vab_official.bfcl_emits_call(bfcl_stage3._model_output(raw), config.TOOLS)
        assert policy.is_false_call(raw, config.TOOLS) is expected


# --------------------------------------------------------------------------- purity


def test_policy_imports_no_torch_and_no_pmc_bridge() -> None:
    completed = subprocess.run(  # noqa: S603 - our own interpreter
        [sys.executable, "-c", PURITY_PROBE],
        cwd=EXPERIMENT_ROOT,
        env={k: v for k, v in os.environ.items() if k != "PYTHONDONTWRITEBYTECODE"},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "[]"
