"""Integration: the real SHARP parser (vab.parse_tool_call via the bridge) drives parse_turn2."""

from __future__ import annotations

from e2e import turn2
from e2e.sharp_bridge import vab

IDS = ["101", "102"]


def test_real_select_image_output_parses_as_select():
    out = turn2.parse_turn2("[select_image(image_id='102')]", IDS, vab.parse_tool_call)
    assert out == {"action": "SELECT", "image_id": "102"}


def test_real_parser_none_and_invalid():
    assert turn2.parse_turn2("NONE", IDS, vab.parse_tool_call)["action"] == "NONE"
    assert turn2.parse_turn2("[select_image(image_id='9')]", IDS, vab.parse_tool_call)["action"] == "INVALID"


def test_prompt_with_real_system_text_matches_turn1_layout():
    p = turn2.build_turn2_prompt("r", "search_images", "q", [], system_text=vab.BFCL_SYSTEM_PROMPT)
    expected_head = vab.build_bfcl_prompt({"functions": [turn2.SELECT_IMAGE_TOOL]}, "r")
    assert p.startswith(expected_head)
