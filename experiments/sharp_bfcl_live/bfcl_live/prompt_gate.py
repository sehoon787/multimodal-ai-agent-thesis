"""PREREG_SBL sec. 7 gate 2 over one prompts file, written as gate_prompts_<arm>.json beside it
(the file pmc_sharp_e2e/colab/launch_plan.py gate_problems checks: arm, pass, prompts_sha256).

(a) function_block: the prompt's function block follows the rule of its kind, and the rule each
    prompt follows is recorded. full_list: it parses to a list equal to the record's full
    functions list (every pass-1 prompt; B prompts outside BARE_SIGNATURE_CATEGORIES). bare_signature:
    it parses to the record's single offered function itself, SHARP's own BFCL simple format (B
    prompts of live_simple, built from records.offered_call_record; DEVIATIONS_SBL.md). Pass-1
    prompts carry the block in the {functions} slot of vab.BFCL_SYSTEM_PROMPT, B prompts on the
    line after "Tool signature (JSON):". A multi-function B prompt built from a gold-carrying
    record shows only the gold function's signature and fails here.
(b) gold_call: the serialized gold does not occur, and no call expression in the prompt is the
    gold call by SHARP's port of the official AST checker (vab_official.bfcl_ast_check on
    bfcl_stage3._model_output). Not scanned: the function block (the BFCL item as given, checked
    by (a)) and, in B prompts, the first-pass call line: that line is condition A's own output, and
    when A was already right it is a gold-equivalent call by SHARP's design ("A right at risk").
(c) gold_free_records: the record handed to SHARP's builder for the prompt carries no gold field.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from . import common as C
from .conditions import BARE_SIGNATURE_CATEGORIES
from .records import GOLD_FIELDS
from .sharp_bridge import bfcl_stage3, vab, vab_official

EXAMPLES = 10
FULL_LIST, BARE_SIGNATURE = "full_list", "bare_signature"
_PASS1_LEAD = vab.BFCL_SYSTEM_PROMPT.split("{functions}")[0]
_SIGNATURE_MARK = "\nTool signature (JSON):\n"
_FIRST_CALL_MARK = "A first-pass tool call from the top transcript was:\n  "
_CALL_START = re.compile(r"[A-Za-z_][\w.]*\s*\(")
RULES = {
    "function_block": f"{FULL_LIST}: the block is the record's full functions list (pass 1; B prompts "
    f"outside {list(BARE_SIGNATURE_CATEGORIES)}); {BARE_SIGNATURE}: the block is the single offered "
    f"function's bare signature (B prompts of {list(BARE_SIGNATURE_CATEGORIES)}, exactly one function)",
    "gold_call": "no serialized gold and no call expression accepted by vab_official.bfcl_ast_check "
    "against the gold, outside the function block and the B prompt's first-pass call line",
    "gold_free_records": "the record handed to SHARP's builder carries none of " + ", ".join(GOLD_FIELDS),
}


def is_escalation(row: Mapping[str, Any]) -> bool:
    """A pass-2 (B) row; pass-1 rows carry A and/or ORACLE cells."""
    return all(cell.rsplit("|", 1)[-1] == "B" for cell in row["cells"])


def _line_after(text: str, marker: str) -> tuple[int, int] | None:
    start = text.find(marker)
    if start < 0:
        return None
    begin = start + len(marker)
    end = text.find("\n", begin)
    return begin, len(text) if end < 0 else end


def function_block_span(prompt: str, escalation: bool) -> tuple[int, int] | None:
    if escalation:
        return _line_after(prompt, _SIGNATURE_MARK)
    return _line_after(prompt, _PASS1_LEAD) if prompt.startswith(_PASS1_LEAD) else None


def expected_block_rule(row: Mapping[str, Any]) -> str:
    category = row["cells"][0].split("|")[1]
    return BARE_SIGNATURE if is_escalation(row) and category in BARE_SIGNATURE_CATEGORIES else FULL_LIST


def block_rule(prompt: str, escalation: bool, functions: Sequence[Any]) -> str | None:
    """The rule the prompt's function block follows (FULL_LIST, BARE_SIGNATURE), or None."""
    span = function_block_span(prompt, escalation)
    if span is None:
        return None
    try:
        block = json.loads(prompt[span[0] : span[1]])
    except json.JSONDecodeError:
        return None
    if isinstance(block, list) and block == list(functions):
        return FULL_LIST
    return BARE_SIGNATURE if len(functions) == 1 and block == functions[0] else None


def scan_text(prompt: str, escalation: bool) -> str:
    """The prompt without the spans check (b) does not scan."""
    spans = [function_block_span(prompt, escalation)]
    if escalation:
        spans.append(_line_after(prompt, _FIRST_CALL_MARK))
    pieces, cursor = [], 0
    for begin, end in sorted(span for span in spans if span is not None):
        pieces.append(prompt[cursor:begin])
        cursor = end
    return "\n".join([*pieces, prompt[cursor:]])


def gold_call_hits(text: str, record: Mapping[str, Any]) -> list[str]:
    """Where `text` holds the record's gold call ([] for a record without one)."""
    gold = record.get("expected_tool_call") or []
    if not gold:
        return []
    serialized = (json.dumps(x, ensure_ascii=False) for x in (gold, *gold))
    hits = [s for s in serialized if s in text]
    for match in _CALL_START.finditer(text):
        call = bfcl_stage3._model_output(text[match.start() :])
        if vab_official.bfcl_ast_check(call, record["functions"], gold):
            hits.append(text[match.start() : match.start() + 120])
    return hits


def _example(row: Mapping[str, Any], **extra: Any) -> dict[str, Any]:
    return {"uid": row["uid"], "cells": row["cells"], "prompt_hash": row["prompt_hash"], **extra}


def _summary(rule: str, checked: int, violations: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {"rule": RULES[rule], "checked": checked, "violations": len(violations),
            "examples": list(violations[:EXAMPLES])}


def check_rows(
    rows: Sequence[Mapping[str, Any]],
    records: Mapping[str, Mapping[str, Any]],
    handed: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Gate 2 over prompt rows. `records`: full records by id (functions and gold); `handed`: the
    gold-free records the pass gave to SHARP's functions, by id."""
    found: dict[str, list[dict[str, Any]]] = {rule: [] for rule in RULES}
    rule_by_prompt_hash: dict[str, str | None] = {}
    for row in rows:
        record, escalation = records[row["uid"]], is_escalation(row)
        used, expected = block_rule(row["prompt"], escalation, record["functions"]), expected_block_rule(row)
        rule_by_prompt_hash[row["prompt_hash"]] = used
        if used != expected:
            found["function_block"].append(_example(row, expected=expected, found=used))
        hits = gold_call_hits(scan_text(row["prompt"], escalation), record)
        if hits:
            found["gold_call"].append(_example(row, hit=hits[0]))
        given = handed.get(row["uid"])
        if given is None or any(field in given for field in GOLD_FIELDS):
            found["gold_free_records"].append(_example(row))
    checks = {rule: _summary(rule, len(rows), found[rule]) for rule in RULES}
    checks["function_block"]["rule_counts"] = dict(Counter(str(r) for r in rule_by_prompt_hash.values()))
    checks["function_block"]["rule_by_prompt_hash"] = rule_by_prompt_hash
    return {"pass": bool(rows) and not any(found.values()), "checks": checks}


def write_gate(path: Path, arm: str, stage: str, prompts: Path, gate: Mapping[str, Any],
               rows: Sequence[Mapping[str, Any]], inputs: Mapping[str, Any]) -> dict[str, Any]:
    """gate_prompts_<arm>.json, bound to the prompts file by its sha256."""
    report = {
        "arm": arm,
        "stage": stage,
        "pass": gate["pass"],
        "prompts_file": Path(prompts).name,
        "prompts_sha256": C.sha256_file(Path(prompts)),
        "rows": len(rows),
        "unique_prompts": len({row["prompt_hash"] for row in rows}),
        "checks": gate["checks"],
        "inputs": dict(inputs),
    }
    C.atomic_write_bytes(Path(path), (json.dumps(report, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    return report
