"""Turn 2 of the closed-loop (2-turn) agent experiment (PREREG_CL sec. 3, 4, 7): prompt, parsing,
membership gate, re-query prompt and the C1/C2/C4 sensitivity helpers.

Pure and deterministic: no torch, no model, no I/O, no SHARP import. The caller injects what lives
in SHARP:
  system_text   vab.BFCL_SYSTEM_PROMPT (the turn-1 system text, with its "{functions}" slot)
  parse_fn      vab.parse_tool_call (raw text -> {"name", "args"} or None)
The functions JSON is filled exactly as vab._functions_json does for turn 1
(json.dumps(list, ensure_ascii=False)), so the layout is the build_bfcl_prompt layout:
`system.replace("{functions}", ...) + "\\nUser query: <request>\\n"`, followed by the turn-1 call,
the tool output and the instruction.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

K = 10
SHUFFLE_SEED = 20261126
ORACLE_SEED = 20261127

SELECT_IMAGE_TOOL: dict[str, Any] = {
    "name": "select_image",
    "description": "Show the user the image from the search results that matches their request.",
    "parameters": {
        "type": "dict",
        "properties": {
            "image_id": {
                "type": "string",
                "description": "The image_id of the search result that matches the request.",
            }
        },
        "required": ["image_id"],
    },
}

INSTRUCTION = (
    "Call select_image with the image_id of the search result that best matches the user's "
    "request, or respond with NONE if no result matches."
)
REQUERY_NOTICE = "image_id must be one of the listed ids, or the answer must be NONE."

_NONE_RE = re.compile(r"NONE\b", re.IGNORECASE)  # NONE as a word: "None." yes, "nonexistent" no
_SEPARATORS = (", ", ": ")  # json.dumps defaults, fixed explicitly so prompts are byte-stable


def _dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=_SEPARATORS)


def build_turn2_prompt(
    request_text: str,
    turn1_name: str,
    turn1_query: str,
    candidates: Sequence[Mapping[str, str]],
    *,
    system_text: str,
) -> str:
    """The turn-2 prompt. `candidates` is [{"image_id", "description"}] in display order; only
    those two fields are serialized, so no rank, score, index name or gold can leak."""
    system = system_text.replace("{functions}", _dumps([SELECT_IMAGE_TOOL]))
    tool_output = _dumps(
        [{"image_id": c["image_id"], "description": c["description"]} for c in candidates]
    )
    return (
        f"{system}\nUser query: {request_text}\n"
        f"\nPrevious tool call: [{turn1_name}(query={_dumps(turn1_query)})]\n"
        f"Tool output: {tool_output}\n"
        f"\n{INSTRUCTION}\n"
    )


def parse_turn2(
    raw: str,
    candidate_ids: Sequence[str],
    parse_fn: Callable[[str], Mapping[str, Any] | None],
) -> dict[str, Any]:
    """{"action": "SELECT"|"NONE"|"INVALID", "image_id": str|None} (PREREG_CL sec. 4)."""
    call = parse_fn(raw)
    if call is not None:
        image_id = (call.get("args") or {}).get("image_id")
        if (
            call.get("name") == "select_image"
            and isinstance(image_id, str)
            and image_id.strip() in set(candidate_ids)
        ):
            return {"action": "SELECT", "image_id": image_id.strip()}
        return {"action": "INVALID", "image_id": None}
    if isinstance(raw, str) and _NONE_RE.match(raw.strip()):
        return {"action": "NONE", "image_id": None}
    return {"action": "INVALID", "image_id": None}


def membership_gate(parsed: Mapping[str, Any]) -> bool:
    """True iff the turn-2 outcome is INVALID (condition B then issues one re-query)."""
    return parsed["action"] == "INVALID"


def build_turn2_requery_prompt(turn2_prompt: str, previous_output: str) -> str:
    return (
        f"{turn2_prompt}\nYour previous output was:\n{previous_output}\n\n"
        f"That output is not valid. {REQUERY_NOTICE}\n"
    )


def shuffle_permutations(
    n_items: int, seed: int = SHUFFLE_SEED, k: int = K
) -> list[list[int]]:
    """One permutation of range(k) per item, drawn sequentially (C1)."""
    rng = np.random.default_rng(seed)
    return [[int(i) for i in rng.permutation(k)] for _ in range(n_items)]


def apply_permutation(candidates: Sequence[Any], perm: Sequence[int]) -> list[Any]:
    """New list with new[i] = candidates[perm[i]]."""
    return [candidates[i] for i in perm]


def oracle_positions(n_items: int, seed: int = ORACLE_SEED, k: int = K) -> list[int]:
    """One position in [0, k) per item, drawn for every item, used or not (C2)."""
    rng = np.random.default_rng(seed)
    return [int(rng.integers(0, k)) for _ in range(n_items)]


def oracle_pool(
    candidates: Sequence[Mapping[str, str]], gold: Mapping[str, str], position: int
) -> list[dict[str, str]]:
    """The pool unchanged if the gold is in it, else the entry at `position` replaced by gold."""
    pool = [dict(c) for c in candidates]
    if any(c["image_id"] == gold["image_id"] for c in pool):
        return pool
    pool[position] = {"image_id": gold["image_id"], "description": gold["description"]}
    return pool


def human_caption_description(
    sentences: Sequence[Mapping[str, Any]], exclude_sentid: int | None
) -> str:
    """C4: raw text of the first Karpathy sentence by sentid whose sentid != exclude_sentid."""
    for sentence in sorted(sentences, key=lambda s: s["sentid"]):
        if exclude_sentid is None or sentence["sentid"] != exclude_sentid:
            return sentence["raw"]
    raise ValueError("no sentence left after excluding the spoken caption")
