"""Agent policy of the PMC x SHARP end-to-end 2x2 (PREREG sec. 3, 5): what the LLM is shown and
which raw output becomes the final call.

Pure: no torch, no model, no I/O. SHARP code is reached only through `e2e.sharp_bridge`.

  record               {"id", "functions"} for the SHARP builders and the gate; never any gold
  with_carrier         carrier phrase + text with its first character lower-cased
  r_transcripts        R item: every ASR hypothesis behind the carrier phrase
  n_transcripts        N item: the ASR hypotheses unchanged
  call_str             the A call as the escalation prompt shows it (bfcl_stage3._call_str)
  gate                 SHARP gate on A (vab.should_escalate, fuzzy=True)
  escalation_prompt    prompt B = the thesis A2 prompt (decline option, both tools shown)
  final_raw            final raw output under config A / PRIMARY / S1 / S2
  is_false_call        N-set false-call indicator (No-Call FPR numerator)

`final_raw` mirrors scripts/pipeline/bfcl_stage3.py::_effective_b (non-multicall branch): B's raw
text replaces A when the gate escalates and B exists (so `NONE` or an unparseable B means no call),
and the M1 guard (S2) falls back to A when `vab.m1_accept` rejects B. The differences are
plumbing only: _effective_b re-derives the gate from a `track` object and the cached N-best, while
`final_raw` takes the gate decisions already computed by `gate`; it also folds the decline-aware
(A1) and plain gates and the guard into one named config instead of two boolean flags.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from typing import Any

from e2e import config
from e2e.sharp_bridge import call_str, model_output, vab, vab_official

CONFIG_NAMES = ("A", "PRIMARY", "S1", "S2")
DEFAULT_PRIMARY_GATE = "a1"

__all__ = [
    "CONFIG_NAMES",
    "call_str",
    "escalation_prompt",
    "final_raw",
    "gate",
    "gate_of_config",
    "is_false_call",
    "n_transcripts",
    "r_transcripts",
    "record",
    "with_carrier",
]


def record(uid: str) -> dict[str, Any]:
    """The SHARP record of one item: its id and a private copy of the two tools. No gold."""
    return {"id": uid, "functions": copy.deepcopy(config.TOOLS)}


def with_carrier(carrier: str, text: str) -> str:
    """`carrier` + " " + `text` with only the first character of `text` lower-cased."""
    return f"{carrier} {text[:1].lower()}{text[1:]}"


def _hypothesis_texts(nbest_candidates: Sequence[Mapping[str, Any] | str]) -> list[str]:
    """Texts of an N-best list: the `candidates` of a cached N-best file ({"text": ...} dicts), or
    plain strings."""
    return [c["text"] if isinstance(c, Mapping) else c for c in nbest_candidates]


def r_transcripts(nbest_candidates: Sequence[Mapping[str, Any] | str], carrier: str) -> list[str]:
    """R item (PREREG sec. 2): the carrier phrase is prefixed to EVERY hypothesis, treated as
    recognized without error."""
    return [with_carrier(carrier, text) for text in _hypothesis_texts(nbest_candidates)]


def n_transcripts(nbest_candidates: Sequence[Mapping[str, Any] | str]) -> list[str]:
    """N item: the cached Whisper hypotheses as they are."""
    return _hypothesis_texts(nbest_candidates)


def gate(
    a_raw: str, rec: Mapping[str, Any], transcripts: Sequence[str], decline_aware: bool
) -> dict[str, Any]:
    """SHARP contestedness gate on A's raw output: {"escalate", "reasons", "grounding"}.
    `decline_aware=True` is the A1 gate (a bare no-call is a decline, not an error)."""
    return vab.should_escalate(
        vab.parse_tool_call(a_raw),
        rec,
        list(transcripts),
        fuzzy=True,
        decline_aware=decline_aware,
    )


def escalation_prompt(rec: Mapping[str, Any], transcripts: Sequence[str], a_raw: str) -> str:
    """Prompt B (PREREG sec. 3). A record with `expected_tool_call` is refused: SHARP would then
    show only the gold function's signature instead of both tools."""
    if "expected_tool_call" in rec:
        raise ValueError("the escalation prompt needs a record without expected_tool_call (gold)")
    return vab.build_escalation_prompt(rec, list(transcripts), call_str(a_raw), decline_option=True)


def _escalates(decision: Mapping[str, Any] | bool) -> bool:
    """A gate decision: the dict `gate` returns / the gate files hold, or a plain bool."""
    return bool(decision["escalate"]) if isinstance(decision, Mapping) else bool(decision)


def _gate_map(primary_gate: str) -> dict[str, str | None]:
    """Config name -> the gate whose escalations it uses (None: A never escalates)."""
    if primary_gate not in ("plain", "a1"):
        raise ValueError(f"unknown gate {primary_gate!r}; expected 'plain' or 'a1'")
    other = "a1" if primary_gate == "plain" else "plain"
    return {"A": None, "PRIMARY": primary_gate, "S1": other, "S2": primary_gate}


def gate_of_config(arm: str) -> dict[str, str | None]:
    """`_gate_map` of the arm's PRIMARY gate (config.PRIMARY_BY_ARM)."""
    return _gate_map(config.PRIMARY_BY_ARM[arm])


def final_raw(
    config_name: str,
    a_raw: str,
    b_raw: str | None,
    gate_plain: Mapping[str, Any] | bool,
    gate_a1: Mapping[str, Any] | bool,
    rec: Mapping[str, Any],
    primary_gate: str = DEFAULT_PRIMARY_GATE,
) -> str:
    """The raw output the agent finally acts on (default `primary_gate` "a1"; `gate_of_config`).

    A        a_raw
    PRIMARY  b_raw if the A1 gate escalates and B exists, else a_raw
    S1       b_raw if the plain gate escalates and B exists, else a_raw
    S2       PRIMARY, but a_raw when PRIMARY took B and B fails the M1 guard (it must parse and
             have no schema violation, so a `NONE` B is rejected)
    With `primary_gate="plain"` (qwen35_9b) the two gates swap: PRIMARY and S2 use the plain gate,
    S1 the A1 gate.
    `b_raw=None` means no B was generated. B's text is returned unchanged, so `NONE`, an empty
    string or any unparseable text stays "no call" for the scorer.
    """
    if config_name not in CONFIG_NAMES:
        raise ValueError(f"unknown config {config_name!r}; expected one of {CONFIG_NAMES}")
    if config_name == "A" or b_raw is None:
        return a_raw
    escalated = _escalates(gate_plain if _gate_map(primary_gate)[config_name] == "plain" else gate_a1)
    if not escalated:
        return a_raw
    if config_name == "S2" and not vab.m1_accept(vab.parse_tool_call(b_raw), rec):
        return a_raw
    return b_raw


def is_false_call(raw: str, functions: Sequence[Mapping[str, Any]]) -> bool:
    """N set: does `raw` contain a call (the first one SHARP's parser finds) whose name is a
    declared tool, i.e. a call where the correct action is none?
    bfcl_stage3._model_output + vab_official.bfcl_emits_call."""
    return vab_official.bfcl_emits_call(model_output(raw), list(functions))
