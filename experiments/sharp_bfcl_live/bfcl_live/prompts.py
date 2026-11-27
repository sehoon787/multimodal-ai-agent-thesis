"""Pass-1 and pass-2 prompt files of PREREG_SBL sec. 4, each with its gate-2 report.

The files keep the pmc_sharp_e2e cl-stage contract (colab/cl_gen.py read_prompts; colab/launch_plan.py
prompts_report and gate_problems); gate_prompts_<arm>.json lies beside each (bfcl_live.prompt_gate).

  python -m bfcl_live.prompts pass1
      results/prompts/pass1/prompts.jsonl: per item the condition-A prompt
      vab.build_bfcl_prompt(record, 1-best) (cell "SBL|<category>|A") and the text-oracle prompt
      vab.build_bfcl_prompt(record, source text) ("SBL|<category>|ORACLE"), one row when the two
      are identical. The prompts do not depend on the model: one file, one gate report per arm.
  python -m bfcl_live.prompts pass2 --arm ARM --pass1-out T2.jsonl
      results/prompts/pass2/prompts_<arm>.jsonl: for every item SHARP's gate escalates,
      vab.build_escalation_prompt(record, 5-best, A's call, decline_option) ("SBL|<category>|B");
      results/prompts/pass2/decisions_<arm>.json: every item's gate decision and reasons.

A row is {prompt_hash, prompt, uid, cells, candidate_ids, requery_eligible} with prompt_hash =
sha256(prompt)[:16], candidate_ids the placeholder ["0",...,"9"] and requery_eligible false
(PREREG v1.1 sec. 4). Items go in category order (simple, multiple, irrelevance), each in manifest
order. SHARP's functions get the gold-free record (records.gold_free); only live_simple's
escalation-prompt builder gets records.offered_call_record of it, which shows SHARP's bare
signature of the single offered function (DEVIATIONS_SBL.md). The 1-best and the 5-best are read
from the SHARP N-best files by SHARP's readers (dump_a_prompts._one_best, bfcl_stage3._transcripts).
The gate is vab.should_escalate(vab.parse_tool_call(A), record, 5-best, fuzzy=True, decline_aware)
with the frozen configuration (conditions.frozen_config), and A's call is rendered by
bfcl_stage3._call_str_any, as bfcl_stage3.dump_escalation does.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from . import common as C
from . import prompt_gate
from .conditions import (
    ARMS,
    BARE_SIGNATURE_CATEGORIES,
    DEFAULT_NBEST_ROOT,
    NbestTrack,
    SharpConfig,
    frozen_config,
    nbest_track,
)
from .records import gold_free, load_records, offered_call_record, records_path, require_gold_free
from .sharp_bridge import FROZEN_CONFIG, bfcl_stage3, dump_a_prompts, vab, vab_colab_batch

ROW_KEYS = ("prompt_hash", "prompt", "uid", "cells", "candidate_ids", "requery_eligible")
CANDIDATE_IDS = tuple(str(i) for i in range(10))  # PREREG v1.1 sec. 4: never read
PROMPTS_DIR = C.RESULTS / "prompts"
PASS1_FILE = "prompts.jsonl"

Record = Mapping[str, Any]


class InputError(RuntimeError):
    """An input file is missing, incomplete or inconsistent."""


def prompt_hash(prompt: str) -> str:
    """The cl contract's key: sha256(prompt)[:16] in hex."""
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]


def cell(category: str, condition: str) -> str:
    return f"SBL|{category}|{condition}"


def condition_of(cell_label: str) -> str:
    return cell_label.rsplit("|", 1)[-1]


def item_rows(uid: str, entries: Sequence[tuple[str, str]]) -> list[dict[str, Any]]:
    """Rows of one item from its (cell, prompt) entries; identical prompts share a row."""
    by_prompt: dict[str, list[str]] = {}
    for cell_label, prompt in entries:
        by_prompt.setdefault(prompt, []).append(cell_label)
    return [
        {"prompt_hash": prompt_hash(prompt), "prompt": prompt, "uid": uid, "cells": cells,
         "candidate_ids": list(CANDIDATE_IDS), "requery_eligible": False}
        for prompt, cells in by_prompt.items()
    ]


# --------------------------------------------------------------------------- the two passes


def pass1_rows(category: str, handed: Sequence[Record], sources: Mapping[str, str],
               track: NbestTrack) -> list[dict[str, Any]]:
    """A and ORACLE rows of one category; `handed` are gold-free records in manifest order (a
    gold-carrying one raises records.GoldFieldError) and `sources` the source texts by id."""
    rows: list[dict[str, Any]] = []
    for record in handed:
        uid = require_gold_free(record)["id"]
        a_prompt = vab.build_bfcl_prompt(record, dump_a_prompts._one_best(track, uid))
        oracle_prompt = vab.build_bfcl_prompt(record, sources[uid])
        rows += item_rows(uid, [(cell(category, "A"), a_prompt), (cell(category, "ORACLE"), oracle_prompt)])
    return rows


def pass2_rows(category: str, handed: Sequence[Record], a_outputs: Mapping[str, str], track: NbestTrack,
               config: SharpConfig) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(B rows, gate decisions) of one category; `handed` are gold-free records (a gold-carrying
    one raises records.GoldFieldError) and `a_outputs` the A outputs by id. The gate gets the
    gold-free record; in BARE_SIGNATURE_CATEGORIES the escalation-prompt builder gets
    records.offered_call_record of it, applied to every item, so the build fails on any item
    that does not offer exactly one function."""
    rows: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []
    for record in handed:
        uid = require_gold_free(record)["id"]
        shown = offered_call_record(record) if category in BARE_SIGNATURE_CATEGORIES else record
        a_raw = a_outputs[uid]
        texts = bfcl_stage3._transcripts(track, uid)
        gate = vab.should_escalate(vab.parse_tool_call(a_raw), record, texts, fuzzy=True,
                                   decline_aware=config.decline_aware)
        b_hash = None
        if gate["escalate"]:
            prompt = vab.build_escalation_prompt(shown, texts, bfcl_stage3._call_str_any(track, a_raw),
                                                 decline_option=config.decline_option)
            rows += item_rows(uid, [(cell(category, "B"), prompt)])
            b_hash = prompt_hash(prompt)
        decisions.append({"id": uid, "category": category, "escalate": gate["escalate"],
                          "reasons": gate["reasons"], "b_prompt_hash": b_hash})
    return rows, decisions


# --------------------------------------------------------------------------- files


def load_items(results: Path) -> list[tuple[str, dict[str, Any]]]:
    """(category, full record) of every manifest item, in category then manifest order."""
    items = []
    for category in C.CATEGORIES:
        records = load_records(category, results)
        items += [(category, records[m["id"]]) for m in C.read_jsonl(Path(results) / f"manifest_{category}.jsonl")]
    return items


def nbest_ranks(path: Path) -> list[Any] | None:
    """The `rank` of each candidate in file order, or None for a missing or unreadable file."""
    try:
        return [c.get("rank") for c in json.loads(path.read_text(encoding="utf-8"))["candidates"]]
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def require_nbest(items: Sequence[tuple[str, Record]], nbest_root: Path) -> str:
    """Every item's N-best file lists SHARP's 5-best in rank order 0-4, so the candidate SHARP's
    readers take first is rank 0, the 1-best (DEVIATIONS_SBL.md). Returns a digest binding the
    files (sha256 of the id/sha list)."""
    lines, problems = [], []
    for category, record in items:
        path = nbest_track(category, nbest_root).nbest_cache_path(record["id"])
        ranks = nbest_ranks(path)
        if ranks != list(range(vab.NBEST_SIZE)):
            problems.append(f"{path}: ranks {ranks}")
            continue
        lines.append(f"{record['id']} {C.sha256_file(path)}")
    if problems:
        raise InputError(f"{len(problems)} N-best file(s) missing or not in rank order 0-4, e.g. {problems[:2]}")
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def dump_rows(rows: Sequence[Mapping[str, Any]]) -> bytes:
    return "".join(json.dumps({k: row[k] for k in ROW_KEYS}, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")


def read_rows(path: Path) -> list[dict[str, Any]]:
    """A prompts file written by this module (keys and prompt_hash checked)."""
    rows = C.read_jsonl(Path(path))
    bad = [r.get("prompt_hash") for r in rows
           if not set(ROW_KEYS) <= set(r) or r["prompt_hash"] != prompt_hash(r["prompt"])]
    if bad or not rows:
        raise InputError(f"{path}: not a prompts file of this experiment (bad rows: {bad[:3]})")
    return rows


def cell_hashes(rows: Sequence[Mapping[str, Any]]) -> dict[tuple[str, str], str]:
    """(uid, condition) -> prompt_hash."""
    return {(row["uid"], condition_of(c)): row["prompt_hash"] for row in rows for c in row["cells"]}


def read_outputs(path: Path, arm: str) -> dict[str, str]:
    """T2.jsonl of a cl-stage run, prompt_hash -> output; every row from this arm's model."""
    rows = C.read_jsonl(Path(path))
    model_id = vab_colab_batch.MODELS[arm]
    wrong = [r.get("prompt_hash") for r in rows
             if r.get("model_id") != model_id or not isinstance(r.get("output"), str)]
    if wrong:
        raise InputError(f"{path}: {len(wrong)} row(s) not from {model_id} or without output, e.g. {wrong[:3]}")
    outputs = {r["prompt_hash"]: r["output"] for r in rows}
    if len(outputs) != len(rows):
        raise InputError(f"{path}: a prompt_hash occurs twice")
    return outputs


def outputs_for(items: Sequence[tuple[str, Record]], hashes: Mapping[tuple[str, str], str],
                outputs: Mapping[str, str], condition: str) -> dict[str, str]:
    """id -> the output of the item's `condition` prompt; every item must have one."""
    keys = {record["id"]: hashes.get((record["id"], condition)) for _, record in items}
    missing = [uid for uid, key in keys.items() if key is None or key not in outputs]
    if missing:
        raise InputError(f"no {condition} output for {len(missing)} item(s), e.g. {missing[:3]}")
    return {uid: outputs[key] for uid, key in keys.items()}


def _write_prompts(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    C.atomic_write_bytes(path, dump_rows(rows))


def _records_inputs(results: Path) -> dict[str, str]:
    return {records_path(c, results).name: C.sha256_file(records_path(c, results)) for c in C.CATEGORIES}


# --------------------------------------------------------------------------- commands


def build_pass1(results: Path, nbest_root: Path, out_dir: Path, arms: Sequence[str]) -> list[dict[str, Any]]:
    items = load_items(results)
    nbest_digest = require_nbest(items, nbest_root)
    handed = {record["id"]: gold_free(record) for _, record in items}
    rows: list[dict[str, Any]] = []
    for category in C.CATEGORIES:
        chosen = [record for c, record in items if c == category]
        sources = {record["id"]: record["query"] for record in chosen}
        rows += pass1_rows(category, [handed[r["id"]] for r in chosen], sources, nbest_track(category, nbest_root))
    path = Path(out_dir) / PASS1_FILE
    _write_prompts(path, rows)
    gate = prompt_gate.check_rows(rows, {r["id"]: r for _, r in items}, handed)
    inputs = {"records": _records_inputs(results), "nbest_sha256": nbest_digest}
    return [prompt_gate.write_gate(Path(out_dir) / f"gate_prompts_{arm}.json", arm, "pass1", path, gate, rows, inputs)
            for arm in arms]


def build_pass2(arm: str, results: Path, nbest_root: Path, pass1_prompts: Path, pass1_out: Path,
                out_dir: Path, config_path: Path = FROZEN_CONFIG) -> dict[str, Any]:
    items = load_items(results)
    nbest_digest = require_nbest(items, nbest_root)
    a_hashes = cell_hashes(read_rows(pass1_prompts))
    a_outputs = outputs_for(items, a_hashes, read_outputs(pass1_out, arm), "A")
    handed = {record["id"]: gold_free(record) for _, record in items}
    configs = {c: frozen_config(c, arm, config_path) for c in C.CATEGORIES}
    rows: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []
    for category in C.CATEGORIES:
        chosen = [handed[record["id"]] for c, record in items if c == category]
        new_rows, new_decisions = pass2_rows(category, chosen, a_outputs, nbest_track(category, nbest_root),
                                             configs[category])
        rows += new_rows
        decisions += [{**d, "a_prompt_hash": a_hashes[(d["id"], "A")]} for d in new_decisions]
    path = Path(out_dir) / f"prompts_{arm}.jsonl"
    _write_prompts(path, rows)
    inputs = {
        "records": _records_inputs(results),
        "nbest_sha256": nbest_digest,
        "pass1_prompts": {"file": str(pass1_prompts), "sha256": C.sha256_file(Path(pass1_prompts))},
        "pass1_outputs": {"file": str(pass1_out), "sha256": C.sha256_file(Path(pass1_out))},
        "frozen_config": {"file": str(config_path), "sha256": C.sha256_file(Path(config_path))},
        "configs": {c: asdict(cfg) for c, cfg in configs.items()},
    }
    counts = {c: {"items": sum(d["category"] == c for d in decisions),
                  "escalated": sum(d["category"] == c and d["escalate"] for d in decisions)} for c in C.CATEGORIES}
    report = {"arm": arm, "inputs": inputs, "counts": counts, "items": decisions}
    C.atomic_write_bytes(Path(out_dir) / f"decisions_{arm}.json",
                         (json.dumps(report, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    gate = prompt_gate.check_rows(rows, {r["id"]: r for _, r in items}, handed)
    return prompt_gate.write_gate(Path(out_dir) / f"gate_prompts_{arm}.json", arm, "pass2", path, gate, rows, inputs)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m bfcl_live.prompts", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("pass1", help="A and ORACLE prompts (model-independent) + a gate per arm")
    one.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    one.add_argument("--out-dir", type=Path, default=PROMPTS_DIR / "pass1")
    two = commands.add_parser("pass2", help="B prompts of one arm from its pass-1 outputs")
    two.add_argument("--arm", choices=ARMS, required=True)
    two.add_argument("--pass1-out", type=Path, required=True, help="T2.jsonl of the arm's pass-1 run")
    two.add_argument("--pass1-prompts", type=Path, default=PROMPTS_DIR / "pass1" / PASS1_FILE)
    two.add_argument("--out-dir", type=Path, default=PROMPTS_DIR / "pass2")
    two.add_argument("--frozen-config", type=Path, default=FROZEN_CONFIG)
    for command in (one, two):
        command.add_argument("--results-dir", type=Path, default=C.RESULTS)
        command.add_argument("--nbest-root", type=Path, default=DEFAULT_NBEST_ROOT)
    args = parser.parse_args(argv)
    try:
        if args.command == "pass1":
            reports = build_pass1(args.results_dir, args.nbest_root, args.out_dir, args.arms)
        else:
            reports = [build_pass2(args.arm, args.results_dir, args.nbest_root, args.pass1_prompts,
                                   args.pass1_out, args.out_dir, args.frozen_config)]
    except (InputError, OSError) as error:
        print(f"[prompts] FAIL {error}", file=sys.stderr)
        return 2
    for report in reports:
        print(json.dumps({k: report[k] for k in ("arm", "stage", "pass", "rows", "unique_prompts", "prompts_sha256")}))
    return 0 if all(r["pass"] for r in reports) else 1


if __name__ == "__main__":
    sys.exit(main())
