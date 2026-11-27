"""Scorer of SHARP on spoken BFCL v3 live (PREREG_SBL v1.1 secs 5-6; DEVIATIONS_SBL.md).

    python -m bfcl_live.score [--results-dir DIR] [--run-dir TEMPLATE] [--frozen-config PATH]
                              [--deviations PATH] [--out PATH]

writes results/sbl_results.json from, for each of the three backbones (all are required):
  final/final_<arm>.jsonl              bfcl_live.final: per item and condition (A, SHARP, ORACLE)
                                       {id, category, condition, output, prompt_hashes}, and on
                                       SHARP rows escalated, b_present, guard_accepts
  prompts/pass2/decisions_<arm>.json   SHARP's gate decision and reasons per item
  prompts/pass1/prompts.jsonl, prompts/pass2/prompts_<arm>.jsonl   the prompt files of the runs
  <run dir>/T2.jsonl, environment.json per pass (template fields {pass} = pass1|pass2 and {arm}):
                                       tokens, seconds, device (preflight.gpu_name, else device)
                                       and cl_prompts_sha256, which must be the prompt file's
and from records_<category>.json (the gold; no other module reads it before scoring), SHARP's
docs/DEV_FROZEN_CONFIG.json (the dev escalation rate of each frozen configuration) and the
headings of DEVIATIONS_SBL.md, which the report cites.

Items are taken in records order (sorted by id). Each condition's final output is parsed with
bfcl_stage3._model_output and scored as bfcl_stage3.compute scores it:
  live_simple, live_multiple   whole-call accuracy: vab_official.bfcl_ast_check(parsed, functions, gold)
  live_irrelevance             false call: vab_official.bfcl_emits_call(parsed, functions)
  no call (simple, multiple)   nothing parses (parsed is None), SHARP's own no-call
Hypotheses (sec. 6), SHARP - A per backbone with bfcl_live.stats (paired bootstrap 2,000 draws
seed 0, exact McNemar): H1 live_simple accuracy with Holm over the three backbones; H2
live_irrelevance false-call rate and H3 live_multiple accuracy outside Holm. Also: the ASR gap
ORACLE - A and the share of it SHARP recovers (simple, multiple); diagnostics (escalation beside
SHARP's dev rate, guard rejections, repairs, harms, A right at risk, gate reasons); cost per
condition (generations consumed, tokens); the volatile per-device wall-clock of each pass.
A missing or inconsistent input prints "INCOMPLETE: ..." and exits 2; nothing is written then.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from . import common as C
from .conditions import ARMS, TASK_BY_CATEGORY, SharpConfig, frozen_config
from .records import records_path
from .sharp_bridge import FROZEN_CONFIG, bfcl_stage3, vab_official
from .stats import (
    BOOT_DRAWS,
    BOOT_SEED,
    CI_PERCENTILES,
    cell_summary,
    holm_adjust,
    mean_with_ci,
    paired_difference,
    summarize,
)

SCHEMA_VERSION = 1
EXIT_INCOMPLETE = 2
RESULTS_NAME = "sbl_results.json"
CONDITIONS = ("A", "SHARP", "ORACLE")
PASSES = ("pass1", "pass2")
DEFAULT_RUN_DIR = str(C.DATA_ROOT / "gen" / "{pass}" / "{arm}")
DEVIATIONS = C.ROOT / "DEVIATIONS_SBL.md"
METRIC = {"simple": "whole_call_accuracy", "multiple": "whole_call_accuracy", "irrelevance": "false_call_rate"}
HYPOTHESES = {"H1": "simple", "H2": "irrelevance", "H3": "multiple"}
HOLM_FAMILY, HOLM_ALPHA = "H1", 0.05
PREDICTIONS = {  # PREREG_SBL sec. 6, per backbone
    "H1": {"qwen35_08b": "positive", "llama3b": "near zero", "qwen35_9b": "positive"},
    "H2": {"qwen35_08b": "no change", "llama3b": "no change", "qwen35_9b": "decrease"},
    "H3": dict.fromkeys(ARMS, "same sign as H1"),
}
REASON_KINDS = ("schema", "ungrounded", "contested")
WALL_CLOCK_NOTE = "volatile, per device; one run per pass"
CODE_FILES = ("score.py", "stats.py", "report.py", "final.py", "prompts.py", "prompt_gate.py", "records.py",
              "conditions.py", "sharp_bridge.py")


class CompletenessError(RuntimeError):
    """A required input is missing, stale or inconsistent: nothing is scored."""


class Reader:
    """Reads the scorer's inputs and keeps every file it read, for the provenance."""

    def __init__(self) -> None:
        self.paths: list[Path] = []

    def path(self, path: Path) -> Path:
        path = Path(path)
        if not path.is_file():
            raise CompletenessError(f"{path} does not exist")
        self.paths.append(path)
        return path

    def json(self, path: Path) -> Any:
        return json.loads(self.path(path).read_text(encoding="utf-8"))

    def jsonl(self, path: Path) -> list[dict[str, Any]]:
        return C.read_jsonl(self.path(path))


@dataclass(frozen=True)
class Run:
    """One pass of one backbone: its T2 rows by prompt_hash and its environment.json."""

    t2: Mapping[str, Mapping[str, Any]]
    env: Mapping[str, Any]


@dataclass(frozen=True)
class Outcomes:
    """One backbone and category, items in records order."""

    hit: Mapping[str, np.ndarray]  # condition -> metric indicator (right call; irrelevance: false call)
    no_call: Mapping[str, np.ndarray]
    correct: Mapping[str, np.ndarray]  # condition -> right behaviour (irrelevance: no false call)
    escalated: np.ndarray
    guard_accepts: tuple[bool | None, ...]


def count_block(count: int, n: int) -> dict[str, Any]:
    return {"n": n, "count": count, "rate": count / n if n else None}


def pass_of(position: int) -> str:
    """The pass of the generation at `position` of a final row's prompt_hashes (A first, then B)."""
    return PASSES[0] if position == 0 else PASSES[1]


def outcome(category: str, raw: str, record: Mapping[str, Any]) -> tuple[bool, bool]:
    """(metric hit, no call) of one final output, scored as bfcl_stage3.compute scores it."""
    parsed = bfcl_stage3._model_output(raw)
    if category == "irrelevance":
        return bool(vab_official.bfcl_emits_call(parsed, record["functions"])), parsed is None
    return bool(vab_official.bfcl_ast_check(parsed, record["functions"], record["expected_tool_call"])), parsed is None


# --------------------------------------------------------------------------- inputs of one backbone


def prompts_file(results: Path, pass_name: str, arm: str) -> Path:
    return results / "prompts" / pass_name / ("prompts.jsonl" if pass_name == "pass1" else f"prompts_{arm}.jsonl")


def load_run(reader: Reader, run_dir: Path, arm: str, prompts: Path) -> Run:
    rows: dict[str, Mapping[str, Any]] = {}
    for row in reader.jsonl(run_dir / "T2.jsonl"):
        if row["prompt_hash"] in rows:
            raise CompletenessError(f"{run_dir / 'T2.jsonl'} repeats prompt_hash {row['prompt_hash']}")
        rows[row["prompt_hash"]] = row
    env = reader.json(run_dir / "environment.json")
    digest = C.sha256_file(reader.path(prompts))
    if env.get("arm") != arm or env.get("cl_prompts_sha256") != digest:
        raise CompletenessError(f"{run_dir / 'environment.json'}: arm {env.get('arm')!r}, cl_prompts_sha256 "
                                f"{env.get('cl_prompts_sha256')}; expected {arm!r} and {prompts.name} {digest}")
    device = (env.get("preflight") or {}).get("gpu_name") or env.get("device")
    if not isinstance(device, str):
        raise CompletenessError(f"{run_dir / 'environment.json'} names no device")
    return Run(rows, env)


def final_table(rows: Sequence[Mapping[str, Any]], records: Mapping[str, Mapping[str, Any]],
                path: Path) -> dict[tuple[str, str], Mapping[str, Any]]:
    """(id, condition) -> final row; exactly one per manifest item and condition."""
    table: dict[tuple[str, str], Mapping[str, Any]] = {}
    for row in rows:
        key = (row["id"], row["condition"])
        if key in table:
            raise CompletenessError(f"{path}: two rows for {key}")
        table[key] = row
    category_of = {uid: category for category, recs in records.items() for uid in recs}
    expected = {(uid, condition) for uid in category_of for condition in CONDITIONS}
    wrong = sorted(k for k in set(table) & expected if table[k]["category"] != category_of[k[0]])
    if set(table) != expected or wrong:
        missing, extra = sorted(expected - set(table)), sorted(set(table) - expected)
        raise CompletenessError(f"{path}: missing {missing[:2]} ({len(missing)}), unexpected {extra[:2]} "
                                f"({len(extra)}), wrong category {wrong[:2]}")
    return table


def check_outputs(table: Mapping[tuple[str, str], Mapping[str, Any]], runs: Mapping[str, Run], path: Path) -> None:
    """Every generation a final row names is in its pass's T2.jsonl, and the row's output is one of them."""
    for (uid, condition), row in table.items():
        produced = []
        for position, key in enumerate(row["prompt_hashes"]):
            t2 = runs[pass_of(position)].t2
            if key not in t2:
                raise CompletenessError(f"{path}: {uid} {condition} names {key}, absent from the "
                                        f"{pass_of(position)} T2.jsonl")
            produced.append(t2[key]["output"])
        if row["output"] not in produced:
            raise CompletenessError(f"{path}: the {condition} output of {uid} is none of its generations")


def check_decisions(report: Mapping[str, Any], table: Mapping[tuple[str, str], Mapping[str, Any]],
                    path: Path) -> dict[str, Mapping[str, Any]]:
    by_id = {d["id"]: d for d in report["items"]}
    for (uid, condition), row in table.items():
        if condition == "SHARP" and (uid not in by_id or by_id[uid]["escalate"] != row["escalated"]):
            raise CompletenessError(f"{path}: the gate decision of {uid} disagrees with the final file")
    return by_id


# --------------------------------------------------------------------------- one category


def outcomes(category: str, records: Mapping[str, Mapping[str, Any]],
             table: Mapping[tuple[str, str], Mapping[str, Any]]) -> Outcomes:
    hit, no_call = {}, {}
    for condition in CONDITIONS:
        pairs = [outcome(category, table[(uid, condition)]["output"], rec) for uid, rec in records.items()]
        hit[condition] = np.array([h for h, _ in pairs], dtype=bool)
        no_call[condition] = np.array([z for _, z in pairs], dtype=bool)
    correct = {c: ~hit[c] if category == "irrelevance" else hit[c] for c in CONDITIONS}
    sharp = [table[(uid, "SHARP")] for uid in records]
    return Outcomes(hit, no_call, correct, np.array([bool(r["escalated"]) for r in sharp], dtype=bool),
                    tuple(r["guard_accepts"] for r in sharp))


def asr_gap(out: Outcomes) -> dict[str, Any]:
    """ORACLE - A with its CI, and the share of it SHARP recovers (descriptive; None without a gap)."""
    successes = {c: int(out.hit[c].sum()) for c in CONDITIONS}
    gained, gap = successes["SHARP"] - successes["A"], successes["ORACLE"] - successes["A"]
    return {"oracle_minus_a": mean_with_ci(out.hit["ORACLE"].astype(np.int64) - out.hit["A"].astype(np.int64)),
            "sharp_minus_a_items": gained, "oracle_minus_a_items": gap,
            "recovered_share": gained / gap if gap > 0 else None}


def sharp_dev(frozen_doc: Mapping[str, Any], category: str, arm: str) -> dict[str, Any]:
    """SHARP's dev numbers of the frozen configuration this category applies (DEV_FROZEN_CONFIG.json)."""
    task = TASK_BY_CATEGORY[category]
    config = frozen_doc["frozen"][task][arm]["config"]
    entry = next((e for e in frozen_doc["dev_grid"][task][arm] if e["config"] == config), None)
    if entry is None:
        raise CompletenessError(f"DEV_FROZEN_CONFIG.json has no dev_grid entry for {task}/{arm} {config}")
    return {"task": task, "n": entry["n"], "escalation_rate": entry["escalation_rate"], "A": entry["A"],
            "B": entry["B"]}


def diagnostics(out: Outcomes, config: SharpConfig, dev: Mapping[str, Any],
                decisions: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    n, n_esc = len(out.escalated), int(out.escalated.sum())
    escalated = [d for d in decisions if d["escalate"]]
    return {
        "escalation": count_block(n_esc, n),
        "sharp_dev": dict(dev),
        "guard_rejections": count_block(sum(g is False for g in out.guard_accepts), n_esc) if config.m1_guard else None,
        "repairs": int((~out.correct["A"] & out.correct["SHARP"]).sum()),
        "harms": int((out.correct["A"] & ~out.correct["SHARP"]).sum()),
        "a_right_at_risk": count_block(int((out.escalated & out.correct["A"]).sum()), n_esc),
        "escalation_reasons": {kind: sum(any(r.startswith(f"{kind}:") for r in d["reasons"]) for d in escalated)
                               for kind in REASON_KINDS},
    }


def condition_cost(rows: Sequence[Mapping[str, Any]], runs: Mapping[str, Run]) -> dict[str, Any]:
    """Generations a condition consumes (A, ORACLE: one; SHARP: A, plus B when escalated) and their tokens."""
    generations = [runs[pass_of(i)].t2[key] for row in rows for i, key in enumerate(row["prompt_hashes"])]
    return {"calls": len(generations), "calls_per_item": len(generations) / len(rows),
            "prompt_tokens": sum(int(g["n_prompt_tok"]) for g in generations),
            "completion_tokens": sum(int(g["n_gen_tok"]) for g in generations)}


def category_block(category: str, out: Outcomes, config: SharpConfig, dev: Mapping[str, Any],
                   decisions: Sequence[Mapping[str, Any]], rows: Mapping[str, Sequence[Mapping[str, Any]]],
                   runs: Mapping[str, Run]) -> dict[str, Any]:
    block: dict[str, Any] = {
        "n": len(out.escalated),
        "metric": METRIC[category],
        "config": asdict(config),
        "conditions": {c: cell_summary(out.hit[c]) for c in CONDITIONS},
        "diagnostics": diagnostics(out, config, dev, decisions),
        "cost": {c: condition_cost(rows[c], runs) for c in CONDITIONS},
    }
    if category != "irrelevance":
        block["no_call"] = {c: count_block(int(out.no_call[c].sum()), len(out.no_call[c])) for c in CONDITIONS}
        block["asr_gap"] = asr_gap(out)
    return block


def run_block(run: Run) -> dict[str, Any]:
    rows = list(run.t2.values())
    return {
        "device": (run.env.get("preflight") or {}).get("gpu_name") or run.env.get("device"),
        "generations": len(rows),
        "prompt_tokens": sum(int(r["n_prompt_tok"]) for r in rows),
        "completion_tokens": sum(int(r["n_gen_tok"]) for r in rows),
        "hit_cap": sum(bool(r.get("hit_cap")) for r in rows),
        "wall_clock_sec_per_generation": {**summarize([float(r["sec"]) for r in rows]), "note": WALL_CLOCK_NOTE},
    }


# --------------------------------------------------------------------------- backbones and run


def score_arm(reader: Reader, arm: str, results: Path, run_template: str,
              records: Mapping[str, Mapping[str, Mapping[str, Any]]], frozen_path: Path,
              frozen_doc: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Outcomes]]:
    final_path = results / "final" / f"final_{arm}.jsonl"
    table = final_table(reader.jsonl(final_path), records, final_path)
    runs = {p: load_run(reader, Path(run_template.format(**{"pass": p, "arm": arm})), arm,
                        prompts_file(results, p, arm)) for p in PASSES}
    check_outputs(table, runs, final_path)
    decisions_path = results / "prompts" / "pass2" / f"decisions_{arm}.json"
    decisions = check_decisions(reader.json(decisions_path), table, decisions_path)
    blocks, arrays = {}, {}
    for category, recs in records.items():
        arrays[category] = outcomes(category, recs, table)
        rows = {c: [table[(uid, c)] for uid in recs] for c in CONDITIONS}
        blocks[category] = category_block(category, arrays[category], frozen_config(category, arm, frozen_path),
                                          sharp_dev(frozen_doc, category, arm), [decisions[uid] for uid in recs],
                                          rows, runs)
    return {"categories": blocks, "runs": {p: run_block(runs[p]) for p in PASSES}}, arrays


def hypotheses(arrays: Mapping[str, Mapping[str, Outcomes]]) -> dict[str, Any]:
    """H1-H3: SHARP - A per backbone; Holm over the three backbones of H1 only."""
    out = {}
    for name, category in HYPOTHESES.items():
        by_arm = {arm: {**paired_difference(arrays[arm][category].hit["SHARP"], arrays[arm][category].hit["A"]),
                        "prediction": PREDICTIONS[name][arm]} for arm in ARMS}
        if name == HOLM_FAMILY:
            for arm, p_holm in zip(ARMS, holm_adjust([by_arm[a]["p_mcnemar"] for a in ARMS]), strict=True):
                by_arm[arm] = {**by_arm[arm], "p_holm": p_holm, "holm_reject": bool(p_holm < HOLM_ALPHA)}
        out[name] = {"category": category, "metric": METRIC[category], "comparison": "SHARP - A",
                     "in_holm_family": name == HOLM_FAMILY, "by_arm": by_arm}
    return out


def deviation_headings(path: Path) -> dict[str, Any]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return {"file": path.name, "sha256": C.sha256_file(path),
            "headings": [line[3:].strip() for line in lines if line.startswith("## ")]}


def provenance(paths: Sequence[Path]) -> dict[str, Any]:
    code_dir = Path(__file__).resolve().parent
    return {"inputs_sha256": {str(p): C.sha256_file(p) for p in sorted(set(paths))},
            "code_sha256": {name: C.sha256_file(code_dir / name) for name in CODE_FILES if (code_dir / name).is_file()}}


def score_all(results: Path, run_template: str, frozen_path: Path = FROZEN_CONFIG,
              deviations_path: Path = DEVIATIONS) -> dict[str, Any]:
    reader, results = Reader(), Path(results)
    records = {c: {r["id"]: r for r in reader.json(records_path(c, results))} for c in C.CATEGORIES}
    frozen_doc = reader.json(frozen_path)
    deviations = deviation_headings(reader.path(deviations_path))
    arms, arrays = {}, {}
    for arm in ARMS:
        arms[arm], arrays[arm] = score_arm(reader, arm, results, run_template, records, frozen_path, frozen_doc)
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "prereg": "PREREG_SBL.md v1.1 secs 5-6",
        "data": {"arms": list(ARMS), "categories": list(C.CATEGORIES), "conditions": list(CONDITIONS),
                 "n": {c: len(records[c]) for c in C.CATEGORIES}, "metrics": METRIC,
                 "no_call": "nothing parses: bfcl_stage3._model_output(output) is None",
                 "bootstrap": {"draws": BOOT_DRAWS, "seed": BOOT_SEED, "ci_percentiles": list(CI_PERCENTILES)},
                 "holm_family": HOLM_FAMILY, "holm_alpha": HOLM_ALPHA},
        "hypotheses": hypotheses(arrays),
        "arms": arms,
        "deviations": deviations,
        "provenance": provenance(reader.paths),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m bfcl_live.score", description=__doc__.splitlines()[0])
    parser.add_argument("--results-dir", type=Path, default=C.RESULTS)
    parser.add_argument("--run-dir", default=DEFAULT_RUN_DIR, help="template with {pass} and {arm}")
    parser.add_argument("--frozen-config", type=Path, default=FROZEN_CONFIG)
    parser.add_argument("--deviations", type=Path, default=DEVIATIONS)
    parser.add_argument("--out", type=Path, default=None, help="default: <results-dir>/sbl_results.json")
    args = parser.parse_args(argv)
    try:
        results = score_all(args.results_dir, args.run_dir, args.frozen_config, args.deviations)
    except CompletenessError as error:
        print(f"INCOMPLETE: {error}", file=sys.stderr)
        return EXIT_INCOMPLETE
    out = args.out or Path(args.results_dir) / RESULTS_NAME
    C.atomic_write_bytes(out, (json.dumps(results, indent=2, allow_nan=False) + "\n").encode("utf-8"))
    for name, hyp in results["hypotheses"].items():
        diffs = " ".join(f"{arm}={block['diff']:+.4f}" for arm, block in hyp["by_arm"].items())
        print(f"[score] {name} ({hyp['category']}) SHARP - A: {diffs}")
    print(f"[score] wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
