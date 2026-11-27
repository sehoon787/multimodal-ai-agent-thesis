"""Scorer of the closed-loop (2-turn) experiment (PREREG_CL secs. 5-7).

Run from the experiment root:  python -m e2e.score_cl score [--arms ARM ...] [--run-dir TEMPLATE]
writes RESULTS_DIR/cl/cl_results.json from, per arm,
  RESULTS_DIR/cl/prompts_turn2_<arm>.jsonl   rows {prompt_hash, prompt, uid, cells, candidate_ids,
                                             requery_eligible}; one row serves every cell in `cells`
  <run dir>/T2.jsonl                         {prompt_hash, output, n_prompt_tok, n_gen_tok, ...}
  <run dir>/T2R.jsonl                        {prompt_hash, requery_prompt_hash, output, ...}
  RESULTS_DIR/manifest_R.jsonl               gold image = str(cocoid)
  RESULTS_DIR/cl/rankings_c3.jsonl           C3 rankings (randdir@norerank, exact), by text_sha256
  RESULTS_DIR/rankings.jsonl + cl/rankings_cl.jsonl   vanilla / pmc_primary rankings, by text_sha256
  <run dir>/environment.json                 preflight.gpu_name (cost device)
  RESULTS_DIR/cl/gate2_exclusions.json       {"all": [uids], "C4": [uids]} (DEVIATIONS_CL.md CL-D1, CL-D2)
Analysis item sets: primary cells, C1 and C2 = manifest minus "all"; C4 = minus "all" and "C4".
Excluded items are absent (never 0); their prompt rows, if any, are ignored and counted. Every
derived quantity and every bootstrap runs on the analysis's item set.
The run dir template defaults to GEN_DIR/cl/{arm}.

Cells are "<set>|<index>|<condition>[|<variant>]": R|Van|A, R|PMC|B, R|Van|A|C1, N|PMC|A, ...
The pool of a cell is its displayed `candidate_ids` (the frozen top-10, PREREG_CL gate 2), so the
pool term and the rank-1 baseline are read from the prompt row; an R item without a prompt row has
no executed turn-1 search_images call and scores 0 everywhere (it counts in every n).
Parsing: turn2.parse_turn2 with vab.parse_tool_call. The final action of a B cell is the T2R output
when the membership gate fired (requery_eligible and the T2 outcome is INVALID), else the T2 output.
Statistics: e2e.score_stats (paired bootstrap, exact McNemar, Holm), nothing re-implemented.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from statistics import fmean, median
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from e2e import agent, config, turn2
from e2e.score import ann_fidelity
from e2e.score_inputs import (
    CompletenessError,
    load_manifests,
    r_calls,
    load_arm,
    read_json,
    results_path,
    sha256_file,
    sha256_hex,
)
from e2e.score_stats import cell_summary, holm_adjust, interaction, mean_with_ci, paired_difference
from e2e.sharp_bridge import vab

SCHEMA_VERSION = 1
EXIT_INCOMPLETE = agent.EXIT_INCOMPLETE
CL_DIR = "cl"
RESULTS_NAME = "cl_results.json"
PROMPTS_NAME = "prompts_turn2_{arm}.jsonl"
EXCLUSIONS_NAME = "gate2_exclusions.json"
C3_RANKINGS_NAME, C3_META_NAME = "rankings_c3.jsonl", "c3_meta.json"
ENVIRONMENT_NAME = "environment.json"
C3_INDEX = "randdir@norerank"
C3_COMPARED = ("vanilla@norerank", "pmc_primary@norerank")
WALL_CLOCK_NOTE = "volatile, per device; single run"
T2_NAME, T2R_NAME = "T2.jsonl", "T2R.jsonl"
CODE_FILES = ("score_cl.py", "report_cl.py", "score_stats.py", "turn2.py", "config.py")
ACTIONS = ("SELECT", "NONE", "INVALID")
PRIMARY_CELLS = ("R|Van|A", "R|PMC|A", "R|Van|B", "R|PMC|B")
HOLM_ALPHA = 0.05
HOLM_FAMILY = ("H1_A", "H2_Van", "H4")
IDENTITY_TOLERANCE = 1e-12


def run_dir_default() -> str:
    return str(config.GEN_DIR / CL_DIR / "{arm}")


# --------------------------------------------------------------------------- reading


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise CompletenessError(f"{path} does not exist")
    return [
        json.loads(line) for line in path.read_bytes().decode("utf-8").split("\n") if line.strip()
    ]


def by_hash(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(path):
        if row["prompt_hash"] in rows:
            raise CompletenessError(f"{path} repeats prompt_hash {row['prompt_hash']}")
        rows[row["prompt_hash"]] = row
    return rows


def cell_parts(cell: str) -> tuple[str, str, str, str | None]:
    parts = cell.split("|")
    if len(parts) not in (3, 4):
        raise CompletenessError(f"malformed cell name {cell!r}")
    return parts[0], parts[1], parts[2], (parts[3] if len(parts) == 4 else None)


def index_cells(prompts: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Mapping[str, Any]]]:
    """cell -> uid -> prompt row."""
    cells: dict[str, dict[str, Mapping[str, Any]]] = {}
    for row in prompts:
        for cell in row["cells"]:
            cell_parts(cell)
            if row["uid"] in cells.setdefault(cell, {}):
                raise CompletenessError(f"two prompt rows for ({cell}, {row['uid']})")
            cells[cell][row["uid"]] = row
    return cells


# --------------------------------------------------------------------------- one item


@dataclass(frozen=True)
class Item:
    """The turn-2 result of one item in one cell."""

    action: str  # SELECT | NONE | INVALID | NO_TURN2
    image_id: str | None
    candidate_ids: tuple[str, ...]
    gated: bool  # B: the membership gate fired
    requery_action: str | None
    first_raw: str | None
    n_calls: int
    prompt_tok: int
    gen_tok: int


NO_TURN2 = Item("NO_TURN2", None, (), False, None, None, 0, 0, 0)


def evaluate_item(
    cell: str, row: Mapping[str, Any], t2: Mapping[str, Mapping[str, Any]], t2r: Mapping[str, Any]
) -> Item:
    ids = tuple(row["candidate_ids"])
    first = t2.get(row["prompt_hash"])
    if first is None:
        raise CompletenessError(f"no T2 output for prompt_hash {row['prompt_hash']} ({cell})")
    final = turn2.parse_turn2(first["output"], ids, vab.parse_tool_call)
    calls, p_tok, g_tok = 1, int(first["n_prompt_tok"]), int(first["n_gen_tok"])
    gated, requery_action = False, None
    if cell_parts(cell)[2] == "B" and row["requery_eligible"] and turn2.membership_gate(final):
        again = t2r.get(row["prompt_hash"])
        if again is None:
            raise CompletenessError(
                f"membership gate fired but no T2R output for prompt_hash {row['prompt_hash']}"
            )
        gated = True
        final = turn2.parse_turn2(again["output"], ids, vab.parse_tool_call)
        requery_action = final["action"]
        calls, p_tok, g_tok = 2, p_tok + int(again["n_prompt_tok"]), g_tok + int(again["n_gen_tok"])
    return Item(
        final["action"], final["image_id"], ids, gated, requery_action, first["output"],
        calls, p_tok, g_tok,
    )  # fmt: skip


def rate(count: int, n: int) -> float | None:
    return count / n if n else None


def count_block(count: int, n: int) -> dict[str, Any]:
    return {"n": n, "count": count, "rate": rate(count, n)}


# --------------------------------------------------------------------------- one cell


@dataclass(frozen=True)
class CellEval:
    cell: str
    items: tuple[Item, ...]
    gold: tuple[str, ...]  # aligned with items

    def arrays(self) -> dict[str, np.ndarray]:
        pairs = list(zip(self.items, self.gold))
        return {
            "pool": np.array([g in it.candidate_ids for it, g in pairs]),
            "select": np.array([it.action == "SELECT" and it.image_id == g for it, g in pairs]),
            "none": np.array([it.action == "NONE" for it, _ in pairs]),
            "e1": np.array([bool(it.candidate_ids) and it.candidate_ids[0] == g for it, g in pairs]),
        }


def requery_block(ev: CellEval, n_turn2: int) -> dict[str, Any]:
    fired = [(it, g) for it, g in zip(ev.items, ev.gold) if it.gated]
    return {
        "rate": count_block(len(fired), n_turn2),
        "outcomes": {
            "SELECT_gold": sum(it.action == "SELECT" and it.image_id == g for it, g in fired),
            "SELECT_other": sum(it.action == "SELECT" and it.image_id != g for it, g in fired),
            "NONE": sum(it.requery_action == "NONE" for it, _ in fired),
            "INVALID": sum(it.requery_action == "INVALID" for it, _ in fired),
        },
    }


def cell_metrics(ev: CellEval) -> dict[str, Any]:
    a = ev.arrays()
    pool, select, none = a["pool"], a["select"], a["none"]
    n = len(ev.items)
    n_turn2 = sum(it.action != "NO_TURN2" for it in ev.items)
    has_turn2 = np.array([it.action != "NO_TURN2" for it in ev.items])
    n_pool = int(pool.sum())
    conditional = rate(int(select.sum()), n_pool)
    product = None if conditional is None else float(pool.mean()) * conditional
    chosen = [it for it in ev.items if it.action == "SELECT"]
    block: dict[str, Any] = {
        "n": n,
        "n_turn2": n_turn2,
        "select_at_10": cell_summary(select),
        "pool_term": cell_summary(pool),
        "conditional_selection": count_block(int(select.sum()), n_pool),
        "select_identity": {
            "pool_x_conditional": product,
            "select_rate": float(select.mean()),
            "holds": abs((product or 0.0) - float(select.mean())) < IDENTITY_TOLERANCE,
        },
        "correct_decline": count_block(
            int((none & ~pool).sum()), int((~pool & has_turn2).sum())
        ),
        "false_decline": count_block(int((none & pool).sum()), n_pool),
        "invalid": count_block(sum(it.action == "INVALID" for it in ev.items), n_turn2),
        "position_1_share": count_block(
            sum(it.image_id == it.candidate_ids[0] for it in chosen), len(chosen)
        ),
    }
    parts = cell_parts(ev.cell)
    if parts[3] is None:
        block["e2e_at_1"] = cell_summary(a["e1"])
        block["llm_gain"] = mean_with_ci(select.astype(np.int64) - a["e1"].astype(np.int64))
    if parts[2] == "B":
        block["requery"] = requery_block(ev, n_turn2)
    return block


def n_cell_metrics(items: Sequence[Item]) -> dict[str, Any]:
    n = len(items)
    return {
        "n": n,
        **{a.lower(): count_block(sum(it.action == a for it in items), n) for a in ACTIONS},
    }


def cost_block(items: Sequence[Item], n: int) -> dict[str, Any]:
    calls = sum(it.n_calls for it in items)
    return {
        "calls": calls,
        "calls_per_item": calls / n,
        "prompt_tokens": sum(it.prompt_tok for it in items),
        "completion_tokens": sum(it.gen_tok for it in items),
    }


# --------------------------------------------------------------------------- hypotheses, controls


def hypotheses(evals: Mapping[str, CellEval]) -> dict[str, Any]:
    missing = [cell for cell in PRIMARY_CELLS if cell not in evals]
    if missing:
        raise CompletenessError(f"primary cells without prompt rows: {missing}")
    arr = {cell: evals[cell].arrays() for cell in PRIMARY_CELLS}
    van_a, pmc_a, van_b, pmc_b = (arr[cell]["select"] for cell in PRIMARY_CELLS)
    both = arr["R|Van|A"]["pool"] & arr["R|PMC|A"]["pool"]
    family = {
        "H1_A": paired_difference(pmc_a, van_a),
        "H2_Van": paired_difference(van_b, van_a),
        "H4": {
            **paired_difference(pmc_a[both], van_a[both]),
            "stratum": "gold in top-10 under both indexes",
        },
    }
    adjusted = holm_adjust([family[key]["p_mcnemar"] for key in HOLM_FAMILY])
    for key, p_holm in zip(HOLM_FAMILY, adjusted):
        family[key]["p_holm"] = p_holm
        family[key]["holm_reject"] = bool(p_holm < HOLM_ALPHA)
    gain = {
        cell: arr[cell]["select"].astype(np.int64) - arr[cell]["e1"].astype(np.int64)
        for cell in ("R|Van|A", "R|PMC|A")
    }
    return {
        "cells": {cell: cell_summary(arr[cell]["select"]) for cell in PRIMARY_CELLS},
        "holm_family": list(HOLM_FAMILY),
        "holm_alpha": HOLM_ALPHA,
        "comparisons": {
            **family,
            "H3": interaction(pmc_b, pmc_a, van_b, van_a),
            "H1_B": paired_difference(pmc_b, van_b),
            "H2_PMC": paired_difference(pmc_b, pmc_a),
            "combined": paired_difference(pmc_b, van_a),
            "llm_gain_diff": mean_with_ci(gain["R|PMC|A"] - gain["R|Van|A"]),
        },
    }


def controls(evals: Mapping[str, CellEval]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for variant in ("C1", "C2", "C4"):
        cells = {c: ev for c, ev in evals.items() if cell_parts(c)[3] == variant}
        if not cells:
            continue
        out[variant] = {"cells": {c: cell_metrics(ev) for c, ev in cells.items()}}
        van, pmc = f"R|Van|A|{variant}", f"R|PMC|A|{variant}"
        if variant != "C1" and van in cells and pmc in cells:
            out[variant]["pmc_minus_van"] = paired_difference(
                cells[pmc].arrays()["select"], cells[van].arrays()["select"]
            )
    return out


def integer_literal(item: Item) -> bool:
    """The output names select_image with an in-list id given as an integer literal or positionally."""
    call = vab.parse_tool_call(item.first_raw or "")
    if call is None or call["name"] != "select_image":
        return False
    args = call["args"]
    value = args.get("image_id", args.get(0))
    if value is None or isinstance(value, bool) or str(value).strip() not in item.candidate_ids:
        return False
    positional = 0 in args and "image_id" not in args
    return isinstance(value, int) or positional


def diagnostics(
    evals: Mapping[str, CellEval], n_items: Mapping[str, Sequence[Item]]
) -> dict[str, Any]:
    literal: dict[str, Any] = {}
    pooled_invalid = pooled_hits = 0
    for cell in ("R|Van|A", "R|PMC|A"):
        if cell in evals:
            invalid = [it for it in evals[cell].items if it.action == "INVALID"]
            hits = sum(integer_literal(it) for it in invalid)
            literal[cell] = count_block(hits, len(invalid))
            pooled_invalid, pooled_hits = pooled_invalid + len(invalid), pooled_hits + hits
    literal["pooled"] = count_block(pooled_hits, pooled_invalid)
    return {
        "a_invalid_integer_literal": literal,
        "n_set_none_share": {
            cell: count_block(sum(it.action == "NONE" for it in items), len(items))
            for cell, items in n_items.items()
        },
    }


# --------------------------------------------------------------------------- arm and run


def load_exclusions(path: Path) -> dict[str, Any]:
    raw = read_json(path)
    for key in ("all", "C4"):
        if not isinstance(raw.get(key), list):
            raise CompletenessError(f"{path}: `{key}` is not a list of uids")
    return {"all": list(raw["all"]), "C4": list(raw["C4"])}


@dataclass(frozen=True)
class C3Input:
    """Agent-A final query per uid (None: no executed call) and the ranking rows by text_sha256."""

    queries: Mapping[str, str | None]
    c3_rows: Mapping[str, Mapping[str, Any]]
    base_rows: Mapping[str, Mapping[str, Any]]


def load_rank_rows(*paths: Path) -> dict[str, Mapping[str, Any]]:
    rows: dict[str, Mapping[str, Any]] = {}
    for path in paths:
        for row in read_jsonl(path):
            rows[row["text_sha256"]] = row
    return rows


def c3_block(
    cocoids: Mapping[str, int], c3: C3Input
) -> dict[str, Any]:
    """E2E@1, E2E@10 and ANN fidelity of the random-direction index beside vanilla / pmc_primary,
    on the agent-A final queries; an item without an executed call scores 0 and has no fidelity."""
    uids = list(cocoids)
    executed = [u for u in uids if c3.queries.get(u)]
    sources = {C3_INDEX: c3.c3_rows, **{key: c3.base_rows for key in C3_COMPARED}}
    out: dict[str, Any] = {}
    for key, rows in sources.items():
        found: dict[str, Mapping[str, Any]] = {}
        for uid in executed:
            row = rows.get(sha256_hex(c3.queries[uid]))
            if row is None or key not in row or "exact" not in row:
                raise CompletenessError(f"C3: no `{key}` ranking for the query of {uid}")
            found[uid] = row
        ranks = {u: found[u][key] for u in executed}

        def hit(k: int) -> np.ndarray:
            return np.array([u in ranks and cocoids[u] in ranks[u][:k] for u in uids])

        fid = [ann_fidelity(ranks[u], found[u]["exact"]) for u in executed]
        out[key] = {
            "e2e_at_1": cell_summary(hit(1)),
            "e2e_at_10": cell_summary(hit(10)),
            "ann_fidelity": fmean(fid) if fid else None,
        }
    return {"n_items": len(uids), "n_executed": len(executed), "indexes": out}


def run_cost(t2: Mapping[str, Any], t2r: Mapping[str, Any], device: str | None) -> dict[str, Any]:
    secs = [float(r["sec"]) for r in (*t2.values(), *t2r.values())]
    return {
        "device": device,
        "wall_clock_sec_per_call": {
            "n": len(secs),
            "mean": fmean(secs) if secs else None,
            "median": median(secs) if secs else None,
            "note": WALL_CLOCK_NOTE,
        },
        "hit_cap": {
            "T2": sum(bool(r.get("hit_cap")) for r in t2.values()),
            "T2R": sum(bool(r.get("hit_cap")) for r in t2r.values()),
        },
    }


def read_device(run_dir: Path) -> str:
    path = run_dir / ENVIRONMENT_NAME
    env = read_json(path)
    gpu = env.get("preflight", {}).get("gpu_name")
    if not isinstance(gpu, str):
        raise CompletenessError(f"{path} lacks preflight.gpu_name")
    return gpu


def score_arm(
    manifest_r: Sequence[Mapping[str, Any]],
    prompts_path: Path,
    run_dir: Path,
    exclusions: Mapping[str, Sequence[str]],
    c3: C3Input | None = None,
    device: str | None = None,
) -> dict[str, Any]:
    t2 = by_hash(run_dir / T2_NAME)
    t2r = by_hash(run_dir / T2R_NAME) if (run_dir / T2R_NAME).is_file() else {}
    cells = index_cells(read_jsonl(prompts_path))
    full = {item["uid"]: str(item["cocoid"]) for item in manifest_r}
    drop_all, drop_c4 = set(exclusions["all"]), set(exclusions["C4"])
    unlisted = sorted((drop_all | drop_c4) - set(full))
    if unlisted:
        raise CompletenessError(f"exclusion uids not in manifest_R: {unlisted[:3]}")
    gold_main = {u: g for u, g in full.items() if u not in drop_all}
    gold_c4 = {u: g for u, g in gold_main.items() if u not in drop_c4}
    evals: dict[str, CellEval] = {}
    n_items: dict[str, list[Item]] = {}
    ignored: dict[str, int] = {}
    for cell, rows in sorted(cells.items()):
        if cell_parts(cell)[0] == "N":
            n_items[cell] = [evaluate_item(cell, rows[uid], t2, t2r) for uid in sorted(rows)]
            continue
        unknown = sorted(set(rows) - set(full))
        if unknown:
            raise CompletenessError(f"{cell}: uids not in manifest_R (e.g. {unknown[:3]})")
        gold = gold_c4 if cell_parts(cell)[3] == "C4" else gold_main
        skipped = len(set(rows) - set(gold))
        if skipped:
            ignored[cell] = skipped
        items = tuple(
            evaluate_item(cell, rows[uid], t2, t2r) if uid in rows else NO_TURN2 for uid in gold
        )
        evals[cell] = CellEval(cell, items, tuple(gold.values()))
    return {
        "n_items": {"primary_C1_C2": len(gold_main), "C4": len(gold_c4)},
        "excluded_rows_ignored": ignored,
        "cells": {
            **{cell: cell_metrics(ev) for cell, ev in evals.items()},
            **{cell: n_cell_metrics(items) for cell, items in n_items.items()},
        },
        "hypotheses": hypotheses(evals),
        "controls": {
            **controls(evals),
            **({"C3": c3_block({u: int(g) for u, g in gold_main.items()}, c3)} if c3 else {}),
        },
        "diagnostics": diagnostics(evals, n_items),
        "cost_run": run_cost(t2, t2r, device),
        "cost": {
            **{cell: cost_block(ev.items, len(ev.items)) for cell, ev in evals.items()},
            **{cell: cost_block(items, len(items)) for cell, items in n_items.items()},
        },
    }


def provenance(paths: Sequence[Path], exclusions: Mapping[str, Any] | None = None) -> dict[str, Any]:
    code_dir = Path(__file__).resolve().parent
    return {
        "gate2_exclusions": exclusions,
        "inputs_sha256": {str(p): sha256_file(p) for p in sorted(paths) if p.is_file()},
        "code_sha256": {
            name: sha256_file(code_dir / name)
            for name in CODE_FILES
            if (code_dir / name).is_file()
        },
    }


def score_all(arms: Sequence[str], run_dir_template: str) -> dict[str, Any]:
    arms = list(dict.fromkeys(arms))
    manifests = load_manifests()
    manifest = manifests.r
    exclusions_path = results_path(f"{CL_DIR}/{EXCLUSIONS_NAME}")
    exclusions = load_exclusions(exclusions_path)
    c3_path = results_path(f"{CL_DIR}/{C3_RANKINGS_NAME}")
    base_paths = [results_path("rankings.jsonl"), results_path(f"{CL_DIR}/rankings_cl.jsonl")]
    c3_rows, base_rows = load_rank_rows(c3_path), load_rank_rows(*base_paths)
    results: dict[str, Any] = {}
    paths = [
        results_path("manifest_R.jsonl"),
        exclusions_path,
        c3_path,
        results_path(f"{CL_DIR}/{C3_META_NAME}"),
        *base_paths,
    ]
    for arm in arms:
        prompts_path = results_path(f"{CL_DIR}/{PROMPTS_NAME.format(arm=arm)}")
        run_dir = Path(run_dir_template.format(arm=arm))
        calls = r_calls(load_arm(arm, manifests), manifest)["A"]
        queries = {
            item["uid"]: (call.query if call.executed else None)
            for item, call in zip(manifest, calls)
        }
        results[arm] = score_arm(
            manifest, prompts_path, run_dir, exclusions,
            C3Input(queries, c3_rows, base_rows), read_device(run_dir),
        )  # fmt: skip
        paths += [prompts_path, run_dir / T2_NAME, run_dir / T2R_NAME, run_dir / ENVIRONMENT_NAME]
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data": {"arms": arms, "primary_metric": "Select@10", "n_R": len(manifest)},
        "arms": results,
        "provenance": provenance(
            paths, {**exclusions, "sha256": sha256_file(exclusions_path)}
        ),
    }


def run_score(arms: Sequence[str], run_dir_template: str) -> int:
    results = score_all(arms, run_dir_template)
    out = results_path(f"{CL_DIR}/{RESULTS_NAME}")
    agent.write_text_atomic(out, json.dumps(results, indent=2, allow_nan=False) + "\n")
    for arm, block in results["arms"].items():
        rates = " ".join(f"{c}={v['rate']:.4f}" for c, v in block["hypotheses"]["cells"].items())
        print(f"[{arm}] Select@10 {rates}", flush=True)
    print(f"wrote {out}", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m e2e.score_cl", description=__doc__.split("\n")[0]
    )
    command = parser.add_subparsers(dest="command", required=True).add_parser(
        "score", help="write cl_results.json"
    )
    command.add_argument(
        "--arms", nargs="+", choices=sorted(config.BACKBONES), default=sorted(config.BACKBONES)
    )
    command.add_argument(
        "--run-dir",
        default=run_dir_default(),
        help="directory template with {arm} holding T2.jsonl and T2R.jsonl",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return run_score(args.arms, args.run_dir)
    except CompletenessError as error:
        print(f"INCOMPLETE: {error}", file=sys.stderr)
        return EXIT_INCOMPLETE


if __name__ == "__main__":
    raise SystemExit(main())
