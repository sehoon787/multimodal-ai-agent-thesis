"""Materialize every unique turn-2 prompt of the closed-loop experiment (PREREG_CL sec. 1-8).

    python -m e2e.turn2_prompts build --arm {qwen35_08b,llama3b,qwen35_9b}

writes results/cl/prompts_turn2_<arm>.jsonl (one row per item and distinct prompt, the cells that
share it listed together), merges the arm into results/cl/prompt_counts.json and writes the
automated gates results/cl/gate_prompts_<arm>.json. No model is run and no existing result file is
modified; rankings the frozen results/rankings.jsonl lacks go to results/cl/rankings_cl.jsonl.

Cell labels: "<R|N>|<Van|PMC>|<A|B>" with an optional variant suffix C1 (shuffled order), C2 (oracle
pool) or C4 (human-caption descriptions, llama3b only). B cells exist for R only.

The top half of this module is pure (numpy + e2e.turn2) so tests/common can exercise it. SHARP is
imported only inside `collect_items` / `build_arm`; the retrieval stack (PMC) runs in a
subprocess (`python -m e2e.retrieval rank`), because one process cannot hold both thesis repos.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from e2e import config, turn2

INDEX_LABELS = {"Van": "vanilla@norerank", "PMC": "pmc_primary@norerank"}
CONDITIONS = ("A", "B")
N_DESCRIPTIONS = 5000
C4_ARMS = ("llama3b",)
B_CONFIG = {"qwen35_08b": "PRIMARY", "llama3b": "PRIMARY", "qwen35_9b": "PRIMARY"}  # per-arm PRIMARY (config.PRIMARY_BY_ARM); ADDENDUM_9B.md
ROW_KEYS = ("prompt_hash", "prompt", "uid", "cells", "candidate_ids", "requery_eligible")
LEAK_EXAMPLES = 10
EXCLUSIONS_NAME = "gate2_exclusions.json"
EXCLUSION_BASIS = "PREREG_CL.md sec. 8 gate 2(b); DEVIATIONS_CL.md CL-D1, CL-D2"
EXCLUSION_RULES = {
    "all": "R item whose gold-image description equals or contains its spoken caption under vab.norm.",
    "C4": "R item for which the C4 rule yields, for any of the 5,000 images, a description that "
    "equals or contains its spoken caption under vab.norm.",
}
JST = timezone(timedelta(hours=9))
RANK_POLL_NOTE = "ranking the missing query texts (python -m e2e.retrieval rank)"

# An item: {"uid", "set": "R"|"N", "request": str, "queries": {"A": str|None, "B": str|None},
#           "gold": None | {"cocoid": int, "sentid": int, "caption": str}, "position": int}
Item = Mapping[str, Any]
Top10 = Callable[[str, str], list[str]]  # (query text, "Van"|"PMC") -> 10 image ids as str


def cl_dir() -> Path:
    return config.RESULTS_DIR / "cl"


def prompt_hash(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]


def label(item_set: str, index: str, condition: str, variant: str | None = None) -> str:
    return "|".join(p for p in (item_set, index, condition, variant) if p)


# --------------------------------------------------------------------------- pure core


def top10_from_row(row: Mapping[str, Any], index: str) -> list[str]:
    """The first 10 cocoids of a rankings row for `index` ("Van"/"PMC") as decimal strings."""
    return [str(cocoid) for cocoid in row[INDEX_LABELS[index]][: turn2.K]]


def cell_entries(
    item: Item,
    top10: Top10,
    describe: Callable[[str], str],
    *,
    perm: Sequence[int] | None,
    oracle_position: int | None,
    human: Callable[[str, int | None], str] | None,
) -> list[tuple[str, list[dict[str, str]]]]:
    """(cell label, displayed candidates) of every turn-2 prompt one item needs."""
    entries: list[tuple[str, list[dict[str, str]]]] = []
    item_set, queries, gold = item["set"], item["queries"], item["gold"]
    for condition in CONDITIONS:
        query = queries.get(condition)
        if query is None:
            continue
        for index in INDEX_LABELS:
            ids = top10(query, index)
            base = [{"image_id": i, "description": describe(i)} for i in ids]
            entries.append((label(item_set, index, condition), base))
            if condition != "A" or item_set != "R":
                continue
            entries.append((label(item_set, index, condition, "C1"), turn2.apply_permutation(base, perm)))
            gold_entry = {"image_id": str(gold["cocoid"]), "description": describe(str(gold["cocoid"]))}
            entries.append(
                (label(item_set, index, condition, "C2"),
                 turn2.oracle_pool(base, gold_entry, oracle_position))
            )
            if human is not None:
                human_pool = [
                    {
                        "image_id": i,
                        "description": human(i, gold["sentid"] if i == str(gold["cocoid"]) else None),
                    }
                    for i in ids
                ]
                entries.append((label(item_set, index, condition, "C4"), human_pool))
    return entries


def item_rows(item: Item, entries: Sequence[tuple[str, list[dict[str, str]]]], system_text: str) -> list[dict[str, Any]]:
    """Rows of one item: entries with an identical prompt are merged, their cells listed together."""
    merged: dict[str, dict[str, Any]] = {}
    for cell, candidates in entries:
        condition = cell.split("|")[2]
        prompt = turn2.build_turn2_prompt(
            item["request"], "search_images", item["queries"][condition], candidates,
            system_text=system_text,
        )
        row = merged.setdefault(
            prompt,
            {
                "prompt_hash": prompt_hash(prompt),
                "prompt": prompt,
                "uid": item["uid"],
                "cells": [],
                "candidate_ids": [c["image_id"] for c in candidates],
                "requery_eligible": False,
            },
        )
        row["cells"].append(cell)
        row["requery_eligible"] = row["requery_eligible"] or cell.split("|")[2] == "B"
    return list(merged.values())


def count_prompts(rows: Sequence[Mapping[str, Any]], items: Sequence[Item]) -> dict[str, Any]:
    """Per-cell item and unique-prompt counts, row totals and the no-turn-2 item counts."""
    items_per_cell: dict[str, set[str]] = defaultdict(set)
    prompts_per_cell: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        for cell in row["cells"]:
            items_per_cell[cell].add(row["uid"])
            prompts_per_cell[cell].add(row["prompt"])
    r_items = [item for item in items if item["set"] == "R"]
    return {
        "cells": {
            cell: {"items": len(items_per_cell[cell]), "unique_prompts": len(prompts_per_cell[cell])}
            for cell in sorted(items_per_cell)
        },
        "rows": len(rows),
        "unique_prompts": len({row["prompt"] for row in rows}),
        "requery_eligible_rows": sum(row["requery_eligible"] for row in rows),
        "R_items": len(r_items),
        "R_items_no_executed_call": {
            condition: sum(item["queries"].get(condition) is None for item in r_items)
            for condition in CONDITIONS
        },
        "N_items_with_turn2": sum(item["set"] == "N" for item in items),
    }


def expected_ids(
    cell: str, item: Item, top10: Top10, perm: Sequence[int] | None, oracle_position: int | None
) -> list[str]:
    """Gate (a): the id list a cell must show, recomputed from the frozen top-10 alone."""
    parts = cell.split("|")
    ids = top10(item["queries"][parts[2]], parts[1])
    variant = parts[3] if len(parts) > 3 else None
    if variant == "C1":
        return [ids[i] for i in perm]
    if variant == "C2":
        gold_id = str(item["gold"]["cocoid"])
        if gold_id in ids:
            return ids
        return [gold_id if i == oracle_position else v for i, v in enumerate(ids)]
    return ids


def tool_output(prompt: str) -> list[dict[str, str]]:
    """The parsed JSON of the prompt's `Tool output:` line."""
    line = next(l for l in prompt.split("\n") if l.startswith("Tool output: "))
    return json.loads(line[len("Tool output: "):])


def check_gates(
    rows: Sequence[Mapping[str, Any]],
    items: Mapping[str, Item],
    top10: Top10,
    norm: Callable[[str], str],
    perms: Mapping[str, Sequence[int]],
    positions: Mapping[str, int],
) -> dict[str, Any]:
    """PREREG_CL sec. 8 gate 2: (a) every candidate list is the frozen top-10 of its cell or its
    declared variant; (b) no candidate description equals or contains the spoken gold caption
    (under `norm`). The request line carries the transcript by design and is not checked."""
    list_violations: list[dict[str, Any]] = []
    leaks: list[dict[str, Any]] = []
    n_lists = n_descriptions = 0
    for row in rows:
        item = items[row["uid"]]
        shown = tool_output(row["prompt"])
        shown_ids = [c["image_id"] for c in shown]
        if shown_ids != row["candidate_ids"]:
            list_violations.append({"uid": row["uid"], "cells": row["cells"], "why": "tool output != candidate_ids"})
        for cell in row["cells"]:
            n_lists += 1
            want = expected_ids(cell, item, top10, perms.get(row["uid"]), positions.get(row["uid"]))
            if shown_ids != want:
                list_violations.append({"uid": row["uid"], "cell": cell, "why": "ids differ from frozen top-10 / variant"})
        if item["gold"] is None:
            continue
        spoken = norm(item["gold"]["caption"])
        for candidate in shown:
            n_descriptions += 1
            described = norm(candidate["description"])
            if described == spoken or (spoken and spoken in described):
                leaks.append({"uid": row["uid"], "image_id": candidate["image_id"]})
    return {
        "pass": not list_violations and not leaks,
        "a_candidate_lists": {
            "checked": n_lists,
            "violations": len(list_violations),
            "examples": list_violations[:LEAK_EXAMPLES],
        },
        "b_description_leak": {
            "checked": n_descriptions,
            "violations": len(leaks),
            "examples": leaks[:LEAK_EXAMPLES],
        },
    }


def _matches(spoken: str, described: str) -> bool:
    return bool(spoken) and (described == spoken or spoken in described)


def scan_exclusions(
    r_items: Sequence[Item],
    descriptions: Mapping[str, str],
    human: Callable[[str, int | None], str],
    norm: Callable[[str], str],
) -> dict[str, Any]:
    """CL-D1 / CL-D2: item-level, arm-independent exclusions computed from the data. The C4 scan
    calls `human` exactly as the builder does (the item's sentid excluded for its gold image only)."""
    image_ids = sorted(descriptions)
    described = {i: norm(descriptions[i]) for i in image_ids}
    human_plain = {i: norm(human(i, None)) for i in image_ids}
    gold_hits: list[dict[str, str]] = []
    nongold_hits: list[dict[str, str]] = []
    c4_pairs: list[dict[str, Any]] = []
    for item in r_items:
        uid, gold_id = item["uid"], str(item["gold"]["cocoid"])
        spoken = norm(item["gold"]["caption"])
        for image_id in image_ids:
            is_gold = image_id == gold_id
            if _matches(spoken, described[image_id]):
                (gold_hits if is_gold else nongold_hits).append({"uid": uid, "image_id": image_id})
            text = norm(human(image_id, item["gold"]["sentid"])) if is_gold else human_plain[image_id]
            if _matches(spoken, text):
                c4_pairs.append({"uid": uid, "image_id": image_id, "gold": is_gold})
    return {
        "all": sorted({h["uid"] for h in gold_hits}),
        "C4": sorted({p["uid"] for p in c4_pairs}),
        "scan": {
            "n_items": len(r_items),
            "n_images": len(image_ids),
            "gold_description_hits": gold_hits,
            "nongold_description_hits": nongold_hits,
            "c4_pairs": c4_pairs,
        },
    }


class ExclusionMismatchError(RuntimeError):
    """The recomputed exclusions differ from the write-once gate2_exclusions.json."""


def ensure_exclusions(path: Path, computed: Mapping[str, Any]) -> dict[str, Any]:
    """Write `path` once; when it exists require the recomputed all/C4/scan to equal it."""
    if path.is_file():
        stored = json.loads(path.read_text(encoding="utf-8"))
        for key in ("all", "C4", "scan"):
            if stored.get(key) != computed[key]:
                raise ExclusionMismatchError(
                    f"{path} differs from the recomputed exclusions in `{key}`; it is write-once "
                    "and is never rewritten: investigate the data change"
                )
        return stored
    record = {
        "schema": 1,
        "decided": datetime.now(JST).isoformat(timespec="seconds"),
        "basis": EXCLUSION_BASIS,
        "rules": EXCLUSION_RULES,
        "all": computed["all"],
        "C4": computed["C4"],
        "scan": computed["scan"],
    }
    write_text_atomic(path, json.dumps(record, indent=2, ensure_ascii=False) + "\n")
    return record


def apply_exclusions(
    rows: Sequence[Mapping[str, Any]], excluded_all: Sequence[str], excluded_c4: Sequence[str]
) -> tuple[list[dict[str, Any]], int, int]:
    """(kept rows, rows dropped, cells dropped): every row of an `all` uid goes; a `C4` uid loses
    its C4 cells and the row when none is left."""
    drop_all, drop_c4 = set(excluded_all), set(excluded_c4)
    kept: list[dict[str, Any]] = []
    rows_dropped = cells_dropped = 0
    for row in rows:
        if row["uid"] in drop_all:
            rows_dropped, cells_dropped = rows_dropped + 1, cells_dropped + len(row["cells"])
            continue
        cells = [c for c in row["cells"] if not (row["uid"] in drop_c4 and c.endswith("|C4"))]
        cells_dropped += len(row["cells"]) - len(cells)
        if not cells:
            rows_dropped += 1
            continue
        kept.append({**row, "cells": cells})
    return kept, rows_dropped, cells_dropped


def write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".tmp")
    partial.write_text(text, encoding="utf-8")
    os.replace(partial, path)


def dump_rows(rows: Sequence[Mapping[str, Any]]) -> str:
    return "".join(json.dumps({k: row[k] for k in ROW_KEYS}, ensure_ascii=False) + "\n" for row in rows)


def merge_counts(path: Path, arm: str, counts: Mapping[str, Any]) -> dict[str, Any]:
    """prompt_counts.json is {arm: counts}; this arm's entry is replaced, the others are kept."""
    existing = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    merged = {**existing, arm: counts}
    write_text_atomic(path, json.dumps(merged, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
    return merged


# --------------------------------------------------------------------------- inputs (I/O)


def ready_state() -> tuple[bool, str]:
    """The run condition: 5,000 descriptions and a passing caption determinism gate."""
    descriptions = cl_dir() / "descriptions.jsonl"
    n = sum(1 for line in descriptions.read_text(encoding="utf-8").splitlines() if line.strip()) if descriptions.is_file() else 0
    gate = cl_dir() / "gate_caption_determinism.json"
    passed = gate.is_file() and json.loads(gate.read_text(encoding="utf-8")).get("pass") is True
    return n == N_DESCRIPTIONS and passed, f"descriptions rows {n}/{N_DESCRIPTIONS}, determinism gate pass={passed}"


def load_descriptions() -> dict[str, str]:
    rows = [json.loads(l) for l in (cl_dir() / "descriptions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    mapping = {str(r["cocoid"]): r["description"] for r in rows}
    if len(mapping) != len(rows):
        raise ValueError("descriptions.jsonl repeats a cocoid")
    return mapping


def load_karpathy_sentences() -> dict[str, list[dict[str, Any]]]:
    images = json.loads(Path(config.KARPATHY_JSON).read_text(encoding="utf-8"))["images"]
    return {str(im["cocoid"]): im["sentences"] for im in images}


def collect_items(arm: str) -> tuple[list[dict[str, Any]], str]:
    """Items with their final executed turn-1 queries (SHARP; reuses the scorer's call logic) and
    the system text. R: A = config A, B = the arm's primary config. N: false search_images calls
    of config A only."""
    from e2e import agent, score_inputs  # noqa: PLC0415  (pulls SHARP)
    from e2e.sharp_bridge import vab  # noqa: PLC0415

    manifests = score_inputs.load_manifests()
    data = score_inputs.load_arm(arm, manifests)
    calls = score_inputs.r_calls(data, manifests.r)
    items: list[dict[str, Any]] = []
    for position, item in enumerate(manifests.r):
        transcripts = agent.transcripts_for("R", item)
        request = transcripts[0]
        if f"User query: {request}\n" not in agent.prompt_a(item["uid"], request):
            raise RuntimeError(f"{item['uid']}: request text is not the turn-1 'User query' text")
        a_call, b_call = calls["A"][position], calls[B_CONFIG[arm]][position]
        items.append(
            {
                "uid": item["uid"],
                "set": "R",
                "request": request,
                "queries": {
                    "A": a_call.query if a_call.executed else None,
                    "B": b_call.query if b_call.executed else None,
                },
                "gold": {"cocoid": item["cocoid"], "sentid": item["sentid"], "caption": item["gold_caption"]},
                "position": position,
            }
        )
    for item in manifests.n:
        a_call = score_inputs.resolve_call(data.gen["A_N"][item["uid"]]["output"])
        if a_call.executed:
            request = agent.transcripts_for("N", item)[0]
            items.append(
                {"uid": item["uid"], "set": "N", "request": request,
                 "queries": {"A": a_call.query, "B": None}, "gold": None, "position": -1}
            )
    return items, vab.BFCL_SYSTEM_PROMPT


def load_ranking_rows(*paths: Path) -> dict[str, Mapping[str, Any]]:
    """Rankings rows by text_sha256 from the frozen file and the CL file (when it exists)."""
    from e2e import score_inputs  # noqa: PLC0415

    rows: dict[str, Mapping[str, Any]] = {}
    for path in paths:
        if path.is_file():
            rows.update(score_inputs.load_rankings(path).rows)
    return rows


def rank_missing(texts: Sequence[str], rankings_cl: Path) -> None:
    """Rank `texts` with the existing retrieval code in a PMC subprocess, into `rankings_cl`."""
    in_path = cl_dir() / "queries_to_rank_cl.jsonl"
    write_text_atomic(in_path, "".join(json.dumps({"text": t}, ensure_ascii=False) + "\n" for t in texts))
    print(RANK_POLL_NOTE, flush=True)
    subprocess.run(
        [sys.executable, "-m", "e2e.retrieval", "rank", "--in", str(in_path), "--out", str(rankings_cl)],
        check=True,
        cwd=Path(__file__).resolve().parents[1],
    )


def build_arm(arm: str) -> dict[str, Any]:
    from e2e.score_inputs import sha256_hex  # noqa: PLC0415
    from e2e.sharp_bridge import vab  # noqa: PLC0415

    ok, state = ready_state()
    if not ok:
        raise RuntimeError(f"not ready: {state}")
    items, system_text = collect_items(arm)
    frozen, rankings_cl = config.RESULTS_DIR / "rankings.jsonl", cl_dir() / "rankings_cl.jsonl"
    rows_by_hash = load_ranking_rows(frozen, rankings_cl)
    texts = list(dict.fromkeys(q for item in items for q in item["queries"].values() if q))
    missing = [t for t in texts if sha256_hex(t) not in rows_by_hash]
    if missing:
        rank_missing(missing, rankings_cl)
        rows_by_hash = load_ranking_rows(frozen, rankings_cl)
    still = [t for t in texts if sha256_hex(t) not in rows_by_hash]
    if still:
        raise RuntimeError(f"{len(still)} queries still without a ranking (e.g. {still[:3]})")

    def top10(query: str, index: str) -> list[str]:
        return top10_from_row(rows_by_hash[sha256_hex(query)], index)

    descriptions = load_descriptions()
    sentences = load_karpathy_sentences()

    def human_caption(cocoid: str, exclude: int | None) -> str:
        return turn2.human_caption_description(sentences[cocoid], exclude)

    human = human_caption if arm in C4_ARMS else None
    r_items = [i for i in items if i["set"] == "R"]
    perm_list = turn2.shuffle_permutations(len(r_items))
    position_list = turn2.oracle_positions(len(r_items))
    perms = {i["uid"]: perm_list[i["position"]] for i in r_items}
    positions = {i["uid"]: position_list[i["position"]] for i in r_items}
    out_rows: list[dict[str, Any]] = []
    for item in items:
        entries = cell_entries(
            item, top10, descriptions.__getitem__,
            perm=perms.get(item["uid"]), oracle_position=positions.get(item["uid"]), human=human,
        )
        out_rows.extend(item_rows(item, entries, system_text))
    exclusions_path = cl_dir() / EXCLUSIONS_NAME
    exclusions = ensure_exclusions(
        exclusions_path, scan_exclusions(r_items, descriptions, human_caption, vab.norm)
    )
    out_rows, rows_dropped, cells_dropped = apply_exclusions(out_rows, exclusions["all"], exclusions["C4"])
    kept_items = [i for i in items if i["uid"] not in set(exclusions["all"])]
    prompts_path = cl_dir() / f"prompts_turn2_{arm}.jsonl"
    write_text_atomic(prompts_path, dump_rows(out_rows))
    counts = {
        **count_prompts(out_rows, kept_items),
        "n_new_rankings": len(missing),
        "excluded": {"all": len(exclusions["all"]), "C4": len(exclusions["C4"])},
    }
    merge_counts(cl_dir() / "prompt_counts.json", arm, counts)
    gate = check_gates(out_rows, {i["uid"]: i for i in items}, top10, vab.norm, perms, positions)
    gate = {
        "arm": arm,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        **gate,
        "prompts_sha256": hashlib.sha256(prompts_path.read_bytes()).hexdigest(),
        "exclusions": {
            "file": f"results/cl/{EXCLUSIONS_NAME}",
            "sha256": hashlib.sha256(exclusions_path.read_bytes()).hexdigest(),
            "items_all": exclusions["all"],
            "items_C4": exclusions["C4"],
            "rows_dropped": rows_dropped,
            "cells_dropped": cells_dropped,
        },
    }
    write_text_atomic(cl_dir() / f"gate_prompts_{arm}.json", json.dumps(gate, indent=2, ensure_ascii=False) + "\n")
    return {"counts": counts, "gate": gate}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m e2e.turn2_prompts", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="write the turn-2 prompts of one arm")
    build.add_argument("--arm", choices=sorted(B_CONFIG), required=True)
    args = parser.parse_args(argv)
    try:
        result = build_arm(args.arm)
    except ExclusionMismatchError as error:
        print(f"ERROR {error}", file=sys.stderr)
        return 3
    print(json.dumps({"pass": result["gate"]["pass"], **{k: result["counts"][k] for k in ("rows", "unique_prompts", "n_new_rankings")}}))
    return 0 if result["gate"]["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
