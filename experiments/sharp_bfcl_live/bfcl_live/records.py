"""BFCL v3 live items -> SHARP BFCL records (PREREG_SBL sec. 4).

A record is built the way SHARP's vab.prepare_bfcl builds one from a BFCL_v3_audio parquet row:

  {"id": the item id,
   "query": the final user message (the parquet's question text),
   "functions": the item's BFCL function list exactly as given, or [] (no type rewriting),
   "expected_tool_call": the possible answer's ground_truth, or [] (live_irrelevance has none),
   "path": the item's wav, relative to the data root (prepare_bfcl: relative to SHARP's repo)}

and a records file is sorted by id, like prepare_bfcl's gold file. Gold isolation (sec. 4):
every SHARP function that runs before scoring receives gold_free(record).

  python -m bfcl_live.records build   -> results/records_<category>.json for the manifest items
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from . import common as C
from .data_card import DATA, final_user, load

#: What only the scorer may read: the gold call, and the source text (the ASR reference; the
#: oracle passes it to the prompt builder explicitly, exactly as condition A passes the 1-best).
GOLD_FIELDS = ("expected_tool_call", "query")
SINGLE_CALL_CATEGORIES = ("simple", "multiple")  # PREREG rule (e)


def build_record(item: Mapping[str, Any], answer: Mapping[str, Any] | None, category: str) -> dict[str, Any]:
    """One SHARP BFCL record; `answer` is the item's possible_answer row (None: no gold call)."""
    item_id = C.safe_id(str(item["id"]))
    return {
        "id": item_id,
        "query": final_user(item),
        "functions": item.get("function") or [],
        "expected_tool_call": (answer or {}).get("ground_truth") or [],
        "path": f"wav/{category}/{item_id}.wav",
    }


class GoldFieldError(ValueError):
    """A record that still carries a gold field was about to reach a SHARP function."""


def gold_free(record: Mapping[str, Any]) -> dict[str, Any]:
    """A copy of the record without its gold fields (the input record is not changed)."""
    return {key: value for key, value in record.items() if key not in GOLD_FIELDS}


def require_gold_free(record: Mapping[str, Any]) -> Mapping[str, Any]:
    """The record itself, if it carries no gold field; else GoldFieldError (PREREG sec. 4)."""
    carried = [field for field in GOLD_FIELDS if field in record]
    if carried:
        raise GoldFieldError(f"{record.get('id')}: carries {carried}; SHARP functions get records.gold_free(record)")
    return record


def offered_call_record(record: Mapping[str, Any]) -> dict[str, Any]:
    """For live_simple B prompts only (DEVIATIONS_SBL.md): the gold-free record plus a synthetic
    expected_tool_call naming its single OFFERED function with no arguments, so that
    vab.build_escalation_prompt shows SHARP's bare signature, as in SHARP's own BFCL simple runs.
    It is derived from record["functions"], never from the gold, and it is leak-free only with
    exactly one offered function: any other count raises ValueError."""
    functions = require_gold_free(record).get("functions") or []
    if len(functions) != 1:
        raise ValueError(f"{record.get('id')}: {len(functions)} offered functions; the bare-signature "
                         "B prompt needs exactly one")
    return {**record, "expected_tool_call": [{functions[0]["name"]: {}}]}


def records_path(category: str, results: Path = C.RESULTS) -> Path:
    return Path(results) / f"records_{category}.json"


def load_records(category: str, results: Path = C.RESULTS) -> dict[str, dict[str, Any]]:
    """The records file of a category, by id."""
    rows = json.loads(records_path(category, results).read_text(encoding="utf-8"))
    return {row["id"]: row for row in rows}


def source_files(category: str, data_dir: Path = DATA) -> tuple[Path, Path]:
    """(items, possible answers) of a live category at the PREREG commit (v3 names)."""
    v3 = Path(data_dir) / "v3"
    name = f"BFCL_v3_live_{category}.json"
    return v3 / name, v3 / "possible_answer" / name


def load_source(category: str, data_dir: Path = DATA) -> tuple[dict[str, Any], dict[str, Any]]:
    """(items by id, possible answers by id); answers are {} when the category has no file."""
    items_file, answers_file = source_files(category, data_dir)
    items = load(items_file)
    if items is None:
        raise FileNotFoundError(items_file)
    return {i["id"]: i for i in items}, {a["id"]: a for a in load(answers_file) or []}


def build_records(category: str, ids: Sequence[str], data_dir: Path = DATA) -> list[dict[str, Any]]:
    """Records of `ids`, sorted by id. simple/multiple items must have exactly one gold call."""
    items, answers = load_source(category, data_dir)
    missing = [i for i in ids if i not in items]
    if missing:
        raise KeyError(f"{category}: {len(missing)} id(s) not in the BFCL file, e.g. {missing[:3]}")
    records = [build_record(items[i], answers.get(i), category) for i in ids]
    if category in SINGLE_CALL_CATEGORIES:
        bad = [r["id"] for r in records if len(r["expected_tool_call"]) != 1]
        if bad:
            raise ValueError(f"{category}: rule (e) fails for {bad[:3]} ({len(bad)} in all)")
    return sorted(records, key=lambda r: str(r["id"]))


def write_records(category: str, results: Path = C.RESULTS, data_dir: Path = DATA) -> Path:
    """results/records_<category>.json for the items of results/manifest_<category>.jsonl."""
    manifest = C.read_jsonl(Path(results) / f"manifest_{category}.jsonl")
    records = build_records(category, [m["id"] for m in manifest], data_dir)
    by_id = {r["id"]: r for r in records}
    differs = [m["id"] for m in manifest if by_id[m["id"]]["query"] != m["text"]]
    if differs:
        raise ValueError(f"{category}: manifest text differs from the BFCL text for {differs[:3]}")
    out = records_path(category, results)
    C.atomic_write_bytes(out, json.dumps(records, ensure_ascii=False, indent=2).encode("utf-8"))
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m bfcl_live.records", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="records of the manifest items, one file per category")
    build.add_argument("--category", choices=C.CATEGORIES, action="append", default=None)
    build.add_argument("--results-dir", type=Path, default=C.RESULTS)
    build.add_argument("--data-dir", type=Path, default=DATA)
    args = parser.parse_args(argv)
    for category in args.category or C.CATEGORIES:
        out = write_records(category, args.results_dir, args.data_dir)
        print(f"[records] {category}: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
