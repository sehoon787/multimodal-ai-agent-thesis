"""Retrieval cost of the PMC x SHARP end-to-end 2x2 (PREREG sec. 5), READ from the outputs of
e2e.retrieval: this process never imports e2e.retrieval or e2e.pmc_bridge.

results/indexes_meta.json
  per index (vanilla, pmc_primary, pmc_thesiscal): vectors, calibration texts, gap norm, file and
  code bytes per vector, build seconds; the PMC gap norms and how far apart they are; the database
  and index parameters. It must describe the manifest being scored: its manifest_R sha256 has to
  equal the current results/manifest_R.jsonl (else the PMC calibration set is not the scored R
  split).
results/rankings_timing.jsonl
  one row per ranked text, {"text_sha256", "encode_sec", "search_sec": {rank key: seconds}}. Only
  the texts that were scored count (every executed query of every arm, config and the text oracle,
  plus the gold captions): each needs exactly one row, and the block reports the mean and median of
  the encode and of every search (the exact search and the six index@op keys).
A missing or malformed file, a missing or repeated row, or a meta of another manifest raises
CompletenessError.
"""

from __future__ import annotations

import json
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from e2e.score_inputs import (
    INDEX_NAMES,
    RANK_KEYS,
    CompletenessError,
    read_json,
    results_path,
    sha256_file,
    sha256_hex,
)
from e2e.score_stats import summarize

META_NAME = "indexes_meta.json"
TIMING_NAME = "rankings_timing.jsonl"
CL_TIMING_NAME = "cl/rankings_cl_timing.jsonl"
MANIFEST_NAME = "manifest_R.jsonl"
META_FIELDS = ("n_db", "dim", "nlist", "seed", "alpha", "faiss", "faiss_threads")
GAP_FIELDS = ("pmc_primary_norm", "pmc_thesiscal_norm", "norm_of_difference", "cosine_between")
INDEX_FIELDS = (
    "n_vectors",
    "n_calibration_text",
    "file_bytes",
    "file_bytes_per_vector",
    "code_bytes_per_vector",
    "build_seconds",
)


@dataclass(frozen=True)
class RetrievalOutputs:
    """The two retrieval files, checked: `meta` is the used part of indexes_meta.json, `timing` the
    rows of rankings_timing.jsonl by text sha256."""

    meta: Mapping[str, Any]
    timing: Mapping[str, Mapping[str, Any]]


def is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def require(where: str, mapping: Any, keys: tuple[str, ...]) -> None:
    if not isinstance(mapping, Mapping) or any(key not in mapping for key in keys):
        raise CompletenessError(f"{where} must hold {list(keys)}")


def check_index_entry(where: str, entry: Any) -> None:
    require(where, entry, (*INDEX_FIELDS, "gap_norm"))
    gap_norm = entry["gap_norm"]
    if not all(is_number(entry[key]) for key in INDEX_FIELDS) or not (
        gap_norm is None or is_number(gap_norm)
    ):
        raise CompletenessError(f"{where} has a non-numeric field")


def read_indexes_meta(path: Path) -> dict[str, Any]:
    """The used part of indexes_meta.json, after checking it is complete and was built for the
    current manifest_R."""
    meta = read_json(path)
    where = str(path)
    require(where, meta, (*META_FIELDS, "calibration", "gap", "indexes", "manifest_R"))
    require(f"{where}: gap", meta["gap"], GAP_FIELDS)
    require(f"{where}: indexes", meta["indexes"], INDEX_NAMES)
    require(f"{where}: calibration", meta["calibration"], INDEX_NAMES)
    for name in INDEX_NAMES:
        check_index_entry(f"{where}: indexes.{name}", meta["indexes"][name])
    if not all(is_number(meta["gap"][key]) for key in GAP_FIELDS):
        raise CompletenessError(f"{where}: gap has a non-numeric field")
    built_for = meta["manifest_R"]
    require(f"{where}: manifest_R", built_for, ("sha256",))
    current = sha256_file(results_path(MANIFEST_NAME))
    if built_for["sha256"] != current:
        raise CompletenessError(
            f"{path} was built for another {MANIFEST_NAME} (sha256 {built_for['sha256'][:12]}, "
            f"now {current[:12]}): its PMC calibration set is not the scored R split; rebuild "
            "with `python -m e2e.retrieval build`"
        )
    return {
        **{key: meta[key] for key in META_FIELDS},
        "calibration": {name: meta["calibration"][name] for name in INDEX_NAMES},
        "gap": {key: meta["gap"][key] for key in GAP_FIELDS},
        "indexes": {
            name: {key: meta["indexes"][name][key] for key in (*INDEX_FIELDS, "gap_norm")}
            for name in INDEX_NAMES
        },
    }


def check_timing_row(where: str, row: Any) -> None:
    require(where, row, ("text_sha256", "encode_sec", "search_sec"))
    search = row["search_sec"]
    ok = (
        isinstance(row["text_sha256"], str)
        and is_number(row["encode_sec"])
        and row["encode_sec"] >= 0
        and isinstance(search, Mapping)
        and all(is_number(search.get(key)) and search[key] >= 0 for key in RANK_KEYS)
    )
    if not ok:
        raise CompletenessError(
            f"{where} is not a timing row (encode_sec and search_sec {RANK_KEYS})"
        )


def read_timing(path: Path) -> dict[str, dict[str, Any]]:
    """Every row of rankings_timing.jsonl by text sha256; each row is checked and unique."""
    if not path.is_file():
        raise CompletenessError(
            f"{path} does not exist; it is written by `python -m e2e.retrieval rank`"
        )
    rows: dict[str, dict[str, Any]] = {}
    for number, line in enumerate(path.read_bytes().decode("utf-8").split("\n"), 1):
        if not line.strip():
            continue
        where = f"{path}:{number}"
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise CompletenessError(f"{where} is not valid JSON ({error})") from error
        check_timing_row(where, row)
        if row["text_sha256"] in rows:
            raise CompletenessError(f"{where} repeats text_sha256 {row['text_sha256']}")
        rows[row["text_sha256"]] = row
    return rows


def load_retrieval_outputs() -> RetrievalOutputs:
    """The meta and the timing rows of rankings_timing.jsonl plus, when present, those of
    results/cl/rankings_cl_timing.jsonl (a text in both keeps the first row)."""
    timing = read_timing(results_path(TIMING_NAME))
    extra = results_path(CL_TIMING_NAME)
    if extra.is_file():
        for digest, row in read_timing(extra).items():
            timing.setdefault(digest, row)
    return RetrievalOutputs(read_indexes_meta(results_path(META_NAME)), timing)


def retrieval_cost_block(outputs: RetrievalOutputs, texts: Collection[str]) -> dict[str, Any]:
    """The index figures and, over the `texts` that were scored, the mean and median seconds of the
    encode and of every search. Every text needs a timing row."""
    by_digest = {sha256_hex(text): text for text in texts}
    missing = [text for digest, text in sorted(by_digest.items()) if digest not in outputs.timing]
    if missing:
        raise CompletenessError(
            f"{len(missing)} scored text(s) have no row in {TIMING_NAME} (e.g. {missing[:3]}); "
            f"delete their rows from rankings.jsonl and run `python -m e2e.retrieval rank` again"
        )
    rows = [outputs.timing[digest] for digest in sorted(by_digest)]
    return {
        "index": outputs.meta,
        "timing": {
            "n_texts": len(rows),
            "encode_sec": summarize([row["encode_sec"] for row in rows]),
            "search_sec": {
                key: summarize([row["search_sec"][key] for row in rows]) for key in RANK_KEYS
            },
        },
    }
