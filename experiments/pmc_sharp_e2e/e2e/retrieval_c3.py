"""Control C3 (PREREG_CL.md sec. 7, DEVIATIONS_CL.md CL-D3): an index built like pmc_primary but
shifted by a random direction of the same norm; retrieval only, no LLM.

    python -m e2e.retrieval c3

Writes INDEX_DIR/pmc_randdir.faiss, results/cl/c3_meta.json and results/cl/rankings_c3.jsonl.
The vanilla / pmc_primary / pmc_thesiscal indexes, indexes_meta.json and every other rankings file
are only read.
"""

from __future__ import annotations

import functools
import hashlib
import json
import logging
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import faiss
import numpy as np

from e2e import config
from e2e.pmc_bridge import build_vanilla_rabitq, shift_db_vectors
from e2e.retrieval_core import (
    Embed,
    Features,
    Rank,
    calibration_rows,
    indexed_vectors,
    rank_query,
    rank_texts,
    read_input_texts,
    read_jsonl,
    save_index,
    timed,
)

logger = logging.getLogger(__name__)

C3_ARMS = ("qwen35_08b", "llama3b", "qwen35_9b")
C3_NAME = "pmc_randdir"
C3_KEY = "randdir"
DIRECTION_SEED = 42
NORM_TOLERANCE = 1e-6  # recomputed pmc_primary gap norm vs indexes_meta.json
CL_DIR = config.RESULTS_DIR / "cl"
RANKINGS_C3 = CL_DIR / "rankings_c3.jsonl"
C3_META = CL_DIR / "c3_meta.json"
EXISTING_RANKINGS = (config.RESULTS_DIR / "rankings.jsonl", CL_DIR / "rankings_cl.jsonl")
INDEXES_META = config.RESULTS_DIR / "indexes_meta.json"
MANIFEST_R = config.RESULTS_DIR / "manifest_R.jsonl"
DRAW_METHOD = (
    "numpy.random.default_rng(42).standard_normal(dim), scaled to the pmc_primary gap norm"
)


def random_direction(dim: int, norm: float) -> np.ndarray:
    """The C3 gap: a seeded standard-normal draw, normalized, then scaled to `norm` (float64)."""
    draw = np.random.default_rng(DIRECTION_SEED).standard_normal(dim)
    return draw / np.linalg.norm(draw) * norm


def check_exact_matches(rows: Sequence[Mapping], reference_paths: Sequence[Path]) -> None:
    """Every C3 row's `exact` list equals the one stored for the same text in the reference files;
    a text without a reference row or a different list raises."""
    reference: dict[str, list[int]] = {}
    for path in reference_paths:
        if path.is_file():
            for row in read_jsonl(path):
                reference.setdefault(row["text_sha256"], row["exact"])
    for row in rows:
        stored = reference.get(row["text_sha256"])
        if stored is None:
            raise ValueError(f"no stored ranking for text {row['text']!r}")
        if stored != row["exact"]:
            raise ValueError(f"`exact` of text {row['text']!r} differs from the stored ranking")


def build_c3(
    features: Features, r_cocoids: Sequence[int], nlist: int = config.NLIST
) -> tuple[faiss.Index, dict]:
    """(the C3 raw faiss index, its meta). Recomputes g_pmc_primary as retrieval_core does and
    asserts its norm against indexes_meta.json."""
    _, gap = indexed_vectors(features, calibration_rows(features.cocoids, r_cocoids))
    norm = float(np.linalg.norm(gap))
    stored = json.loads(INDEXES_META.read_text(encoding="utf-8"))["gap"]["pmc_primary_norm"]
    if abs(norm - stored) > NORM_TOLERANCE:
        raise ValueError(f"recomputed pmc_primary gap norm {norm} != indexes_meta.json {stored}")
    direction = random_direction(features.image.shape[1], norm)
    vectors = shift_db_vectors(
        features.image, direction.astype(features.image.dtype), alpha=config.PMC_ALPHA
    )
    index, seconds = timed(
        lambda: build_vanilla_rabitq(vectors, nlist=nlist, seed=config.INDEX_SEED)
    )
    gap64 = gap.astype(np.float64)
    meta = {
        "draw_method": DRAW_METHOD,
        "rng_seed": DIRECTION_SEED,
        "direction_norm": float(np.linalg.norm(direction)),
        "pmc_primary_gap_norm": norm,
        "cosine_to_pmc_primary_gap": float(
            direction @ gap64 / (np.linalg.norm(direction) * np.linalg.norm(gap64))
        ),
        "alpha": config.PMC_ALPHA,
        "build_seconds": seconds,
        "faiss": faiss.__version__,
        "nlist": nlist,
        "index_seed": config.INDEX_SEED,
    }
    return index.index, meta


def agent_a_texts() -> list[str]:
    """Distinct executed agent-A queries of the three arms, via `e2e.c3_texts` (own process: the
    scorer loads SHARP's `src`)."""
    with tempfile.TemporaryDirectory() as directory:
        out = Path(directory) / "texts.jsonl"
        subprocess.run(
            [sys.executable, "-m", "e2e.c3_texts", "--arms", *C3_ARMS, "--out", str(out)],
            check=True,
            cwd=config.THESIS_EXP_ROOT,
        )
        return read_input_texts(out)


def run_c3(
    features: Features,
    r_cocoids: Sequence[int],
    texts: Sequence[str],
    load_embedder: Callable[[], Embed],
    index_file: Path,
    meta_file: Path,
    rankings_file: Path,
    reference_paths: Sequence[Path],
    nlist: int = config.NLIST,
) -> dict:
    """Build and save the C3 index and meta, rank `texts` into `rankings_file` (resumable), and
    check every row's `exact` against `reference_paths`. Returns the rank-run summary."""
    index, meta = build_c3(features, r_cocoids, nlist)
    save_index(index, index_file)
    meta = {
        **meta,
        "index_path": str(index_file),
        "index_sha256": hashlib.sha256(index_file.read_bytes()).hexdigest(),
    }

    def load_tools() -> tuple[Embed, Rank]:
        rank = functools.partial(
            rank_query,
            database=features.image.astype(np.float64),
            cocoids=features.cocoids,
            indexes={C3_KEY: index},
        )
        return load_embedder(), rank

    meta_file.parent.mkdir(parents=True, exist_ok=True)
    meta_file.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    run = rank_texts(texts, rankings_file, load_tools)
    rows = read_jsonl(rankings_file)
    wanted = set(texts)
    check_exact_matches([row for row in rows if row["text"] in wanted], reference_paths)
    return {**run, "n_rows": len(rows)}
