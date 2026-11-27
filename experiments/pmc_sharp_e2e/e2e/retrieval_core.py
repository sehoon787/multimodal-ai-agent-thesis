"""Model-free core of the retrieval layer: features, the three indexes, ranking, rankings file.

Everything here works on arrays and files; the CLIP encoder, the gates, the oracle and the command
line are in e2e.retrieval. PMC code comes only through e2e.pmc_bridge, so a process importing this
module never holds SHARP's `src`.

rankings.jsonl holds one row per distinct non-empty text, keyed by the sha256 of its UTF-8 bytes;
the text is embedded exactly as given (no strip, no lower-casing):
    {"text_sha256", "text", "exact", "<index>@norerank", "<index>@rerank"}  (index in INDEX_NAMES)
Every list holds 100 cocoids (ints, best first); equal scores go to the smaller cocoid.
    exact     brute-force inner product over the 5,000 normalized image embeddings
    norerank  the index's own top 100 at nprobe 16
    rerank    the index's top 400 at nprobe 64, re-scored by exact inner product against the
              original normalized image embeddings, top 100
`rankings_timing.jsonl` beside it holds the per-text wall-clock (encode, each search).
A row is a function of its text alone (the caller embeds one text per call, see e2e.retrieval),
so a re-run reproduces every row bit for bit and an interrupted run resumes without touching the
rows it already wrote.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import logging
import os
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, TextIO, TypeVar

import faiss
import numpy as np

from e2e import config
from e2e.pmc_bridge import build_vanilla_rabitq, compute_gap, l2_normalize, shift_db_vectors

logger = logging.getLogger(__name__)

T = TypeVar("T")

PROGRESS_EVERY = 25
INDEX_NAMES = ("vanilla", "pmc_primary", "pmc_thesiscal")
OPS = ("norerank", "rerank")
RANK_KEYS = ("exact", *(f"{name}@{op}" for name in INDEX_NAMES for op in OPS))
INDEX_DIR = Path(os.environ.get("INDEX_DIR", config.DATA_ROOT / "indexes"))


class ThesisIndex(Protocol):
    """What this experiment uses of the thesis index wrapper (src.core.pmc.SimpleRaBitQIndex)."""

    index: faiss.Index  # the raw faiss index inside the wrapper

    def search(
        self, queries: np.ndarray, top_k: int, nprobe: int
    ) -> tuple[np.ndarray, np.ndarray]: ...

    def bytes_per_vec(self) -> int: ...


Embed = Callable[[str], np.ndarray]
Rank = Callable[[np.ndarray], tuple[dict[str, list[int]], dict[str, float]]]


# --------------------------------------------------------------------------- small helpers


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def timed(function: Callable[[], T]) -> tuple[T, float]:
    started = time.perf_counter()
    result = function()
    return result, time.perf_counter() - started


def mean_or_none(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def read_jsonl(path: Path) -> list[dict]:
    lines = path.read_bytes().decode("utf-8").split("\n")
    return [json.loads(line) for line in lines if line.strip()]


# --------------------------------------------------------------------------- features


@dataclass(frozen=True, eq=False)
class Features:
    """The cached MSCOCO-5K CLIP ViT-B/32 features, both L2-normalized, rows aligned by cocoid."""

    cocoids: np.ndarray  # (N,) int64
    image: np.ndarray  # (N, d) float32: the database
    text: np.ndarray  # (N, d) float32: one caption per image (PMC's calibration queries)


def load_features() -> Features:
    """Load and normalize the features as the thesis protocol does (script 49: l2_normalize)."""
    image_ids = json.loads(config.PMC_IMAGE_IDS_JSON.read_text(encoding="utf-8"))
    text_ids = json.loads(config.PMC_TEXT_IDS_JSON.read_text(encoding="utf-8"))
    if image_ids != text_ids:
        raise ValueError("the text and image feature sidecars list different cocoids or orders")
    if len(set(image_ids)) != len(image_ids):
        raise ValueError("the feature sidecar repeats a cocoid")
    image = l2_normalize(np.load(config.PMC_IMAGE_FEATURES).astype(np.float32))
    text = l2_normalize(np.load(config.PMC_TEXT_FEATURES).astype(np.float32))
    if not len(image_ids) == len(image) == len(text):
        raise ValueError(f"{len(image_ids)} ids but {len(image)} image / {len(text)} text rows")
    return Features(np.asarray(image_ids, dtype=np.int64), image, text)


def calibration_rows(cocoids: np.ndarray, r_cocoids: Sequence[int]) -> np.ndarray:
    """Feature rows of the images that are NOT in R (the primary PMC calibration set)."""
    r_set = {int(cocoid) for cocoid in r_cocoids}
    if len(r_set) != len(r_cocoids):
        raise ValueError("R lists a cocoid twice")
    known = set(cocoids.tolist())
    if not r_set <= known:
        raise ValueError(f"{len(r_set - known)} R cocoids are not in the feature sidecar")
    rows = np.flatnonzero([cocoid not in r_set for cocoid in cocoids.tolist()])
    if len(rows) != len(cocoids) - len(r_set):
        raise ValueError("calibration set size does not equal the images outside R")
    return rows


# --------------------------------------------------------------------------- indexes


@dataclass(frozen=True, eq=False)
class BuiltIndex:
    index: ThesisIndex
    gap: np.ndarray | None  # None for the vanilla index
    n_calibration: int
    build_seconds: float


def indexed_vectors(
    features: Features, calibration: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray | None]:
    """(vectors to index, gap). Vanilla (`calibration` None): the normalized database. PMC:
    normalize(DB + alpha * gap) with gap = mean(T_cal) - mean(DB), T_cal = the text rows."""
    if calibration is None:
        return features.image, None
    gap = compute_gap(features.image, features.text[calibration])
    return shift_db_vectors(features.image, gap, alpha=config.PMC_ALPHA), gap


def build_indexes(
    features: Features, r_cocoids: Sequence[int], nlist: int = config.NLIST
) -> dict[str, BuiltIndex]:
    """The three indexes of PREREG sec. 4 (alpha = PMC_ALPHA, seed INDEX_SEED, thesis builder)."""
    calibration = {
        "vanilla": None,
        "pmc_primary": calibration_rows(features.cocoids, r_cocoids),
        "pmc_thesiscal": np.arange(len(features.cocoids)),
    }
    built = {}
    for name, rows in calibration.items():
        vectors, gap = indexed_vectors(features, rows)
        index, seconds = timed(
            lambda vectors=vectors: build_vanilla_rabitq(
                vectors, nlist=nlist, seed=config.INDEX_SEED
            )
        )
        built[name] = BuiltIndex(index, gap, 0 if rows is None else len(rows), seconds)
    return built


def index_path(name: str) -> Path:
    return INDEX_DIR / f"{name}.faiss"


def save_index(raw_index: faiss.Index, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".tmp")
    faiss.write_index(raw_index, str(partial))
    os.replace(partial, path)


def load_indexes(n_vectors: int) -> dict[str, faiss.Index]:
    """The persisted raw faiss indexes, in INDEX_NAMES order."""
    indexes = {}
    for name in INDEX_NAMES:
        path = index_path(name)
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing: run `python -m e2e.retrieval build`")
        index = faiss.read_index(str(path))
        if index.ntotal != n_vectors:
            raise ValueError(f"{path} holds {index.ntotal} vectors, expected {n_vectors}")
        indexes[name] = index
    return indexes


# --------------------------------------------------------------------------- ranking


def search_rows(index: faiss.Index, query: np.ndarray, k: int, nprobe: int) -> np.ndarray:
    """Row ids of one query's k nearest vectors, nearest first; refuses a short result."""
    index.nprobe = nprobe
    _, rows = index.search(query[None, :], k)
    if (rows[0] < 0).any():
        raise RuntimeError(f"index filled only {int((rows[0] >= 0).sum())} of {k} slots")
    return rows[0]


def top_by_score(scores: np.ndarray, cocoids: np.ndarray, top_k: int) -> list[int]:
    """The top_k cocoids by descending score; equal scores go to the smaller cocoid."""
    order = np.lexsort((cocoids, -scores))[:top_k]
    return cocoids[order].tolist()


def rank_query(
    query: np.ndarray,
    database: np.ndarray,
    cocoids: np.ndarray,
    indexes: Mapping[str, faiss.Index],
    *,
    top_k: int = config.TOPK_EVAL,
    nprobe_norerank: int = config.NPROBE_NORERANK,
    nprobe_rerank: int = config.NPROBE_RERANK,
    rerank_candidates: int = config.RERANK_CAND,
) -> tuple[dict[str, list[int]], dict[str, float]]:
    """All rankings of one normalized float32 `query`, plus the seconds each one took.

    `database` is the float64 copy of the original normalized image embeddings (row i = cocoids[i]).
    The exact scores of all rows are computed once, so a rerank score is bit-identical to the same
    image's exact score and the reranked order is the exact order restricted to the candidates.
    """
    started = time.perf_counter()
    scores = database @ query.astype(np.float64)
    rankings = {"exact": top_by_score(scores, cocoids, top_k)}
    seconds = {"exact": time.perf_counter() - started}
    for name, index in indexes.items():
        rows, seconds[f"{name}@norerank"] = timed(
            lambda index=index: search_rows(index, query, top_k, nprobe_norerank)
        )
        rankings[f"{name}@norerank"] = cocoids[rows].tolist()
        started = time.perf_counter()
        candidates = search_rows(index, query, rerank_candidates, nprobe_rerank)
        rankings[f"{name}@rerank"] = top_by_score(scores[candidates], cocoids[candidates], top_k)
        seconds[f"{name}@rerank"] = time.perf_counter() - started
    return rankings, seconds


# --------------------------------------------------------------------------- rankings file


@contextlib.contextmanager
def exclusive_lock(path: Path) -> Iterator[None]:
    """Hold `<path>.lock`: two writers on one rankings file would duplicate rows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_name(path.name + ".lock")
    with lock_path.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"another process is writing {path} (lock {lock_path})") from error
        yield


def drop_partial_last_line(path: Path) -> None:
    """A killed run can leave its last line unfinished; cut it so appends start on a clean line."""
    if not path.exists():
        return
    data = path.read_bytes()
    tail = data[data.rfind(b"\n") + 1 :]
    if tail:
        logger.warning("dropping %d bytes of an unfinished last line from %s", len(tail), path)
        with path.open("r+b") as handle:
            handle.truncate(len(data) - len(tail))


def load_ranked_hashes(path: Path) -> set[str]:
    """sha256 keys of the rows of a clean rankings file; a bad, mismatched or repeated row
    raises."""
    if not path.exists():
        return set()
    hashes: set[str] = set()
    for number, line in enumerate(path.read_bytes().decode("utf-8").split("\n"), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            digest, text = row["text_sha256"], row["text"]
        except (ValueError, KeyError, TypeError) as error:
            raise ValueError(f"{path}:{number} is not a rankings row ({error})") from error
        if sha256_hex(text) != digest:
            raise ValueError(f"{path}:{number}: text_sha256 does not match its text")
        if digest in hashes:
            raise ValueError(f"{path}:{number} repeats text_sha256 {digest}")
        hashes.add(digest)
    return hashes


def read_input_texts(path: Path) -> list[str]:
    """The `text` of every row of a JSONL file; null texts are skipped, other non-strings raise."""
    texts = []
    for number, row in enumerate(read_jsonl(path), 1):
        if "text" not in row:
            raise ValueError(f"{path}: row {number} has no `text`")
        if row["text"] is not None and not isinstance(row["text"], str):
            raise ValueError(f"{path}: row {number}: `text` is not a string")
        if row["text"] is not None:
            texts.append(row["text"])
    return texts


def append_jsonl(handle: TextIO, row: Mapping) -> None:
    handle.write(json.dumps(row) + "\n")
    handle.flush()


def append_rankings(
    pending: Sequence[str], out_path: Path, timing_path: Path, embed: Embed, rank: Rank
) -> dict:
    """Rank each pending text and append its row (then its timing row); returns mean seconds."""
    encode_seconds: list[float] = []
    search_seconds: list[Mapping[str, float]] = []
    started = time.perf_counter()
    with (
        out_path.open("a", encoding="utf-8") as out,
        timing_path.open("a", encoding="utf-8") as log,
    ):
        for position, text in enumerate(pending, 1):
            query, encode_sec = timed(lambda text=text: l2_normalize(embed(text)[None, :])[0])
            rankings, search_sec = rank(query)
            digest = sha256_hex(text)
            append_jsonl(out, {"text_sha256": digest, "text": text, **rankings})
            append_jsonl(
                log, {"text_sha256": digest, "encode_sec": encode_sec, "search_sec": search_sec}
            )
            encode_seconds.append(encode_sec)
            search_seconds.append(search_sec)
            if position % PROGRESS_EVERY == 0:
                logger.info(
                    "ranked %d/%d, %.0f s", position, len(pending), time.perf_counter() - started
                )
    return {
        "encode_sec_mean": mean_or_none(encode_seconds),
        "search_sec_mean": {
            key: mean_or_none([s[key] for s in search_seconds])
            for key in (search_seconds[0] if search_seconds else RANK_KEYS)  # C3 has its own keys
        },
        "wall_sec": time.perf_counter() - started,
    }


def rank_texts(
    texts: Sequence[str], out_path: Path, load_tools: Callable[[], tuple[Embed, Rank]]
) -> dict:
    """Append a ranking row for every distinct non-empty text that `out_path` does not hold yet.

    `load_tools` (the slow part: torch, the model, the indexes) runs only if there is work.
    """
    distinct = list(dict.fromkeys(text for text in texts if text))
    timing_path = out_path.with_name(f"{out_path.stem}_timing.jsonl")
    with exclusive_lock(out_path):
        drop_partial_last_line(out_path)
        drop_partial_last_line(timing_path)
        done = load_ranked_hashes(out_path)
        pending = [text for text in distinct if sha256_hex(text) not in done]
        summary = {
            "n_distinct_texts": len(distinct),
            "n_already_ranked": len(distinct) - len(pending),
            "n_new": len(pending),
        }
        if not pending:
            return {**summary, "encode_sec_mean": None, "search_sec_mean": None, "wall_sec": 0.0}
        embed, rank = load_tools()
        return {**summary, **append_rankings(pending, out_path, timing_path, embed, rank)}
