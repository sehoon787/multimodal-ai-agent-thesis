"""Retrieval layer of the PMC x SHARP end-to-end 2x2: gates, index build, ranking tool, oracle.

PREREG.md (v1.2) is the contract (secs. 4, 5, 7.1, 7.2). Run from the experiment root, with
HF_HOME=/Volumes/Barracuda/pmc_sharp_e2e/hf_home and HF_HUB_OFFLINE=1:

    python -m e2e.retrieval gate-encoder [--device cpu|mps]   results/gate_encoder.json
    python -m e2e.retrieval gate-anchor                       results/gate_anchor.json
    python -m e2e.retrieval build          INDEX_DIR/*.faiss + results/indexes_meta.json
    python -m e2e.retrieval rank --in X.jsonl [--out F]       appends to results/rankings.jsonl
    python -m e2e.retrieval oracle         R gold captions -> rankings.jsonl + oracle_direct_R.json
    python -m e2e.retrieval c3             control C3 (PREREG_CL.md sec. 7): pmc_randdir index and
                                           results/cl/rankings_c3.jsonl
    python -m e2e.retrieval rank-missing --arm qwen35_9b   queries of the arm that rankings.jsonl
                                           lacks -> results/cl/rankings_cl.jsonl (append-only)

The model-free part (features, indexes, ranking, the rankings file and its schema) is
e2e.retrieval_core. PMC code comes only through e2e.pmc_bridge, so this process never holds
SHARP's `src`. faiss runs single-threaded (the thesis protocol; it also keeps the k-means
deterministic). `rank` and `oracle` embed with the CPU encoder, one text per call on one torch
thread: batched or multi-threaded encodes differ by ~1e-7, which would make a ranking depend on
its batch mates.
"""

from __future__ import annotations

import argparse
import csv
import functools
import hashlib
import importlib.metadata
import importlib.util
import json
import logging
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

import faiss
import numpy as np

from e2e import config
from e2e.pmc_bridge import (
    build_vanilla_rabitq,
    compute_gap,
    compute_ground_truth,
    l2_normalize,
    recall_at_k,
    shift_db_vectors,
    shift_query_vectors,
)
from e2e.retrieval_core import (
    RANK_KEYS,
    BuiltIndex,
    Embed,
    Features,
    Rank,
    ThesisIndex,
    build_indexes,
    index_path,
    load_features,
    load_indexes,
    load_ranked_hashes,
    rank_query,
    rank_texts,
    read_input_texts,
    read_jsonl,
    save_index,
    sha256_hex,
    timed,
)

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

ENCODER_NAME = "clip-ViT-B-32"  # the PMC feature extractor's model (src/encoders/clip.py)
N_CALIBRATION_PRIMARY = 4000  # PREREG sec. 4: the 5,000 images minus the 1,000 sampled into R
ENCODER_COS_THRESHOLD = 0.999  # PREREG 7.2
ENCODER_SHARE_THRESHOLD = 0.99  # PREREG 7.2
ANCHOR_TOLERANCE = 0.01  # PREREG 7.1
QUERY_IDENTITY_TOLERANCE = 1e-6  # alpha = 1: shift_query_vectors only re-normalizes
DEVICE_TOLERANCE = 1e-6  # MPS counts as identical to CPU when 1 - min cosine stays below this
N_DEVICE_CHECK = 50
ENCODE_BATCH = 64
ENCODE_CHUNK = 1024  # captions per progress line of the encoder gate
N_WORST_EXAMPLES = 5

PYDEPS_DIR = Path(os.environ.get("PYDEPS_DIR", config.DATA_ROOT / "pydeps"))
MANIFEST_R = config.RESULTS_DIR / "manifest_R.jsonl"
RANKINGS = config.RESULTS_DIR / "rankings.jsonl"
GATE_ENCODER_JSON = config.RESULTS_DIR / "gate_encoder.json"
GATE_ANCHOR_JSON = config.RESULTS_DIR / "gate_anchor.json"
INDEXES_META_JSON = config.RESULTS_DIR / "indexes_meta.json"
ORACLE_JSON = config.RESULTS_DIR / "oracle_direct_R.json"
CL_RANKINGS = config.RESULTS_DIR / "cl" / "rankings_cl.jsonl"


# --------------------------------------------------------------------------- small helpers


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json_atomic(path: Path, report: Mapping) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".tmp")
    partial.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    os.replace(partial, path)


def load_manifest_r() -> list[dict]:
    return read_jsonl(MANIFEST_R)


# --------------------------------------------------------------------------- encoder


def load_encoder(device: str) -> SentenceTransformer:
    """sentence-transformers `clip-ViT-B-32` on `device` (CPU runs on one torch thread)."""
    os.environ.setdefault("HF_HOME", str(config.HF_HOME))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    if importlib.util.find_spec("PIL") is None and PYDEPS_DIR.is_dir():
        # sentence-transformers 6 builds a full CLIP processor, which needs Pillow even for text;
        # the shared venv has none, so a Pillow wheel is kept on the data volume.
        logger.warning("Pillow is not installed in this interpreter: using %s", PYDEPS_DIR)
        sys.path.append(str(PYDEPS_DIR))
    import torch
    from sentence_transformers import SentenceTransformer

    if device == "cpu":
        torch.set_num_threads(1)
    return SentenceTransformer(ENCODER_NAME, device=device)


def encode_texts(model: SentenceTransformer, texts: Sequence[str], batch_size: int) -> np.ndarray:
    """Unnormalized (n, d) float32, called as src.encoders.clip.CLIPEncoder.encode_text does."""
    embeddings = model.encode(
        list(texts), batch_size=batch_size, convert_to_numpy=True, show_progress_bar=False
    )
    return np.asarray(embeddings, dtype=np.float32)


def make_embedder(model: SentenceTransformer) -> Embed:
    """One text per encoder call: the embedding then depends on that text only."""
    return lambda text: encode_texts(model, [text], batch_size=1)[0]


def load_tools() -> tuple[Embed, Rank]:
    """The CPU embedder and the ranker over the persisted indexes."""
    features = load_features()
    indexes = load_indexes(len(features.cocoids))
    rank = functools.partial(
        rank_query,
        database=features.image.astype(np.float64),
        cocoids=features.cocoids,
        indexes=indexes,
    )
    return make_embedder(load_encoder("cpu")), rank


# --------------------------------------------------------------------------- gate: encoder


def load_test_captions(cocoids: np.ndarray) -> list[list[str]]:
    """Per feature row, the stripped Karpathy `raw` of every sentence of that test image."""
    images = json.loads(config.KARPATHY_JSON.read_text(encoding="utf-8"))["images"]
    by_cocoid = {
        image["cocoid"]: [sentence["raw"].strip() for sentence in image["sentences"]]
        for image in images
        if image["split"] == "test"
    }
    if set(by_cocoid) != set(cocoids.tolist()):
        raise ValueError("the Karpathy test images are not the images of the feature sidecar")
    captions = [by_cocoid[int(cocoid)] for cocoid in cocoids]
    if not all(captions):
        raise ValueError("a test image has no caption")
    return captions


def check_device_matches_cpu(
    model: SentenceTransformer, captions: Sequence[str], cached: np.ndarray
) -> dict:
    """Encode `captions` on CPU, then on MPS (the model is left on MPS). `cached` holds the
    normalized cached text row of each caption's image."""
    cpu = l2_normalize(encode_texts(model, captions, ENCODE_BATCH))
    model.to("mps")
    mps = l2_normalize(encode_texts(model, captions, ENCODE_BATCH))
    cosine_gap = 1.0 - float((cpu * mps).sum(axis=1).min())
    return {
        "n_captions": len(captions),
        "one_minus_min_cosine_cpu_vs_mps": cosine_gap,
        "max_abs_component_difference": float(np.abs(cpu - mps).max()),
        "max_abs_difference_of_cosines_to_cached": float(
            np.abs((cpu * cached).sum(axis=1) - (mps * cached).sum(axis=1)).max()
        ),
        "tolerance": DEVICE_TOLERANCE,
        "identical": cosine_gap <= DEVICE_TOLERANCE,
    }


def encode_all(model: SentenceTransformer, captions: Sequence[str]) -> tuple[np.ndarray, float]:
    """Unit-norm embeddings of all captions (chunked, with progress lines) and the seconds taken."""
    started = time.perf_counter()
    chunks = []
    for begin in range(0, len(captions), ENCODE_CHUNK):
        chunks.append(encode_texts(model, captions[begin : begin + ENCODE_CHUNK], ENCODE_BATCH))
        logger.info(
            "encoded %d/%d captions, %.0f s",
            min(begin + ENCODE_CHUNK, len(captions)),
            len(captions),
            time.perf_counter() - started,
        )
    return l2_normalize(np.concatenate(chunks)), time.perf_counter() - started


def worst_examples(
    cocoids: np.ndarray, captions: Sequence[Sequence[str]], per_image: Sequence[np.ndarray]
) -> list[dict]:
    best = np.array([cosines.max() for cosines in per_image])
    return [
        {
            "cocoid": int(cocoids[row]),
            "max_cos": float(best[row]),
            "best_caption_index": int(per_image[row].argmax()),
            "captions": list(captions[row]),
            "cosines": [float(cosine) for cosine in per_image[row]],
        }
        for row in np.argsort(best)[:N_WORST_EXAMPLES]
    ]


def check_device_if_mps(
    model: SentenceTransformer,
    device: str,
    captions: Sequence[str],
    owner: np.ndarray,
    cached: np.ndarray,
) -> dict | None:
    """For an MPS run: the 50-caption CPU vs MPS comparison (the model ends up on MPS)."""
    if device != "mps":
        return None
    sample = np.linspace(0, len(captions) - 1, N_DEVICE_CHECK).astype(int)
    check = check_device_matches_cpu(model, [captions[i] for i in sample], cached[owner[sample]])
    if not check["identical"]:
        raise RuntimeError(f"MPS differs from CPU ({check}); rerun with --device cpu")
    return check


def encoder_report(
    features: Features,
    captions: Sequence[Sequence[str]],
    per_image: Sequence[np.ndarray],
    device: str,
    check: dict | None,
    encode_seconds: float,
) -> dict:
    best = np.array([image_cosines.max() for image_cosines in per_image], dtype=np.float64)
    best_index = np.array([image_cosines.argmax() for image_cosines in per_image])
    share = float((best >= ENCODER_COS_THRESHOLD).mean())
    n_captions = sum(len(per_image_captions) for per_image_captions in captions)
    return {
        "gate": "PREREG 7.2 encoder check",
        "pass": share >= ENCODER_SHARE_THRESHOLD,
        "share_max_cos_ge_threshold": share,
        "cos_threshold": ENCODER_COS_THRESHOLD,
        "share_threshold": ENCODER_SHARE_THRESHOLD,
        "n_images": len(captions),
        "n_images_below_threshold": int((best < ENCODER_COS_THRESHOLD).sum()),
        "n_captions": n_captions,
        "max_cos": {
            "min": float(best.min()),
            "p01": float(np.percentile(best, 1)),
            "median": float(np.median(best)),
            "mean": float(best.mean()),
        },
        "best_caption_index_counts": {
            str(index): int((best_index == index).sum()) for index in np.unique(best_index)
        },
        "worst_examples": worst_examples(features.cocoids, captions, per_image),
        "sidecars_same_order": True,
        "encoder": {
            "model": ENCODER_NAME,
            "device": device,
            "sentence_transformers": importlib.metadata.version("sentence-transformers"),
            "torch": importlib.metadata.version("torch"),
        },
        "device_check": check,
        "timing": {
            "encode_seconds": encode_seconds,
            "encode_seconds_per_caption": encode_seconds / n_captions,
            "batch_size": ENCODE_BATCH,
        },
        "generated_utc": utc_now(),
    }


def gate_encoder(device: str = "cpu") -> dict:
    """PREREG 7.2: the cached text embedding of >= 99% of the images has cosine >= 0.999 with a
    fresh encode of one of that image's Karpathy captions."""
    features = load_features()
    captions = load_test_captions(features.cocoids)
    flat = [caption for per_image in captions for caption in per_image]
    owner = np.repeat(np.arange(len(captions)), [len(per_image) for per_image in captions])
    model = load_encoder("cpu")
    check = check_device_if_mps(model, device, flat, owner, features.text)
    unit, encode_seconds = encode_all(model, flat)
    cosines = (unit * features.text[owner]).sum(axis=1)
    per_image = np.split(cosines, np.flatnonzero(np.diff(owner)) + 1)
    return encoder_report(features, captions, per_image, device, check, encode_seconds)


# --------------------------------------------------------------------------- gate: anchor


def thesis_anchor_row(path: Path = config.PMC_NPROBE_SWEEP_CSV) -> dict[str, float]:
    """The pivot row for MSCOCO, CLIP-B/32, text->image, nlist 71 (sqrtN), nprobe 16."""
    with path.open(newline="", encoding="utf-8") as handle:
        rows = [
            row
            for row in csv.DictReader(handle)
            if (row["dataset"], row["backbone"], row["direction"], row["nlist_setting"])
            == ("MSCOCO", "CLIP-B/32", "text->image", "sqrtN")
            and int(row["nlist"]) == config.NLIST
            and int(row["nprobe"]) == config.NPROBE_NORERANK
        ]
    if len(rows) != 1:
        raise ValueError(f"expected one anchor row in {path}, found {len(rows)}")
    return {
        key: float(rows[0][key]) for key in ("vanilla_R10", "pmc_R10", "vanilla_R100", "pmc_R100")
    }


def measure_recall(index: ThesisIndex, queries: np.ndarray, truth: np.ndarray) -> dict:
    """Search all queries in one batch at the no-rerank operating point (thesis: script 49)."""
    (_, found), seconds = timed(
        lambda: index.search(queries, top_k=config.TOPK_EVAL, nprobe=config.NPROBE_NORERANK)
    )
    return {
        **{f"recall_at_{k}": recall_at_k(found, truth, k) for k in (1, 10, 100)},
        "search_seconds_total": seconds,
        "search_seconds_per_query": seconds / len(queries),
    }


def anchor_report(
    measured: Mapping[str, Mapping],
    thesis: Mapping[str, float],
    identity_error: float,
    features: Features,
) -> dict:
    difference = {
        method: measured[method]["recall_at_100"] - thesis[f"{method}_R100"] for method in measured
    }
    return {
        "gate": "PREREG 7.1 reproduction anchor",
        "pass": all(abs(diff) <= ANCHOR_TOLERANCE for diff in difference.values()),
        "tolerance_recall_at_100": ANCHOR_TOLERANCE,
        "thesis_row": {"source": str(config.PMC_NPROBE_SWEEP_CSV), **thesis},
        "measured": measured,
        "difference_recall_at_100": difference,
        "difference_recall_at_10": {
            method: measured[method]["recall_at_10"] - thesis[f"{method}_R10"]
            for method in measured
        },
        "protocol": {
            "dataset": "MSCOCO val5k",
            "backbone": "CLIP-B/32",
            "direction": "text->image",
            "n_queries": len(features.text),
            "n_db": len(features.image),
            "nlist": config.NLIST,
            "nprobe": config.NPROBE_NORERANK,
            "top_k": config.TOPK_EVAL,
            "seed": config.INDEX_SEED,
            "alpha": config.PMC_ALPHA,
            "gap": "mean(all 5,000 text) - mean(DB)",
            "pmc_queries": "unshifted (alpha = 1)",
            "query_shift_identity_max_abs_error": identity_error,
            "faiss_threads": faiss.omp_get_max_threads(),
        },
        "generated_utc": utc_now(),
    }


def gate_anchor() -> dict:
    """PREREG 7.1: the thesis protocol (script 49, eval_one_nlist) on MSCOCO CLIP-B/32
    text->image: the cached caption embeddings are the queries, the ground truth is the exact
    top-100, the gap comes from all 5,000 captions."""
    features = load_features()
    queries, database = features.text, features.image
    truth = compute_ground_truth(queries, database, top_k=config.TOPK_EVAL)
    gap = compute_gap(database, queries)
    identity_error = float(
        np.abs(shift_query_vectors(queries, gap, alpha=config.PMC_ALPHA) - queries).max()
    )
    if identity_error > QUERY_IDENTITY_TOLERANCE:
        raise RuntimeError(f"alpha=1 query shift is not the identity (max error {identity_error})")
    vanilla = build_vanilla_rabitq(database, nlist=config.NLIST, seed=config.INDEX_SEED)
    shifted = shift_db_vectors(database, gap, alpha=config.PMC_ALPHA)
    pmc = build_vanilla_rabitq(shifted, nlist=config.NLIST, seed=config.INDEX_SEED)
    measured = {
        "vanilla": measure_recall(vanilla, queries, truth),
        "pmc": measure_recall(pmc, queries, truth),
    }
    return anchor_report(measured, thesis_anchor_row(), identity_error, features)


# --------------------------------------------------------------------------- build


def verify_persisted(built: BuiltIndex, path: Path, queries: np.ndarray, truth: np.ndarray) -> dict:
    """Reload `path` and search all cached caption queries: same ids as the in-memory index?"""
    _, in_memory = built.index.search(
        queries, top_k=config.TOPK_EVAL, nprobe=config.NPROBE_NORERANK
    )
    reloaded = faiss.read_index(str(path))
    reloaded.nprobe = config.NPROBE_NORERANK
    _, from_disk = reloaded.search(queries, config.TOPK_EVAL)
    return {
        "roundtrip_identical": bool(np.array_equal(in_memory, from_disk)),
        "cached_text_queries_recall_at_100": recall_at_k(from_disk, truth, 100),
    }


def anchor_consistency(entries: Mapping[str, Mapping]) -> bool | None:
    """Do the persisted vanilla / pmc_thesiscal indexes reproduce gate_anchor.json's recalls?
    None when the anchor gate has not been run."""
    if not GATE_ANCHOR_JSON.exists():
        return None
    gate = json.loads(GATE_ANCHOR_JSON.read_text(encoding="utf-8"))["measured"]
    pairs = (("vanilla", "vanilla"), ("pmc", "pmc_thesiscal"))
    return all(
        abs(gate[method]["recall_at_100"] - entries[name]["cached_text_queries_recall_at_100"])
        <= 1e-9
        for method, name in pairs
    )


def gap_report(built: Mapping[str, BuiltIndex]) -> dict:
    primary, thesis = built["pmc_primary"].gap, built["pmc_thesiscal"].gap
    return {
        "pmc_primary_norm": float(np.linalg.norm(primary)),
        "pmc_thesiscal_norm": float(np.linalg.norm(thesis)),
        "norm_of_difference": float(np.linalg.norm(primary - thesis)),
        "cosine_between": float(
            primary @ thesis / (np.linalg.norm(primary) * np.linalg.norm(thesis))
        ),
    }


def persist_index(item: BuiltIndex, path: Path, queries: np.ndarray, truth: np.ndarray) -> dict:
    """Write one index and describe it (size, build cost, gap, and the reload check)."""
    save_index(item.index.index, path)
    size = path.stat().st_size
    n_vectors = item.index.index.ntotal
    return {
        "path": str(path),
        "file_bytes": size,
        "file_bytes_per_vector": size / n_vectors,
        "code_bytes_per_vector": item.index.bytes_per_vec(),
        "sha256": sha256_file(path),
        "n_vectors": n_vectors,
        "n_calibration_text": item.n_calibration,
        "gap_norm": None if item.gap is None else float(np.linalg.norm(item.gap)),
        "build_seconds": item.build_seconds,
        **verify_persisted(item, path, queries, truth),
    }


def build() -> dict:
    """Persist the three indexes (PREREG sec. 4) and describe them."""
    features = load_features()
    manifest = load_manifest_r()
    built = build_indexes(features, [row["cocoid"] for row in manifest])
    if built["pmc_primary"].n_calibration != N_CALIBRATION_PRIMARY:
        raise ValueError(f"primary calibration set has {built['pmc_primary'].n_calibration} images")
    truth = compute_ground_truth(features.text, features.image, top_k=config.TOPK_EVAL)
    entries = {
        name: persist_index(item, index_path(name), features.text, truth)
        for name, item in built.items()
    }
    meta = {
        "n_db": len(features.cocoids),
        "dim": int(features.image.shape[1]),
        "nlist": config.NLIST,
        "seed": config.INDEX_SEED,
        "alpha": config.PMC_ALPHA,
        "faiss": faiss.__version__,
        "faiss_threads": faiss.omp_get_max_threads(),
        "calibration": {
            "vanilla": "none (normalized database)",
            "pmc_primary": "cached text embeddings of the images NOT in manifest_R (cocoid match)",
            "pmc_thesiscal": "cached text embeddings of all 5,000 images (thesis protocol)",
        },
        "manifest_R": {
            "path": str(MANIFEST_R),
            "sha256": sha256_file(MANIFEST_R),
            "n": len(manifest),
        },
        "gap": gap_report(built),
        "indexes": entries,
        "anchor_consistent": anchor_consistency(entries),
        "generated_utc": utc_now(),
    }
    write_json_atomic(INDEXES_META_JSON, meta)
    return meta


# --------------------------------------------------------------------------- oracle


def oracle_report(items: Sequence[tuple[int, str]], rows: Mapping[str, Mapping]) -> dict:
    """Direct-query oracle over (gold cocoid, query text) items: the share whose gold image is in
    each ranking's top K, and ANN fidelity = mean |top-100 ∩ exact top-100| / 100."""
    lists = {key: [rows[sha256_hex(text)][key] for _, text in items] for key in RANK_KEYS}
    gold = [cocoid for cocoid, _ in items]
    exact = lists["exact"]
    return {
        "n_items": len(items),
        "gold_in_topk": {
            key: {
                str(k): sum(g in ranked[:k] for g, ranked in zip(gold, per_item, strict=True))
                / len(items)
                for k in config.K_LIST
            }
            for key, per_item in lists.items()
        },
        "ann_fidelity": {
            key: sum(
                len(set(ranked) & set(truth)) / len(truth)
                for ranked, truth in zip(per_item, exact, strict=True)
            )
            / len(items)
            for key, per_item in lists.items()
            if key != "exact"
        },
    }


def load_ranking_rows(path: Path, wanted: set[str]) -> dict[str, dict]:
    return {row["text_sha256"]: row for row in read_jsonl(path) if row["text_sha256"] in wanted}


def oracle() -> dict:
    """Rank the gold caption of every R item (no carrier) and score it against its gold image."""
    items = [(row["cocoid"], row["gold_caption"]) for row in load_manifest_r()]
    run = rank_texts([text for _, text in items], RANKINGS, load_tools)
    rows = load_ranking_rows(RANKINGS, {sha256_hex(text) for _, text in items})
    report = {
        "texts": "gold caption of each R item (manifest_R.jsonl), embedded as is, no carrier",
        "k_list": list(config.K_LIST),
        **oracle_report(items, rows),
        "rank_run": run,
        "generated_utc": utc_now(),
    }
    write_json_atomic(ORACLE_JSON, report)
    return report


# --------------------------------------------------------------------------- rank-missing


def arm_query_texts(arm: str) -> list[str]:
    """Texts the arm executes (and the R gold captions), from `python -m e2e.score collect`. It
    runs in its own process: the scorer loads SHARP's `src`, this process must never hold it."""
    with tempfile.TemporaryDirectory() as directory:
        queries = Path(directory) / "queries.jsonl"
        subprocess.run(
            [sys.executable, "-m", "e2e.score", "collect", "--arms", arm, "--out", str(queries)],
            check=True,
            cwd=config.THESIS_EXP_ROOT,
        )
        return read_input_texts(queries)


def rank_missing(
    texts: Sequence[str],
    rankings: Path,
    cl_rankings: Path,
    load_tools: Callable[[], tuple[Embed, Rank]],
) -> dict:
    """Append to `cl_rankings` the texts that neither it nor `rankings` holds (deduped by
    text_sha256; `rankings` is never written). Timing goes to the file beside `cl_rankings`."""
    held = load_ranked_hashes(rankings)
    missing = [text for text in texts if text and sha256_hex(text) not in held]
    cl_rankings.parent.mkdir(parents=True, exist_ok=True)
    return {"n_missing_from_main": len(set(missing)), **rank_texts(missing, cl_rankings, load_tools)}


# --------------------------------------------------------------------------- CLI


def write_gate(report: dict, path: Path) -> int:
    write_json_atomic(path, report)
    logger.info("%s: %s -> %s", report["gate"], "PASS" if report["pass"] else "FAIL", path)
    return 0 if report["pass"] else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m e2e.retrieval", description=__doc__.splitlines()[0]
    )
    commands = parser.add_subparsers(dest="command", required=True)
    encoder = commands.add_parser("gate-encoder", help="PREREG 7.2 encoder check")
    encoder.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    commands.add_parser("gate-anchor", help="PREREG 7.1 reproduction anchor")
    commands.add_parser("build", help="persist the three indexes")
    rank = commands.add_parser("rank", help="append rankings for the texts of a JSONL file")
    rank.add_argument("--in", dest="in_path", type=Path, required=True)
    rank.add_argument("--out", dest="out_path", type=Path, default=RANKINGS)
    commands.add_parser("oracle", help="rank the R gold captions and score them")
    commands.add_parser("c3", help="control C3: random-direction index + agent-A rankings")
    missing = commands.add_parser(
        "rank-missing", help="rank an arm's queries absent from rankings.jsonl into results/cl/"
    )
    missing.add_argument("--arm", choices=sorted(config.BACKBONES), required=True)
    missing.add_argument("--out", dest="out_path", type=Path, default=CL_RANKINGS)
    missing.add_argument(
        "--queries", type=Path, default=None, help="rank this JSONL's texts instead of the arm's"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    faiss.omp_set_num_threads(1)
    if args.command == "gate-encoder":
        return write_gate(gate_encoder(args.device), GATE_ENCODER_JSON)
    if args.command == "gate-anchor":
        return write_gate(gate_anchor(), GATE_ANCHOR_JSON)
    if args.command == "build":
        meta = build()
        logger.info(
            "indexes -> %s (anchor_consistent=%s)", INDEXES_META_JSON, meta["anchor_consistent"]
        )
        return 0 if meta["anchor_consistent"] is not False else 1
    if args.command == "rank":
        run = rank_texts(read_input_texts(args.in_path), args.out_path, load_tools)
        logger.info("rank: %s", json.dumps(run))
        return 0
    if args.command == "c3":
        from e2e import retrieval_c3  # noqa: PLC0415

        features = load_features()
        run = retrieval_c3.run_c3(
            features,
            [row["cocoid"] for row in load_manifest_r()],
            retrieval_c3.agent_a_texts(),
            lambda: make_embedder(load_encoder("cpu")),
            index_path(retrieval_c3.C3_NAME),
            retrieval_c3.C3_META,
            retrieval_c3.RANKINGS_C3,
            retrieval_c3.EXISTING_RANKINGS,
        )
        logger.info("c3: %s", json.dumps(run))
        return 0
    if args.command == "rank-missing":
        texts = (
            read_input_texts(args.queries) if args.queries else arm_query_texts(args.arm)
        )
        run = rank_missing(texts, RANKINGS, args.out_path, load_tools)
        logger.info("rank-missing: %s", json.dumps(run))
        return 0
    run = oracle()["rank_run"]
    logger.info("oracle -> %s (rank: %s)", ORACLE_JSON, json.dumps(run))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
