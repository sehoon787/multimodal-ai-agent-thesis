"""Paths, seeds and constants for the PMC x SHARP end-to-end 2x2 experiment.

PREREG.md (v1.1) is the contract; every value it fixes is copied from it verbatim. Every path
constant NAME can be overridden by an environment variable of the same name. This module imports
neither thesis repo's `src` (both ship a top-level package called `src`).

TOOLS is shared by every prompt: treat it as read-only (deep-copy before editing a record).
"""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path


def _path(name: str, default: Path) -> Path:
    """`default`, unless the environment variable `name` overrides it."""
    return Path(os.environ.get(name, default))


# --------------------------------------------------------------------------- paths

_MY_RESEARCH = Path(__file__).resolve().parents[4]

THESIS_EXP_ROOT = _path("THESIS_EXP_ROOT", Path(__file__).resolve().parents[1])
DATA_ROOT = _path("DATA_ROOT", Path("/Volumes/Barracuda/pmc_sharp_e2e"))
SHARP_ROOT = _path("SHARP_ROOT", _MY_RESEARCH / "icassp2027" / "current" / "sharp_slu")
PMC_ROOT = _path("PMC_ROOT", _MY_RESEARCH / "cikm2026" / "current" / "pmc_crossmodal")

RESULTS_DIR = _path("RESULTS_DIR", THESIS_EXP_ROOT / "results")

# SpokenCOCO (whybe-choi/SpokenCOCOA2IRetrieval): qrels + 7 query shards (id, audio{bytes,path}).
N_QUERY_SHARDS = 7
SPOKENCOCO_DIR = _path("SPOKENCOCO_DIR", DATA_ROOT / "data" / "spokencoco")
QRELS = _path("QRELS", SPOKENCOCO_DIR / "qrels.parquet")
QUERY_SHARDS_GLOB = str(SPOKENCOCO_DIR / "queries" / f"test-*-of-{N_QUERY_SHARDS:05d}.parquet")
KARPATHY_JSON = _path(
    "KARPATHY_JSON",
    PMC_ROOT / "data" / "raw" / "mscoco_karpathy" / "karpathy" / "dataset_coco.json",
)

# PMC MSCOCO-5K CLIP ViT-B/32 features (5000 x 512, unnormalized); the json is the cocoid order.
_PMC_FEATURES_DIR = PMC_ROOT / "data" / "features"
PMC_IMAGE_FEATURES = _path(
    "PMC_IMAGE_FEATURES", _PMC_FEATURES_DIR / "mscoco_karpathy_val5k_clip_image_seed42.npy"
)
PMC_IMAGE_IDS_JSON = _path(
    "PMC_IMAGE_IDS_JSON", _PMC_FEATURES_DIR / "mscoco_karpathy_val5k_clip_image_seed42.json"
)
PMC_TEXT_FEATURES = _path(
    "PMC_TEXT_FEATURES", _PMC_FEATURES_DIR / "mscoco_karpathy_val5k_clip_text_seed42.npy"
)
PMC_TEXT_IDS_JSON = _path(
    "PMC_TEXT_IDS_JSON", _PMC_FEATURES_DIR / "mscoco_karpathy_val5k_clip_text_seed42.json"
)
PMC_NPROBE_SWEEP_CSV = _path(
    "PMC_NPROBE_SWEEP_CSV", PMC_ROOT / "results" / "nprobe_sweep_pivot.csv"
)

# N set: SHARP's BFCL-irrelevance gold + cached Whisper small.en 5-best.
BFCL_IRRELEVANCE_GOLD = _path(
    "BFCL_IRRELEVANCE_GOLD",
    SHARP_ROOT / "results" / "sources" / "bfcl" / "bfcl_irrelevance_gold.json",
)
BFCL_IRRELEVANCE_NBEST_DIR = _path(
    "BFCL_IRRELEVANCE_NBEST_DIR", SHARP_ROOT / ".cache" / "nbest" / "bfcl" / "bfcl_irrelevance"
)

# Large artifacts (external volume).
WAV_R_DIR = _path("WAV_R_DIR", DATA_ROOT / "wav" / "R")
NBEST_R_DIR = _path("NBEST_R_DIR", DATA_ROOT / "nbest" / "R")
GEN_DIR = _path("GEN_DIR", DATA_ROOT / "gen")
LOG_DIR = _path("LOG_DIR", DATA_ROOT / "logs")
HF_HOME = _path("HF_HOME", DATA_ROOT / "hf_home")

FFMPEG = os.environ.get("FFMPEG") or shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"

# --------------------------------------------------------------------------- seeds, sizes

SAMPLE_SEED = 20261124
CARRIER_SEED = 20261125
INDEX_SEED = 42
BOOT_SEED = 0
BOOT_DRAWS = 2000

N_R = 1000
NBEST_SIZE = 5
WAV_SAMPLE_RATE = 16000

# PREREG sec. 2: text carriers prefixed to every ASR hypothesis of an R item.
CARRIERS = (
    "Show me photos of",
    "Find pictures of",
    "Search my photos for",
    "I'm looking for an image of",
    "Can you find a picture of",
)

# PREREG sec. 2: N items whose question text matches this (case-insensitively) are dropped.
EXCLUSION_REGEX = r"\b(photos?|pictures?|images?|pics?|sounds?|audio|music|songs?|videos?|clips?)\b"
EXCLUSION_RE = re.compile(EXCLUSION_REGEX, re.IGNORECASE)

# --------------------------------------------------------------------------- agent

# PREREG sec. 3 (v1.1): BFCL JSON function format ("dict" is the parameters type SHARP's BFCL
# records use), one required string parameter each, no optional parameters. The function
# descriptions are PREREG's wording; PREREG gives no parameter-level description, so the
# `query` descriptions below are this file's own (symmetric) wording.
TOOLS = [
    {
        "name": "search_images",
        "description": (
            "Search the user's photo library for images that match a natural-language description."
        ),
        "parameters": {
            "type": "dict",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "A natural-language description of the images to find.",
                }
            },
            "required": ["query"],
        },
    },
    {
        "name": "search_audio",
        "description": (
            "Search the sound library for audio clips that match a natural-language description "
            "of a sound."
        ),
        "parameters": {
            "type": "dict",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "A natural-language description of the sound to find.",
                }
            },
            "required": ["query"],
        },
    },
]

# Keys match scripts/pipeline/vab_colab_batch.py MODELS (the thesis Ch.4 backbones).
BACKBONES = {
    "qwen35_08b": "Qwen/Qwen3.5-0.8B",
    "llama3b": "meta-llama/Llama-3.2-3B-Instruct",
    "qwen35_9b": "Qwen/Qwen3.5-9B",  # ADDENDUM_9B.md: Colab L4/A100 only
}
MAX_NEW_TOKENS = 128

# Which gate's escalations the PRIMARY config uses, per arm ("a1" = decline-aware, "plain"). The other
# gate is S1; S2 = PRIMARY + M1 guard. qwen35_9b (ADDENDUM_9B.md, post hoc) adopts the plain gate.
PRIMARY_BY_ARM = {"qwen35_08b": "a1", "llama3b": "a1", "qwen35_9b": "plain"}

# --------------------------------------------------------------------------- retrieval

NLIST = 71  # ceil(sqrt(5000))
NPROBE_NORERANK = 16
NPROBE_RERANK = 64
RERANK_CAND = 400
TOPK_EVAL = 100
K_LIST = (1, 5, 10, 100)
PMC_ALPHA = 1.0
