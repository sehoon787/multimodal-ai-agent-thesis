"""PREREG_SBL secs 1-2: the (a)-(f) pool, the samples, the voices and the manifests.

    python -m bfcl_live.sample

1. Reads results/eligible_<category>.json, the rule (a)-(d) pools of bfcl_live/data_card.py.
2. Applies rule (e) (simple, multiple: a possible answer with exactly one gold call), then rule (f):
   the final user text, lowercased with whitespace collapsed, equals no string value of SHARP's
   results/sources/bfcl/*_gold.json. Every exclusion is recorded.
3. Draws from the (a)-(f) pool: simple takes every item (sorted); multiple and irrelevance shuffle
   the sorted ids with default_rng(20261211 / 20261212).permutation and take the first 500.
4. Voices: one default_rng(20261213).integers(0, 8) per item, simple then multiple then
   irrelevance, each in manifest order, indexing common.VOICES (the PREREG sec. 2 order).
5. Writes results/manifest_<category>.jsonl rows {id, category, text, voice_index, voice}
   (DEVIATIONS_SBL.md), then results/sample_provenance.json (sha256 of data_card.py, of the source
   files, of the (a)-(d) files as read and of the (a)-(f) files as written; exclusions, seeds,
   counts), and last rewrites results/eligible_<category>.json to the (a)-(f) pool (PREREG v1.1).

Write-once: the run refuses to start when a manifest or the provenance file exists, because it
rewrites the eligible files it reads (to sample again, regenerate them with data_card.py first).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from . import common as C
from . import data_card
from .records import SINGLE_CALL_CATEGORIES, load_source, source_files
from .sharp_bridge import BFCL_GOLD_DIR

SAMPLE_N = 500
SAMPLE_SEEDS = {"multiple": 20261211, "irrelevance": 20261212}  # simple: every pool item
VOICE_SEED = 20261213
PROVENANCE = "sample_provenance.json"


class RefusedError(RuntimeError):
    """A manifest or the provenance file already exists (sampling is write-once)."""


@dataclass(frozen=True)
class Pool:
    """One category after rules (e) and (f)."""

    eligible_bytes: bytes  # results/eligible_<category>.json as read: the (a)-(d) pool
    texts: Mapping[str, str]  # id -> final user message, for every (a)-(d) id
    ids: list[str]  # the (a)-(f) pool, sorted
    excluded: list[dict[str, str]]


def normalize(text: str) -> str:
    """Rule (f) normalization: lowercase, whitespace collapsed."""
    return " ".join(str(text).lower().split())


def _string_values(node: Any) -> Iterator[str]:
    if isinstance(node, str):
        yield node
    elif isinstance(node, list):
        for value in node:
            yield from _string_values(value)
    elif isinstance(node, dict):
        for value in node.values():
            yield from _string_values(value)


def gold_strings(paths: Sequence[Path]) -> set[str]:
    """Every string value (dict keys excluded) of the given JSON files, normalized."""
    return {
        normalize(s)
        for path in paths
        for s in _string_values(json.loads(Path(path).read_text(encoding="utf-8")))
    }


def apply_rules(
    category: str,
    ids: Sequence[str],
    texts: Mapping[str, str],
    answers: Mapping[str, Any],
    strings: set[str],
) -> tuple[list[str], list[dict[str, str]]]:
    """(sorted (a)-(f) pool, exclusions); each exclusion names its first failing rule, e then f."""
    pool: list[str] = []
    excluded: list[dict[str, str]] = []
    for item_id in sorted(ids):
        gold = (answers.get(item_id) or {}).get("ground_truth") or []
        if category in SINGLE_CALL_CATEGORIES and len(gold) != 1:
            excluded.append({"id": item_id, "rule": "e"})
        elif normalize(texts[item_id]) in strings:
            excluded.append({"id": item_id, "rule": "f", "text_normalized": normalize(texts[item_id])})
        else:
            pool.append(item_id)
    return pool, excluded


def draw(category: str, pool: Sequence[str]) -> list[str]:
    """The sample of one category, in manifest order."""
    ids = sorted(pool)
    if category not in SAMPLE_SEEDS:
        return ids
    if len(ids) < SAMPLE_N:
        raise ValueError(f"{category}: pool of {len(ids)} is smaller than {SAMPLE_N}")
    shuffled = np.random.default_rng(SAMPLE_SEEDS[category]).permutation(np.array(ids))
    return [str(item_id) for item_id in shuffled[:SAMPLE_N]]


def assign_voices(samples: Mapping[str, Sequence[str]]) -> dict[str, list[int]]:
    """Voice indices, one draw per item in category order, each category in manifest order."""
    rng = np.random.default_rng(VOICE_SEED)
    voices: dict[str, list[int]] = {}
    for category in C.CATEGORIES:
        voices[category] = [int(rng.integers(0, len(C.VOICES))) for _ in samples[category]]
    return voices


def manifest_rows(
    category: str, sample: Sequence[str], voices: Sequence[int], texts: Mapping[str, str]
) -> list[dict[str, Any]]:
    return [
        {"id": i, "category": category, "text": texts[i], "voice_index": v, "voice": C.VOICES[v]}
        for i, v in zip(sample, voices, strict=True)
    ]


def load_pool(category: str, results: Path, data_dir: Path, strings: set[str]) -> Pool:
    eligible_bytes = (results / f"eligible_{category}.json").read_bytes()
    ids = json.loads(eligible_bytes)
    items, answers = load_source(category, data_dir)
    missing = [i for i in ids if i not in items]
    if missing:
        raise KeyError(f"{category}: eligible ids missing from the BFCL file: {missing[:3]}")
    texts = {i: data_card.final_user(items[i]) for i in ids}
    pool, excluded = apply_rules(category, ids, texts, answers, strings)
    return Pool(eligible_bytes, texts, pool, excluded)


def pool_file_bytes(pool: Pool) -> bytes:
    """The (a)-(f) eligible file, in data_card.py's format."""
    return json.dumps(pool.ids, indent=0).encode("utf-8")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _source_entry(path: Path) -> dict[str, Any]:
    return {"file": str(path), "sha256": C.sha256_file(path) if path.is_file() else None}


def category_entry(category: str, pool: Pool, sample: Sequence[str], voices: Sequence[int],
                   manifest: Path, data_dir: Path) -> dict[str, Any]:
    items_file, answers_file = source_files(category, data_dir)
    name = f"eligible_{category}.json"
    return {
        "source": {"items": _source_entry(items_file), "answers": _source_entry(answers_file)},
        "eligible_a_to_d": {"file": name, "sha256": _sha(pool.eligible_bytes), "n": len(pool.texts)},
        "excluded": pool.excluded,
        "n_excluded": {rule: sum(e["rule"] == rule for e in pool.excluded) for rule in ("e", "f")},
        "eligible_a_to_f": {"file": name, "sha256": _sha(pool_file_bytes(pool)), "n": len(pool.ids)},
        "sample": {"n": len(sample), "seed": SAMPLE_SEEDS.get(category)},
        "manifest": {"file": manifest.name, "sha256": C.sha256_file(manifest)},
        "voice_counts": dict(sorted(Counter(C.VOICES[v] for v in voices).items())),
    }


def run(results: Path, data_dir: Path, gold_dir: Path) -> dict[str, Any]:
    """The whole step (see the module docstring); returns the provenance it wrote."""
    results = Path(results)
    existing = sorted(p.name for p in results.glob("manifest_*.jsonl"))
    existing += [PROVENANCE] if (results / PROVENANCE).exists() else []
    if existing:
        raise RefusedError(f"sampling is write-once and {results} already holds {existing}")
    gold_files = sorted(Path(gold_dir).glob("*_gold.json"))
    if not gold_files:
        raise FileNotFoundError(f"no *_gold.json under {gold_dir}")
    strings = gold_strings(gold_files)
    pools = {c: load_pool(c, results, data_dir, strings) for c in C.CATEGORIES}
    samples = {c: draw(c, pools[c].ids) for c in C.CATEGORIES}
    voices = assign_voices(samples)
    categories = {}
    for c in C.CATEGORIES:
        manifest = results / f"manifest_{c}.jsonl"
        C.write_jsonl(manifest, manifest_rows(c, samples[c], voices[c], pools[c].texts))
        categories[c] = category_entry(c, pools[c], samples[c], voices[c], manifest, data_dir)
    provenance = {
        "prereg": "PREREG_SBL.md v1.1 secs 1-2; manifest schema per DEVIATIONS_SBL.md",
        "data_card_py": {"file": "bfcl_live/data_card.py", "sha256": C.sha256_file(Path(data_card.__file__))},
        "sharp_gold_files": {p.name: C.sha256_file(p) for p in gold_files},
        "n_gold_strings": len(strings),
        "rule_f_normalization": "lowercase, whitespace collapsed; string values only, dict keys excluded",
        "seeds": {**SAMPLE_SEEDS, "voice": VOICE_SEED},
        "voices": list(C.VOICES),
        "categories": categories,
    }
    C.atomic_write_bytes(results / PROVENANCE, (json.dumps(provenance, indent=2) + "\n").encode("utf-8"))
    for c in C.CATEGORIES:
        C.atomic_write_bytes(results / f"eligible_{c}.json", pool_file_bytes(pools[c]))
    return provenance


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m bfcl_live.sample", description=__doc__.splitlines()[0])
    parser.add_argument("--results-dir", type=Path, default=C.RESULTS)
    parser.add_argument("--data-dir", type=Path, default=data_card.DATA)
    parser.add_argument("--sharp-gold-dir", type=Path, default=BFCL_GOLD_DIR)
    args = parser.parse_args(argv)
    try:
        provenance = run(args.results_dir, args.data_dir, args.sharp_gold_dir)
    except RefusedError as error:
        print(f"[sample] REFUSED: {error}", file=sys.stderr)
        return 2
    for category, entry in provenance["categories"].items():
        print(
            f"[sample] {category}: (a)-(d) {entry['eligible_a_to_d']['n']}, excluded {entry['n_excluded']}, "
            f"pool {entry['eligible_a_to_f']['n']}, sample {entry['sample']['n']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
