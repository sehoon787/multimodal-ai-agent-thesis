"""Shared pure helpers for the speech modules (no heavy imports)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DATA_ROOT = Path("/Volumes/Barracuda/sharp_bfcl_live")
CATEGORIES = ("simple", "multiple", "irrelevance")  # PREREG sec 2 draw order

# PREREG sec 2: index 0-7 (group order af, am, bf, bm; grade then name inside a group).
VOICES = ("af_heart", "af_bella", "am_fenrir", "am_michael",
          "bf_emma", "bf_isabella", "bm_fable", "bm_george")

SEED_GATE_T = 20261214
SEED_GATE_A = 20261215
GATE_A_N = 20
GATE_T_PER_VOICE = 3


def voice_name(voice: Any) -> str:
    """Manifest voice field (index 0-7, numeric string, or exact name) -> voice name."""
    if isinstance(voice, str) and voice in VOICES:
        return voice
    try:
        idx = int(voice)
    except (TypeError, ValueError):
        raise ValueError(f"unknown voice {voice!r}") from None
    if isinstance(voice, bool) or not 0 <= idx < len(VOICES):
        raise ValueError(f"voice index out of range: {voice!r}")
    return VOICES[idx]


def row_voice(row: Dict[str, Any]) -> str:
    """Voice of a manifest row: voice_index preferred, else the voice name."""
    return voice_name(row["voice_index"] if row.get("voice_index") is not None else row["voice"])


def lang_code(voice: str) -> str:
    """Kokoro lang code: 'a' American (af/am), 'b' British (bf/bm)."""
    return {"a": "a", "b": "b"}[voice[0]]


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)
    atomic_write_bytes(path, body.encode("utf-8"))


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_id(item_id: str) -> str:
    """Item ids become file names; reject anything that could escape the directory."""
    if not item_id or "/" in item_id or "\\" in item_id or item_id.startswith("."):
        raise ValueError(f"unsafe item id {item_id!r}")
    return item_id


def load_union(manifest_dir: Path) -> List[Dict[str, Any]]:
    """Union of manifests: concatenation in CATEGORIES order, each in manifest order; adds 'category'."""
    rows: List[Dict[str, Any]] = []
    for cat in CATEGORIES:
        p = manifest_dir / f"manifest_{cat}.jsonl"
        if p.exists():
            rows += [dict(r, category=cat) for r in read_jsonl(p)]
    return rows


def gate_t_sample(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """3 items per voice (voice index order) via one default_rng(20261214), choice w/o replacement."""
    rng = np.random.default_rng(SEED_GATE_T)
    out: List[Dict[str, Any]] = []
    for v in VOICES:
        pool = [r for r in rows if row_voice(r) == v]
        if len(pool) < GATE_T_PER_VOICE:
            raise ValueError(f"voice {v} has only {len(pool)} items in the union")
        out += [pool[i] for i in sorted(rng.choice(len(pool), GATE_T_PER_VOICE, replace=False))]
    return out


def gate_a_sample(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """20 utterances via default_rng(20261215), choice w/o replacement over the union order."""
    rng = np.random.default_rng(SEED_GATE_A)
    return [rows[i] for i in sorted(rng.choice(len(rows), min(GATE_A_N, len(rows)), replace=False))]


def compare_dirs(ref: Path, other: Path, names: List[str]) -> Dict[str, Any]:
    """Byte-compare same-named files in two directories."""
    per = {}
    for n in names:
        a, b = ref / n, other / n
        per[n] = a.exists() and b.exists() and a.read_bytes() == b.read_bytes()
    return {"n": len(names), "n_identical": sum(per.values()), "pass": all(per.values()) and bool(names),
            "per_file": per}
