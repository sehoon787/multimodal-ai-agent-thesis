"""SHARP N-best extraction for synthesized BFCL-live wavs (PREREG_SBL sec 3).

Venv: /Users/sehunkim/.cache/pmc_sharp_e2e_venv (openai-whisper 20250625).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import common as C

N_CANDIDATES = 5
TASK_PREFIX = "bfcl_live_"


def nbest_record(utt_id: str, category: str, wav_path: str, candidates: List[Dict[str, Any]]) -> Dict[str, Any]:
    """SHARP N-best file content; 5 candidates required, rank 0 = 1-best (SHARP convention)."""
    if len(candidates) != N_CANDIDATES:
        raise ValueError(f"{utt_id}: expected {N_CANDIDATES} candidates, got {len(candidates)}")
    for key in ("text", "logp_asr", "avg_logprob", "rank"):
        if any(key not in c for c in candidates):
            raise ValueError(f"{utt_id}: candidate missing {key!r}")
    return {"utt_id": utt_id, "task": TASK_PREFIX + category, "path": wav_path, "candidates": candidates}


def serialize(record: Dict[str, Any]) -> bytes:
    """Same serialization as SHARP's stage0 (indent=2, ensure_ascii=False)."""
    return json.dumps(record, ensure_ascii=False, indent=2).encode("utf-8")


def is_complete(path: Path) -> bool:
    try:
        rec = json.loads(path.read_text(encoding="utf-8"))
        return len(rec["candidates"]) == N_CANDIDATES
    except (OSError, ValueError, KeyError):
        return False


def decode_items(items: List[Dict[str, Any]], out_dir: Path, decoder=None) -> Dict[str, int]:
    """items: dicts with id, category, path. Resume-safe; returns counts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    done = skipped = 0
    todo = [it for it in items if not is_complete(out_dir / f"{C.safe_id(it['id'])}.json")]
    skipped = len(items) - len(todo)
    if todo and decoder is None:
        from .speech_bridge import SharpDecoder  # noqa: PLC0415
        decoder = SharpDecoder()
    t0 = time.time()
    for i, it in enumerate(todo, 1):
        rec = nbest_record(it["id"], it["category"], it["path"], decoder.nbest(Path(it["path"])))
        C.atomic_write_bytes(out_dir / f"{it['id']}.json", serialize(rec))
        done += 1
        if i % 25 == 0 or i == len(todo):
            print(f"[asr] {i}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
    return {"done": done, "skipped": skipped}


def synth_items(category: str, synth_manifest: Optional[Path]) -> List[Dict[str, Any]]:
    p = synth_manifest or C.RESULTS / f"synthesis_manifest_{category}.jsonl"
    return [{"id": r["id"], "category": category, "path": r["path"]} for r in C.read_jsonl(p)]


def cmd_run(a) -> None:
    items = synth_items(a.category, a.synth_manifest)
    out = Path(a.nbest_root) / a.category
    print(decode_items(items, out))


def cmd_decode(a) -> None:  # internal: used by gate A subprocesses
    items = json.loads(Path(a.items).read_text(encoding="utf-8"))
    decode_items(items, Path(a.out))


def cmd_determinism(a) -> None:
    rows, wav_index = [], {}
    for cat in C.CATEGORIES:
        p = C.RESULTS / f"synthesis_manifest_{cat}.jsonl"
        if p.exists():
            for r in C.read_jsonl(p):
                rows.append({"id": r["id"], "category": cat, "path": r["path"]})
    sample = C.gate_a_sample(rows)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        (td / "items.json").write_text(json.dumps(sample), encoding="utf-8")
        for tag in ("a", "b"):
            subprocess.run([sys.executable, "-m", "bfcl_live.asr", "_decode", "--items", str(td / "items.json"),
                            "--out", str(td / tag)], check=True, cwd=C.ROOT)
        names = [f"{s['id']}.json" for s in sample]
        res = C.compare_dirs(td / "a", td / "b", names)
    res.update(gate="A", seed=C.SEED_GATE_A, ids=[s["id"] for s in sample],
               note="two fresh processes, byte-compared")
    C.atomic_write_bytes(C.RESULTS / "gate_asr_determinism.json",
                         json.dumps(res, indent=2).encode("utf-8"))
    print({k: res[k] for k in ("n", "n_identical", "pass")})
    if not res["pass"]:
        raise SystemExit(1)


def word_edit_distance(ref: List[str], hyp: List[str]) -> int:
    d = list(range(len(hyp) + 1))
    for i, x in enumerate(ref, 1):
        prev, d[0] = d[0], i
        for j, y in enumerate(hyp, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
    return d[-1]


def corpus_wer(pairs: List[tuple], norm) -> Dict[str, Any]:
    errs = words = 0
    for ref, hyp in pairs:
        r, h = norm(ref).split(), norm(hyp).split()
        errs += word_edit_distance(r, h)
        words += len(r)
    return {"n_utts": len(pairs), "n_ref_words": words, "n_errors": errs,
            "wer": errs / words if words else None}


def cmd_wer(a) -> None:
    from .speech_bridge import normalize  # noqa: PLC0415
    out = {"normalizer": "sharp vab.norm (lowercase, strip punctuation, collapse whitespace; numerals not expanded)",
           "categories": {}}
    for cat in C.CATEGORIES:
        mp = C.RESULTS / f"manifest_{cat}.jsonl"
        if not mp.exists():
            continue
        pairs = []
        for r in C.read_jsonl(mp):
            f = Path(a.nbest_root) / cat / f"{r['id']}.json"
            if is_complete(f):
                pairs.append((r["text"], json.loads(f.read_text(encoding="utf-8"))["candidates"][0]["text"]))
        out["categories"][cat] = corpus_wer(pairs, normalize)
    C.atomic_write_bytes(C.RESULTS / "asr_wer.json", json.dumps(out, indent=2).encode("utf-8"))
    print(json.dumps(out["categories"]))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="bfcl_live.asr")
    sub = ap.add_subparsers(dest="cmd", required=True)
    nb = str(C.DATA_ROOT / "nbest")
    r = sub.add_parser("run")
    r.add_argument("--category", required=True, choices=C.CATEGORIES)
    r.add_argument("--synth-manifest", type=Path, default=None)
    r.add_argument("--nbest-root", default=nb)
    r.set_defaults(f=cmd_run)
    d = sub.add_parser("_decode")
    d.add_argument("--items", required=True)
    d.add_argument("--out", required=True)
    d.set_defaults(f=cmd_decode)
    sub.add_parser("determinism").set_defaults(f=cmd_determinism)
    w = sub.add_parser("wer")
    w.add_argument("--nbest-root", default=nb)
    w.set_defaults(f=cmd_wer)
    a = ap.parse_args(argv)
    a.f(a)


if __name__ == "__main__":
    main()
