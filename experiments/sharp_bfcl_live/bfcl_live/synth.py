"""Kokoro-82M synthesis of manifest rows (PREREG_SBL sec 2).

Venv: /Users/sehunkim/.cache/sharp_bfcl_live_tts_venv
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import tempfile
import time
from importlib import metadata
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import common as C

HF_HOME = C.DATA_ROOT / "hf_home"
REPO_ID = "hexgrad/Kokoro-82M"
REVISION = "f3ff3571791e39611d31c381e3a41a3af07b4987"
PINS = {"kokoro": "0.9.4", "misaki": "0.9.4", "torch": "2.15.0"}
SAMPLE_RATE = 24000
SPEED = 1.0
SEED = 0
ESPEAK_PREFIX = Path(os.environ.get("SBL_ESPEAK_PREFIX", "/opt/homebrew/opt/espeak-ng"))
ESPEAK_LIB = ESPEAK_PREFIX / "lib" / "libespeak-ng.dylib"
ESPEAK_DATA = ESPEAK_PREFIX / "share" / "espeak-ng-data"
SEGMENT_SPLIT = r"\n+"  # kokoro's default split_pattern


def espeak_info() -> Dict[str, str]:
    """Point misaki at the Homebrew espeak-ng (the wheel-bundled data is incomplete) and report it."""
    import espeakng_loader  # noqa: PLC0415, F401
    from phonemizer.backend.espeak.wrapper import EspeakWrapper  # noqa: PLC0415
    import misaki.espeak  # noqa: PLC0415, F401  (sets the bundled paths on import; we override after)
    if not ESPEAK_LIB.exists() or not ESPEAK_DATA.is_dir():
        raise RuntimeError(f"espeak-ng not found under {ESPEAK_PREFIX}; run: brew install espeak-ng")
    EspeakWrapper.set_library(str(ESPEAK_LIB.resolve()))
    EspeakWrapper.set_data_path(str(ESPEAK_DATA.resolve()))
    return {"version": str(EspeakWrapper().version), "library": str(ESPEAK_LIB.resolve()),
            "data_path": str(ESPEAK_DATA.resolve()),
            "fallback_path": "misaki.en.G2P(fallback=misaki.espeak.EspeakFallback) via kokoro.KPipeline"}


class CountingFallback:
    """Wraps misaki's fallback unchanged; counts invocations (one per out-of-lexicon word)."""

    def __init__(self, inner) -> None:
        self.inner, self.words = inner, []

    def __call__(self, token):
        self.words.append(token.text)
        return self.inner(token)


def snapshot_dir() -> Path:
    return Path(os.environ["HF_HOME"]) / "hub" / "models--hexgrad--Kokoro-82M" / "snapshots" / REVISION


def check_environment() -> Dict[str, str]:
    os.environ.setdefault("HF_HOME", str(HF_HOME))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")  # the pinned snapshot must not drift
    versions = {k: metadata.version(k) for k in PINS}
    bad = {k: v for k, v in versions.items() if not v.startswith(PINS[k])}
    if bad:
        raise RuntimeError(f"package pin mismatch: {bad} (want {PINS})")
    if not snapshot_dir().is_dir():
        raise RuntimeError(f"pinned weights snapshot missing: {snapshot_dir()}")
    return versions


def is_complete(path: Path) -> bool:
    """Complete = readable 16-bit mono 24 kHz wav with >0 frames (atomic writes avoid partials)."""
    try:
        import soundfile as sf  # noqa: PLC0415
        info = sf.info(str(path))
        return (info.samplerate == SAMPLE_RATE and info.channels == 1
                and info.subtype == "PCM_16" and info.frames > 0)
    except (OSError, RuntimeError):
        return False


class Synthesizer:
    def __init__(self) -> None:
        self.versions = check_environment()
        self.espeak = espeak_info()
        self._pipes: Dict[str, Any] = {}

    def _pipe(self, voice: str):
        lc = C.lang_code(voice)
        if lc not in self._pipes:
            from kokoro import KPipeline  # noqa: PLC0415
            pipe = KPipeline(lang_code=lc, repo_id=REPO_ID)
            if pipe.g2p.fallback is None:
                raise RuntimeError("misaki espeak fallback is not active; OOV words would be dropped")
            pipe.g2p.fallback = CountingFallback(pipe.g2p.fallback)
            self._pipes[lc] = pipe
        return self._pipes[lc]

    def fallback_words(self, text: str, voice: str) -> List[str]:
        """Words that take the espeak-ng fallback (g2p only, no audio), segmented as kokoro does."""
        import re  # noqa: PLC0415
        pipe = self._pipe(voice)
        pipe.g2p.fallback.words = []
        for seg in re.split(SEGMENT_SPLIT, text):
            if seg.strip():
                pipe.g2p(seg)
        return list(pipe.g2p.fallback.words)

    def synth(self, text: str, voice: str):
        import numpy as np  # noqa: PLC0415
        import torch  # noqa: PLC0415
        # The first g2p pass over a text changes the torch random stream that the vocoder then
        # draws from (observed: first vs repeated synthesis of one text differ). Running g2p first and
        # seeding afterwards makes the samples a function of (text, voice) only.
        self.fallback_words(text, voice)
        torch.manual_seed(SEED)
        chunks = [r.audio.numpy() for r in self._pipe(voice)(text, voice=voice, speed=SPEED)]
        if not chunks:
            raise RuntimeError("Kokoro returned no audio")
        return np.concatenate(chunks)


def write_wav(path: Path, audio) -> None:
    import soundfile as sf  # noqa: PLC0415
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    sf.write(str(tmp), audio, SAMPLE_RATE, subtype="PCM_16", format="WAV")
    tmp.replace(path)


def synth_rows(rows: List[Dict[str, Any]], wav_dir: Path, synthesizer=None) -> List[Dict[str, Any]]:
    """Synthesize rows (id, text, voice) into wav_dir; skip complete files; return manifest rows."""
    out: List[Dict[str, Any]] = []
    t0, n_new = time.time(), 0
    for i, r in enumerate(rows, 1):
        voice = C.row_voice(r)
        path = wav_dir / f"{C.safe_id(r['id'])}.wav"
        synthesizer = synthesizer or Synthesizer()
        if not is_complete(path):
            write_wav(path, synthesizer.synth(r["text"], voice))
            n_new += 1
        import soundfile as sf  # noqa: PLC0415
        n = sf.info(str(path)).frames
        words = synthesizer.fallback_words(r["text"], voice)
        out.append({"id": r["id"], "voice": voice, "n_fallback": len(words), "fallback_words": words, "path": str(path), "sha256": C.sha256_file(path),
                    "duration_s": round(n / SAMPLE_RATE, 4), "n_samples": n})
        if i % 25 == 0 or i == len(rows):
            print(f"[synth] {i}/{len(rows)} new={n_new} {time.time() - t0:.0f}s", flush=True)
    return out


def category_of(manifest: Path) -> str:
    return manifest.stem.removeprefix("manifest_")


def cmd_run(a) -> None:
    manifest = Path(a.manifest)
    cat = category_of(manifest)
    start = dt.datetime.now(dt.timezone.utc).isoformat()
    versions = check_environment()
    rows = C.read_jsonl(manifest)
    res_dir = Path(a.results_dir)
    out = synth_rows(rows, Path(a.wav_root) / cat)
    C.write_jsonl(res_dir / f"synthesis_manifest_{cat}.jsonl", out)
    voices_used = sorted({o["voice"] for o in out})
    meta = {"category": cat, "manifest": str(manifest), "manifest_sha256": C.sha256_file(manifest),
            "n_items": len(out), "espeak_ng": espeak_info(),
            "n_fallback_total": sum(o["n_fallback"] for o in out),
            "n_items_with_fallback": sum(o["n_fallback"] > 0 for o in out), "packages": dict(versions, spacy=metadata.version("spacy"),
                             en_core_web_sm=metadata.version("en_core_web_sm")), "repo_id": REPO_ID, "weights_revision": REVISION,
            "speed": SPEED, "seed": SEED, "sample_rate": SAMPLE_RATE, "subtype": "PCM_16",
            "voice_file_sha256": {v: C.sha256_file(snapshot_dir() / "voices" / f"{v}.pt") for v in voices_used},
            "start_utc": start, "end_utc": dt.datetime.now(dt.timezone.utc).isoformat()}
    C.atomic_write_bytes(res_dir / f"synthesis_meta_{cat}.json", json.dumps(meta, indent=2).encode("utf-8"))
    print(f"[synth] wrote {len(out)} rows for {cat}")


def cmd_synth_subset(a) -> None:  # internal: run in a fresh process by gate T
    rows = json.loads(Path(a.items).read_text(encoding="utf-8"))
    synth_rows(rows, Path(a.out))


def cmd_determinism(a) -> None:
    sample = C.gate_t_sample(C.load_union(C.RESULTS))
    names = [f"{s['id']}.wav" for s in sample]
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        (td / "items.json").write_text(json.dumps(sample), encoding="utf-8")
        for tag in ("a", "b"):
            subprocess.run([sys.executable, "-m", "bfcl_live.synth", "_synth_subset", "--items",
                            str(td / "items.json"), "--out", str(td / tag)], check=True, cwd=C.ROOT)
        res = C.compare_dirs(td / "a", td / "b", names)
        run_sha = {r["id"]: r["sha256"] for cat in C.CATEGORIES
                   for r in (C.read_jsonl(C.RESULTS / f"synthesis_manifest_{cat}.jsonl")
                             if (C.RESULTS / f"synthesis_manifest_{cat}.jsonl").exists() else [])}
        vs_run = {s["id"]: C.sha256_file(td / "a" / f"{s['id']}.wav") == run_sha[s["id"]]
                  for s in sample if s["id"] in run_sha}
    res["vs_run_output"] = {"n": len(vs_run), "n_identical": sum(vs_run.values())}
    res["pass"] = res["pass"] and all(vs_run.values())
    res.update(gate="T", seed=C.SEED_GATE_T, per_voice=C.GATE_T_PER_VOICE,
               items=[{"id": s["id"], "voice": C.row_voice(s)} for s in sample],
               note="two fresh processes, byte-compared")
    C.atomic_write_bytes(C.RESULTS / "gate_tts_determinism.json", json.dumps(res, indent=2).encode("utf-8"))
    print({k: res[k] for k in ("n", "n_identical", "pass")})
    if not res["pass"]:
        raise SystemExit(1)


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(prog="bfcl_live.synth")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--manifest", required=True)
    r.add_argument("--wav-root", default=str(C.DATA_ROOT / "wav"))
    r.add_argument("--results-dir", default=str(C.RESULTS))
    r.set_defaults(f=cmd_run)
    s = sub.add_parser("_synth_subset")
    s.add_argument("--items", required=True)
    s.add_argument("--out", required=True)
    s.set_defaults(f=cmd_synth_subset)
    sub.add_parser("determinism").set_defaults(f=cmd_determinism)
    a = ap.parse_args(argv)
    a.f(a)


if __name__ == "__main__":
    main()
