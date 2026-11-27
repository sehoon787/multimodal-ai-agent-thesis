"""Read-only bridge to SHARP's own Whisper N-best code path (stage0_extract / vab)."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

SHARP_ROOT = Path("/Users/sehunkim/Desktop/proj/my-research/icassp2027/current/sharp_slu")


def _load():
    for p in (str(SHARP_ROOT / "scripts" / "pipeline"), str(SHARP_ROOT), str(SHARP_ROOT / "scripts")):
        if p not in sys.path:
            sys.path.insert(0, p)
    import stage0_extract as base  # noqa: PLC0415
    from src.experiments import vab  # noqa: PLC0415
    return base, vab


def decode_config() -> Dict[str, Any]:
    return dict(_load()[1].VAB_DECODE_CONFIG)


def normalize(text: str) -> str:
    """SHARP's text normalizer (vab.norm: lowercase, strip punctuation, collapse whitespace)."""
    return _load()[1].norm(text)


class SharpDecoder:
    """SHARP's frozen small.en beam-5 decoder; wraps stage0_extract functions unchanged."""

    def __init__(self) -> None:
        import whisper  # noqa: PLC0415
        self._whisper = whisper
        self._base, vab = _load()
        self.config = dict(vab.VAB_DECODE_CONFIG)
        self.model, self.tokenizer = self._base._load_whisper(self.config["model"])
        self.capture = self._base._ensure_whisper_beam_capture()

    def nbest(self, wav_path: Path) -> List[Dict[str, Any]]:
        w = self._whisper
        audio = w.load_audio(str(wav_path))
        mel = w.log_mel_spectrogram(w.pad_or_trim(audio), self.model.dims.n_mels)
        return self._base._whisper_nbest_candidates(self.model, self.tokenizer, mel, self.capture)
