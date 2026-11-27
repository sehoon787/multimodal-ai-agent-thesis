"""CPU tests for the speech modules; no real items, no models (real-model test needs SBL_REAL_MODELS=1)."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bfcl_live import asr, common as C  # noqa: E402


def fake_cands():
    return [{"text": f"t{i}", "logp_asr": -float(i), "avg_logprob": -0.1 * i, "rank": i} for i in range(5)]


def test_voice_mapping():
    assert [C.voice_name(i) for i in range(8)] == list(C.VOICES)
    assert C.voice_name("3") == "am_michael" and C.voice_name("bm_george") == "bm_george"
    assert [C.lang_code(v) for v in C.VOICES] == list("aaaabbbb")
    for bad in (8, -1, "zz", None, True):
        with pytest.raises(ValueError):
            C.voice_name(bad)


def test_row_voice_prefers_index():
    assert C.row_voice({"voice_index": 3, "voice": "af_heart"}) == "am_michael"
    assert C.row_voice({"voice": "bm_fable"}) == "bm_fable"
    assert C.row_voice({"voice_index": 0, "voice": "af_heart"}) == "af_heart"


def test_nbest_schema():
    rec = asr.nbest_record("u1", "simple", "/x/u1.wav", fake_cands())
    assert list(rec) == ["utt_id", "task", "path", "candidates"] and rec["task"] == "bfcl_live_simple"
    with pytest.raises(ValueError):
        asr.nbest_record("u1", "simple", "p", fake_cands()[:4])
    bad = fake_cands(); del bad[2]["avg_logprob"]
    with pytest.raises(ValueError):
        asr.nbest_record("u1", "simple", "p", bad)


class FakeDecoder:
    calls = 0

    def nbest(self, path):
        FakeDecoder.calls += 1
        return fake_cands()


def test_resume_skip_and_determinism_bytes(tmp_path):
    items = [{"id": f"i{k}", "category": "simple", "path": f"/w/i{k}.wav"} for k in range(3)]
    FakeDecoder.calls = 0
    assert asr.decode_items(items, tmp_path, FakeDecoder()) == {"done": 3, "skipped": 0}
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    assert asr.decode_items(items, tmp_path, FakeDecoder()) == {"done": 0, "skipped": 3}
    assert FakeDecoder.calls == 3
    (tmp_path / "i1.json").write_text("{trunc")  # incomplete file is redone
    assert asr.decode_items(items, tmp_path, FakeDecoder()) == {"done": 1, "skipped": 2}
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


def test_compare_dirs(tmp_path):
    for d in "ab":
        (tmp_path / d).mkdir()
        (tmp_path / d / "x").write_bytes(b"1")
        (tmp_path / d / "y").write_bytes(b"2")
    assert C.compare_dirs(tmp_path / "a", tmp_path / "b", ["x", "y"])["pass"]
    (tmp_path / "b" / "y").write_bytes(b"3")
    r = C.compare_dirs(tmp_path / "a", tmp_path / "b", ["x", "y"])
    assert not r["pass"] and r["n_identical"] == 1
    assert not C.compare_dirs(tmp_path / "a", tmp_path / "b", ["missing"])["pass"]


def test_gate_samples_deterministic():
    rows = [{"id": f"r{i}", "voice": i % 8, "category": "simple"} for i in range(200)]
    t = C.gate_t_sample(rows)
    assert len(t) == 24 and len({r["id"] for r in t}) == 24
    assert all(sum(C.voice_name(r["voice"]) == v for r in t) == 3 for v in C.VOICES)
    assert t == C.gate_t_sample(rows)
    a = C.gate_a_sample(rows)
    assert len(a) == 20 and a == C.gate_a_sample(rows)


def test_wer_and_safe_id():
    assert asr.word_edit_distance("a b c".split(), "a x c d".split()) == 2
    w = asr.corpus_wer([("Hello, World!", "hello world"), ("a b", "a")], lambda s: s.lower().replace(",", "").replace("!", ""))
    assert w["n_errors"] == 1 and w["n_ref_words"] == 4
    for bad in ("", "../x", "a/b", ".h"):
        with pytest.raises(ValueError):
            C.safe_id(bad)


def test_synth_resume_logic_without_model(tmp_path):
    pytest.importorskip("soundfile")
    from bfcl_live import synth
    audio = np.zeros(2400, dtype=np.float32)

    class Fake:
        n = 0
        def synth(self, text, voice):
            Fake.n += 1
            return audio

        def fallback_words(self, text, voice):
            return ["zz"] if "yo" in text else []
    rows = [{"id": "a", "text": "hi", "voice": 0}, {"id": "b", "text": "yo", "voice": "7"}]
    out = synth.synth_rows(rows, tmp_path, Fake())
    assert Fake.n == 2 and [o["voice"] for o in out] == ["af_heart", "bm_george"]
    assert out[0]["n_samples"] == 2400 and out[0]["duration_s"] == 0.1
    assert [o["n_fallback"] for o in out] == [0, 1]
    out2 = synth.synth_rows(rows, tmp_path, Fake())
    assert Fake.n == 2 and out2 == out


@pytest.mark.skipif(not os.environ.get("SBL_REAL_MODELS"), reason="real models off")
def test_real_models_smoke(tmp_path):
    from bfcl_live import synth
    out = synth.synth_rows([{"id": "s", "text": "Set the thermostat to twenty two degrees.", "voice": 0}], tmp_path)
    r = asr.decode_items([{"id": "s", "category": "simple", "path": out[0]["path"]}], tmp_path / "nb")
    assert r["done"] == 1
