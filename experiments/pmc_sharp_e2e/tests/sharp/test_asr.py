"""ASR stage tests: WER / oracle aggregation, resume skip, output schema and CLI wiring. CPU only:
no Whisper model, no audio, no network (the Whisper and ffmpeg calls are stubbed). Part of the
`sharp` group because `e2e.asr` loads SHARP's `src` through `e2e.sharp_bridge`."""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import types
from pathlib import Path
from unittest import mock

import jiwer
import pytest

from e2e import asr, config, sharp_bridge

vab = sharp_bridge.vab

# --------------------------------------------------------------------------- fixtures

# uid -> (gold caption, five candidate texts, extraction seconds). Hand-counted against vab.norm:
#   a: ref "a dog on a couch" (5 words); 1-best 1 edit (deletion), best candidate 0 edits (rank 1);
#      4 distinct normalised texts (rank 1 and 2 differ only in punctuation)
#   b: ref "two cats" (2 words); every candidate has exactly 1 edit; 4 distinct texts
#   c: ref 10 words; every candidate normalises to the reference: 0 edits, 1 distinct text
UTTERANCES = {
    "a": (
        "A dog on a couch.",
        [
            "A dog on couch.",
            "A dog on a couch",
            "a dog on a couch.",
            "the dog on a couch",
            "a dogs on a couch",
        ],
        1.5,
    ),
    "b": ("Two cats", ["2 cats", "two cat", "to cats", "two cats sat", "2 cats"], 2.5),
    "c": (
        "A man riding a wave on top of a surfboard.",
        [
            "A man riding a wave on top of a surfboard.",
            "a man riding a wave on top of a surfboard",
            "A man riding a wave on top of a surfboard",
            "a man riding a wave, on top of a surfboard.",
            "A MAN riding a wave on top of a surfboard!",
        ],
        3.0,
    ),
}


def make_row(uid: str, gold: str = "a dog on a couch") -> dict:
    return {"uid": uid, "gold_caption": gold, "wav_path": f"/audio/{uid}.wav"}


def make_candidates(texts: list[str]) -> list[dict]:
    return [
        {
            "text": text,
            "logp_asr": -0.1 * k,
            "raw_score": -1.0 - k,
            "avg_logprob": -0.1 - 0.01 * k,
            "rank": k,
            "token_spans": None,
        }
        for k, text in enumerate(texts)
    ]


def toy_rows() -> list[dict]:
    return [make_row(uid, gold) for uid, (gold, _, _) in UTTERANCES.items()]


def toy_nbests() -> list[dict]:
    return [
        {"utt_id": uid, "candidates": make_candidates(texts), "sec": sec}
        for uid, (_, texts, sec) in UTTERANCES.items()
    ]


def stub_transcribe(wav_path: str) -> list[dict]:
    """Stand-in for the Whisper decode: the toy candidates of the utterance named by the path."""
    uid = Path(wav_path).stem
    return make_candidates(UTTERANCES[uid][1])


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """A results dir holding the toy manifest, and an empty N-best dir, both wired into config."""
    results, nbest = tmp_path / "results", tmp_path / "nbest"
    results.mkdir()
    monkeypatch.setattr(config, "RESULTS_DIR", results)
    monkeypatch.setattr(config, "NBEST_R_DIR", nbest)
    manifest = "".join(json.dumps(row) + "\n" for row in toy_rows())
    (results / asr.MANIFEST_NAME).write_text(manifest, encoding="utf-8")
    return results, nbest


# --------------------------------------------------------------------------- WER aggregation


def test_word_errors_counts_edits_and_reference_words():
    assert asr.word_errors("a dog", "a dog") == (0, 2)
    assert asr.word_errors("a dog", "a big dog") == (1, 2)  # insertion
    assert asr.word_errors("a dog on a couch", "a dog on couch") == (1, 5)  # deletion
    assert asr.word_errors("two cats", "2 cats") == (1, 2)  # substitution
    assert asr.word_errors("a dog", "") == (2, 2)  # an empty hypothesis deletes every word


def test_report_aggregates_one_best_and_oracle_by_hand():
    report = asr.asr_report(toy_rows(), toy_nbests())

    # 1-best (rank 0): edits 1 + 1 + 0 over 5 + 2 + 10 reference words
    assert report["one_best"]["edits"] == 2
    assert report["one_best"]["ref_words"] == 17
    assert report["one_best"]["corpus_wer"] == pytest.approx(2 / 17)
    assert report["one_best"]["mean_utt_wer"] == pytest.approx((1 / 5 + 1 / 2 + 0) / 3)
    # oracle (fewest edits among the 5): 0 + 1 + 0
    assert report["nbest_oracle"]["edits"] == 1
    assert report["nbest_oracle"]["ref_words"] == 17
    assert report["nbest_oracle"]["corpus_wer"] == pytest.approx(1 / 17)
    assert report["nbest_oracle"]["mean_utt_wer"] == pytest.approx((0 + 1 / 2 + 0) / 3)
    # corpus WER weights by reference length, so it differs from the per-utterance mean
    assert report["one_best"]["corpus_wer"] != pytest.approx(report["one_best"]["mean_utt_wer"])


def test_corpus_wer_matches_jiwer_on_the_normalised_one_best():
    rows, nbests = toy_rows(), toy_nbests()
    references = [vab.norm(row["gold_caption"]) for row in rows]
    hypotheses = [vab.norm(nbest["candidates"][0]["text"]) for nbest in nbests]
    report = asr.asr_report(rows, nbests)
    assert report["one_best"]["corpus_wer"] == pytest.approx(jiwer.wer(references, hypotheses))


def test_one_best_is_rank_zero_not_the_best_candidate():
    report = asr.asr_report(toy_rows()[:1], toy_nbests()[:1])  # utterance a: rank 1 is perfect
    assert report["one_best"]["edits"] == 1
    assert report["nbest_oracle"]["edits"] == 0


def test_oracle_never_exceeds_one_best():
    report = asr.asr_report(toy_rows(), toy_nbests())
    assert report["nbest_oracle"]["corpus_wer"] <= report["one_best"]["corpus_wer"]
    assert report["nbest_oracle"]["mean_utt_wer"] <= report["one_best"]["mean_utt_wer"]


def test_whisper_pick_is_the_highest_length_normalised_score_first_on_ties():
    def scored(avgs: list[float]) -> list[dict]:
        return [{"avg_logprob": avg} for avg in avgs]

    assert asr.whisper_pick(scored([-0.5706, -0.6714, -0.5260, -0.5307, -0.6093])) == 2
    assert asr.whisper_pick(scored([-0.1, -0.2, -0.3, -0.4, -0.5])) == 0
    assert asr.whisper_pick(scored([-0.3, -0.1, -0.2, -0.1, -0.5])) == 1  # tie -> lowest rank


def test_whisper_pick_equals_rank_zero_when_scores_fall_with_rank():
    report = asr.asr_report(toy_rows(), toy_nbests())  # toy avg_logprob falls with rank
    assert report["whisper_pick"] == {**report["one_best"], "n_differs_from_rank0": 0}


def test_report_scores_whisper_pick_apart_from_rank_zero():
    nbests = toy_nbests()
    nbests[0]["candidates"][1]["avg_logprob"] = 0.0  # utterance a: the perfect rank 1 wins
    report = asr.asr_report(toy_rows(), nbests)

    assert report["one_best"]["edits"] == 2  # unchanged: rank 0 is still the 1-best
    assert report["whisper_pick"]["edits"] == 1  # a: 0 (was 1) + b: 1 + c: 0
    assert report["whisper_pick"]["ref_words"] == 17
    assert report["whisper_pick"]["corpus_wer"] == pytest.approx(1 / 17)
    assert report["whisper_pick"]["n_differs_from_rank0"] == 1


def test_distinct_hypotheses_are_counted_after_normalisation():
    report = asr.asr_report(toy_rows(), toy_nbests())
    distinct = report["distinct_hypotheses"]
    assert distinct["by"] == "vab.norm"
    assert distinct["per_utterance_count"] == {"1": 1, "2": 0, "3": 0, "4": 2, "5": 0}
    assert distinct["mean"] == pytest.approx((4 + 4 + 1) / 3)


def test_report_counts_utterances_and_sums_extraction_seconds():
    report = asr.asr_report(toy_rows(), toy_nbests())
    assert report["n"] == 3
    assert report["extraction_sec"]["total"] == pytest.approx(7.0)
    assert report["extraction_sec"]["mean"] == pytest.approx(7.0 / 3)
    assert report["decode_config_hash"] == vab.decode_config_hash()


def test_report_rejects_a_gold_caption_that_is_empty_after_normalisation():
    with pytest.raises(ValueError, match="empty after vab.norm"):
        asr.asr_report([make_row("a", gold="...")], toy_nbests()[:1])


# --------------------------------------------------------------------------- manifest


def test_load_manifest_keeps_file_order_and_skips_blank_lines(tmp_path):
    path = tmp_path / "manifest.jsonl"
    rows = [make_row("z"), make_row("m"), make_row("a")]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n\n", encoding="utf-8")
    assert [row["uid"] for row in asr.load_manifest(path)] == ["z", "m", "a"]


def test_load_manifest_rejects_an_empty_manifest(tmp_path):
    path = tmp_path / "manifest.jsonl"
    path.write_text("\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no rows"):
        asr.load_manifest(path)


# --------------------------------------------------------------------------- extract: resume


def test_extract_skips_an_existing_file_and_never_decodes_it(tmp_path, capsys):
    rows = toy_rows()
    sentinel = asr.nbest_path(tmp_path, "b")
    sentinel.write_text("sentinel", encoding="utf-8")
    decoded: list[str] = []

    def transcribe(wav_path: str) -> list[dict]:
        decoded.append(wav_path)
        return stub_transcribe(wav_path)

    stats = asr.extract_rows(rows, tmp_path, transcribe)

    assert decoded == ["/audio/a.wav", "/audio/c.wav"]
    assert sentinel.read_text(encoding="utf-8") == "sentinel"
    assert (stats["total"], stats["done"], stats["skipped"], stats["n_failures"]) == (3, 2, 1, 0)
    first_line = capsys.readouterr().out.splitlines()[0]
    assert first_line.startswith("[asr:extract] total=3 pending=2 ")  # files still missing
    assert f"decode_config_hash={vab.decode_config_hash()}" in first_line


def test_a_second_pass_decodes_nothing(tmp_path):
    asr.extract_rows(toy_rows(), tmp_path, stub_transcribe)
    decoded: list[str] = []

    def transcribe(wav_path: str) -> list[dict]:
        decoded.append(wav_path)
        return stub_transcribe(wav_path)

    stats = asr.extract_rows(toy_rows(), tmp_path, transcribe)

    assert decoded == []
    assert (stats["done"], stats["skipped"]) == (0, 3)


def test_a_failure_is_recorded_and_the_run_continues(tmp_path, capsys):
    def transcribe(wav_path: str) -> list[dict]:
        if wav_path == "/audio/b.wav":
            raise RuntimeError("Failed to load audio: boom\nsecond line")
        return stub_transcribe(wav_path)

    stats = asr.extract_rows(toy_rows(), tmp_path, transcribe)

    assert [failure["utt_id"] for failure in stats["failures"]] == ["b"]
    assert stats["failures"][0]["error"].startswith("RuntimeError: Failed to load audio")
    assert (stats["done"], stats["n_failures"]) == (2, 1)
    assert asr.nbest_path(tmp_path, "a").exists() and asr.nbest_path(tmp_path, "c").exists()
    assert not asr.nbest_path(tmp_path, "b").exists()  # a retry on resume will pick it up
    summary = [line for line in capsys.readouterr().out.splitlines() if "SUMMARY" in line]
    assert len(summary) == 1  # one line even though the exception message has two
    assert '"utt_id": "b"' in summary[0] and "RuntimeError" in summary[0]


def test_a_candidate_list_of_the_wrong_length_is_a_failure_and_writes_nothing(tmp_path):
    stats = asr.extract_rows(
        [make_row("a")],
        tmp_path,
        lambda wav_path: make_candidates(["only", "four", "hyps", "here"]),
    )
    assert stats["n_failures"] == 1
    assert "4 candidates, expected 5" in stats["failures"][0]["error"]
    assert not asr.nbest_path(tmp_path, "a").exists()


def test_progress_is_logged_every_n_items_with_elapsed_and_rate(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(asr, "PROGRESS_EVERY", 2)
    rows = [make_row(f"u{i}") for i in range(5)]
    asr.extract_rows(rows, tmp_path, lambda wav_path: make_candidates(["x"] * 5))
    lines = capsys.readouterr().out.splitlines()
    progress = [line for line in lines if re.search(r"\] \d+/5 ", line)]
    assert [line.split()[1] for line in progress] == ["2/5", "4/5", "5/5"]  # every 2nd and the last
    pattern = r"\[asr:extract\] \d+/5 done=\d+ skip=0 err=0 elapsed=\d+s items/h=\d+$"
    assert all(re.fullmatch(pattern, line) for line in progress)
    assert lines[-1].startswith("[asr:extract] SUMMARY ")


# --------------------------------------------------------------------------- extract: output


def test_output_file_schema(tmp_path):
    texts = ["café au lait", "cafe au lait", "coffee au lait", "cafe a lait", "café a lait"]
    asr.extract_rows([make_row("a")], tmp_path, lambda wav_path: make_candidates(texts))
    raw = asr.nbest_path(tmp_path, "a").read_text(encoding="utf-8")
    payload = json.loads(raw)

    assert set(payload) == {
        "utt_id",
        "task",
        "path",
        "candidates",
        "decode_config",
        "decode_config_hash",
        "sec",
    }
    assert payload["utt_id"] == "a"
    assert payload["task"] == "spokencoco_r"
    assert payload["path"] == "/audio/a.wav"
    assert payload["candidates"] == make_candidates(texts)
    assert payload["decode_config"] == vab.VAB_DECODE_CONFIG
    assert payload["decode_config_hash"] == vab.decode_config_hash()
    assert isinstance(payload["sec"], float) and payload["sec"] >= 0
    assert "café" in raw  # ensure_ascii=False
    assert raw.startswith('{\n  "utt_id": "a"')  # indent=2


def test_a_finished_run_leaves_no_partial_files(tmp_path):
    asr.extract_rows(toy_rows(), tmp_path, stub_transcribe)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["a.json", "b.json", "c.json"]


def test_two_processes_finishing_the_same_item_do_not_share_a_temp_file(tmp_path):
    target = asr.nbest_path(tmp_path, "a")
    real_replace = os.replace
    rival_done = False

    def replace(src, dst):
        nonlocal rival_done
        if not rival_done:
            rival_done = True
            with mock.patch("os.getpid", return_value=4242):  # the rival writes and renames first
                asr.write_json_atomic(target, {"writer": "rival"})
        real_replace(src, dst)

    with mock.patch("os.getpid", return_value=1111), mock.patch("os.replace", replace):
        asr.write_json_atomic(target, {"writer": "first"})

    assert json.loads(target.read_text(encoding="utf-8")) == {"writer": "first"}
    assert [path.name for path in tmp_path.iterdir()] == ["a.json"]


# --------------------------------------------------------------------------- wer: files


def extract_toy(nbest_dir: Path) -> None:
    asr.extract_rows(toy_rows(), nbest_dir, stub_transcribe)


def test_wer_command_reads_the_extracted_files_and_writes_the_report(workspace):
    results, nbest = workspace
    extract_toy(nbest)

    assert asr.main(["wer"]) == 0

    report = json.loads((results / "asr_wer.json").read_text(encoding="utf-8"))
    files = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(nbest.glob("*.json"))]
    assert report == {**asr.asr_report(toy_rows(), files), "n_manifest": 3}
    assert report["n"] == 3
    assert report["one_best"]["corpus_wer"] == pytest.approx(2 / 17)
    assert report["nbest_oracle"]["corpus_wer"] == pytest.approx(1 / 17)
    assert report["extraction_sec"]["total"] >= 0


def test_wer_limit_takes_the_first_rows_and_out_redirects_the_report(workspace, tmp_path):
    results, nbest = workspace
    extract_toy(nbest)
    out = tmp_path / "elsewhere" / "smoke.json"

    asr.main(["wer", "--limit", "2", "--out", str(out)])

    report = json.loads(out.read_text(encoding="utf-8"))
    assert (report["n"], report["n_manifest"]) == (2, 3)
    assert report["one_best"]["ref_words"] == 5 + 2  # rows a and b
    assert not (results / "asr_wer.json").exists()


def test_wer_refuses_a_missing_file(workspace):
    _, nbest = workspace
    extract_toy(nbest)
    asr.nbest_path(nbest, "b").unlink()
    with pytest.raises(FileNotFoundError, match=r"no N-best file for 1 of 3 rows.*\['b'\]"):
        asr.main(["wer"])


def test_wer_refuses_a_file_decoded_with_another_config(workspace):
    _, nbest = workspace
    extract_toy(nbest)
    path = asr.nbest_path(nbest, "a")
    payload = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**payload, "decode_config_hash": "deadbeef0000"}), encoding="utf-8")
    with pytest.raises(ValueError, match="deadbeef0000"):
        asr.main(["wer"])


def test_wer_refuses_a_file_that_belongs_to_another_utterance(workspace):
    _, nbest = workspace
    extract_toy(nbest)
    path = asr.nbest_path(nbest, "a")
    payload = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**payload, "utt_id": "b"}), encoding="utf-8")
    with pytest.raises(ValueError, match="N-best file of a"):
        asr.main(["wer"])


def test_wer_refuses_a_file_with_the_wrong_number_of_candidates(workspace):
    _, nbest = workspace
    extract_toy(nbest)
    path = asr.nbest_path(nbest, "c")
    payload = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(
        json.dumps({**payload, "candidates": payload["candidates"][:3]}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="N-best file of c"):
        asr.main(["wer"])


# --------------------------------------------------------------------------- cli and wiring


def test_extract_command_decodes_only_the_first_limit_rows(workspace, monkeypatch):
    _, nbest = workspace
    monkeypatch.setattr(asr, "ensure_ffmpeg", lambda: None)
    monkeypatch.setattr(asr, "make_transcriber", lambda: stub_transcribe)

    assert asr.main(["extract", "--limit", "2"]) == 0

    assert sorted(path.name for path in nbest.iterdir()) == ["a.json", "b.json"]


def stub_extract_run(monkeypatch, on_decode=None) -> list[str]:
    """Wire stubs into `extract`; the returned list collects the uid of every decoded row."""
    decoded: list[str] = []

    def transcribe(wav_path: str) -> list[dict]:
        decoded.append(Path(wav_path).stem)
        if on_decode is not None:
            on_decode(decoded[-1])
        return stub_transcribe(wav_path)

    monkeypatch.setattr(asr, "ensure_ffmpeg", lambda: None)
    monkeypatch.setattr(asr, "make_transcriber", lambda: transcribe)
    return decoded


@pytest.mark.parametrize(
    ("flags", "expected"),
    [
        ([], ["a", "b", "c"]),
        (["--reverse"], ["c", "b", "a"]),
        (["--limit", "2"], ["a", "b"]),
        (["--limit", "2", "--reverse"], ["b", "a"]),  # the first 2 rows, visited last to first
    ],
)
def test_extract_visits_rows_in_manifest_order_or_reversed(workspace, monkeypatch, flags, expected):
    decoded = stub_extract_run(monkeypatch)

    assert asr.main(["extract", *flags]) == 0

    assert decoded == expected


def test_reverse_run_skips_items_another_process_finished(workspace, monkeypatch):
    _, nbest = workspace
    nbest.mkdir()
    asr.nbest_path(nbest, "b").write_text("done before the start", encoding="utf-8")

    def forward_process_finishes_a(uid: str) -> None:
        if uid == "c":  # while c decodes, the forward process writes a
            asr.nbest_path(nbest, "a").write_text("done meanwhile", encoding="utf-8")

    decoded = stub_extract_run(monkeypatch, forward_process_finishes_a)

    assert asr.main(["extract", "--reverse"]) == 0

    assert decoded == ["c"]  # the existence check runs right before each item, not up front
    assert asr.nbest_path(nbest, "a").read_text(encoding="utf-8") == "done meanwhile"
    assert asr.nbest_path(nbest, "b").read_text(encoding="utf-8") == "done before the start"
    assert json.loads(asr.nbest_path(nbest, "c").read_text(encoding="utf-8"))["utt_id"] == "c"


def test_extract_command_exits_nonzero_when_an_item_failed(workspace, monkeypatch):
    _, nbest = workspace
    monkeypatch.setattr(asr, "ensure_ffmpeg", lambda: None)
    monkeypatch.setattr(asr, "make_transcriber", lambda: lambda wav_path: [])

    assert asr.main(["extract"]) == 1
    assert list(nbest.iterdir()) == []


@pytest.mark.parametrize("command", ["extract", "wer"])
@pytest.mark.parametrize("bad_limit", ["0", "-3", "x"])
def test_limit_must_be_a_positive_integer(command, bad_limit):
    with pytest.raises(SystemExit) as exit_info:
        asr.main([command, "--limit", bad_limit])
    assert exit_info.value.code == 2


def test_make_transcriber_follows_the_bfcl_stage0_recipe(monkeypatch):
    calls: list[tuple] = []
    model = types.SimpleNamespace(dims=types.SimpleNamespace(n_mels=128))  # not the 80 default
    fake_whisper = types.SimpleNamespace(
        load_audio=lambda path: calls.append(("load_audio", path)) or "AUDIO",
        pad_or_trim=lambda audio: calls.append(("pad_or_trim", audio)) or "PADDED",
        log_mel_spectrogram=lambda audio, n_mels: calls.append(("mel", audio, n_mels)) or "MEL",
    )
    monkeypatch.setitem(sys.modules, "whisper", fake_whisper)
    monkeypatch.setattr(
        sharp_bridge,
        "load_whisper",
        lambda name: calls.append(("load_whisper", name)) or (model, "TOK"),
    )
    monkeypatch.setattr(sharp_bridge, "ensure_whisper_beam_capture", lambda: "CAPTURE")
    monkeypatch.setattr(
        sharp_bridge,
        "whisper_nbest_candidates",
        lambda model_, tokenizer, mel, capture: [model_, tokenizer, mel, capture],
    )

    transcribe = asr.make_transcriber()
    assert calls == [("load_whisper", "small.en")]  # the model loads before any audio is touched

    assert transcribe("/audio/a.wav") == [model, "TOK", "MEL", "CAPTURE"]
    assert calls[1:] == [
        ("load_audio", "/audio/a.wav"),
        ("pad_or_trim", "AUDIO"),
        ("mel", "PADDED", 128),
    ]


def test_ensure_ffmpeg_falls_back_to_the_configured_binary(tmp_path, monkeypatch):
    binary = tmp_path / "bin" / "ffmpeg"
    binary.parent.mkdir()
    binary.write_text("#!/bin/sh\n", encoding="utf-8")
    binary.chmod(0o755)
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    monkeypatch.setattr(config, "FFMPEG", str(binary))

    asr.ensure_ffmpeg()

    assert shutil.which("ffmpeg") == str(binary)


def test_ensure_ffmpeg_fails_loudly_when_there_is_none(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr(config, "FFMPEG", str(tmp_path / "missing" / "ffmpeg"))
    with pytest.raises(FileNotFoundError, match="ffmpeg"):
        asr.ensure_ffmpeg()
