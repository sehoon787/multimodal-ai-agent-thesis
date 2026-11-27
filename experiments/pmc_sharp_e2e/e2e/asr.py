"""Whisper small.en 5-best for the R set (PREREG sec. 2-3), CPU only.

Run from the experiment root:
  python -m e2e.asr extract [--limit N] [--reverse]
  python -m e2e.asr wer [--limit N] [--out PATH]

extract: for every row of results/manifest_R.jsonl, in file order, writes NBEST_R_DIR/<uid>.json
  {utt_id, task, path, candidates, decode_config, decode_config_hash, sec}. `sec` is the wall-clock
  of load_audio + mel + 5-beam decode for that utterance (not of the file write). An existing file
  is skipped, so a restart never decodes a finished item again; each file is written atomically
  (own temp name per process), so a killed run leaves no truncated file for that check to count as
  done. A failure (uid + exception) is logged, skipped and listed in the final SUMMARY line (exit
  code 1); a candidate list that is not NBEST_SIZE long counts as a failure. The helpers and their
  order mirror icassp2027/current/sharp_slu/scripts/pipeline/bfcl_stage0.py::run, so the decode is
  SHARP's frozen config (small.en, beam 5, temperature 0, fp32 CPU, without timestamps, en). The
  carrier phrase is NOT applied here: the N-best holds the raw hypotheses of the human-read
  description. --limit keeps the first N manifest rows; --reverse then visits the selected rows
  last to first, so a second process can meet a forward run in the middle: the existence check
  runs right before each item, hence at most one item is decoded twice (identical content).

wer: writes results/asr_wer.json from the extracted files. 1-best = candidates[0] (SHARP's rank 0:
  highest sum_logprob); the N-best oracle takes, per utterance, the candidate with the fewest word
  edits. Reference and hypotheses both go through vab.norm. corpus_wer = total edits / total
  reference words (jiwer alignments); mean_utt_wer = mean of the per-utterance WERs. "Distinct" is
  counted on the vab.norm'd texts, the form the SHARP gate compares. `whisper_pick` scores what a
  plain whisper.decode returns instead of rank 0 (its highest length-normalised log-prob, which is
  not always the highest sum_logprob) and counts the utterances where the two differ. It refuses to
  report unless every selected manifest row has a valid N-best file of the current decode config.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from statistics import fmean

import jiwer

from e2e import config, sharp_bridge

vab = sharp_bridge.vab

PROGRESS_EVERY = 25
TASK_TAG = "spokencoco_r"
MANIFEST_NAME = "manifest_R.jsonl"
WER_REPORT_NAME = "asr_wer.json"

Transcribe = Callable[[str], list[dict]]

# --------------------------------------------------------------------------- files


def load_manifest(path: Path) -> list[dict]:
    """Every row of the R manifest, in file order."""
    rows = [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    if not rows:
        raise ValueError(f"{path} has no rows")
    return rows


def nbest_path(nbest_dir: Path, uid: str) -> Path:
    return nbest_dir / f"{uid}.json"


def write_json_atomic(path: Path, payload: Mapping) -> None:
    """Write then rename: the resume check counts any existing file as done, so a file must never
    exist half-written. The temp name carries the pid, so two processes finishing the same item
    never share one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    partial.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(partial, path)


# --------------------------------------------------------------------------- extract


def ensure_ffmpeg() -> None:
    """whisper.load_audio runs a bare `ffmpeg`; find it even when the PATH lacks homebrew."""
    if shutil.which("ffmpeg") is None:
        os.environ["PATH"] = os.pathsep.join(
            [str(Path(config.FFMPEG).parent), os.environ.get("PATH", "")]
        )
    if shutil.which("ffmpeg") is None:
        raise FileNotFoundError(f"ffmpeg is neither on PATH nor at {config.FFMPEG}")


def make_transcriber() -> Transcribe:
    """Load Whisper and hook the beam capture (the order of bfcl_stage0.run); the returned function
    decodes one wav to its NBEST_SIZE candidates."""
    import whisper  # imports torch, so it stays out of module import (the unit tests need no model)

    model, tokenizer = sharp_bridge.load_whisper(vab.VAB_DECODE_CONFIG["model"])
    capture = sharp_bridge.ensure_whisper_beam_capture()

    def transcribe(wav_path: str) -> list[dict]:
        audio = whisper.load_audio(wav_path)
        mel = whisper.log_mel_spectrogram(whisper.pad_or_trim(audio), model.dims.n_mels)
        return sharp_bridge.whisper_nbest_candidates(model, tokenizer, mel, capture)

    return transcribe


def extract_one(row: Mapping, out: Path, transcribe: Transcribe) -> None:
    """Decode one utterance and write its N-best file; on any failure nothing is written."""
    started = time.perf_counter()
    candidates = transcribe(row["wav_path"])
    sec = time.perf_counter() - started
    if len(candidates) != config.NBEST_SIZE:
        raise ValueError(f"{len(candidates)} candidates, expected {config.NBEST_SIZE}")
    write_json_atomic(
        out,
        {
            "utt_id": row["uid"],
            "task": TASK_TAG,
            "path": row["wav_path"],
            "candidates": candidates,
            "decode_config": vab.VAB_DECODE_CONFIG,
            "decode_config_hash": vab.decode_config_hash(),
            "sec": round(sec, 3),
        },
    )


def extract_rows(rows: Sequence[Mapping], nbest_dir: Path, transcribe: Transcribe) -> dict:
    """N-best files for every row that lacks one; returns the stats of the SUMMARY line."""
    total = len(rows)
    done = skipped = 0
    failures: list[dict] = []
    pending = sum(not nbest_path(nbest_dir, row["uid"]).exists() for row in rows)
    print(
        f"[asr:extract] total={total} pending={pending} dir={nbest_dir} "
        f"decode_config_hash={vab.decode_config_hash()}",
        flush=True,
    )
    started = time.perf_counter()
    for i, row in enumerate(rows, 1):
        out = nbest_path(nbest_dir, row["uid"])
        if out.exists():
            skipped += 1
        else:
            try:
                extract_one(row, out, transcribe)
                done += 1
            except Exception as exc:  # one bad item must not stop the run; it is listed in SUMMARY
                failure = {"utt_id": row["uid"], "error": f"{type(exc).__name__}: {exc}"}
                failures.append(failure)
                print(f"[asr:extract] FAILED {json.dumps(failure, ensure_ascii=False)}", flush=True)
        if i % PROGRESS_EVERY == 0 or i == total:
            elapsed = time.perf_counter() - started
            items_per_hour = done / elapsed * 3600 if done else 0.0
            print(
                f"[asr:extract] {i}/{total} done={done} skip={skipped} err={len(failures)} "
                f"elapsed={elapsed:.0f}s items/h={items_per_hour:.0f}",
                flush=True,
            )
    stats = {
        "total": total,
        "done": done,
        "skipped": skipped,
        "n_failures": len(failures),
        "wall_seconds": round(time.perf_counter() - started, 2),
        "failures": failures,
    }
    print(f"[asr:extract] SUMMARY {json.dumps(stats, ensure_ascii=False)}", flush=True)
    return stats


def run_extract(limit: int | None, reverse: bool = False) -> int:
    rows = load_manifest(config.RESULTS_DIR / MANIFEST_NAME)[:limit]
    config.NBEST_R_DIR.mkdir(parents=True, exist_ok=True)
    ensure_ffmpeg()
    transcribe = make_transcriber()
    stats = extract_rows(rows[::-1] if reverse else rows, config.NBEST_R_DIR, transcribe)
    return 1 if stats["failures"] else 0


# --------------------------------------------------------------------------- wer


def check_nbest(nbest: Mapping, uid: str) -> None:
    """`uid`'s file must hold its own NBEST_SIZE-best list, decoded with the current config."""
    if nbest.get("utt_id") != uid or len(nbest.get("candidates", [])) != config.NBEST_SIZE:
        raise ValueError(
            f"N-best file of {uid} is not a {config.NBEST_SIZE}-best list for that utterance"
        )
    if nbest.get("decode_config_hash") != vab.decode_config_hash():
        raise ValueError(
            f"N-best file of {uid} was decoded with config {nbest.get('decode_config_hash')}, "
            f"not the frozen {vab.decode_config_hash()}"
        )


def load_nbests(rows: Sequence[Mapping], nbest_dir: Path) -> list[dict]:
    """The checked N-best file of every row; raises if any is missing or does not belong."""
    missing = [row["uid"] for row in rows if not nbest_path(nbest_dir, row["uid"]).is_file()]
    if missing:
        raise FileNotFoundError(
            f"no N-best file for {len(missing)} of {len(rows)} rows in {nbest_dir} "
            f"(first: {missing[:5]}); run `python -m e2e.asr extract` first"
        )
    nbests = [
        json.loads(nbest_path(nbest_dir, row["uid"]).read_text(encoding="utf-8")) for row in rows
    ]
    for row, nbest in zip(rows, nbests, strict=True):
        check_nbest(nbest, row["uid"])
    return nbests


def word_errors(reference: str, hypothesis: str) -> tuple[int, int]:
    """(word edits, reference words) of an already vab.norm'd hypothesis against its reference."""
    counts = jiwer.process_words(reference, hypothesis)
    edits = counts.substitutions + counts.deletions + counts.insertions
    return edits, counts.hits + counts.substitutions + counts.deletions


def error_summary(edits: Sequence[int], ref_words: Sequence[int]) -> dict:
    return {
        "corpus_wer": sum(edits) / sum(ref_words),
        "mean_utt_wer": fmean(e / w for e, w in zip(edits, ref_words, strict=True)),
        "edits": sum(edits),
        "ref_words": sum(ref_words),
    }


def whisper_pick(candidates: Sequence[Mapping]) -> int:
    """Index of the candidate a plain whisper.decode returns: the highest length-normalised
    log-prob (its MaximumLikelihoodRanker), first on ties. It is rank 0 (highest sum_logprob)
    unless a longer hypothesis has the better per-token score."""
    return max(range(len(candidates)), key=lambda k: candidates[k]["avg_logprob"])


def utterance_errors(row: Mapping, nbest: Mapping) -> dict:
    """Word edits of rank 0, of the best candidate and of Whisper's own pick, for one utterance."""
    reference = vab.norm(row["gold_caption"])
    if not reference:
        raise ValueError(f"{row['uid']}: the gold caption is empty after vab.norm")
    hypotheses = [vab.norm(candidate["text"]) for candidate in nbest["candidates"]]
    errors = [word_errors(reference, hypothesis) for hypothesis in hypotheses]
    pick = whisper_pick(nbest["candidates"])
    return {
        "ref_words": errors[0][1],
        "one_best": errors[0][0],
        "oracle": min(edits for edits, _ in errors),
        "whisper_pick": errors[pick][0],
        "pick_differs": pick != 0,
        "distinct": len(set(hypotheses)),
        "sec": nbest["sec"],
    }


def asr_report(rows: Sequence[Mapping], nbests: Sequence[Mapping]) -> dict:
    """The asr_wer.json content for manifest `rows` and their loaded N-best files (same order)."""
    per_utt = [utterance_errors(row, nbest) for row, nbest in zip(rows, nbests, strict=True)]

    def column(key: str) -> list:
        return [utt[key] for utt in per_utt]

    ref_words, distinct, secs = column("ref_words"), column("distinct"), column("sec")
    histogram = Counter(distinct)
    return {
        "n": len(rows),
        "decode_config_hash": vab.decode_config_hash(),
        "normalisation": "vab.norm on reference and hypotheses",
        "one_best": error_summary(column("one_best"), ref_words),
        "nbest_oracle": error_summary(column("oracle"), ref_words),
        "whisper_pick": {
            **error_summary(column("whisper_pick"), ref_words),
            "n_differs_from_rank0": sum(column("pick_differs")),
        },
        "distinct_hypotheses": {
            "by": "vab.norm",
            "per_utterance_count": {
                str(k): histogram.get(k, 0) for k in range(1, config.NBEST_SIZE + 1)
            },
            "mean": fmean(distinct),
        },
        "extraction_sec": {"total": sum(secs), "mean": fmean(secs)},
    }


def run_wer(limit: int | None, out: Path | None) -> int:
    manifest = load_manifest(config.RESULTS_DIR / MANIFEST_NAME)
    rows = manifest[:limit]
    report = {
        **asr_report(rows, load_nbests(rows, config.NBEST_R_DIR)),
        "n_manifest": len(manifest),
    }
    out = out or config.RESULTS_DIR / WER_REPORT_NAME
    write_json_atomic(out, report)
    print(
        f"[asr:wer] n={report['n']}/{report['n_manifest']} "
        f"1-best corpus WER={report['one_best']['corpus_wer']:.4f} "
        f"oracle={report['nbest_oracle']['corpus_wer']:.4f} -> {out}",
        flush=True,
    )
    return 0


# --------------------------------------------------------------------------- cli


def positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"{text} is not a positive integer")
    return value


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Whisper small.en 5-best for the R set.")
    commands = parser.add_subparsers(dest="command", required=True)
    extract = commands.add_parser(
        "extract", help="write NBEST_R_DIR/<uid>.json for every manifest row"
    )
    wer = commands.add_parser("wer", help="write results/asr_wer.json from the extracted N-best")
    for command in (extract, wer):
        command.add_argument(
            "--limit", type=positive_int, default=None, help="only the first N manifest rows"
        )
    extract.add_argument(
        "--reverse",
        action="store_true",
        help="visit the selected rows last to first (to meet a forward run in the middle)",
    )
    wer.add_argument(
        "--out", type=Path, default=None, help="report path (default: RESULTS_DIR/asr_wer.json)"
    )
    args = parser.parse_args(argv)
    if args.command == "extract":
        return run_extract(args.limit, args.reverse)
    return run_wer(args.limit, args.out)


if __name__ == "__main__":
    raise SystemExit(main())
