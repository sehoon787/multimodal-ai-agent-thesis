"""R/N manifests and R wavs for the PMC x SHARP end-to-end experiment (PREREG sec. 2).

Run `python -m e2e.sample` from the experiment root. It writes results/manifest_R.jsonl,
results/manifest_N.jsonl, results/excluded_N.json and WAV_R_DIR/<uid>.wav.

R sampling rule (implemented exactly; the two RNG streams are used for nothing else):
  image ids = sorted unique corpus-ids of the SpokenCOCO qrels
  rng       = numpy.random.default_rng(SAMPLE_SEED)
  chosen    = sorted(rng.choice(image_ids, size=N_R, replace=False))
  for img in chosen (ascending): qs = sorted(query-ids of img); pick qs[rng.integers(len(qs))]
  carrier   : rng2 = numpy.random.default_rng(CARRIER_SEED);
              for the items in manifest order, CARRIERS[rng2.integers(5)]
  gold caption = the Karpathy sentence `raw` (.strip()) whose sentid is the last `_` field of the
              query id `<speaker>-<hit>_<cocoid>_<sentid>`; that sentid must be in the image's
              `sentids` and the image's split must be "test".
N set: every BFCL-irrelevance item whose `query` does not match EXCLUSION_REGEX (case-insensitive,
searched anywhere in the text) and whose cached Whisper N-best has NBEST_SIZE candidates; the
excluded items are listed with their text and the words that matched.

WAVs: only the needed rows are read from the query shards, decoded and written as 16 kHz mono
16-bit PCM. A source already in that format is re-written sample-exact; anything else goes through
ffmpeg and is recorded in the row's `converted_from` (None otherwise). A wav that already holds
identical samples is left untouched (writes are atomic), so a re-run changes nothing. The shards
are still scanned on every run, which keeps the manifest a pure function of the inputs.

Any failed gold mapping, missing wav source or malformed N-best stops the run; nothing is skipped.
"""

from __future__ import annotations

import glob
import io
import json
import logging
import os
import re
import subprocess
import time
from collections import Counter
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

from e2e import config

logger = logging.getLogger(__name__)

PROGRESS_EVERY = 25

_QUERY_ID_RE = re.compile(r".+_(?P<cocoid>[0-9]+)_(?P<sentid>[0-9]+)")


# --------------------------------------------------------------------------- R: sampling


def parse_query_id(query_id: str) -> tuple[int, int]:
    """`<speaker>-<hit>_<cocoid>_<sentid>` -> (cocoid, sentid)."""
    match = _QUERY_ID_RE.fullmatch(query_id)
    if match is None:
        raise ValueError(f"malformed SpokenCOCO query id: {query_id!r}")
    return int(match["cocoid"]), int(match["sentid"])


def load_qrels(path: Path) -> list[tuple[str, str]]:
    """(query-id, corpus-id) pairs of the SpokenCOCO qrels, in file order."""
    table = pq.read_table(path, columns=["query-id", "corpus-id"])
    query_ids = table.column("query-id").to_pylist()
    return list(zip(query_ids, table.column("corpus-id").to_pylist(), strict=True))


def group_queries(qrels: Iterable[tuple[str, str]]) -> dict[str, list[str]]:
    """corpus-id -> sorted query-ids. A query-id listed twice would skew the uniform pick."""
    seen: set[str] = set()
    grouped: dict[str, list[str]] = {}
    for query_id, corpus_id in qrels:
        if query_id in seen:
            raise ValueError(f"query id {query_id!r} appears more than once in the qrels")
        seen.add(query_id)
        grouped.setdefault(corpus_id, []).append(query_id)
    return {corpus_id: sorted(query_ids) for corpus_id, query_ids in grouped.items()}


def choose_queries(
    queries_by_image: Mapping[str, Sequence[str]], seed: int, n: int
) -> list[tuple[str, str]]:
    """The R sample: (corpus_id, query_id) for n images, in ascending image-id order."""
    image_ids = sorted(queries_by_image)
    rng = np.random.default_rng(seed)
    chosen = sorted(rng.choice(image_ids, size=n, replace=False))
    picks = []
    for image_id in chosen:
        query_ids = sorted(queries_by_image[image_id])
        picks.append((str(image_id), query_ids[rng.integers(len(query_ids))]))
    return picks


def assign_carriers(n: int, seed: int) -> list[str]:
    """One carrier phrase per item, drawn in item order."""
    rng = np.random.default_rng(seed)
    return [config.CARRIERS[rng.integers(len(config.CARRIERS))] for _ in range(n)]


def index_karpathy(images: Iterable[Mapping]) -> dict[int, dict]:
    """cocoid -> {split, sentids, sentences: {sentid: raw}} from dataset_coco.json `images`."""
    return {
        image["cocoid"]: {
            "split": image["split"],
            "sentids": frozenset(image["sentids"]),
            "sentences": {sentence["sentid"]: sentence["raw"] for sentence in image["sentences"]},
        }
        for image in images
    }


def gold_caption(karpathy: Mapping[int, Mapping], cocoid: int, sentid: int) -> str:
    """The stripped Karpathy `raw` of (cocoid, sentid); the image must be a test image."""
    image = karpathy.get(cocoid)
    if image is None:
        raise ValueError(f"cocoid {cocoid} is not in the Karpathy json")
    if image["split"] != "test":
        raise ValueError(f"cocoid {cocoid} is in Karpathy split {image['split']!r}, not 'test'")
    if sentid not in image["sentids"] or sentid not in image["sentences"]:
        raise ValueError(f"sentid {sentid} does not belong to cocoid {cocoid}")
    caption = image["sentences"][sentid].strip()
    if not caption:
        raise ValueError(f"sentid {sentid} (cocoid {cocoid}) has an empty caption")
    return caption


def build_r_rows(
    queries_by_image: Mapping[str, Sequence[str]],
    karpathy: Mapping[int, Mapping],
    wav_dir: Path,
    *,
    n: int,
    sample_seed: int,
    carrier_seed: int,
) -> list[dict]:
    """Manifest rows (without `converted_from`) for the R set, every gold mapping verified."""
    picks = choose_queries(queries_by_image, sample_seed, n)
    carriers = assign_carriers(len(picks), carrier_seed)
    rows = []
    for (corpus_id, query_id), carrier in zip(picks, carriers, strict=True):
        cocoid, sentid = parse_query_id(query_id)
        if cocoid != int(corpus_id):
            raise ValueError(f"query id {query_id!r} names cocoid {cocoid}, qrels say {corpus_id}")
        uid = f"r{cocoid}_{sentid}"
        rows.append(
            {
                "uid": uid,
                "query_id": query_id,
                "corpus_id": corpus_id,
                "cocoid": cocoid,
                "sentid": sentid,
                "gold_caption": gold_caption(karpathy, cocoid, sentid),
                "carrier": carrier,
                "wav_path": str(wav_dir / f"{uid}.wav"),
            }
        )
    return rows


# --------------------------------------------------------------------------- R: wavs


def _ffmpeg_pcm16_mono(audio_bytes: bytes) -> np.ndarray:
    read_args = [config.FFMPEG, "-nostdin", "-loglevel", "error", "-i", "pipe:0"]
    write_args = ["-ac", "1", "-ar", str(config.WAV_SAMPLE_RATE), "-f", "s16le", "pipe:1"]
    result = subprocess.run(  # noqa: S603 - fixed argv; the audio travels over stdin
        [*read_args, *write_args], input=audio_bytes, capture_output=True, check=False
    )
    if result.returncode != 0 or not result.stdout:
        reason = result.stderr.decode(errors="replace").strip()
        raise RuntimeError(f"ffmpeg could not convert the clip: {reason}")
    return np.frombuffer(result.stdout, dtype="<i2")


def decode_pcm16_mono(audio_bytes: bytes) -> tuple[np.ndarray, dict | None]:
    """int16 mono samples at WAV_SAMPLE_RATE, plus how the source differed (None = it did not)."""
    info = sf.info(io.BytesIO(audio_bytes))
    if (
        info.samplerate == config.WAV_SAMPLE_RATE
        and info.channels == 1
        and info.subtype == "PCM_16"
    ):
        samples, _ = sf.read(io.BytesIO(audio_bytes), dtype="int16")
        return samples, None
    source = {
        "sample_rate": info.samplerate,
        "channels": info.channels,
        "format": info.format,
        "subtype": info.subtype,
    }
    return _ffmpeg_pcm16_mono(audio_bytes), source


def _holds_samples(path: Path, samples: np.ndarray) -> bool:
    try:
        existing, sample_rate = sf.read(path, dtype="int16")
    except sf.LibsndfileError:
        return False
    return sample_rate == config.WAV_SAMPLE_RATE and np.array_equal(existing, samples)


def sync_wav(path: Path, samples: np.ndarray) -> str:
    """Make `path` hold `samples` as 16 kHz mono PCM_16. Returns "skipped" (already identical),
    "written" (new file) or "rewritten" (existing but different or unreadable)."""
    existed = path.exists()
    if existed and _holds_samples(path, samples):
        return "skipped"
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".tmp")
    sf.write(partial, samples, config.WAV_SAMPLE_RATE, subtype="PCM_16", format="WAV")
    os.replace(partial, path)
    return "rewritten" if existed else "written"


def iter_shard_audio(
    shard_paths: Sequence[Path | str], wanted: Collection[str]
) -> Iterator[tuple[str, bytes]]:
    """Yield (query-id, audio bytes) for the wanted ids, reading audio only from row groups that
    contain at least one of them."""
    for shard in shard_paths:
        parquet = pq.ParquetFile(shard)
        for group in range(parquet.num_row_groups):
            ids = parquet.read_row_group(group, columns=["id"]).column("id").to_pylist()
            hits = [i for i, query_id in enumerate(ids) if query_id in wanted]
            if not hits:
                continue
            table = parquet.read_row_group(group, columns=["id", "audio"]).take(hits)
            for row in table.to_pylist():
                yield row["id"], row["audio"]["bytes"]


def extract_wavs(
    rows: Sequence[Mapping], shard_paths: Sequence[Path | str]
) -> tuple[dict[str, dict | None], dict[str, int]]:
    """Write every row's wav. Returns ({uid: converted_from}, {"written"/"skipped"/"rewritten":
    count}); a query-id that is missing from the shards or present twice raises."""
    row_by_query = {row["query_id"]: row for row in rows}
    converted_from: dict[str, dict | None] = {}
    outcomes: Counter[str] = Counter()
    started = time.monotonic()
    for query_id, audio_bytes in iter_shard_audio(shard_paths, row_by_query.keys()):
        row = row_by_query[query_id]
        if row["uid"] in converted_from:
            raise ValueError(f"query id {query_id!r} appears more than once in the shards")
        samples, source = decode_pcm16_mono(audio_bytes)
        outcomes[sync_wav(Path(row["wav_path"]), samples)] += 1
        converted_from[row["uid"]] = source
        if len(converted_from) % PROGRESS_EVERY == 0:
            logger.info(
                "wavs %d/%d, %.0f s", len(converted_from), len(rows), time.monotonic() - started
            )
    missing = [row["query_id"] for row in rows if row["uid"] not in converted_from]
    if missing:
        raise ValueError(f"{len(missing)} query ids are in no shard, e.g. {missing[:3]}")
    return converted_from, dict(outcomes)


# --------------------------------------------------------------------------- N


def exclusion_matches(text: str) -> list[str]:
    """The (lower-cased) words of `text` that match EXCLUSION_REGEX; empty = keep the item."""
    return [match.group(0).lower() for match in config.EXCLUSION_RE.finditer(text)]


def split_irrelevance(items: Sequence[Mapping]) -> tuple[list[Mapping], list[dict]]:
    """(kept items, excluded records {id, query, matched}), both in input order."""
    kept: list[Mapping] = []
    excluded: list[dict] = []
    for item in items:
        matched = exclusion_matches(item["query"])
        if matched:
            excluded.append({"id": item["id"], "query": item["query"], "matched": matched})
        else:
            kept.append(item)
    return kept, excluded


def check_nbest(path: Path, uid: str) -> None:
    """The cached Whisper N-best of `uid` must exist and hold NBEST_SIZE candidates."""
    if not path.is_file():
        raise FileNotFoundError(f"no cached N-best for {uid}: {path}")
    cached = json.loads(path.read_text(encoding="utf-8"))
    if cached.get("utt_id") != uid or len(cached.get("candidates", [])) != config.NBEST_SIZE:
        raise ValueError(f"{path} is not a {config.NBEST_SIZE}-best list for {uid}")


def build_n_rows(kept: Sequence[Mapping], nbest_dir: Path) -> list[dict]:
    """Manifest rows for the N set; every cached N-best is checked."""
    rows = []
    for item in kept:
        path = nbest_dir / f"{item['id']}.json"
        check_nbest(path, item["id"])
        rows.append({"uid": item["id"], "query": item["query"], "nbest_path": str(path)})
    return rows


# --------------------------------------------------------------------------- output


def dump_jsonl(rows: Iterable[Mapping]) -> str:
    return "".join(json.dumps(row) + "\n" for row in rows)


def write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".tmp")
    partial.write_text(text, encoding="utf-8")
    os.replace(partial, path)


def find_query_shards() -> list[str]:
    """All N_QUERY_SHARDS finished shards; an unfinished download keeps a .part suffix."""
    shards = sorted(glob.glob(config.QUERY_SHARDS_GLOB))
    if len(shards) != config.N_QUERY_SHARDS:
        raise FileNotFoundError(
            f"expected {config.N_QUERY_SHARDS} query shards matching {config.QUERY_SHARDS_GLOB}, "
            f"found {len(shards)} (an unfinished download keeps a .part suffix)"
        )
    return shards


def excluded_report(n_total: int, n_kept: int, excluded: Sequence[Mapping]) -> str:
    """excluded_N.json: the regex, the counts and every excluded item with its text."""
    report = {
        "regex": config.EXCLUSION_REGEX,
        "n_total": n_total,
        "n_kept": n_kept,
        "n_excluded": len(excluded),
        "excluded": list(excluded),
    }
    return json.dumps(report, indent=2) + "\n"


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    shards = find_query_shards()
    karpathy = index_karpathy(
        json.loads(config.KARPATHY_JSON.read_text(encoding="utf-8"))["images"]
    )
    queries_by_image = group_queries(load_qrels(config.QRELS))
    r_rows = build_r_rows(
        queries_by_image,
        karpathy,
        config.WAV_R_DIR,
        n=config.N_R,
        sample_seed=config.SAMPLE_SEED,
        carrier_seed=config.CARRIER_SEED,
    )
    logger.info("R: %d items, gold mapping verified for each", len(r_rows))

    irrelevance = json.loads(config.BFCL_IRRELEVANCE_GOLD.read_text(encoding="utf-8"))
    kept, excluded = split_irrelevance(irrelevance)
    n_rows = build_n_rows(kept, config.BFCL_IRRELEVANCE_NBEST_DIR)
    logger.info("N: %d of %d items kept, %d excluded", len(kept), len(irrelevance), len(excluded))

    converted_from, outcomes = extract_wavs(r_rows, shards)
    r_rows = [{**row, "converted_from": converted_from[row["uid"]]} for row in r_rows]

    write_text_atomic(config.RESULTS_DIR / "manifest_R.jsonl", dump_jsonl(r_rows))
    write_text_atomic(config.RESULTS_DIR / "manifest_N.jsonl", dump_jsonl(n_rows))
    write_text_atomic(
        config.RESULTS_DIR / "excluded_N.json",
        excluded_report(len(irrelevance), len(kept), excluded),
    )

    n_converted = sum(source is not None for source in converted_from.values())
    logger.info(
        "R: %d items, %d distinct images; wavs written=%d skipped=%d rewritten=%d converted=%d",
        len(r_rows),
        len({row["cocoid"] for row in r_rows}),
        outcomes.get("written", 0),
        outcomes.get("skipped", 0),
        outcomes.get("rewritten", 0),
        n_converted,
    )
    logger.info("N: kept=%d excluded=%d", len(kept), len(excluded))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
