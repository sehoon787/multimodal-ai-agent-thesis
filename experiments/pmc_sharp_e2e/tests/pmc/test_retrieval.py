"""Retrieval-layer tests on synthetic unit vectors: no real features, no model, no network.

Run alone (`pytest tests/pmc`): this process loads PMC's `src`, so it cannot also load SHARP's.
"""

from __future__ import annotations

import functools
import hashlib
import json
from pathlib import Path

import faiss
import numpy as np
import pytest

from e2e import retrieval
from e2e import retrieval_core as core
from e2e.pmc_bridge import compute_ground_truth, l2_normalize
from e2e.retrieval_core import Features

N_IMAGES = 600
N_R = 150
DIM = 64
NLIST = 8
N_QUERIES = 12


@pytest.fixture(scope="module", autouse=True)
def single_thread() -> None:
    faiss.omp_set_num_threads(1)


@pytest.fixture(scope="module")
def features() -> Features:
    rng = np.random.default_rng(0)
    image = l2_normalize(rng.normal(size=(N_IMAGES, DIM)).astype(np.float32))
    modality_gap = rng.normal(size=DIM)
    noisy = image + 0.8 * rng.normal(size=(N_IMAGES, DIM)) + modality_gap
    cocoids = rng.permutation(np.arange(N_IMAGES) * 7 + 1000).astype(np.int64)
    return Features(cocoids, image, l2_normalize(noisy.astype(np.float32)))


@pytest.fixture(scope="module")
def r_cocoids(features: Features) -> np.ndarray:
    return np.random.default_rng(1).choice(features.cocoids, size=N_R, replace=False)


@pytest.fixture(scope="module")
def built(features: Features, r_cocoids: np.ndarray) -> dict[str, core.BuiltIndex]:
    return core.build_indexes(features, r_cocoids, nlist=NLIST)


@pytest.fixture(scope="module")
def rank(features: Features, built: dict[str, core.BuiltIndex]) -> core.Rank:
    """The real ranker over the synthetic indexes; probes scaled down to the 600-vector database."""
    return functools.partial(
        core.rank_query,
        database=features.image.astype(np.float64),
        cocoids=features.cocoids,
        indexes={name: item.index.index for name, item in built.items()},
        nprobe_norerank=6,
        nprobe_rerank=NLIST,
        rerank_candidates=400,
    )


def make_queries(features: Features) -> np.ndarray:
    noise = np.random.default_rng(2).normal(size=(N_QUERIES, DIM))
    return l2_normalize((features.text[:N_QUERIES] + 0.3 * noise).astype(np.float32))


def fake_embedder(calls: list[str] | None = None) -> core.Embed:
    """A deterministic, deliberately unnormalized stand-in for the CLIP text encoder."""

    def embed(text: str) -> np.ndarray:
        if calls is not None:
            calls.append(text)
        rng = np.random.default_rng(int(core.sha256_hex(text)[:16], 16))
        return 3.0 * rng.normal(size=DIM).astype(np.float32)

    return embed


def tools_for(rank: core.Rank, calls: list[str] | None = None):
    return lambda: (fake_embedder(calls), rank)


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


# --------------------------------------------------------------------------- calibration


def test_calibration_rows_are_exactly_the_images_outside_r(
    features: Features, r_cocoids: np.ndarray
) -> None:
    rows = core.calibration_rows(features.cocoids, r_cocoids)
    kept = set(features.cocoids[rows].tolist())
    assert len(rows) == N_IMAGES - N_R
    assert not kept & set(r_cocoids.tolist())
    assert kept | set(r_cocoids.tolist()) == set(features.cocoids.tolist())
    assert (np.diff(rows) > 0).all()


def test_calibration_rows_reject_a_foreign_or_repeated_r_cocoid(features: Features) -> None:
    with pytest.raises(ValueError, match="not in the feature sidecar"):
        core.calibration_rows(features.cocoids, [-1])
    with pytest.raises(ValueError, match="twice"):
        core.calibration_rows(features.cocoids, [features.cocoids[0]] * 2)


def test_primary_gap_never_sees_r_text_but_the_thesis_gap_does(
    features: Features, r_cocoids: np.ndarray, built: dict[str, core.BuiltIndex]
) -> None:
    rows = core.calibration_rows(features.cocoids, r_cocoids)
    image_mean = features.image.mean(axis=0)
    np.testing.assert_allclose(
        built["pmc_primary"].gap, features.text[rows].mean(axis=0) - image_mean, atol=1e-6
    )
    np.testing.assert_allclose(
        built["pmc_thesiscal"].gap, features.text.mean(axis=0) - image_mean, atol=1e-6
    )
    assert built["vanilla"].gap is None
    assert [built[name].n_calibration for name in core.INDEX_NAMES] == [
        0,
        N_IMAGES - N_R,
        N_IMAGES,
    ]

    in_r = np.setdiff1d(np.arange(N_IMAGES), rows)
    scrambled = features.text.copy()
    scrambled[in_r] = l2_normalize(np.random.default_rng(3).normal(size=(N_R, DIM)).astype("f4"))
    other = core.build_indexes(
        Features(features.cocoids, features.image, scrambled), r_cocoids, nlist=NLIST
    )
    assert np.array_equal(other["pmc_primary"].gap, built["pmc_primary"].gap)
    assert not np.allclose(other["pmc_thesiscal"].gap, built["pmc_thesiscal"].gap)


def test_vanilla_indexes_the_plain_database_and_pmc_the_shifted_one(features: Features) -> None:
    plain, no_gap = core.indexed_vectors(features, None)
    assert plain is features.image and no_gap is None

    rows = np.arange(0, N_IMAGES, 2)
    shifted, gap = core.indexed_vectors(features, rows)
    expected_gap = features.text[rows].mean(axis=0) - features.image.mean(axis=0)
    np.testing.assert_allclose(gap, expected_gap, atol=1e-6)
    np.testing.assert_allclose(shifted, l2_normalize(features.image + gap), atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(shifted, axis=1), 1.0, atol=1e-5)
    assert not np.allclose(shifted, features.image)


# --------------------------------------------------------------------------- persistence


def test_saved_index_searches_like_the_in_memory_one(
    features: Features, built: dict[str, core.BuiltIndex], tmp_path: Path
) -> None:
    item = built["pmc_primary"]
    path = tmp_path / "pmc_primary.faiss"
    core.save_index(item.index.index, path)
    reloaded = faiss.read_index(str(path))
    reloaded.nprobe = 4
    _, from_disk = reloaded.search(features.text[:30], 50)
    _, in_memory = item.index.search(features.text[:30], top_k=50, nprobe=4)
    assert np.array_equal(from_disk, in_memory)
    assert [p.name for p in tmp_path.iterdir()] == ["pmc_primary.faiss"]


def test_load_indexes_returns_the_three_in_order_and_checks_size(
    built: dict[str, core.BuiltIndex], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(core, "INDEX_DIR", tmp_path)
    with pytest.raises(FileNotFoundError, match="build"):
        core.load_indexes(N_IMAGES)
    for name, item in built.items():
        core.save_index(item.index.index, core.index_path(name))
    assert list(core.load_indexes(N_IMAGES)) == list(core.INDEX_NAMES)
    with pytest.raises(ValueError, match="expected 7"):
        core.load_indexes(7)


# --------------------------------------------------------------------------- ranking


def test_top_by_score_breaks_ties_by_the_smaller_cocoid() -> None:
    scores = np.array([1.0, 1.0, 0.5, 1.0])
    cocoids = np.array([30, 10, 20, 5])
    assert core.top_by_score(scores, cocoids, 3) == [5, 10, 30]
    assert core.top_by_score(scores, cocoids, 4) == [5, 10, 30, 20]


def test_search_rows_refuses_a_short_result(
    features: Features, built: dict[str, core.BuiltIndex]
) -> None:
    index = built["vanilla"].index.index
    with pytest.raises(RuntimeError, match="filled only"):
        core.search_rows(index, features.text[0], N_IMAGES + 5, NLIST)


def test_rankings_have_the_schema_the_scorer_reads(features: Features, rank: core.Rank) -> None:
    rankings, seconds = rank(make_queries(features)[0])
    assert list(rankings) == list(core.RANK_KEYS)
    assert set(seconds) == set(core.RANK_KEYS)
    for ranked in rankings.values():
        assert len(ranked) == 100
        assert all(type(cocoid) is int for cocoid in ranked)
        assert len(set(ranked)) == 100
        assert set(ranked) <= set(features.cocoids.tolist())


def test_exact_is_brute_force_inner_product_and_rerank_orders_candidates_exactly(
    features: Features, built: dict[str, core.BuiltIndex], rank: core.Rank
) -> None:
    database = features.image.astype(np.float64)
    for query in make_queries(features):
        rankings, _ = rank(query)
        scores = database @ query.astype(np.float64)
        by_score = sorted(range(N_IMAGES), key=lambda r: (-scores[r], int(features.cocoids[r])))
        assert rankings["exact"] == [int(features.cocoids[r]) for r in by_score[:100]]
        for name, item in built.items():
            item.index.index.nprobe = NLIST
            _, candidates = item.index.index.search(query[None, :], 400)
            expected = sorted(candidates[0], key=lambda r: (-scores[r], int(features.cocoids[r])))[
                :100
            ]
            assert rankings[f"{name}@rerank"] == [int(features.cocoids[r]) for r in expected]


def test_rerank_over_every_candidate_equals_the_exact_ranking(
    features: Features, rank: core.Rank
) -> None:
    everything = functools.partial(rank, rerank_candidates=N_IMAGES)
    for query in make_queries(features):
        rankings, _ = everything(query)
        for name in core.INDEX_NAMES:
            assert rankings[f"{name}@rerank"] == rankings["exact"]


def test_norerank_keeps_the_index_order_not_the_exact_order(
    features: Features, built: dict[str, core.BuiltIndex], rank: core.Rank
) -> None:
    query = make_queries(features)[0]
    rankings, _ = rank(query)
    item = built["pmc_primary"].index.index
    item.nprobe = 6
    _, rows = item.search(query[None, :], 100)
    assert rankings["pmc_primary@norerank"] == features.cocoids[rows[0]].tolist()


# --------------------------------------------------------------------------- rankings file


def test_two_identical_rank_calls_write_identical_rows(rank: core.Rank, tmp_path: Path) -> None:
    texts = ["a dog on a beach", "two cats", "a red bus"]
    first, second = tmp_path / "a" / "rankings.jsonl", tmp_path / "b" / "rankings.jsonl"
    core.rank_texts(texts, first, tools_for(rank))
    core.rank_texts(texts, second, tools_for(rank))
    assert first.read_bytes() == second.read_bytes()
    rows = read_rows(first)
    assert [list(row) for row in rows] == [["text_sha256", "text", *core.RANK_KEYS]] * 3
    timing = read_rows(tmp_path / "a" / "rankings_timing.jsonl")
    assert [row["text_sha256"] for row in timing] == [row["text_sha256"] for row in rows]
    assert set(timing[0]["search_sec"]) == set(core.RANK_KEYS)


def test_texts_are_embedded_exactly_as_given_and_empty_ones_skipped(
    rank: core.Rank, tmp_path: Path
) -> None:
    out = tmp_path / "rankings.jsonl"
    calls: list[str] = []
    texts = ["", "A dog", "A dog", "", "  Mixed CASE  ", "café", ""]
    summary = core.rank_texts(texts, out, tools_for(rank, calls))
    assert calls == ["A dog", "  Mixed CASE  ", "café"]
    assert (summary["n_distinct_texts"], summary["n_new"]) == (3, 3)
    rows = read_rows(out)
    assert [row["text"] for row in rows] == calls
    assert [row["text_sha256"] for row in rows] == [core.sha256_hex(t) for t in calls]
    assert rows[2]["text_sha256"] == hashlib.sha256("caf\u00e9".encode()).hexdigest()


def test_input_file_reader_skips_null_and_rejects_bad_rows(tmp_path: Path) -> None:
    path = tmp_path / "in.jsonl"
    path.write_text('{"text": "x"}\n\n{"text": null}\n{"text": ""}\n{"text": "y", "uid": 1}\n')
    assert core.read_input_texts(path) == ["x", "", "y"]
    path.write_text('{"text": 7}\n')
    with pytest.raises(ValueError, match="not a string"):
        core.read_input_texts(path)
    path.write_text('{"query": "x"}\n')
    with pytest.raises(ValueError, match="no `text`"):
        core.read_input_texts(path)


def test_resume_appends_only_new_texts_and_never_loads_the_tools_without_work(
    rank: core.Rank, tmp_path: Path
) -> None:
    out = tmp_path / "rankings.jsonl"
    core.rank_texts(["a", "b"], out, tools_for(rank))
    before = out.read_bytes()
    calls: list[str] = []
    summary = core.rank_texts(["b", "c", "a"], out, tools_for(rank, calls))
    assert calls == ["c"]
    assert (summary["n_already_ranked"], summary["n_new"]) == (2, 1)
    assert out.read_bytes().startswith(before)
    assert [row["text"] for row in read_rows(out)] == ["a", "b", "c"]

    def must_not_load() -> None:
        raise AssertionError("tools were loaded although every text is ranked")

    idle = core.rank_texts(["c", "a"], out, must_not_load)
    assert idle["n_new"] == 0
    assert out.read_bytes().startswith(before)


def test_a_run_killed_mid_line_resumes_cleanly(rank: core.Rank, tmp_path: Path) -> None:
    out = tmp_path / "rankings.jsonl"
    core.rank_texts(["a", "b"], out, tools_for(rank))
    intact = out.read_bytes()
    with out.open("ab") as handle:
        handle.write(b'{"text_sha256": "ab12", "text": "unfin')
    core.rank_texts(["a", "b", "c"], out, tools_for(rank))
    assert out.read_bytes().startswith(intact)
    assert [row["text"] for row in read_rows(out)] == ["a", "b", "c"]


@pytest.mark.parametrize(
    "damage, message",
    [
        (lambda row: {**row, "text": "changed"}, "does not match"),
        (lambda row: {"text": row["text"]}, "not a rankings row"),
    ],
    ids=["text-changed", "key-missing"],
)
def test_a_damaged_rankings_row_stops_the_run(
    rank: core.Rank, tmp_path: Path, damage, message: str
) -> None:
    out = tmp_path / "rankings.jsonl"
    core.rank_texts(["a"], out, tools_for(rank))
    row = read_rows(out)[0]
    out.write_text(json.dumps(damage(row)) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        core.rank_texts(["b"], out, tools_for(rank))


def test_a_repeated_row_or_garbage_line_stops_the_run(rank: core.Rank, tmp_path: Path) -> None:
    out = tmp_path / "rankings.jsonl"
    core.rank_texts(["a"], out, tools_for(rank))
    line = out.read_text(encoding="utf-8")
    out.write_text(line + line, encoding="utf-8")
    with pytest.raises(ValueError, match="repeats"):
        core.rank_texts(["b"], out, tools_for(rank))
    out.write_text(line + "not json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not a rankings row"):
        core.rank_texts(["b"], out, tools_for(rank))


def test_a_second_writer_on_the_same_file_is_refused(rank: core.Rank, tmp_path: Path) -> None:
    out = tmp_path / "rankings.jsonl"
    with core.exclusive_lock(out), pytest.raises(RuntimeError, match="another process"):
        core.rank_texts(["a"], out, tools_for(rank))
    core.rank_texts(["a"], out, tools_for(rank))
    assert len(read_rows(out)) == 1


# --------------------------------------------------------------------------- oracle


def test_oracle_report_counts_gold_in_top_k_and_ann_fidelity() -> None:
    exact = {"a": [11, 2, 3, 4], "b": [22, 5, 6, 7]}
    degraded = {"a": [2, 11, 3, 9], "b": [8, 9, 10, 12]}
    rows = {
        core.sha256_hex(text): {
            "exact": exact[text],
            **dict.fromkeys(core.RANK_KEYS[1:], exact[text]),
            "vanilla@norerank": degraded[text],
        }
        for text in exact
    }
    report = retrieval.oracle_report([(11, "a"), (22, "b")], rows)
    assert report["n_items"] == 2
    assert report["gold_in_topk"]["exact"] == {"1": 1.0, "5": 1.0, "10": 1.0, "100": 1.0}
    assert report["gold_in_topk"]["vanilla@norerank"] == {"1": 0.0, "5": 0.5, "10": 0.5, "100": 0.5}
    assert report["ann_fidelity"]["vanilla@norerank"] == (3 / 4 + 0) / 2
    assert report["ann_fidelity"]["pmc_primary@rerank"] == 1.0
    assert "exact" not in report["ann_fidelity"]


def test_oracle_ranks_every_gold_caption_once_and_writes_the_report(
    features: Features,
    built: dict[str, core.BuiltIndex],
    rank: core.Rank,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gold_by_text = {f"gold caption {i}": int(features.cocoids[i]) for i in range(40)}
    manifest = [{"cocoid": cocoid, "gold_caption": text} for text, cocoid in gold_by_text.items()]
    row_of = {int(cocoid): row for row, cocoid in enumerate(features.cocoids)}

    def embed(text: str) -> np.ndarray:  # the caption of image X embeds to X's own image vector
        return 5.0 * features.image[row_of[gold_by_text[text]]]

    monkeypatch.setattr(retrieval, "load_manifest_r", lambda: manifest)
    monkeypatch.setattr(retrieval, "RANKINGS", tmp_path / "rankings.jsonl")
    monkeypatch.setattr(retrieval, "ORACLE_JSON", tmp_path / "oracle.json")
    monkeypatch.setattr(retrieval, "load_tools", lambda: (embed, rank))

    report = retrieval.oracle()
    assert report["n_items"] == 40
    assert report["rank_run"]["n_new"] == 40
    assert report["gold_in_topk"]["exact"]["1"] == 1.0
    assert set(report["gold_in_topk"]) == set(core.RANK_KEYS)
    assert json.loads((tmp_path / "oracle.json").read_text()) == report
    assert len(read_rows(tmp_path / "rankings.jsonl")) == 40

    again = retrieval.oracle()
    assert again["rank_run"]["n_new"] == 0
    assert again["gold_in_topk"] == report["gold_in_topk"]
    assert again["ann_fidelity"] == report["ann_fidelity"]


def test_rank_command_wires_input_and_output_paths(
    rank: core.Rank, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, out = tmp_path / "in.jsonl", tmp_path / "out" / "rankings.jsonl"
    source.write_text('{"text": "one"}\n{"text": "two"}\n{"text": "one"}\n')
    monkeypatch.setattr(retrieval, "load_tools", tools_for(rank))
    assert retrieval.main(["rank", "--in", str(source), "--out", str(out)]) == 0
    assert [row["text"] for row in read_rows(out)] == ["one", "two"]


def test_rank_missing_ranks_only_texts_absent_from_the_main_file(
    rank: core.Rank, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    main, cl = tmp_path / "rankings.jsonl", tmp_path / "cl" / "rankings_cl.jsonl"
    core.rank_texts(["held"], main, tools_for(rank))
    main_before = main.read_bytes()
    queries = tmp_path / "queries.jsonl"
    queries.write_text('{"text": "held"}\n{"text": "new one"}\n{"text": "new one"}\n')
    calls: list[str] = []
    monkeypatch.setattr(retrieval, "RANKINGS", main)
    monkeypatch.setattr(retrieval, "load_tools", tools_for(rank, calls))
    argv = ["rank-missing", "--arm", "qwen35_9b", "--queries", str(queries), "--out", str(cl)]
    assert retrieval.main(argv) == 0
    assert calls == ["new one"]
    assert [row["text"] for row in read_rows(cl)] == ["new one"]
    assert [row["text_sha256"] for row in read_rows(cl.with_name("rankings_cl_timing.jsonl"))] == [
        core.sha256_hex("new one")
    ]
    assert main.read_bytes() == main_before  # the main rankings file is never written
    assert retrieval.main(argv) == 0  # append-only and deduped: a rerun ranks nothing
    assert calls == ["new one"] and len(read_rows(cl)) == 1


# --------------------------------------------------------------------------- gates


def test_thesis_anchor_row_picks_the_mscoco_text_to_image_nprobe_16_row(tmp_path: Path) -> None:
    header = (
        "dataset,backbone,direction,N_db,nlist_setting,nlist,nprobe,probed_fraction,"
        "vanilla_R10,ms_R10,pmc_R10,vanilla_R100,ms_R100,pmc_R100"
    )
    rows = [
        "MSCOCO,CLIP-B/32,text->image,5000,sqrtN,71,16,0.2,0.4,0.3,0.46,0.57,0.53,0.62",
        "MSCOCO,CLIP-B/32,text->image,5000,sqrtN,71,8,0.1,0.1,0.1,0.1,0.1,0.1,0.1",
        "MSCOCO,CLIP-B/32,image->text,5000,sqrtN,71,16,0.2,0.9,0.9,0.9,0.9,0.9,0.9",
        "MSCOCO,CLIP-L/14,text->image,5000,sqrtN,71,16,0.2,0.8,0.8,0.8,0.8,0.8,0.8",
    ]
    path = tmp_path / "pivot.csv"
    path.write_text("\n".join([header, *rows]) + "\n")
    assert retrieval.thesis_anchor_row(path) == {
        "vanilla_R10": 0.4,
        "pmc_R10": 0.46,
        "vanilla_R100": 0.57,
        "pmc_R100": 0.62,
    }
    path.write_text("\n".join([header, rows[1]]) + "\n")
    with pytest.raises(ValueError, match="expected one anchor row"):
        retrieval.thesis_anchor_row(path)


def test_load_test_captions_follows_feature_order_and_strips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    images = [
        {"cocoid": 11, "split": "test", "sentences": [{"raw": " A dog. "}, {"raw": "B\n"}]},
        {"cocoid": 22, "split": "train", "sentences": [{"raw": "ignored"}]},
        {"cocoid": 33, "split": "test", "sentences": [{"raw": "C"}]},
    ]
    path = tmp_path / "karpathy.json"
    path.write_text(json.dumps({"images": images}))
    monkeypatch.setattr(retrieval.config, "KARPATHY_JSON", path)
    assert retrieval.load_test_captions(np.array([33, 11])) == [["C"], ["A dog.", "B"]]
    with pytest.raises(ValueError, match="not the images"):
        retrieval.load_test_captions(np.array([33]))


class FakeClip:
    """Stands in for the sentence-transformers model. Caption 0 of an image encodes to a scaled
    copy of that image's cached text row unless the image is listed in `broken`."""

    def __init__(self, vectors: dict[str, np.ndarray], mps_noise: float = 0.0) -> None:
        self.vectors, self.mps_noise, self.device = vectors, mps_noise, "cpu"

    def to(self, device: str) -> FakeClip:
        self.device = device
        return self

    def encode(self, texts, batch_size, convert_to_numpy, show_progress_bar) -> np.ndarray:
        out = np.stack([self.vectors[text] for text in texts])
        if self.device == "mps":
            out = out + self.mps_noise * np.random.default_rng(4).normal(size=out.shape)
        return out.astype(np.float32)


def stage_encoder_gate(
    monkeypatch: pytest.MonkeyPatch,
    broken: tuple[int, ...] = (),
    mps_noise: float = 0.0,
    n_images: int = 60,
) -> Features:
    per_image = 5
    rng = np.random.default_rng(5)
    feats = Features(
        np.arange(n_images, dtype=np.int64) * 3 + 100,
        l2_normalize(rng.normal(size=(n_images, DIM)).astype(np.float32)),
        l2_normalize(rng.normal(size=(n_images, DIM)).astype(np.float32)),
    )
    captions = [[f"img{r} cap{j}" for j in range(per_image)] for r in range(n_images)]
    vectors = {c: rng.normal(size=DIM) for row in captions for c in row}
    for row in range(n_images):
        vectors[captions[row][0]] = (
            rng.normal(size=DIM) if row in broken else 2.5 * feats.text[row].astype(np.float64)
        )
    model = FakeClip(vectors, mps_noise)
    monkeypatch.setattr(retrieval, "load_features", lambda: feats)
    monkeypatch.setattr(retrieval, "load_test_captions", lambda cocoids: captions)
    monkeypatch.setattr(retrieval, "load_encoder", lambda device: model)
    return feats


def test_encoder_gate_passes_when_the_cached_row_is_one_of_the_captions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stage_encoder_gate(monkeypatch)
    report = retrieval.gate_encoder("cpu")
    assert report["pass"] is True
    assert report["share_max_cos_ge_threshold"] == 1.0
    assert (report["n_images"], report["n_captions"]) == (60, 300)
    assert report["best_caption_index_counts"] == {"0": 60}
    assert report["max_cos"]["min"] == pytest.approx(1.0, abs=1e-6)
    assert len(report["worst_examples"]) == retrieval.N_WORST_EXAMPLES
    assert report["device_check"] is None


def test_encoder_gate_fails_below_the_share_threshold_and_names_the_worst_images(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    feats = stage_encoder_gate(monkeypatch, broken=(3, 17, 40, 41, 42, 43))
    report = retrieval.gate_encoder("cpu")
    assert report["pass"] is False
    assert report["share_max_cos_ge_threshold"] == pytest.approx(54 / 60)
    assert report["n_images_below_threshold"] == 6
    worst = {example["cocoid"] for example in report["worst_examples"]}
    assert worst <= {int(feats.cocoids[row]) for row in (3, 17, 40, 41, 42, 43)}


def test_encoder_gate_on_mps_requires_the_device_check_to_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stage_encoder_gate(monkeypatch, mps_noise=1e-9)
    report = retrieval.gate_encoder("mps")
    assert report["pass"] is True
    assert report["device_check"]["identical"] is True
    assert report["device_check"]["n_captions"] == retrieval.N_DEVICE_CHECK

    stage_encoder_gate(monkeypatch, mps_noise=1e-2)
    with pytest.raises(RuntimeError, match="MPS differs from CPU"):
        retrieval.gate_encoder("mps")


def test_encoder_gate_threshold_is_inclusive_at_exactly_99_percent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stage_encoder_gate(monkeypatch, broken=(7,), n_images=100)
    at_threshold = retrieval.gate_encoder("cpu")
    assert at_threshold["share_max_cos_ge_threshold"] == 0.99
    assert at_threshold["pass"] is True

    stage_encoder_gate(monkeypatch, broken=(7, 8), n_images=100)
    below = retrieval.gate_encoder("cpu")
    assert below["share_max_cos_ge_threshold"] == 0.98
    assert below["pass"] is False


# --------------------------------------------------------------------------- anchor and build


def anchor_inputs(vanilla: float, pmc: float) -> tuple[dict, dict]:
    measured = {
        "vanilla": {"recall_at_10": 0.40, "recall_at_100": vanilla},
        "pmc": {"recall_at_10": 0.46, "recall_at_100": pmc},
    }
    thesis = {"vanilla_R10": 0.40, "pmc_R10": 0.46, "vanilla_R100": 0.5772, "pmc_R100": 0.6274}
    return measured, thesis


@pytest.mark.parametrize(
    "vanilla, pmc, expected",
    [
        (0.5772, 0.6274, True),
        (0.5772 + 0.0099, 0.6274 - 0.0099, True),
        (0.5772, 0.6274 - 0.011, False),
        (0.5772 + 0.011, 0.6274, False),
    ],
    ids=["exact", "inside-tolerance", "pmc-off", "vanilla-off"],
)
def test_anchor_gate_needs_both_methods_within_tolerance(
    features: Features, vanilla: float, pmc: float, expected: bool
) -> None:
    measured, thesis = anchor_inputs(vanilla, pmc)
    report = retrieval.anchor_report(measured, thesis, 0.0, features)
    assert report["pass"] is expected
    assert report["difference_recall_at_100"]["pmc"] == pytest.approx(pmc - 0.6274)
    assert report["difference_recall_at_10"] == {"vanilla": 0.0, "pmc": 0.0}


def test_gate_anchor_runs_the_thesis_protocol_end_to_end(
    features: Features, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    zero = {"vanilla_R10": 0.0, "pmc_R10": 0.0, "vanilla_R100": 0.0, "pmc_R100": 0.0}
    monkeypatch.setattr(retrieval, "load_features", lambda: features)
    monkeypatch.setattr(retrieval, "thesis_anchor_row", lambda: zero)
    monkeypatch.setattr(retrieval, "GATE_ANCHOR_JSON", tmp_path / "gate_anchor.json")
    first = retrieval.gate_anchor()
    measured = first["measured"]
    assert first["pass"] is False  # the "thesis" recalls were set to 0
    assert all(0 < measured[m][f"recall_at_{k}"] <= 1 for m in measured for k in (1, 10, 100))
    assert first["protocol"]["query_shift_identity_max_abs_error"] <= 1e-6
    assert first["protocol"]["faiss_threads"] == 1

    matching = {
        **zero,
        "vanilla_R100": measured["vanilla"]["recall_at_100"],
        "pmc_R100": measured["pmc"]["recall_at_100"],
    }
    monkeypatch.setattr(retrieval, "thesis_anchor_row", lambda: matching)
    second = retrieval.gate_anchor()
    assert second["pass"] is True
    assert second["difference_recall_at_100"] == {"vanilla": 0.0, "pmc": 0.0}
    assert retrieval.main(["gate-anchor"]) == 0
    assert json.loads((tmp_path / "gate_anchor.json").read_text())["pass"] is True


@pytest.fixture
def staged_build(
    features: Features, r_cocoids: np.ndarray, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Path:
    """`build()` pointed at synthetic features, a tmp manifest and tmp output paths."""
    manifest = tmp_path / "manifest_R.jsonl"
    rows = [{"cocoid": int(cocoid), "gold_caption": f"caption {cocoid}"} for cocoid in r_cocoids]
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
    monkeypatch.setattr(retrieval, "load_features", lambda: features)
    monkeypatch.setattr(retrieval, "MANIFEST_R", manifest)
    monkeypatch.setattr(retrieval, "N_CALIBRATION_PRIMARY", N_IMAGES - N_R)
    monkeypatch.setattr(core, "INDEX_DIR", tmp_path / "indexes")
    monkeypatch.setattr(retrieval, "INDEXES_META_JSON", tmp_path / "indexes_meta.json")
    monkeypatch.setattr(retrieval, "GATE_ANCHOR_JSON", tmp_path / "gate_anchor.json")
    monkeypatch.setattr(retrieval.config, "NPROBE_NORERANK", 6)
    return tmp_path


def test_build_persists_three_reloadable_indexes_and_describes_them(
    features: Features, staged_build: Path
) -> None:
    meta = retrieval.build()
    assert sorted(p.name for p in (staged_build / "indexes").iterdir()) == [
        "pmc_primary.faiss",
        "pmc_thesiscal.faiss",
        "vanilla.faiss",
    ]
    assert list(meta["indexes"]) == list(core.INDEX_NAMES)
    entries = meta["indexes"]
    assert [entries[n]["n_calibration_text"] for n in core.INDEX_NAMES] == [0, 450, 600]
    assert entries["vanilla"]["gap_norm"] is None
    assert entries["pmc_primary"]["gap_norm"] > 0
    assert all(
        e["roundtrip_identical"] and e["code_bytes_per_vector"] > 0 for e in entries.values()
    )
    assert all(e["n_vectors"] == N_IMAGES and e["build_seconds"] >= 0 for e in entries.values())
    assert meta["manifest_R"]["n"] == N_R
    assert meta["anchor_consistent"] is None
    assert meta["gap"]["pmc_primary_norm"] == pytest.approx(entries["pmc_primary"]["gap_norm"])
    assert json.loads((staged_build / "indexes_meta.json").read_text()) == meta
    assert list(core.load_indexes(N_IMAGES)) == list(core.INDEX_NAMES)


def test_build_checks_itself_against_the_anchor_gate(staged_build: Path) -> None:
    entries = retrieval.build()["indexes"]
    gate = {
        "measured": {
            "vanilla": {"recall_at_100": entries["vanilla"]["cached_text_queries_recall_at_100"]},
            "pmc": {"recall_at_100": entries["pmc_thesiscal"]["cached_text_queries_recall_at_100"]},
        }
    }
    (staged_build / "gate_anchor.json").write_text(json.dumps(gate))
    assert retrieval.build()["anchor_consistent"] is True
    assert retrieval.main(["build"]) == 0

    gate["measured"]["pmc"]["recall_at_100"] += 0.5
    (staged_build / "gate_anchor.json").write_text(json.dumps(gate))
    assert retrieval.build()["anchor_consistent"] is False
    assert retrieval.main(["build"]) == 1


def test_build_refuses_a_calibration_set_of_the_wrong_size(
    staged_build: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(retrieval, "N_CALIBRATION_PRIMARY", 4000)
    with pytest.raises(ValueError, match="primary calibration set has 450"):
        retrieval.build()
    assert not (staged_build / "indexes").exists()


def test_reload_check_catches_a_file_that_is_not_the_index(
    features: Features,
    built: dict[str, core.BuiltIndex],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(retrieval.config, "NPROBE_NORERANK", 6)
    truth = compute_ground_truth(features.text, features.image, top_k=100)
    path = tmp_path / "pmc_primary.faiss"
    core.save_index(built["pmc_primary"].index.index, path)
    faithful = retrieval.verify_persisted(built["pmc_primary"], path, features.text, truth)
    swapped = retrieval.verify_persisted(built["vanilla"], path, features.text, truth)
    assert faithful["roundtrip_identical"] is True
    assert swapped["roundtrip_identical"] is False


# --------------------------------------------------------------------------- control C3


@pytest.fixture
def c3_env(
    features: Features, r_cocoids: np.ndarray, built: dict[str, core.BuiltIndex],
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    from e2e import retrieval_c3 as c3

    norm = float(np.linalg.norm(built["pmc_primary"].gap))
    meta = tmp_path / "indexes_meta.json"
    meta.write_text(json.dumps({"gap": {"pmc_primary_norm": norm}}))
    monkeypatch.setattr(c3, "INDEXES_META", meta)
    return c3, norm, tmp_path


def reference_rows(rank: core.Rank, texts: list[str], path: Path) -> None:
    core.rank_texts(texts, path, tools_for(rank))


def test_c3_direction_has_the_target_norm_and_comes_from_seed_42() -> None:
    from e2e import retrieval_c3 as c3

    direction = c3.random_direction(512, 0.8242509365)
    assert np.linalg.norm(direction) == pytest.approx(0.8242509365, abs=1e-12)
    draw = np.random.default_rng(42).standard_normal(512)
    assert np.allclose(direction / np.linalg.norm(direction), draw / np.linalg.norm(draw))
    assert np.array_equal(direction, c3.random_direction(512, 0.8242509365))


def test_c3_ranks_into_its_own_files_and_never_writes_the_references(
    features: Features, r_cocoids: np.ndarray, rank: core.Rank, c3_env
) -> None:
    c3, norm, tmp = c3_env
    reference = tmp / "rankings.jsonl"
    reference_rows(rank, ["q one", "q two"], reference)
    before = reference.read_bytes()
    calls: list[str] = []
    summary = c3.run_c3(
        features, r_cocoids, ["q one", "q two", "q one"], lambda: fake_embedder(calls),
        tmp / "pmc_randdir.faiss", tmp / "cl" / "c3_meta.json", tmp / "cl" / "rankings_c3.jsonl",
        [reference], nlist=NLIST,
    )
    assert summary["n_rows"] == 2 and summary["n_new"] == 2
    rows = read_rows(tmp / "cl" / "rankings_c3.jsonl")
    assert [row["text"] for row in rows] == ["q one", "q two"]
    assert set(rows[0]) == {"text_sha256", "text", "exact", "randdir@norerank", "randdir@rerank"}
    assert all(len(row[key]) == 100 for row in rows for key in row if key.startswith(("exact", "randdir")))
    meta = json.loads((tmp / "cl" / "c3_meta.json").read_text())
    assert meta["direction_norm"] == pytest.approx(norm, abs=1e-6)
    assert meta["rng_seed"] == 42 and len(meta["index_sha256"]) == 64
    assert -1 <= meta["cosine_to_pmc_primary_gap"] <= 1
    assert reference.read_bytes() == before
    assert sorted(p.name for p in tmp.iterdir()) == [
        "cl", "indexes_meta.json", "pmc_randdir.faiss", "rankings.jsonl", "rankings.jsonl.lock",
        "rankings_timing.jsonl",
    ]


def test_c3_stops_when_exact_differs_or_the_gap_norm_does_not_match(
    features: Features, r_cocoids: np.ndarray, rank: core.Rank, c3_env
) -> None:
    c3, _, tmp = c3_env
    reference = tmp / "rankings.jsonl"
    reference_rows(rank, ["q one"], reference)
    row = json.loads(reference.read_text())
    row["exact"] = list(reversed(row["exact"]))
    reference.write_text(json.dumps(row) + "\n")
    args = (features, r_cocoids, ["q one"], lambda: fake_embedder())
    paths = (tmp / "i.faiss", tmp / "m.json", tmp / "r3.jsonl")
    with pytest.raises(ValueError, match="differs from the stored ranking"):
        c3.run_c3(*args, *paths, [reference], nlist=NLIST)
    with pytest.raises(ValueError, match="no stored ranking"):
        c3.check_exact_matches([{"text": "x", "text_sha256": "0", "exact": []}], [reference])
    (tmp / "indexes_meta.json").write_text(json.dumps({"gap": {"pmc_primary_norm": 0.5}}))
    with pytest.raises(ValueError, match="gap norm"):
        c3.build_c3(features, r_cocoids, NLIST)
