"""End-to-end tests of the scorer on the synthetic dataset of test_score_fixtures: `collect`,
every completeness check, the numbers of the qwen arm checked by hand, an independent recomputation
of the headline numbers from the per-utterance CSVs, reproducibility and provenance. The dataset is
written by the real e2e.agent writers; no model, no MPS, no network."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import subprocess
import sys
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
import test_score_fixtures as fx
from scipy import stats as scipy_stats

from e2e import agent, asr, config, report, score
from e2e.score_inputs import CompletenessError
from e2e.sharp_bridge import vab

EXPERIMENT_ROOT = Path(__file__).resolve().parents[2]
ARMS = fx.ARMS
QWEN_TEXTS = {fx.T1, fx.T2A, fx.T2B, fx.T3, fx.T4, *fx.GOLD}  # A, PRIMARY, S1, text oracle + gold
collected_texts = fx.collected_texts
make_workspace = fx.make_workspace


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    return make_workspace(tmp_path, monkeypatch)


def load_results(results: Path) -> dict:
    return json.loads((results / "e2e_results.json").read_text())


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_rows(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def gen_path(name: str, arm: str = fx.ARM) -> Path:
    return agent.phase_path(arm, name)


# --------------------------------------------------------------------------- collect


def test_collect_writes_distinct_sorted_queries_and_every_gold_caption(workspace: Path) -> None:
    texts = collected_texts(workspace)
    assert texts == sorted(set(texts))
    assert set(texts) == QWEN_TEXTS and len(texts) == 9
    assert set(fx.GOLD) <= set(texts)  # the direct-query oracle's queries


def test_collect_covers_every_config_and_the_text_oracle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    results = make_workspace(tmp_path, monkeypatch, arms=(fx.ARM,))
    texts = set(collected_texts(results))
    assert fx.T2A in texts  # only config A executes the ungrounded wording
    assert fx.T2B in texts  # B repaired it (PRIMARY / S1 / S2)
    assert fx.T3 in texts  # only S1 (and the text oracle) reaches r3's call
    assert fx.T4 in texts  # r4's A call is search_audio: only the text oracle executes it
    assert texts == QWEN_TEXTS


def test_collect_is_reproducible_byte_for_byte(workspace: Path) -> None:
    path = workspace / "queries_to_rank.jsonl"
    first = path.read_bytes()
    assert score.run_collect(list(ARMS)) == 0
    assert path.read_bytes() == first
    assert score.run_collect(list(reversed(ARMS))) == 0  # the order of --arms does not matter
    assert path.read_bytes() == first


def test_collect_skips_an_absent_arm_with_a_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    results = fx.build_workspace(tmp_path, monkeypatch, arms=(fx.ARM,))
    capsys.readouterr()
    assert score.main(["collect", "--arms", fx.ARM, fx.OTHER_ARM]) == 0
    out = capsys.readouterr().out
    assert f"skipping arm {fx.OTHER_ARM}" in out and "collected 9 distinct texts" in out
    assert set(collected_texts(results)) == QWEN_TEXTS


def test_collect_without_any_arm_keeps_only_the_gold_captions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    results = fx.build_workspace(tmp_path, monkeypatch, arms=())
    assert score.run_collect([fx.ARM]) == 0
    assert collected_texts(results) == sorted(fx.GOLD)


def test_collect_refuses_an_incomplete_arm(workspace: Path) -> None:
    rows = read_rows(gen_path("A_R"))
    write_rows(gen_path("A_R"), rows[1:])
    with pytest.raises(CompletenessError, match="A_R rows"):
        score.run_collect([fx.ARM])


def test_collect_and_score_resolve_positional_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    needle = fx.a_needle("Show me photos of", fx.T1)
    monkeypatch.setitem(fx.QWEN_SCRIPT, needle, "[search_images('a dog runs on the beach')]")
    results = make_workspace(tmp_path, monkeypatch, arms=(fx.ARM,))
    assert fx.T1 in collected_texts(results)  # the positional argument is the query
    assert score.run_score([fx.ARM]) == 0
    row = read_csv(results / f"per_utt_R_{fx.ARM}.csv")[0]
    assert (row["A_call"], row["A_query"], row["A_arg_em"], row["A_executed"]) == (
        "search_images",
        fx.T1,
        "1",
        "1",
    )


def test_a_tuple_argument_survives_the_gate_file_round_trip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The gate file stores a tuple as a list; the recomputed gate must still compare equal."""
    a_needle = fx.a_needle("Show me photos of", fx.T1)
    monkeypatch.setitem(
        fx.QWEN_SCRIPT, a_needle, "[search_images(query=('a dog runs', 'on the beach'))]"
    )
    monkeypatch.setitem(
        fx.QWEN_SCRIPT, fx.b_needle("Show me photos of", fx.T1), fx.call("search_images", fx.T1)
    )
    results = make_workspace(tmp_path, monkeypatch, arms=(fx.ARM,))
    assert score.run_score([fx.ARM]) == 0
    row = read_csv(results / f"per_utt_R_{fx.ARM}.csv")[0]
    assert (row["A_call"], row["A_executed"], row["A_arg_em"]) == ("search_images", "0", "0")
    assert json.loads(row["A_query"]) == ["a dog runs", "on the beach"]
    assert (row["escalated_plain"], row["escalated_a1"]) == ("1", "1")  # type_mismatch:query
    assert (row["PRIMARY_query"], row["PRIMARY_arg_em"]) == (fx.T1, "1")  # B repaired it


def test_fresh_processes_with_environment_overrides_reproduce_the_in_process_run(
    workspace: Path,
) -> None:
    """How the orchestrator calls it: `python -m e2e.score score`, then `python -m e2e.report`, in
    new processes that find their directories through environment variables only."""
    score.run_score(list(ARMS))
    expected = load_results(workspace)
    (workspace / "e2e_results.json").unlink()
    env = {
        **os.environ,
        "RESULTS_DIR": str(workspace),
        "GEN_DIR": str(config.GEN_DIR),
        "NBEST_R_DIR": str(config.NBEST_R_DIR),
    }

    def run(*args: str) -> subprocess.CompletedProcess[str]:
        done = subprocess.run(
            [sys.executable, "-m", *args],
            cwd=EXPERIMENT_ROOT,
            env=env,
            capture_output=True,
            text=True,
        )
        assert done.returncode == 0, done.stderr
        return done

    assert "wrote" in run("e2e.score", "score", "--arms", *ARMS).stdout
    fresh = load_results(workspace)
    assert {**fresh, "generated_at": None} == {**expected, "generated_at": None}
    run("e2e.report")
    assert (workspace / "report.md").read_text() == report.render(fresh)


def test_a_full_scoring_run_never_imports_the_retrieval_or_pmc_code(workspace: Path) -> None:
    """Reading indexes_meta.json and rankings_timing.jsonl must not load the PMC repo (both thesis
    repos ship a `src` package, so one process can hold only one) nor faiss or torch."""
    env = {
        **os.environ,
        "RESULTS_DIR": str(workspace),
        "GEN_DIR": str(config.GEN_DIR),
        "NBEST_R_DIR": str(config.NBEST_R_DIR),
    }
    probe = (
        "import sys\n"
        "from e2e import report, score\n"
        f"assert score.main(['score', '--arms', {fx.ARM!r}, {fx.OTHER_ARM!r}]) == 0\n"
        "assert report.main([]) == 0\n"
        "print(sorted(m for m in ('e2e.retrieval', 'e2e.retrieval_core', 'e2e.pmc_bridge', "
        "'faiss', 'torch') if m in sys.modules))\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", probe], cwd=EXPERIMENT_ROOT, env=env, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip().splitlines()[-1] == "[]"
    assert "## 4. Retrieval cost" in (workspace / "report.md").read_text()


def test_the_module_runs_as_a_script() -> None:
    run = subprocess.run(
        [sys.executable, "-m", "e2e.score", "--help"],
        cwd=EXPERIMENT_ROOT,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
    assert "{collect,score}" in run.stdout and "python -m e2e.score" in run.stdout


# --------------------------------------------------------------------------- score: the numbers


def test_score_writes_the_results_and_the_per_utterance_csvs(workspace: Path) -> None:
    assert score.main(["score", "--arms", *ARMS]) == 0
    names = {path.name for path in workspace.iterdir()}
    assert {
        "e2e_results.json",
        f"per_utt_R_{fx.ARM}.csv",
        f"per_utt_N_{fx.ARM}.csv",
        f"per_utt_R_{fx.OTHER_ARM}.csv",
        f"per_utt_N_{fx.OTHER_ARM}.csv",
    } <= names
    results = load_results(workspace)
    assert list(results) == [
        "generated_at",
        "schema_version",
        "data",
        "asr",
        "arms",
        "direct_query_oracle",
        "retrieval_cost",
        "provenance",
        "deviations",
    ]
    assert datetime.fromisoformat(results["generated_at"]).tzinfo is not None
    assert results["data"]["arms"] == list(ARMS) and list(results["arms"]) == list(ARMS)
    assert (results["data"]["n_R"], results["data"]["n_N"]) == (4, 3)
    assert results["data"]["k_list"] == [1, 5, 10, 100]
    assert results["data"]["primary_metric"] == "E2E@10"
    assert results["data"]["excluded_N"] == fx.EXCLUDED_N
    assert results["asr"] == json.loads((workspace / "asr_wer.json").read_text())
    for (
        arm
    ) in ARMS:  # two code paths (asr.py's report, the scorer's cost block) read the same `sec`
        cost = results["arms"][arm]["cost"]["asr_sec_per_utt_R"]
        assert cost == pytest.approx(results["asr"]["extraction_sec"]["mean"])


def test_the_qwen_2x2_and_hypotheses_match_the_hand_computation(workspace: Path) -> None:
    score.run_score(list(ARMS))
    block = load_results(workspace)["arms"][fx.ARM]["hypotheses"]
    assert block["metric"] == "E2E@10" and block["b_config"] == "PRIMARY"
    assert block["indexes"] == {"van": "vanilla@norerank", "pmc": "pmc_primary@norerank"}
    cells = {name: (cell["successes"], cell["n"]) for name, cell in block["cells"].items()}
    assert cells == {"van_A": (1, 4), "pmc_A": (2, 4), "van_B": (2, 4), "pmc_B": (2, 4)}

    comparisons = block["comparisons"]
    assert list(comparisons) == ["H1_A", "H1_B", "H2_Van", "H2_PMC", "H3", "H4", "combined"]
    expected = {  # diff, b, c
        "H1_A": (0.25, 1, 0),
        "H1_B": (0.0, 0, 0),
        "H2_Van": (0.25, 1, 0),
        "H2_PMC": (0.0, 0, 0),
        "H4": (-1 / 3, 0, 1),
        "combined": (0.25, 1, 0),
    }
    for name, (diff, b, c) in expected.items():
        got = comparisons[name]
        assert (got["diff"], got["b"], got["c"]) == pytest.approx((diff, b, c)), name
        assert got["p_mcnemar"] == 1.0  # one discordant pair at most
    assert comparisons["H3"]["diff"] == pytest.approx(-0.25)  # 0.5 - 0.5 - 0.5 + 0.25
    assert comparisons["H3"]["p_mcnemar"] is None and comparisons["H3"]["holm_p"] is None
    assert (comparisons["H4"]["n"], comparisons["H1_A"]["n"]) == (3, 4)

    assert block["holm"] == {
        "alpha": 0.05,
        "family": ["H1_A", "H2_Van", "H4"],
        "method": "Holm-Bonferroni step-down",
    }
    for name in ("H1_A", "H2_Van", "H4"):
        assert comparisons[name]["holm_p"] == 1.0 and comparisons[name]["significant"] is False
    for name in ("H1_B", "H2_PMC", "H3", "combined"):
        assert comparisons[name]["holm_p"] is None and comparisons[name]["significant"] is None


def test_the_qwen_metrics_per_config_match_the_hand_computation(workspace: Path) -> None:
    score.run_score(list(ARMS))
    arm = load_results(workspace)["arms"][fx.ARM]
    configs = arm["R"]["configs"]
    flat = {name: (m["tool_call_acc"], m["arg_em"], m["n_executed"]) for name, m in configs.items()}
    assert flat == {
        "A": (0.5, 0.25, 2),
        "PRIMARY": (0.5, 0.5, 2),
        "S1": (0.75, 0.75, 3),
        "S2": (0.5, 0.5, 2),
    }
    wer = configs["A"]["query_wer"]  # "couch" for "sofa" and "sleeping" for "sleep": 2 of 13 words
    assert (wer["edits"], wer["ref_words"]) == (2, 13)
    assert configs["PRIMARY"]["query_wer"]["corpus_wer"] == 0.0

    vanilla_a = configs["A"]["by_index"]["vanilla@norerank"]
    assert vanilla_a["e2e_at_k"] == {"1": 0.25, "5": 0.25, "10": 0.25, "100": 0.5}
    assert vanilla_a["recall_at_k"] == {"1": 0.5, "5": 0.5, "10": 0.5, "100": 1.0}
    assert vanilla_a["e2e_strict_at_k"]["100"] == 0.25
    assert vanilla_a["ann_fidelity"] == pytest.approx(0.99)
    s1_pmc = configs["S1"]["by_index"]["pmc_primary@norerank"]
    assert s1_pmc["e2e_at_k"] == {"1": 0.5, "5": 0.5, "10": 0.75, "100": 0.75}
    assert s1_pmc["recall_at_k"]["1"] == pytest.approx(2 / 3)

    oracle = arm["R"]["text_oracle"]  # every text-oracle call executes: r4 too
    assert (oracle["tool_call_acc"], oracle["arg_em"], oracle["n_executed"]) == (1.0, 1.0, 4)
    assert oracle["by_index"]["vanilla@norerank"]["e2e_at_k"]["5"] == 0.75
    assert oracle["by_index"]["vanilla@norerank"]["ann_fidelity"] == pytest.approx(0.9925)

    direct = load_results(workspace)["direct_query_oracle"]
    assert direct["n"] == 4 and set(direct["by_index"]) == set(fx.INDEX_KEYS)
    assert direct["by_index"]["vanilla@norerank"]["e2e_at_k"] == {
        "1": 0.25,
        "5": 0.5,
        "10": 0.5,
        "100": 0.75,
    }


def test_the_qwen_n_set_separates_false_calls_from_any_call(workspace: Path) -> None:
    score.run_score(list(ARMS))
    configs = load_results(workspace)["arms"][fx.ARM]["N"]["configs"]
    flat = {
        name: (m["n_false_call"], m["n_any_call"], m["false_call_rate"])
        for name, m in configs.items()
    }
    assert flat == {
        "A": (1, 2, 1 / 3),  # search_images (false) + func_name1 (a call to no declared tool)
        "PRIMARY": (0, 0, 0.0),  # B declines both escalated items; n1 keeps A's no-call
        "S1": (1, 1, 1 / 3),  # the plain gate also escalated n1, whose B calls
        "S2": (1, 2, 1 / 3),  # the M1 guard rejects the NONE answers and keeps A
    }


def test_gate_diagnostics_hit_caps_and_cost(workspace: Path) -> None:
    score.run_score(list(ARMS))
    results = load_results(workspace)["arms"]
    qwen = results[fx.ARM]
    gate_r, gate_n = qwen["gate"]["R"], qwen["gate"]["N"]
    assert (gate_r["plain"]["n_escalated"], gate_r["a1"]["n_escalated"]) == (2, 1)
    assert (
        gate_r["plain"]["reasons"]["schema"] == 1 and gate_r["plain"]["reasons"]["ungrounded"] == 1
    )
    assert gate_r["plain"]["b_outcomes"] == {"parsed": 2, "none": 0, "unparseable_other": 0}
    assert (gate_n["plain"]["n_escalated"], gate_n["a1"]["n_escalated"]) == (3, 2)
    assert gate_n["plain"]["b_outcomes"] == {"parsed": 1, "none": 2, "unparseable_other": 0}
    assert gate_n["a1"]["b_outcomes"] == {"parsed": 0, "none": 2, "unparseable_other": 0}
    assert qwen["hit_cap"]["A_R"] == {"n_rows": 4, "n_hit_cap": 1}  # r4 hit the cap
    assert qwen["hit_cap"]["B_R"] == {"n_rows": 2, "n_hit_cap": 0}

    cost = qwen["cost"]
    assert cost["asr_sec_per_utt_R"] == pytest.approx(sum(fx.ASR_SECONDS) / 4)
    assert cost["machine"] == "Apple M1 16 GB, MPS fp16 (LLM), Apple M1 CPU (ASR)"
    assert "single-run" in cost["note"]
    assert results[fx.OTHER_ARM]["cost"]["machine"] == (
        "Colab Tesla T4, CUDA fp16 (LLM), Apple M1 CPU (ASR)"
    )
    assert qwen["generation_environment"]["device"] == "mps"
    assert cost["R"]["A"] == {
        "llm_calls_per_utt": 1.0,
        "prompt_tokens_per_utt": 100.0,
        "completion_tokens_per_utt": (10 + 10 + 10 + fx.CAP_TOKENS) / 4,
        "llm_sec_per_utt": 0.25,
    }
    assert cost["R"]["PRIMARY"]["llm_calls_per_utt"] == 1.25  # only r2 escalates under A1
    assert cost["R"]["PRIMARY"]["prompt_tokens_per_utt"] == 100 + 200 / 4
    assert cost["R"]["S1"]["llm_calls_per_utt"] == 1.5  # r2 and r3 under the plain gate
    assert cost["R"]["S2"] == cost["R"]["PRIMARY"]  # the guarded call is still made
    assert cost["N"]["S1"]["llm_calls_per_utt"] == 2.0

    llama = results[fx.OTHER_ARM]
    assert (
        llama["gate"]["R"]["plain"]["n_escalated"] == 0 and llama["hit_cap"]["B_R"]["n_rows"] == 0
    )
    assert llama["gate"]["N"]["plain"]["b_outcomes"] == {
        "parsed": 0,
        "none": 2,
        "unparseable_other": 1,  # "I cannot help with that."
    }
    assert llama["gate"]["N"]["a1"]["n_escalated"] == 0


def test_the_sensitivity_variants_use_their_own_b_config_and_operating_points(
    workspace: Path,
) -> None:
    score.run_score(list(ARMS))
    sensitivity = load_results(workspace)["arms"][fx.ARM]["sensitivity"]
    assert list(sensitivity) == ["S1", "S2", "pmc_thesiscal", "rerank"]

    def rates(name: str) -> list[float]:
        return [
            sensitivity[name]["cells"][cell]["rate"]
            for cell in ("van_A", "pmc_A", "van_B", "pmc_B")
        ]

    assert rates("S1") == [0.25, 0.5, 0.75, 0.75]
    assert rates("S2") == [0.25, 0.5, 0.5, 0.5]
    assert rates("pmc_thesiscal") == [0.25, 0.5, 0.5, 0.5]
    assert rates("rerank") == [0.5, 0.5, 0.5, 0.5]
    assert sensitivity["S1"]["b_config"] == "S1"
    assert sensitivity["pmc_thesiscal"]["indexes"]["pmc"] == "pmc_thesiscal@norerank"
    assert sensitivity["rerank"]["indexes"] == {
        "van": "vanilla@rerank",
        "pmc": "pmc_primary@rerank",
    }
    s1 = sensitivity["S1"]["comparisons"]
    assert (s1["H2_Van"]["b"], s1["H2_Van"]["c"]) == (2, 0)
    assert (s1["H4"]["b"], s1["H4"]["c"]) == (1, 1)  # S1 fixes n2 and n3 but breaks n1
    for block in sensitivity.values():  # outside the Holm family
        assert all(
            c["holm_p"] is None and c["significant"] is None for c in block["comparisons"].values()
        )
        assert "holm" not in block


# --------------------------------------------------------------------------- retrieval cost


def scored_timing_rows() -> list[dict]:
    """The timing rows of the 9 scored texts (the unscored row is left out)."""
    return [fx.timing_row(text) for text in QWEN_TEXTS]


def test_the_retrieval_cost_block_embeds_the_index_figures(workspace: Path) -> None:
    score.run_score(list(ARMS))
    cost = load_results(workspace)["retrieval_cost"]
    assert list(cost) == ["machine", "note", "index", "timing"]
    assert cost["machine"] == "Apple M1 16 GB, CPU" and "single-run" in cost["note"]
    index = cost["index"]
    assert {key: index[key] for key in ("n_db", "dim", "nlist", "seed", "alpha")} == {
        "n_db": 5000,
        "dim": 512,
        "nlist": 71,
        "seed": 42,
        "alpha": 1.0,
    }
    assert (index["faiss"], index["faiss_threads"]) == ("1.13.2", 1)
    assert index["gap"] == fx.GAP and index["calibration"] == fx.CALIBRATION
    assert list(index["indexes"]) == list(fx.INDEX_NAMES)
    assert index["indexes"] == {  # only the used fields: no path, sha256 or recall of the meta file
        name: dict(entry) for name, entry in fx.INDEX_ENTRIES.items()
    }
    assert index["indexes"]["vanilla"]["gap_norm"] is None
    assert index["indexes"]["pmc_primary"]["n_calibration_text"] == 4000


def test_the_timing_summary_covers_only_the_scored_texts(workspace: Path) -> None:
    score.run_score(list(ARMS))
    timing = load_results(workspace)["retrieval_cost"]["timing"]
    rows = scored_timing_rows()
    assert timing["n_texts"] == 9 == len(QWEN_TEXTS)
    # the 1000 s row of a text nobody executed is in the file but in no mean
    assert any(r["encode_sec"] == 1000.0 for r in read_rows(workspace / "rankings_timing.jsonl"))
    encode = [row["encode_sec"] for row in rows]  # one 19 s cold start, the rest 0.02 .. 0.09
    assert timing["encode_sec"] == {
        "n": 9,
        "mean": pytest.approx(np.mean(encode)),
        "median": pytest.approx(np.median(encode)),
    }
    assert timing["encode_sec"]["median"] == pytest.approx(0.06)
    assert timing["encode_sec"]["mean"] > 2.0  # the cold start moves the mean, not the median
    assert list(timing["search_sec"]) == list(fx.RANK_KEYS)
    for key in fx.RANK_KEYS:
        seconds = [row["search_sec"][key] for row in rows]
        assert timing["search_sec"][key] == {
            "n": 9,
            "mean": pytest.approx(np.mean(seconds)),
            "median": pytest.approx(np.median(seconds)),
        }
    assert timing["search_sec"]["exact"]["mean"] == pytest.approx(0.005)  # 0.001 * mean(1..9)
    assert timing["search_sec"]["pmc_thesiscal@rerank"]["median"] == pytest.approx(
        0.035
    )  # 0.007 * 5


def test_the_timing_summary_follows_the_scored_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """r3's call (T3) is reached only by S1 and by the text oracle. When both answer NONE no
    config executes T3 any more, so its timing row leaves the summary."""
    monkeypatch.setitem(fx.QWEN_SCRIPT, fx.b_needle("Search my photos for", fx.T3), "NONE")
    monkeypatch.setitem(
        fx.QWEN_SCRIPT, fx.oracle_needle("Search my photos for", fx.GOLD[2]), "NONE"
    )
    results = make_workspace(tmp_path, monkeypatch, arms=(fx.ARM,))
    assert fx.T3 not in collected_texts(results)
    score.run_score([fx.ARM])
    timing = load_results(results)["retrieval_cost"]["timing"]
    rows = [fx.timing_row(text) for text in QWEN_TEXTS - {fx.T3}]
    assert timing["n_texts"] == len(rows) == 8
    encode = [row["encode_sec"] for row in rows]
    assert timing["encode_sec"]["mean"] == pytest.approx(np.mean(encode))
    assert timing["encode_sec"]["median"] == pytest.approx(np.median(encode))


def test_the_retrieval_files_are_inputs_of_the_provenance(workspace: Path) -> None:
    score.run_score(list(ARMS))
    inputs = load_results(workspace)["provenance"]["inputs_sha256"]
    for name in ("indexes_meta.json", "rankings_timing.jsonl"):
        assert inputs[str(workspace / name)] == sha256_of(workspace / name)


# --------------------------------------------------------------------------- independent recomputation


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def hits_from_csv(
    rows: list[dict], phase: str, key: str, k: int, strict: bool = False
) -> np.ndarray:
    """E2E@k (or strict) of one phase and index@op, from the CSV columns alone."""
    out = []
    for row in rows:
        rank = row[f"{phase}_rank_{key}"]
        hit = row[f"{phase}_executed"] == "1" and rank != "" and int(rank) <= k
        out.append(hit and (not strict or row[f"{phase}_arg_em"] == "1"))
    return np.array(out)


def test_the_csvs_recompute_every_headline_number(workspace: Path) -> None:
    score.run_score(list(ARMS))
    results = load_results(workspace)
    for arm in ARMS:
        rows = read_csv(workspace / f"per_utt_R_{arm}.csv")
        block = results["arms"][arm]["R"]
        phases = {**{name: block["configs"][name] for name in config_names()}}
        phases["textoracle"] = block["text_oracle"]
        for phase, metrics in phases.items():
            calls = [row[f"{phase}_call"] for row in rows]
            tool_correct = [call == "search_images" for call in calls]
            executed = [t and row[f"{phase}_query"] != "" for t, row in zip(tool_correct, rows)]
            arg_em = [
                t and vab.norm(row[f"{phase}_query"]) == vab.norm(row["gold_caption"])
                for t, row in zip(tool_correct, rows)
            ]
            assert [row[f"{phase}_tool_correct"] == "1" for row in rows] == tool_correct
            assert [row[f"{phase}_executed"] == "1" for row in rows] == executed
            assert [row[f"{phase}_arg_em"] == "1" for row in rows] == arg_em
            assert metrics["tool_call_acc"] == pytest.approx(np.mean(tool_correct))
            assert metrics["arg_em"] == pytest.approx(np.mean(arg_em))
            for key in fx.INDEX_KEYS:
                for k in config.K_LIST:
                    hits = hits_from_csv(rows, phase, key, k)
                    strict = hits_from_csv(rows, phase, key, k, strict=True)
                    by_index = metrics["by_index"][key]
                    assert by_index["e2e_at_k"][str(k)] == pytest.approx(hits.mean())
                    assert by_index["e2e_strict_at_k"][str(k)] == pytest.approx(strict.mean())
                    if any(executed):
                        recall = hits.sum() / sum(executed)
                        assert by_index["recall_at_k"][str(k)] == pytest.approx(recall)


def config_names() -> tuple[str, ...]:
    return ("A", "PRIMARY", "S1", "S2")


def test_the_csvs_recompute_the_n_set_and_the_gate_columns(workspace: Path) -> None:
    score.run_score(list(ARMS))
    results = load_results(workspace)
    for arm in ARMS:
        rows = read_csv(workspace / f"per_utt_N_{arm}.csv")
        tools = {tool["name"] for tool in config.TOOLS}
        for name, metrics in results["arms"][arm]["N"]["configs"].items():
            false_calls = [row[f"{name}_call"] in tools for row in rows]
            assert [row[f"{name}_false_call"] == "1" for row in rows] == false_calls
            assert metrics["false_call_rate"] == pytest.approx(np.mean(false_calls))
            any_call = [row[f"{name}_any_call"] == "1" for row in rows]
            assert metrics["any_call_rate"] == pytest.approx(np.mean(any_call))
        gate = results["arms"][arm]["gate"]["N"]
        assert sum(row["escalated_plain"] == "1" for row in rows) == gate["plain"]["n_escalated"]
        assert sum(row["escalated_a1"] == "1" for row in rows) == gate["a1"]["n_escalated"]
        r_rows = read_csv(workspace / f"per_utt_R_{arm}.csv")
        assert (
            sum(row["escalated_a1"] == "1" for row in r_rows)
            == (results["arms"][arm]["gate"]["R"]["a1"]["n_escalated"])
        )


def test_the_hypothesis_statistics_recompute_from_the_csvs(workspace: Path) -> None:
    score.run_score(list(ARMS))
    results = load_results(workspace)
    for arm in ARMS:
        rows = read_csv(workspace / f"per_utt_R_{arm}.csv")
        n_rows = read_csv(workspace / f"per_utt_N_{arm}.csv")
        van_a = hits_from_csv(rows, "A", "vanilla@norerank", 10)
        pmc_a = hits_from_csv(rows, "A", "pmc_primary@norerank", 10)
        van_b = hits_from_csv(rows, "PRIMARY", "vanilla@norerank", 10)
        pmc_b = hits_from_csv(rows, "PRIMARY", "pmc_primary@norerank", 10)
        fpr_a = np.array([row["A_false_call"] == "1" for row in n_rows])
        fpr_b = np.array([row["PRIMARY_false_call"] == "1" for row in n_rows])
        comparisons = results["arms"][arm]["hypotheses"]["comparisons"]
        pairs = {
            "H1_A": (pmc_a, van_a),
            "H1_B": (pmc_b, van_b),
            "H2_Van": (van_b, van_a),
            "H2_PMC": (pmc_b, pmc_a),
            "H4": (fpr_b, fpr_a),
            "combined": (pmc_b, van_a),
        }
        for name, (first, second) in pairs.items():
            b, c = int((first & ~second).sum()), int((~first & second).sum())
            got = comparisons[name]
            assert (got["b"], got["c"]) == (b, c)
            assert got["diff"] == pytest.approx(first.mean() - second.mean())
            expected_p = (
                1.0 if b + c == 0 else min(1.0, 2 * scipy_stats.binom.cdf(min(b, c), b + c, 0.5))
            )
            assert got["p_mcnemar"] == pytest.approx(expected_p)
            indices = np.random.default_rng(0).integers(0, len(first), size=(2000, len(first)))
            means = (first.astype(int) - second.astype(int))[indices].mean(axis=1)
            low, high = np.percentile(means, [2.5, 97.5])
            assert got["ci"] == pytest.approx([low, high])
        d = pmc_b.astype(int) - pmc_a.astype(int) - van_b.astype(int) + van_a.astype(int)
        assert comparisons["H3"]["diff"] == pytest.approx(d.mean())


# --------------------------------------------------------------------------- reproducibility, provenance


def test_rerunning_reproduces_the_results_apart_from_generated_at(workspace: Path) -> None:
    score.run_score(list(ARMS))
    first = load_results(workspace)
    csvs = {p.name: p.read_bytes() for p in workspace.glob("per_utt_*.csv")}
    score.run_score(list(ARMS))
    second = load_results(workspace)
    assert {**first, "generated_at": None} == {**second, "generated_at": None}
    assert {p.name: p.read_bytes() for p in workspace.glob("per_utt_*.csv")} == csvs
    assert len(csvs) == 4


def test_the_results_file_is_strict_json(workspace: Path) -> None:
    score.run_score(list(ARMS))
    text = (workspace / "e2e_results.json").read_text()

    def refuse(constant: str) -> None:
        raise AssertionError(f"non-finite constant {constant} in e2e_results.json")

    json.loads(text, parse_constant=refuse)
    assert text.endswith("}\n")


def sha256_of(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def test_provenance_hashes_every_input_and_pins_the_code(workspace: Path) -> None:
    score.run_score(list(ARMS))
    provenance = load_results(workspace)["provenance"]

    inputs = provenance["inputs_sha256"]
    assert list(inputs) == sorted(inputs)
    assert all(sha256_of(path) == digest for path, digest in inputs.items())
    expected = {
        *(workspace / name for name in (
            "manifest_R.jsonl", "manifest_N.jsonl", "excluded_N.json", "asr_wer.json",
            "rankings.jsonl", "indexes_meta.json", "rankings_timing.jsonl",
        )),
        *(config.NBEST_R_DIR / f"{uid}.json" for uid, *_ in fx.R_ITEMS),
        *(Path(item["nbest_path"]) for item in agent.load_manifest("N")),
    }  # fmt: skip
    for arm in ARMS:
        for name in ("A_R", "A_N", "A_textoracle_R", "B_R", "B_N", "gate_R", "gate_N"):
            if gen_path(name, arm).is_file():  # llama3b has no B_R
                expected.add(gen_path(name, arm))
        expected.add(config.GEN_DIR / arm / "environment.json")
    assert set(inputs) == {str(path) for path in expected}
    assert len(inputs) == 29 and not gen_path("B_R", fx.OTHER_ARM).exists()

    head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=EXPERIMENT_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert provenance["git_head"] == head and re.fullmatch(r"[0-9a-f]{40}", head)
    for name, digest in provenance["code_sha256"].items():
        assert digest == sha256_of(EXPERIMENT_ROOT / "e2e" / name)
    assert set(provenance["code_sha256"]) >= {
        "score.py",
        "score_inputs.py",
        "score_stats.py",
        "score_retrieval_cost.py",
    }

    constants = provenance["config"]
    assert (constants["BOOT_DRAWS"], constants["BOOT_SEED"], constants["K_LIST"]) == (
        2000,
        0,
        [1, 5, 10, 100],
    )
    assert constants["BACKBONES"] == config.BACKBONES and constants["TOOLS"] == config.TOOLS
    assert "BOOT_SEED" in provenance["bootstrap"] and provenance["numpy"] == np.__version__


def test_a_missing_environment_file_fails_loudly(workspace: Path) -> None:
    (config.GEN_DIR / fx.OTHER_ARM / "environment.json").unlink()
    with pytest.raises(score.CompletenessError, match="environment.json"):
        score.score_all(list(ARMS))


def test_the_deviations_are_embedded(workspace: Path) -> None:
    score.run_score(list(ARMS))
    deviations = load_results(workspace)["deviations"]
    path = Path(deviations["path"])
    assert deviations["sha256"] == sha256_of(path)
    assert deviations["headings"] == [
        line[3:].strip() for line in path.read_text().splitlines() if line.startswith("## ")
    ]


def test_score_all_computes_without_writing(workspace: Path) -> None:
    before = {p.name for p in workspace.iterdir()}
    results, files = score.score_all(list(ARMS))
    assert {p.name for p in workspace.iterdir()} == before
    assert set(files) == {f"per_utt_{s}_{arm}.csv" for s in "RN" for arm in ARMS}
    assert list(results["arms"]) == list(ARMS)


def test_duplicate_arms_are_scored_once(workspace: Path) -> None:
    results, files = score.score_all([fx.ARM, fx.ARM])
    assert results["data"]["arms"] == [fx.ARM] and len(files) == 2


def test_a_single_arm_run_through_the_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    results = make_workspace(tmp_path, monkeypatch, arms=(fx.ARM,))
    capsys.readouterr()
    assert score.main(["score", "--arms", fx.ARM]) == 0
    out = capsys.readouterr().out
    assert f"[{fx.ARM}] E2E@10 van_A=0.2500 pmc_A=0.5000 van_B=0.5000 pmc_B=0.5000" in out
    assert list(load_results(results)["arms"]) == [fx.ARM]


# --------------------------------------------------------------------------- completeness checks


def drop_uid(path: Path, uid: str) -> None:
    write_rows(path, [row for row in read_rows(path) if row["uid"] != uid])


def edit_row(path: Path, uid: str, **changes: object) -> None:
    write_rows(path, [{**row, **changes} if row["uid"] == uid else row for row in read_rows(path)])


def edit_nbest(uid: str, mutate: Callable[[dict], dict]) -> None:
    path = config.NBEST_R_DIR / f"{uid}.json"
    path.write_text(json.dumps(mutate(json.loads(path.read_text()))))


def flip_gate(results: Path) -> None:
    rows = read_rows(gen_path("gate_R"))
    rows[0] = {**rows[0], "plain": {"escalate": True, "reasons": ["schema:unparseable"]}}
    write_rows(gen_path("gate_R"), rows)


def break_rankings(results: Path, mutate: Callable[[list[dict]], list[dict]]) -> None:
    write_rows(results / "rankings.jsonl", mutate(read_rows(results / "rankings.jsonl")))


def edit_meta(results: Path, **changes: object) -> None:
    path = results / "indexes_meta.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), **changes}))


def meta_with(name: str, **changes: object) -> dict:
    return {n: {**e, **(changes if n == name else {})} for n, e in fx.INDEX_ENTRIES.items()}


def meta_without(name: str, key: str) -> dict:
    return {
        n: {k: v for k, v in e.items() if not (n == name and k == key)}
        for n, e in fx.INDEX_ENTRIES.items()
    }


R2, R1, N1 = "r2_100002", "r1_100001", "irrelevance_0"

SCENARIOS: dict[str, tuple[Callable[[Path], None], str]] = {
    "missing A row": (lambda r: drop_uid(gen_path("A_R"), R1), r"A_R rows: 1 missing .*r1_100001"),
    "missing A_N row": (lambda r: drop_uid(gen_path("A_N"), N1), r"A_N rows: 1 missing"),
    "missing B row": (
        lambda r: drop_uid(gen_path("B_R"), R2),
        r"B_R rows .*: 1 missing .*r2_100002",
    ),
    "missing B_N file": (lambda r: gen_path("B_N").unlink(), r"B_N rows .*: 3 missing"),
    "B row for an item the plain gate kept": (
        lambda r: write_rows(
            gen_path("B_R"),
            read_rows(gen_path("B_R")) + [{**read_rows(gen_path("B_R"))[0], "uid": R1}],
        ),
        r"B_R rows .*1 unexpected .*r1_100001",
    ),
    "B row from another escalation prompt": (
        lambda r: edit_row(gen_path("B_R"), R2, prompt_hash="0" * 64),
        r"B_R: 1 row\(s\) were generated from another escalation prompt",
    ),
    "gate decision differs from the recomputed one": (
        flip_gate,
        r"gate_R: the stored decision for r1_100001 differs",
    ),
    "gate file lacks a uid": (
        lambda r: drop_uid(gen_path("gate_N"), N1),
        r"gate_N rows: 1 missing",
    ),
    "gate file absent": (lambda r: gen_path("gate_R").unlink(), r"gate_R\.jsonl does not exist"),
    "A row from an older N-best": (
        lambda r: edit_nbest(R1, lambda nbest: {**nbest, "candidates": nbest["candidates"][::-1]}),
        r"A_R: A row for r1_100001 was generated from a different prompt",
    ),
    "missing text-oracle row": (
        lambda r: drop_uid(gen_path("A_textoracle_R"), R1),
        r"A_textoracle_R rows: 1 missing",
    ),
    "text-oracle row from another prompt": (
        lambda r: edit_row(gen_path("A_textoracle_R"), R1, prompt_hash="0" * 64),
        r"A_textoracle_R: 1 row\(s\) were generated from another prompt",
    ),
    "uid twice in a generation file": (
        lambda r: write_rows(gen_path("A_N"), read_rows(gen_path("A_N")) * 2),
        r"A_N\.jsonl: uid irrelevance_0 appears twice",
    ),
    "row of another model": (
        lambda r: edit_row(gen_path("A_N"), N1, model_id="meta-llama/Llama-3.2-3B-Instruct"),
        r"is phase 'A_N', model 'meta-llama",
    ),
    "row of another phase": (
        lambda r: edit_row(gen_path("A_N"), N1, phase="A_R"),
        r"is phase 'A_R'",
    ),
    "row with a malformed field": (
        lambda r: edit_row(gen_path("A_N"), N1, n_gen_tok="12"),
        r"row of irrelevance_0 has a malformed field",
    ),
    "row with a missing key": (
        lambda r: write_rows(
            gen_path("A_N"),
            [{k: v for k, v in row.items() if k != "sec"} for row in read_rows(gen_path("A_N"))],
        ),
        r"lacks \['sec'\]",
    ),
    "N-best file gone": (
        lambda r: Path(agent.load_manifest("N")[0]["nbest_path"]).unlink(),
        r"no N-best file for N item irrelevance_0",
    ),
    "N-best without sec": (
        lambda r: edit_nbest(R1, lambda nbest: {k: v for k, v in nbest.items() if k != "sec"}),
        r"has no numeric `sec`",
    ),
    "executed query without a rankings row": (
        lambda r: break_rankings(r, lambda rows: [x for x in rows if x["text"] != fx.T3]),
        r"1 executed query without a rankings row .*a man rides a wave on a surfboard",
    ),
    "gold caption without a rankings row": (
        lambda r: break_rankings(r, lambda rows: [x for x in rows if x["text"] != fx.GOLD[3]]),
        r"without a rankings row .*Green bus parked near a tall building\.",
    ),
    "rankings file absent": (
        lambda r: (r / "rankings.jsonl").unlink(),
        r"rankings\.jsonl does not exist",
    ),
    "rankings row of the wrong length": (
        lambda r: break_rankings(
            r, lambda rows: [{**rows[0], "exact": rows[0]["exact"][:99]}, *rows[1:]]
        ),
        r"`exact` is not 100 distinct cocoids",
    ),
    "rankings row with a repeated cocoid": (
        lambda r: break_rankings(
            r, lambda rows: [{**rows[0], "vanilla@rerank": [1] * 100}, *rows[1:]]
        ),
        r"`vanilla@rerank` is not 100 distinct cocoids",
    ),
    "rankings row whose hash does not match": (
        lambda r: break_rankings(r, lambda rows: [{**rows[0], "text": "tampered"}, *rows[1:]]),
        r"text_sha256 does not match its text",
    ),
    "rankings row twice": (
        lambda r: break_rankings(r, lambda rows: [*rows, rows[0]]),
        r"repeats text_sha256",
    ),
    "indexes_meta.json absent": (
        lambda r: (r / "indexes_meta.json").unlink(),
        r"indexes_meta\.json does not exist",
    ),
    "rankings_timing.jsonl absent": (
        lambda r: (r / "rankings_timing.jsonl").unlink(),
        r"rankings_timing\.jsonl does not exist; it is written by `python -m e2e.retrieval rank`",
    ),
    "indexes built for another manifest_R": (
        lambda r: edit_meta(r, manifest_R={"sha256": "0" * 64, "n": 4}),
        r"indexes_meta\.json was built for another manifest_R\.jsonl \(sha256 000000000000, now",
    ),
    "indexes_meta without a gap norm": (
        lambda r: edit_meta(r, gap={"pmc_primary_norm": 0.8}),
        r"indexes_meta\.json: gap must hold \[.*'norm_of_difference'",
    ),
    "indexes_meta without an index": (
        lambda r: edit_meta(r, indexes={"vanilla": fx.INDEX_ENTRIES["vanilla"]}),
        r"indexes_meta\.json: indexes must hold \['vanilla', 'pmc_primary', 'pmc_thesiscal'\]",
    ),
    "indexes_meta with a non-numeric build time": (
        lambda r: edit_meta(r, indexes=meta_with("vanilla", build_seconds="fast")),
        r"indexes\.vanilla has a non-numeric field",
    ),
    "indexes_meta without bytes per vector": (
        lambda r: edit_meta(r, indexes=meta_without("pmc_primary", "file_bytes_per_vector")),
        r"indexes\.pmc_primary must hold .*file_bytes_per_vector",
    ),
    "scored text without a timing row": (
        lambda r: write_rows(
            r / "rankings_timing.jsonl",
            [
                x
                for x in read_rows(r / "rankings_timing.jsonl")
                if x["text_sha256"] != fx.sha256_hex(fx.T3)
            ],
        ),
        r"1 scored text\(s\) have no row in rankings_timing\.jsonl \(e\.g\. \['a man rides a wave",
    ),
    "timing row twice": (
        lambda r: write_rows(
            r / "rankings_timing.jsonl",
            [*read_rows(r / "rankings_timing.jsonl"), fx.timing_row(fx.T1)],
        ),
        r"rankings_timing\.jsonl:\d+ repeats text_sha256",
    ),
    "timing row of the unscored text twice": (
        lambda r: write_rows(
            r / "rankings_timing.jsonl",
            [*read_rows(r / "rankings_timing.jsonl"), fx.UNSCORED_TIMING],
        ),
        r"rankings_timing\.jsonl:\d+ repeats text_sha256",
    ),
    "timing row without a search time": (
        lambda r: write_rows(
            r / "rankings_timing.jsonl",
            [
                {**x, "search_sec": {k: v for k, v in x["search_sec"].items() if k != "exact"}}
                for x in read_rows(r / "rankings_timing.jsonl")
            ],
        ),
        r"is not a timing row",
    ),
    "timing row with a negative encode time": (
        lambda r: write_rows(
            r / "rankings_timing.jsonl",
            [{**x, "encode_sec": -1.0} for x in read_rows(r / "rankings_timing.jsonl")],
        ),
        r"is not a timing row",
    ),
    "timing file with a torn line": (
        lambda r: (r / "rankings_timing.jsonl").open("a").write('{"text_sha256": "ab'),
        r"rankings_timing\.jsonl:\d+ is not valid JSON",
    ),
    "asr report of a smoke run": (
        lambda r: asr.run_wer(2, None),
        r"covers 2 of 4 manifest rows, not the 4 R items",
    ),
    "asr report absent": (lambda r: (r / "asr_wer.json").unlink(), r"asr_wer\.json does not exist"),
    "exclusion report of another manifest": (
        lambda r: (r / "excluded_N.json").write_text(json.dumps({**fx.EXCLUDED_N, "n_kept": 239})),
        r"keeps 239 items, manifest_N has 3",
    ),
    "manifest repeating a uid": (
        lambda r: write_rows(r / "manifest_N.jsonl", read_rows(r / "manifest_N.jsonl")[:2] * 2),
        r"manifest_N\.jsonl repeats a uid",
    ),
}


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_incomplete_inputs_raise_instead_of_being_skipped(workspace: Path, scenario: str) -> None:
    tamper, message = SCENARIOS[scenario]
    tamper(workspace)
    with pytest.raises(CompletenessError, match=message):
        score.score_all([fx.ARM])


def test_the_untouched_workspace_scores_cleanly(workspace: Path) -> None:
    assert list(score.score_all(list(ARMS))[0]["arms"]) == list(ARMS)


def test_a_requested_arm_without_generations_raises(workspace: Path) -> None:
    config.GEN_DIR.joinpath("ghost").mkdir()
    assert score.score_all([fx.ARM])  # an existing arm is fine
    with pytest.raises(CompletenessError, match=r"no generation directory for \['nonexistent'\]"):
        score.score_all([fx.ARM, "nonexistent"])


def test_the_cli_reports_incompleteness_and_writes_no_results(
    workspace: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    drop_uid(gen_path("B_R"), R2)
    capsys.readouterr()
    assert score.main(["score", "--arms", fx.ARM]) == score.EXIT_INCOMPLETE == 2
    err = capsys.readouterr().err
    assert err.startswith("INCOMPLETE: ") and "B_R rows" in err and R2 in err
    assert not (workspace / "e2e_results.json").exists()
    assert not list(workspace.glob("per_utt_*.csv"))
