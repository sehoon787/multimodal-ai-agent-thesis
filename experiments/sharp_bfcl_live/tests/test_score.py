"""score.py and stats.py on synthetic fixtures: AST-check and false-call wiring, the paired statistics
against hand-computed values (and against pmc_sharp_e2e's own score_stats), Holm, the numbers of
the scored toy experiment worked out by hand, the INCOMPLETE exit and re-run determinism."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from toys import IRRELEVANT, MULTIPLE, PMC_COLAB, SIMPLE, import_pmc_colab, score_argv

from bfcl_live import score, stats

# --------------------------------------------------------------------------- wiring


@pytest.mark.parametrize(("raw", "expected"), [
    ("[get_weather(city='Boston')]", (True, False)),  # right; the optional unit may be left out
    ("[get_weather(city='Boston, MA', unit='fahrenheit')]", (True, False)),  # another accepted answer
    ("[get_weather(city='Austin')]", (False, False)),  # wrong value
    ("[get_weather(city='Boston', days=3)]", (False, False)),  # extra argument
    ("[set_timer(minutes=1)]", (False, False)),  # another function
    ("I cannot tell.", (False, True)),  # no call
])
def test_whole_call_accuracy_wiring(raw: str, expected: tuple[bool, bool]) -> None:
    assert score.outcome("simple", raw, SIMPLE) == expected


def test_whole_call_accuracy_checks_types_and_the_gold_function() -> None:
    assert score.outcome("multiple", "[set_timer(minutes=10)]", MULTIPLE) == (True, False)
    assert score.outcome("multiple", "[set_timer(minutes='10')]", MULTIPLE) == (False, False)  # string for integer
    assert score.outcome("multiple", "[get_weather(city='Boston')]", MULTIPLE) == (False, False)  # offered, not gold


@pytest.mark.parametrize(("raw", "expected"), [
    ("[set_timer(minutes=5)]", (True, False)),  # a call to an offered function: a false call
    ("[get_weather(city='Oslo')]", (False, False)),  # a function that is not offered is no false call
    ("NONE", (False, True)),
    ("Sorry, I cannot help with that.", (False, True)),
])
def test_false_call_wiring(raw: str, expected: tuple[bool, bool]) -> None:
    assert score.outcome("irrelevance", raw, IRRELEVANT) == expected


# --------------------------------------------------------------------------- statistics


def test_mcnemar_and_holm_against_hand_values() -> None:
    assert stats.mcnemar_exact(0, 0) == 1.0
    assert stats.mcnemar_exact(1, 4) == 0.375  # 2 * (C(5,0) + C(5,1)) / 2**5
    assert stats.mcnemar_exact(0, 6) == 0.03125  # 2 * C(6,0) / 2**6
    assert stats.mcnemar_exact(3, 3) == 1.0  # capped at 1
    assert stats.holm_adjust([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert stats.holm_adjust([0.2, 0.01, 0.5]) == pytest.approx([0.4, 0.03, 0.5])


def test_paired_difference_uses_the_documented_index_matrix() -> None:
    first = np.array([1, 1, 1, 0, 1, 0, 1, 1], dtype=bool)
    second = np.array([0, 1, 1, 0, 0, 1, 1, 0], dtype=bool)
    result = stats.paired_difference(first, second)
    delta = first.astype(int) - second.astype(int)
    assert (result["n"], result["b"], result["c"], result["diff"]) == (8, 3, 1, 0.25)
    assert result["p_mcnemar"] == 2 * (1 + 4) / 16  # b + c = 4, min 1
    positions = np.random.default_rng(0).integers(0, 8, size=(2000, 8))  # the docstring's construction
    assert result["ci"] == pytest.approx(list(np.percentile(delta[positions].mean(axis=1), [2.5, 97.5])))
    summary = stats.cell_summary(first)
    assert (summary["successes"], summary["rate"]) == (6, 0.75)
    assert summary["ci"] == pytest.approx(list(np.percentile(first.astype(float)[positions].mean(axis=1), [2.5, 97.5])))


def test_copied_statistics_equal_pmc_score_stats() -> None:
    (pmc,) = import_pmc_colab("e2e.score_stats", directory=PMC_COLAB.parent)
    rng = np.random.default_rng(7)
    for n in (5, 37, 200):
        first, second = rng.integers(0, 2, n).astype(bool), rng.integers(0, 2, n).astype(bool)
        assert stats.paired_difference(first, second) == pmc.paired_difference(first, second)
        assert stats.cell_summary(first) == pmc.cell_summary(first)
    assert stats.holm_adjust([0.3, 0.02, 0.04]) == pmc.holm_adjust([0.3, 0.02, 0.04])
    assert (stats.BOOT_SEED, stats.BOOT_DRAWS) == (0, 2000)


# --------------------------------------------------------------------------- the scored toy experiment


def by_arm(results: dict, name: str, arm: str) -> tuple:
    block = results["hypotheses"][name]["by_arm"][arm]
    return block["diff"], block["b"], block["c"], block["p_mcnemar"]


def test_hypotheses_match_hand_computed_toy_values(scored: dict) -> None:
    """live_simple: A is right on items 0, 2, 3, 5 (4/6). 0.8B and 3B (M1 guard): SHARP takes B on
    item 1 (right) and keeps A on 2 (B breaks the schema) and 4 (B = NONE): 5/6. 9B (no guard): B on
    1 (right), 2 (wrong) and 4 (no call): 4/6. live_multiple: A right on item 0; B repairs 1 and 2.
    live_irrelevance: A calls on 1 and 2; B declines 2."""
    r = scored["json"]
    for arm in ("qwen35_08b", "llama3b"):
        assert by_arm(r, "H1", arm) == pytest.approx((1 / 6, 1, 0, 1.0))
    assert by_arm(r, "H1", "qwen35_9b") == pytest.approx((0.0, 1, 1, 1.0))
    h1 = r["hypotheses"]["H1"]
    assert h1["in_holm_family"] and [b["p_holm"] for b in h1["by_arm"].values()] == [1.0, 1.0, 1.0]
    assert not any(b["holm_reject"] for b in h1["by_arm"].values())
    for arm in ("qwen35_08b", "llama3b", "qwen35_9b"):
        assert by_arm(r, "H3", arm) == pytest.approx((2 / 3, 2, 0, 0.5))  # 2 * C(2,0) / 2**2
        assert by_arm(r, "H2", arm) == pytest.approx((-1 / 3, 0, 1, 1.0))
    assert "p_holm" not in r["hypotheses"]["H2"]["by_arm"]["qwen35_9b"]
    assert r["hypotheses"]["H1"]["by_arm"]["llama3b"]["prediction"] == "near zero"


def test_categories_match_hand_computed_toy_values(scored: dict) -> None:
    arms = scored["json"]["arms"]
    simple, nine = arms["qwen35_08b"]["categories"]["simple"], arms["qwen35_9b"]["categories"]["simple"]
    # ORACLE: items 1, 3, 5 right; 0, 2, 4 share A's generation (1-best == source): right, right, no call
    assert [simple["conditions"][c]["successes"] for c in ("A", "SHARP", "ORACLE")] == [4, 5, 5]
    assert {c: b["count"] for c, b in simple["no_call"].items()} == {"A": 1, "SHARP": 1, "ORACLE": 1}
    assert (simple["asr_gap"]["oracle_minus_a_items"], simple["asr_gap"]["recovered_share"]) == (1, 1.0)
    assert nine["asr_gap"]["recovered_share"] == 0.0
    diag = simple["diagnostics"]
    counts = (diag["escalation"]["count"], diag["guard_rejections"]["count"], diag["repairs"], diag["harms"])
    assert counts == (3, 2, 1, 0)
    assert diag["a_right_at_risk"] == {"n": 3, "count": 1, "rate": 1 / 3}  # item 2: right, ungrounded unit
    assert diag["escalation_reasons"] == {"schema": 1, "ungrounded": 2, "contested": 0}
    assert diag["sharp_dev"]["escalation_rate"] == 0.72  # SHARP's dev rate, frozen bfcl_simple config of 0.8B
    assert (nine["diagnostics"]["guard_rejections"], nine["diagnostics"]["harms"]) == (None, 1)
    irr8, irr9 = arms["qwen35_08b"]["categories"]["irrelevance"], arms["qwen35_9b"]["categories"]["irrelevance"]
    assert [irr8["conditions"][c]["successes"] for c in ("A", "SHARP", "ORACLE")] == [2, 1, 0]  # false calls
    assert (irr8["diagnostics"]["escalation"]["count"], irr9["diagnostics"]["escalation"]["count"]) == (1, 2)
    assert "no_call" not in irr8 and "asr_gap" not in irr8
    assert simple["cost"]["A"] == {"calls": 6, "calls_per_item": 1.0, "prompt_tokens": 600, "completion_tokens": 60}
    assert simple["cost"]["SHARP"] == {"calls": 9, "calls_per_item": 1.5, "prompt_tokens": 900, "completion_tokens": 90}


def test_runs_deviations_and_provenance(scored: dict) -> None:
    r = scored["json"]
    runs = r["arms"]["llama3b"]["runs"]
    assert (runs["pass1"]["device"], runs["pass2"]["device"]) == ("NVIDIA L4", "NVIDIA A100-SXM4-40GB")
    assert runs["pass1"]["generations"] == 21 and runs["pass1"]["wall_clock_sec_per_generation"]["median"] == 0.5
    assert r["deviations"]["headings"] == ["First heading (2026-11-26)", "Second heading"]
    assert r["data"]["n"] == {"simple": 6, "multiple": 3, "irrelevance": 3} and r["schema_version"] == 1
    inputs = r["provenance"]["inputs_sha256"]
    for name in ("final_qwen35_9b.jsonl", "records_simple.json", "decisions_llama3b.json", "environment.json"):
        assert any(p.endswith(name) for p in inputs)
    assert set(r["provenance"]["code_sha256"]) >= {"score.py", "stats.py", "report.py"}


def test_rerun_is_deterministic(scored: dict, tmp_path: Path) -> None:
    again = tmp_path / "again.json"
    assert score.main(score_argv(scored["root"], again)) == 0
    second = json.loads(again.read_text(encoding="utf-8"))
    assert {**second, "generated_at": None} == {**scored["json"], "generated_at": None}


def corrupt_missing_t2(root: Path) -> None:
    (root / "gen" / "pass2" / "llama3b" / "T2.jsonl").unlink()


def corrupt_prompts_after_run(root: Path) -> None:
    path = root / "results" / "prompts" / "pass2" / "prompts_qwen35_9b.jsonl"
    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")


def corrupt_final_row(root: Path) -> None:
    path = root / "results" / "final" / "final_qwen35_08b.jsonl"
    path.write_text("".join(path.read_text(encoding="utf-8").splitlines(keepends=True)[1:]), encoding="utf-8")


def corrupt_decision(root: Path) -> None:
    path = root / "results" / "prompts" / "pass2" / "decisions_llama3b.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    report["items"][0]["escalate"] = not report["items"][0]["escalate"]
    path.write_text(json.dumps(report), encoding="utf-8")


def corrupt_deviations(root: Path) -> None:
    (root / "DEVIATIONS.md").unlink()


@pytest.mark.parametrize("corrupt", [corrupt_missing_t2, corrupt_prompts_after_run, corrupt_final_row,
                                     corrupt_decision, corrupt_deviations])
def test_missing_or_stale_input_exits_incomplete(scored: dict, tmp_path: Path, corrupt, capsys) -> None:
    root = tmp_path / "copy"
    shutil.copytree(scored["root"], root)
    corrupt(root)
    out = tmp_path / "out.json"
    assert score.main(score_argv(root, out)) == score.EXIT_INCOMPLETE == 2
    assert not out.exists() and capsys.readouterr().err.startswith("INCOMPLETE: ")
