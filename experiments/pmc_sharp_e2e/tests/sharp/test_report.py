"""Tests of e2e.report: the markdown is rendered from e2e_results.json and from nothing else, every
number comes from that file, a missing value raises, and the PREREG prose is verbatim. The results
come from the real scorer on the synthetic dataset of test_score_fixtures."""

from __future__ import annotations

import ast
import copy
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import test_score_fixtures as fx

from e2e import config, report, score

EXPERIMENT_ROOT = Path(__file__).resolve().parents[2]
SECTIONS = [
    "# PMC x SHARP end-to-end 2x2: results",
    "## 1. Data",
    "## 2. ASR (Whisper small.en, 5-best, R set)",
    "## 3. Results per backbone",
    f"### 3.1 {fx.ARM} (Qwen/Qwen3.5-0.8B)",
    f"### 3.2 {fx.OTHER_ARM} (meta-llama/Llama-3.2-3B-Instruct)",
    "## 4. Retrieval cost",
    "## 5. Reference row: direct-query oracle",
    "## 6. Limitations",
    "## 7. Deviations from the pre-registration",
    "## 8. Provenance",
]


@pytest.fixture(scope="module")
def scored(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """e2e_results.json of the synthetic dataset (both arms), as the scorer wrote it."""
    with pytest.MonkeyPatch.context() as monkeypatch:
        results = fx.make_workspace(tmp_path_factory.mktemp("report"), monkeypatch)
        assert score.run_score(list(fx.ARMS)) == 0
    return json.loads((results / "e2e_results.json").read_text())


@pytest.fixture(scope="module")
def rendered(scored: dict[str, Any]) -> str:
    return report.render(scored)


def row_cells(rendered: str, first_cell: str) -> list[str]:
    """The cells after the first of the (first) table row whose first cell is `first_cell`."""
    for line in rendered.splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if line.startswith("|") and cells[0] == first_cell:
            return cells[1:]
    raise AssertionError(f"no table row starting with {first_cell!r}")


def normalized(text: str) -> str:
    return " ".join(text.split())


# --------------------------------------------------------------------------- structure


def test_sections_come_in_order_and_the_render_is_deterministic(
    scored: dict[str, Any], rendered: str
) -> None:
    positions = [rendered.index(f"\n{heading}\n") if i else 0 for i, heading in enumerate(SECTIONS)]
    assert positions == sorted(positions) and rendered.startswith(SECTIONS[0])
    assert rendered.endswith("\n") and not rendered.endswith("\n\n")
    assert report.render(scored) == rendered


def test_every_table_row_has_as_many_cells_as_its_header(rendered: str) -> None:
    def cells(line: str) -> int:
        return len(re.split(r"(?<!\\)\|", line.strip())) - 2

    blocks, current = [], []
    for line in rendered.splitlines():
        if line.startswith("|"):
            current.append(line)
        elif current:
            blocks, current = [*blocks, current], []
    assert len(blocks) >= 20
    for block in blocks:
        assert {cells(line) for line in block} == {cells(block[0])}, block[0]
        assert set(block[1].replace("|", "").replace(":", "")) == {"-"}  # the rule row


def test_each_arm_has_every_part(rendered: str) -> None:
    for heading in (
        "#### E2E@10 in the 2x2",
        "#### Hypotheses (E2E@10 on R, false-call indicator on N)",
        "#### Tool call and argument metrics, per config",
        "#### Retrieval metrics, primary operating points (no-rerank)",
        "#### Reference row: text-oracle agent",
        "#### Retrieval metrics, remaining operating points",
        "#### Sensitivity (pre-declared",
        "#### Gate diagnostics",
        "#### Cost per utterance",
    ):
        assert rendered.count(heading) == 2, heading  # one per arm


# --------------------------------------------------------------------------- numbers from the JSON


def test_the_2x2_cells_print_rate_ci_and_counts(scored: dict[str, Any], rendered: str) -> None:
    cells = scored["arms"][fx.ARM]["hypotheses"]["cells"]
    expected = {}
    for name, cell in cells.items():
        low, high = cell["ci"]
        expected[name] = (
            f"{cell['rate']:.4f} [{low:.4f}, {high:.4f}] ({cell['successes']}/{cell['n']})"
        )
    assert row_cells(rendered, "A (prompt A only)")[:2] == [expected["van_A"], expected["pmc_A"]]
    assert row_cells(rendered, "B (PRIMARY)")[:2] == [expected["van_B"], expected["pmc_B"]]
    assert expected["pmc_A"] == "0.5000 [0.0000, 1.0000] (2/4)"  # the hand-computed cell


def test_the_hypothesis_table_prints_diff_ci_counts_p_and_holm(
    scored: dict[str, Any], rendered: str
) -> None:
    comparisons = scored["arms"][fx.ARM]["hypotheses"]["comparisons"]
    for name, c in comparisons.items():
        low, high = c["ci"]
        pair = f"{c['b']}/{c['c']}" if c["b"] is not None else "-"
        p = f"{c['p_mcnemar']:.4f}" if c["p_mcnemar"] is not None else "-"
        holm = f"{c['holm_p']:.4f}" if c["holm_p"] is not None else "-"
        significant = {None: "-", True: "yes", False: "no"}[c["significant"]]
        assert row_cells(rendered, c["label"])[:6] == [
            f"{c['diff']:+.4f}",
            f"[{low:+.4f}, {high:+.4f}]",
            pair,
            p,
            holm,
            significant,
        ], name


def test_the_per_config_tables_print_the_metrics(scored: dict[str, Any], rendered: str) -> None:
    arm = scored["arms"][fx.ARM]
    for name in ("A", "PRIMARY", "S1", "S2"):
        r, n = arm["R"]["configs"][name], arm["N"]["configs"][name]
        wer = r["query_wer"]
        assert row_cells(rendered, name)[:7] == [
            f"{r['tool_call_acc']:.4f}",
            f"{r['arg_em']:.4f}",
            f"{r['n_executed']}/{r['n']}",
            f"{wer['corpus_wer']:.4f}",
            f"{wer['mean_utt_wer']:.4f}",
            f"{n['false_call_rate']:.4f}",
            f"{n['any_call_rate']:.4f}",
        ]
    vanilla = arm["R"]["configs"]["A"]["by_index"]["vanilla@norerank"]
    line = next(
        line for line in rendered.splitlines() if line.startswith("| A | vanilla@norerank |")
    )
    cells = [cell.strip() for cell in line.strip("|").split("|")]
    assert cells[2:] == [
        *(f"{vanilla['e2e_at_k'][k]:.4f}" for k in ("1", "5", "10", "100")),
        f"{vanilla['e2e_strict_at_k']['10']:.4f}",
        f"{vanilla['recall_at_k']['10']:.4f}",
        f"{vanilla['ann_fidelity']:.4f}",
    ]


def test_gate_cost_and_reference_rows(scored: dict[str, Any], rendered: str) -> None:
    qwen = scored["arms"][fx.ARM]
    assert "| R | plain gate | 2/4 | 0.5000 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 2 | 0 | 0 |" in rendered
    assert (
        "| N | A1 gate (decline-aware) | 2/3 | 0.6667 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 0 |"
        in rendered
    )
    assert "| A_R | 4 | 1 |" in rendered  # r4 hit the cap
    cost = qwen["cost"]["R"]["PRIMARY"]
    assert (
        f"| R | PRIMARY | {cost['llm_calls_per_utt']:.3f} | {cost['prompt_tokens_per_utt']:.3f} | "
        f"{cost['completion_tokens_per_utt']:.3f} | {cost['llm_sec_per_utt']:.3f} |" in rendered
    )
    assert f"mean {qwen['cost']['asr_sec_per_utt_R']:.3f} s per utterance" in rendered
    assert qwen["cost"]["machine"] in rendered and qwen["cost"]["note"] in rendered
    oracle = qwen["R"]["text_oracle"]
    assert f"Tool-Call Acc {oracle['tool_call_acc']:.4f}, Arg EM {oracle['arg_em']:.4f}" in rendered
    direct = scored["direct_query_oracle"]["by_index"]["vanilla@norerank"]
    oracle_section = rendered.split("## 5. Reference row")[1].split("## 6. Limitations")[0]
    assert row_cells(oracle_section, "vanilla@norerank")[:4] == [
        f"{direct['e2e_at_k'][k]:.4f}" for k in ("1", "5", "10", "100")
    ]


def test_data_and_asr_sections(scored: dict[str, Any], rendered: str) -> None:
    assert "n = 4 (PREREG: 1000)" in rendered and "n = 3, after excluding 1 of 4" in rendered
    assert 'excluded `irrelevance_9`: "Name a pop song." (matched: song)' in rendered
    one_best = scored["asr"]["one_best"]
    assert row_cells(rendered, "1-best (rank 0)") == [
        f"{one_best['corpus_wer']:.4f}",
        f"{one_best['mean_utt_wer']:.4f}",
        f"{one_best['edits']} / {one_best['ref_words']}",
    ]
    assert "ASR wall-clock: mean 2.500 s per utterance" in rendered


def test_sensitivity_blocks_name_their_variant(scored: dict[str, Any], rendered: str) -> None:
    for name, variant in scored["arms"][fx.ARM]["sensitivity"].items():
        indexes = variant["indexes"]
        assert (
            f"**{name}**: B = {variant['b_config']}, Van = {indexes['van']}, PMC = {indexes['pmc']};"
            in rendered
        )
    assert rendered.count("**rerank**: B = PRIMARY, Van = vanilla@rerank") == 2


def test_the_retrieval_cost_section(scored: dict[str, Any], rendered: str) -> None:
    cost = scored["retrieval_cost"]
    index, timing = cost["index"], cost["timing"]
    section = rendered.split("## 4. Retrieval cost")[1].split("## 5. Reference row")[0]
    assert f"machine: {cost['machine']}; {cost['note']}." in section
    assert (
        "Database 5000 x 512, nlist 71, alpha 1.0, seed 42, faiss 1.13.2 on 1 thread(s)." in section
    )
    gap = index["gap"]
    assert (
        f"- PMC gap norm: {gap['pmc_primary_norm']:.4f} (primary calibration), "
        f"{gap['pmc_thesiscal_norm']:.4f} (thesis protocol); norm of their difference "
        f"{gap['norm_of_difference']:.4f}, cosine {gap['cosine_between']:.6f}." in section
    )
    for name, description in index["calibration"].items():
        assert f"- Calibration, {name}: {description}." in section

    primary = index["indexes"]["pmc_primary"]
    assert row_cells(section, "pmc_primary") == [
        "5000",
        "4000",
        f"{primary['gap_norm']:.4f}",
        str(primary["file_bytes"]),
        f"{primary['file_bytes_per_vector']:.3f}",
        "72",
        f"{primary['build_seconds']:.3f}",
    ]
    assert row_cells(section, "vanilla")[:3] == ["5000", "0", "n/a"]  # no gap for the vanilla index

    assert f"over the {timing['n_texts']} texts that were scored" in section
    encode = timing["encode_sec"]
    assert row_cells(section, "encode (CLIP text encoder)") == [
        str(encode["n"]),
        f"{encode['mean'] * 1000:.3f}",
        f"{encode['median'] * 1000:.3f}",
    ]
    for key in ("exact", *scored["data"]["index_keys"]):
        stats = timing["search_sec"][key]
        assert row_cells(section, key) == [
            str(stats["n"]),
            f"{stats['mean'] * 1000:.3f}",
            f"{stats['median'] * 1000:.3f}",
        ], key
    assert row_cells(section, "encode (CLIP text encoder)")[2] == "60.000"  # median 0.06 s, in ms


def test_provenance_section(scored: dict[str, Any], rendered: str) -> None:
    provenance = scored["provenance"]
    assert f"git HEAD of the thesis repo `{provenance['git_head']}`" in rendered
    assert f"Generated at {scored['generated_at']}" in rendered
    assert f"{len(provenance['inputs_sha256'])} input files hashed" in rendered
    assert f"`score.py` {provenance['code_sha256']['score.py'][:12]}" in rendered


def test_per_arm_machine_and_deviations_are_rendered(scored: dict[str, Any], rendered: str) -> None:
    for arm in scored["arms"].values():
        assert f"Machine: {arm['cost']['machine']};" in rendered
    section = rendered.split("## 7. Deviations from the pre-registration")[1].split("## 8.")[0]
    assert all(heading in section for heading in scored["deviations"]["headings"])
    assert "DEVIATIONS.md" in section


def test_the_h3_verdict_follows_the_ci(scored: dict[str, Any]) -> None:
    h3 = scored["arms"][fx.ARM]["hypotheses"]["comparisons"]["H3"]
    low, high = h3["ci"]
    assert h3["ci_excludes_zero"] is False
    contains = (
        f'- H3 in this run: the CI [{low:+.4f}, {high:+.4f}] contains 0: "no interaction detected".'
    )
    assert contains in report.render(scored)
    changed = copy.deepcopy(scored)
    changed["arms"][fx.ARM]["hypotheses"]["comparisons"]["H3"].update(
        ci=[0.1, 0.4], ci_excludes_zero=True
    )
    assert "- H3 in this run: the CI [+0.1000, +0.4000] excludes 0." in report.render(changed)


def test_a_significant_result_prints_its_labels(scored: dict[str, Any]) -> None:
    changed = copy.deepcopy(scored)
    comparison = changed["arms"][fx.ARM]["hypotheses"]["comparisons"]["H1_A"]
    comparison.update(p_mcnemar=0.00001, holm_p=0.0123, significant=True, diff=0.0345)
    cells = row_cells(report.render(changed), comparison["label"])
    assert (cells[0], cells[3:]) == ("+0.0345", ["<0.0001", "0.0123", "yes"])


# --------------------------------------------------------------------------- never invent a number


@pytest.mark.parametrize(
    "path",
    [
        ("asr", "one_best", "corpus_wer"),
        ("data", "primary_metric"),
        ("arms", fx.ARM, "hypotheses", "comparisons", "H1_A", "p_mcnemar"),
        ("arms", fx.ARM, "hypotheses", "cells", "van_A", "ci"),
        ("arms", fx.ARM, "hypotheses", "comparisons", "H3"),  # a whole row
        ("arms", fx.ARM, "hypotheses", "cells", "pmc_B"),
        ("arms", fx.ARM, "sensitivity", "S2"),
        ("arms", fx.ARM, "hit_cap", "B_N"),
        ("arms", fx.ARM, "gate", "R", "plain", "reasons", "schema"),  # a column
        ("arms", fx.ARM, "gate", "N", "a1", "b_outcomes", "none"),
        ("arms", fx.ARM, "cost", "R", "A", "llm_sec_per_utt"),
        ("arms", fx.ARM, "cost", "N", "S2"),
        ("arms", fx.ARM, "R", "text_oracle"),
        ("arms", fx.OTHER_ARM, "N", "configs", "A", "false_call_rate"),
        ("direct_query_oracle", "by_index", "vanilla@norerank", "ann_fidelity"),
        ("provenance", "git_head"),
        ("retrieval_cost", "machine"),
        ("retrieval_cost", "index", "gap", "cosine_between"),
        ("retrieval_cost", "index", "indexes", "pmc_primary"),  # a whole row
        ("retrieval_cost", "index", "indexes", "vanilla", "build_seconds"),
        ("retrieval_cost", "index", "calibration", "pmc_thesiscal"),
        ("retrieval_cost", "timing", "encode_sec", "median"),
        ("retrieval_cost", "timing", "search_sec", "exact"),  # a stage
        ("retrieval_cost", "timing", "n_texts"),
    ],
)
def test_a_missing_value_raises_instead_of_being_defaulted(
    scored: dict[str, Any], path: tuple[str, ...]
) -> None:
    broken = copy.deepcopy(scored)
    holder = broken
    for key in path[:-1]:
        holder = holder[key]
    del holder[path[-1]]
    with pytest.raises(KeyError, match=re.escape(path[-1])):
        report.render(broken)


def test_undefined_values_print_as_not_available(scored: dict[str, Any]) -> None:
    changed = copy.deepcopy(scored)
    metrics = changed["arms"][fx.ARM]["R"]["configs"]["A"]
    metrics["query_wer"] = None
    metrics["by_index"]["vanilla@norerank"]["recall_at_k"] = dict.fromkeys(("1", "5", "10", "100"))
    metrics["by_index"]["vanilla@norerank"]["ann_fidelity"] = None
    rendered = report.render(changed)
    assert row_cells(rendered, "A")[3:5] == ["n/a", "n/a"]  # query WER columns
    line = next(x for x in rendered.splitlines() if x.startswith("| A | vanilla@norerank |"))
    assert line.endswith("| n/a | n/a |")  # Recall@10 and ANN fidelity


def test_the_report_source_holds_no_result_numbers() -> None:
    tree = ast.parse((EXPERIMENT_ROOT / "e2e" / "report.py").read_text())
    numbers = {
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    }
    # indices, decimals, columns, digest prefix, the seconds-to-milliseconds factor
    assert numbers <= {0, 1, 2, 3, 4, 6, 10, 12, 1000}


def test_every_number_printed_in_a_table_follows_the_json(scored: dict[str, Any]) -> None:
    """Add 0.0123 to every float of the results: every decimal number in every table must move, so
    none is a typed-in constant."""

    def bump(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: bump(item) for key, item in value.items()}
        if isinstance(value, list):
            return [bump(item) for item in value]
        return value + 0.0123 if isinstance(value, float) else value

    def printed_numbers(text: str) -> list[str]:
        return [
            number
            for line in text.splitlines()
            if line.startswith("|")
            for number in re.findall(r"[+-]?\d+\.\d{3,4}", line)
        ]

    before = printed_numbers(report.render(scored))
    after = printed_numbers(report.render(bump(scored)))
    assert len(before) == len(after) > 500
    assert all(b != a for b, a in zip(before, after, strict=True))


# --------------------------------------------------------------------------- the report reads one file


def test_the_report_is_rendered_from_the_json_alone(
    scored: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    results_dir = tmp_path / "only_the_json"
    results_dir.mkdir()
    (results_dir / "e2e_results.json").write_text(json.dumps(scored))
    for name in ("RESULTS_DIR", "GEN_DIR", "NBEST_R_DIR", "DATA_ROOT"):
        monkeypatch.setattr(config, name, tmp_path / "nothing_here" / name)
    monkeypatch.setattr(config, "RESULTS_DIR", results_dir)
    assert report.main([]) == 0
    assert sorted(path.name for path in results_dir.iterdir()) == ["e2e_results.json", "report.md"]
    assert (results_dir / "report.md").read_text() == report.render(scored)
    assert "report.md from" in capsys.readouterr().out


def test_explicit_paths_and_a_new_output_directory(scored: dict[str, Any], tmp_path: Path) -> None:
    source, out = tmp_path / "a.json", tmp_path / "deep" / "dir" / "r.md"
    source.write_text(json.dumps(scored))
    assert report.main(["--in", str(source), "--out", str(out)]) == 0
    assert out.read_text() == report.render(scored)


def test_nothing_is_written_when_the_json_is_missing_or_incomplete(
    scored: dict[str, Any], tmp_path: Path
) -> None:
    out = tmp_path / "new_dir" / "report.md"
    with pytest.raises(FileNotFoundError):
        report.main(["--in", str(tmp_path / "absent.json"), "--out", str(out)])
    broken = copy.deepcopy(scored)
    del broken["arms"][fx.ARM]["cost"]
    source = tmp_path / "broken.json"
    source.write_text(json.dumps(broken))
    out.parent.mkdir()
    out.write_text("an earlier report\n")
    with pytest.raises(KeyError, match="cost"):
        report.main(["--in", str(source), "--out", str(out)])
    assert out.read_text() == "an earlier report\n"  # left untouched
    fresh = tmp_path / "never_created" / "report.md"
    with pytest.raises(KeyError):
        report.main(["--in", str(source), "--out", str(fresh)])
    assert not fresh.parent.exists()


def test_post_hoc_9b_scaffolding_appears_only_for_the_9b_arm(scored: dict[str, Any]) -> None:
    assert "Post-hoc extension" not in report.render(scored)
    assert "(A2 + A1 gate)" not in report.render(scored)
    nine = copy.deepcopy(scored)
    nine["data"]["arms"] = [fx.ARM, "qwen35_9b"]
    nine["arms"]["qwen35_9b"] = nine["arms"].pop(fx.OTHER_ARM)
    nine["arms"]["qwen35_9b"]["model_id"] = "Qwen/Qwen3.5-9B"
    nine["arms"]["qwen35_9b"]["cost"]["machine"] = "Colab NVIDIA L4, CUDA fp16 (LLM)"
    text = report.render(nine)
    assert text.count("Post-hoc extension (ADDENDUM_9B.md)") == 1
    assert "Generated on Colab NVIDIA L4, CUDA fp16 (LLM)" in text
    assert text.count("**S1** (A2 + A1 gate)") == 1


def test_a_single_arm_report_has_one_backbone_section(scored: dict[str, Any]) -> None:
    single = copy.deepcopy(scored)
    single["data"]["arms"] = [fx.ARM]
    del single["arms"][fx.OTHER_ARM]
    rendered = report.render(single)
    assert f"### 3.1 {fx.ARM} (" in rendered and "### 3.2" not in rendered
    assert fx.OTHER_ARM not in rendered


def test_running_the_module_imports_no_thesis_code(scored: dict[str, Any], tmp_path: Path) -> None:
    source, out = tmp_path / "e2e_results.json", tmp_path / "report.md"
    source.write_text(json.dumps(scored))
    probe = (
        "import sys, e2e.report\n"
        "print(sorted(m for m in ('e2e.score', 'e2e.score_inputs', 'e2e.sharp_bridge', "
        "'e2e.pmc_bridge', 'e2e.agent', 'torch', 'numpy') if m in sys.modules))\n"
    )
    imported = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=EXPERIMENT_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert imported.stdout.strip() == "[]"
    run = subprocess.run(
        [sys.executable, "-m", "e2e.report", "--in", str(source), "--out", str(out)],
        cwd=EXPERIMENT_ROOT,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
    assert out.read_text() == report.render(scored)


# --------------------------------------------------------------------------- PREREG prose


def test_the_prereg_sentences_are_verbatim_and_rendered(rendered: str) -> None:
    prereg = normalized((EXPERIMENT_ROOT / "PREREG.md").read_text())
    sentences = [*report.PREREG_NOTES.values(), *(sentence for _, sentence in report.LIMITATIONS)]
    assert len(sentences) == 8
    for sentence in sentences:
        assert normalized(sentence) in prereg, sentence
        assert sentence in rendered


def test_the_limitations_cover_the_four_prereg_caveats(rendered: str) -> None:
    topics = [topic for topic, _ in report.LIMITATIONS]
    assert any("carrier" in topic for topic in topics)
    assert any("TTS" in topic and "human" in topic for topic in topics)
    assert any("two local backbones" in topic for topic in topics)
    assert any("single run" in topic for topic in topics)
    section = rendered.split("## 6. Limitations")[1].split("## 7. Deviations from the pre-registration")[0]
    assert all(f"**{topic}.**" in section for topic in topics)


# --------------------------------------------------------------------------- helpers


def test_number_formats() -> None:
    assert report.num(0.5) == "0.5000" and report.num(0.123456) == "0.1235"
    assert report.num(2.5, 3) == "2.500" and report.num(None) == "n/a"
    assert report.signed(0.25) == "+0.2500" and report.signed(-0.0049) == "-0.0049"
    assert report.signed(None) == "n/a"
    assert report.pvalue(None) == "-" and report.pvalue(0.000099) == "<0.0001"
    assert report.pvalue(0.0001) == "0.0001" and report.pvalue(1.0) == "1.0000"
    assert report.interval([0.1, 0.25]) == "[0.1000, 0.2500]"
    assert report.interval([-0.1, 0.25], plus=True) == "[-0.1000, +0.2500]"
    assert (report.flag(True), report.flag(False), report.flag(None)) == ("yes", "no", "-")


def test_text_cells_cannot_break_a_table() -> None:
    assert report.text("a | b\n  c") == "a \\| b c"
    lines = report.table(["x", "y"], [[report.text("p|q"), "1"]])
    assert lines[2] == "| p\\|q | 1 |"


def test_table_alignment_and_row_length() -> None:
    assert report.table(["a", "b", "c"], [["1", "2", "3"]])[1] == "|---|---:|---:|"
    assert report.table(["a", "b", "c"], [["1", "2", "3"]], text_columns=2)[1] == "|---|---|---:|"
    with pytest.raises(ValueError, match="does not have 2 cells"):
        report.table(["a", "b"], [["only one"]])
