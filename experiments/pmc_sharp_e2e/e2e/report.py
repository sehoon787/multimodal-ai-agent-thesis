"""Markdown report of the PMC x SHARP end-to-end 2x2.

Run from the experiment root:  python -m e2e.report [--in PATH] [--out PATH]
renders RESULTS_DIR/report.md from RESULTS_DIR/e2e_results.json and from nothing else: every number
is read from that file (a missing key raises KeyError, nothing is defaulted), and the only text not
taken from it is the prose below, whose PREREG sentences tests/sharp/test_report.py checks verbatim
against PREREG.md. Proportions, differences, CIs, p-values and WERs print with 4 decimals, costs
with 3. This module imports neither SHARP nor PMC code.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from e2e import config

NA = "n/a"
RATE_DIGITS = 4
COST_DIGITS = 3
COSINE_DIGITS = 6  # two gap directions that agree to 4 decimals would all print as 1.0000
MS_PER_S = 1000  # seconds in the file, milliseconds in the report (searches take a few of them)
REPORT_NAME = "report.md"
RESULTS_NAME = "e2e_results.json"

# Verbatim PREREG sentences (checked against PREREG.md by the tests).
PREREG_NOTES = {
    "tests": (
        "p-values: exact two-sided McNemar test on the paired binary outcomes (E2E@10 for H1 and "
        "H2; the false-call indicator for H4). Bootstrap CIs describe effect size only."
    ),
    "h2_prediction": (
        "Thesis-based prediction (Fig. 4.6, boundary #3): spoken-form free-text argument -> small "
        "or null gain except possibly Qwen3.5-0.8B."
    ),
    "h3_reading": (
        'CI containing 0 is reported as "no interaction detected", never as additivity proven.'
    ),
}
LIMITATIONS = (
    (
        "carrier construct (PREREG sec. 2)",
        "The carrier is prefixed (first character of the hypothesis lower-cased) to EVERY one of "
        "the 5 ASR hypotheses, i.e. it is treated as recognized without error; ASR errors "
        "therefore come only from the human-read description. Stated as a limitation.",
    ),
    (
        "human (R) vs TTS (N) acoustics (PREREG sec. 2)",
        "Acoustic mismatch R (human) vs N (TTS) is stated as a limitation.",
    ),
    (
        "scope: one pairing, one ASR, two local backbones (PREREG sec. 0)",
        "Scope of any claim from this run: ONE pairing (SpokenCOCO human speech -> MSCOCO 5K image "
        "index, CLIP ViT-B/32), ONE ASR (Whisper small.en), TWO local frozen backbones, ONE SHARP "
        "configuration (+ pre-declared sensitivity variants). It does not test Qwen3.5-9B, audio "
        "retrieval, or real users.",
    ),
    (
        "single run (PREREG sec. 8)",
        "One scoring run of the frozen generations; no prompt edits after seeing outputs; every "
        "number in the report is read from a result JSON written by the scorer.",
    ),
    (
        "cost figures (PREREG sec. 5)",
        "Cost (this machine, single run, volatile): LLM calls/utterance, prompt and completion "
        "tokens (model tokenizer counts), wall-clock per stage (ASR/utt, LLM/call, encode, "
        "search), index bytes/vector and build time.",
    ),
)

# The structure of e2e_results.json the report expects: a missing entry raises KeyError.
SETS = ("R", "N")
CELLS = ("van_A", "pmc_A", "van_B", "pmc_B")
COMPARISONS = ("H1_A", "H1_B", "H2_Van", "H2_PMC", "H3", "H4", "combined")
VARIANTS = ("S1", "S2", "pmc_thesiscal", "rerank")
PHASES = ("A_R", "A_N", "A_textoracle_R", "B_R", "B_N")
INDEXES = ("vanilla", "pmc_primary", "pmc_thesiscal")
REASONS = (
    "schema",
    "ungrounded",
    "contested",
    "schema+ungrounded",
    "schema+contested",
    "ungrounded+contested",
    "schema+ungrounded+contested",
)
GATE_LABELS = {"plain": "plain gate", "a1": "A1 gate (decline-aware)"}
B_OUTCOME_LABELS = {
    "parsed": "B parses",
    "none": "B = NONE",
    "unparseable_other": "B unparseable, not NONE",
}


# --------------------------------------------------------------------------- formatting


def num(value: float | None, digits: int = RATE_DIGITS) -> str:
    return NA if value is None else f"{value:.{digits}f}"


def signed(value: float | None, digits: int = RATE_DIGITS) -> str:
    return NA if value is None else f"{value:+.{digits}f}"


def pvalue(value: float | None) -> str:
    if value is None:
        return "-"
    return f"<{10**-RATE_DIGITS:.{RATE_DIGITS}f}" if value < 10**-RATE_DIGITS else num(value)


def interval(pair: Sequence[float], digits: int = RATE_DIGITS, plus: bool = False) -> str:
    fmt = signed if plus else num
    return f"[{fmt(pair[0], digits)}, {fmt(pair[1], digits)}]"


def flag(value: bool | None) -> str:
    return "-" if value is None else ("yes" if value else "no")


def text(value: str) -> str:
    """Text for a table cell: no pipe or line break may end the cell early."""
    return " ".join(value.split()).replace("|", "\\|")


def table(
    headers: Sequence[str], rows: Sequence[Sequence[str]], text_columns: int = 1
) -> list[str]:
    """A pipe table; the first `text_columns` columns are left-aligned, the rest right-aligned."""
    for row in rows:
        if len(row) != len(headers):
            raise ValueError(f"table row {row} does not have {len(headers)} cells")
    rule = "|".join("---" if i < text_columns else "---:" for i in range(len(headers)))
    body = ["| " + " | ".join(row) + " |" for row in rows]
    return ["| " + " | ".join(headers) + " |", f"|{rule}|", *body, ""]


def rate_cell(cell: Mapping[str, Any]) -> str:
    return f"{num(cell['rate'])} {interval(cell['ci'])} ({cell['successes']}/{cell['n']})"


# --------------------------------------------------------------------------- data and ASR


def section_data(results: Mapping[str, Any]) -> list[str]:
    data, excluded = results["data"], results["data"]["excluded_N"]
    lines = [
        "## 1. Data",
        "",
        f"- R set (retrieval-needed requests, human speech): n = {data['n_R']} "
        f"(PREREG: {data['prereg_n_R']}).",
        f"- N set (no-call requests, BFCL irrelevance, TTS audio): n = {data['n_N']}, after "
        f"excluding {excluded['n_excluded']} of {excluded['n_total']} items whose question matches "
        f"`{excluded['regex']}`.",
    ]
    for item in excluded["excluded"]:
        lines.append(
            f'  - excluded `{item["id"]}`: "{text(item["query"])}" (matched: '
            f"{', '.join(item['matched'])})"
        )
    for arm in data["arms"]:
        lines.append(f"- Backbone `{arm}`: {results['arms'][arm]['model_id']}.")
    return [*lines, ""]


def section_asr(results: Mapping[str, Any]) -> list[str]:
    asr = results["asr"]
    rows = []
    for label, key in (
        ("1-best (rank 0)", "one_best"),
        ("5-best oracle", "nbest_oracle"),
        ("Whisper's own pick", "whisper_pick"),
    ):
        stats = asr[key]
        rows.append(
            [
                label,
                num(stats["corpus_wer"]),
                num(stats["mean_utt_wer"]),
                f"{stats['edits']} / {stats['ref_words']}",
            ]
        )
    histogram = asr["distinct_hypotheses"]["per_utterance_count"]
    return [
        "## 2. ASR (Whisper small.en, 5-best, R set)",
        "",
        f"WER of the human-read description against the gold caption, {asr['normalisation']} "
        f"(n = {asr['n']}). The carrier phrase is not decoded, so these figures exclude it.",
        "",
        *table(
            ["ASR output", "corpus WER", "mean per-utterance WER", "edits / reference words"], rows
        ),
        f"- Whisper's own pick differs from rank 0 on {asr['whisper_pick']['n_differs_from_rank0']} "
        "utterances.",
        f"- Distinct hypotheses per utterance (by `vab.norm`): mean "
        f"{num(asr['distinct_hypotheses']['mean'], COST_DIGITS)}; count of utterances with "
        + ", ".join(f"{k} distinct: {v}" for k, v in histogram.items())
        + ".",
        f"- ASR wall-clock: mean {num(asr['extraction_sec']['mean'], COST_DIGITS)} s per utterance "
        "(single run, CPU).",
        "",
    ]


# --------------------------------------------------------------------------- one arm


def comparison_rows(comparisons: Mapping[str, Any], holm: bool) -> list[list[str]]:
    rows = []
    for name in COMPARISONS:
        comparison = comparisons[name]
        pair = f"{comparison['b']}/{comparison['c']}" if comparison["b"] is not None else "-"
        row = [
            text(comparison["label"]),
            signed(comparison["diff"]),
            interval(comparison["ci"], plus=True),
            pair,
            pvalue(comparison["p_mcnemar"]),
        ]
        if holm:
            row += [pvalue(comparison["holm_p"]), flag(comparison["significant"])]
        rows.append(row)
    return rows


def h3_verdict(interaction: Mapping[str, Any]) -> str:
    """What the H3 CI says, in PREREG's terms (a CI containing 0 never proves additivity)."""
    if interaction["ci_excludes_zero"]:
        return f"the CI {interval(interaction['ci'], plus=True)} excludes 0"
    return f'the CI {interval(interaction["ci"], plus=True)} contains 0: "no interaction detected"'


def section_primary(block: Mapping[str, Any]) -> list[str]:
    hypotheses = block["hypotheses"]
    cells, indexes = hypotheses["cells"], hypotheses["indexes"]
    holm = hypotheses["holm"]
    headers = ["hypothesis", "difference", "95% CI", "b/c", "McNemar p", "Holm p", "significant"]
    return [
        f"#### {hypotheses['metric']} in the 2x2 (95% bootstrap CI, successes/n)",
        "",
        *table(
            ["agent", f"Vanilla ({indexes['van']})", f"PMC ({indexes['pmc']})"],
            [
                ["A (prompt A only)", rate_cell(cells["van_A"]), rate_cell(cells["pmc_A"])],
                [
                    f"B ({hypotheses['b_config']})",
                    rate_cell(cells["van_B"]),
                    rate_cell(cells["pmc_B"]),
                ],
            ],
        ),
        f"#### Hypotheses ({hypotheses['metric']} on R, false-call indicator on N)",
        "",
        "Paired bootstrap percentile 95% CI over items; b/c = discordant pairs (first-only / "
        f"second-only); exact two-sided McNemar p. Holm-Bonferroni (alpha {holm['alpha']}) over "
        f"{', '.join(holm['family'])}; the other rows are outside the family (no Holm p).",
        "",
        *table(headers, comparison_rows(hypotheses["comparisons"], holm=True)),
        f"- {PREREG_NOTES['tests']}",
        f"- H2: {PREREG_NOTES['h2_prediction']}",
        f"- H3: {PREREG_NOTES['h3_reading']}",
        f"- H3 in this run: {h3_verdict(hypotheses['comparisons']['H3'])}.",
        "",
    ]


def config_rows(block: Mapping[str, Any], data: Mapping[str, Any]) -> list[list[str]]:
    rows = []
    for name in data["configs"]:
        r, n = block["R"]["configs"][name], block["N"]["configs"][name]
        wer = r["query_wer"]
        rows.append(
            [
                name,
                num(r["tool_call_acc"]),
                num(r["arg_em"]),
                f"{r['n_executed']}/{r['n']}",
                num(wer["corpus_wer"] if wer else None),
                num(wer["mean_utt_wer"] if wer else None),
                num(n["false_call_rate"]),
                num(n["any_call_rate"]),
            ]
        )
    return rows


def retrieval_row(
    label: str, metrics: Mapping[str, Any], key: str, data: Mapping[str, Any]
) -> list[str]:
    k_primary = str(primary_k(data))
    by_index = metrics["by_index"][key]
    return [
        label,
        key,
        *(num(by_index["e2e_at_k"][str(k)]) for k in data["k_list"]),
        num(by_index["e2e_strict_at_k"][k_primary]),
        num(by_index["recall_at_k"][k_primary]),
        num(by_index["ann_fidelity"]),
    ]


def primary_k(data: Mapping[str, Any]) -> int:
    """K of the primary metric ("E2E@10")."""
    return int(data["primary_metric"].split("@")[1])


def retrieval_headers(data: Mapping[str, Any]) -> list[str]:
    k = primary_k(data)
    return [
        "config",
        "index@op",
        *(f"E2E@{value}" for value in data["k_list"]),
        f"E2E-strict@{k}",
        f"Recall@{k} (executed)",
        "ANN fidelity",
    ]


def retrieval_table(
    block: Mapping[str, Any], data: Mapping[str, Any], keys: Sequence[str]
) -> list[str]:
    rows = [
        retrieval_row(name, block["R"]["configs"][name], key, data)
        for key in keys
        for name in data["configs"]
    ]
    return table(retrieval_headers(data), rows, text_columns=2)


def section_metrics(block: Mapping[str, Any], data: Mapping[str, Any]) -> list[str]:
    primary = list(block["hypotheses"]["indexes"].values())
    others = [key for key in data["index_keys"] if key not in primary]
    oracle = block["R"]["text_oracle"]
    return [
        "#### Tool call and argument metrics, per config",
        "",
        *table(
            [
                "config",
                "Tool-Call Acc",
                "Arg EM",
                "executed",
                "query WER (corpus)",
                "query WER (mean)",
                "FPR (N)",
                "any-call (N)",
            ],
            config_rows(block, data),
        ),
        "#### Retrieval metrics, primary operating points (no-rerank)",
        "",
        *retrieval_table(block, data, primary),
        "#### Reference row: text-oracle agent (gold caption + carrier as the transcript, prompt A)",
        "",
        f"Tool-Call Acc {num(oracle['tool_call_acc'])}, Arg EM {num(oracle['arg_em'])}, executed "
        f"{oracle['n_executed']}/{oracle['n']}.",
        "",
        *table(
            retrieval_headers(data),
            [retrieval_row("text oracle", oracle, key, data) for key in data["index_keys"]],
            text_columns=2,
        ),
        "#### Retrieval metrics, remaining operating points",
        "",
        *retrieval_table(block, data, others),
    ]


def is_plain_primary(arm: str) -> bool:
    """The post-hoc arm whose PRIMARY is the plain gate (config.PRIMARY_BY_ARM, ADDENDUM_9B.md)."""
    return config.PRIMARY_BY_ARM[arm] == "plain"


def section_post_hoc(arm: str, block: Mapping[str, Any]) -> list[str]:
    """ADDENDUM_9B.md scaffolding; empty for the pre-registered arms."""
    if not is_plain_primary(arm):
        return []
    return [
        "**Post-hoc extension (ADDENDUM_9B.md).** This arm was added after the `qwen35_08b` and "
        "`llama3b` results had been seen; it is not part of the PREREG v1.2 scope. PRIMARY = A2 "
        "prompt + plain gate (A1 off), the thesis's adopted no-call configuration for this "
        "backbone. In this arm S1 = A2 + A1 gate and S2 = PRIMARY + M1 guard; every config is "
        "scored from the same B generations (the plain-gate escalation set). Generated on "
        f"{block['cost']['machine']}; its latency is comparable to its own device only.",
        "",
    ]


def section_sensitivity(arm: str, block: Mapping[str, Any]) -> list[str]:
    lines = [
        "#### Sensitivity (pre-declared; same paired comparisons, outside the Holm family)",
        "",
    ]
    for name in VARIANTS:
        variant = block["sensitivity"][name]
        indexes = variant["indexes"]
        cells = ", ".join(f"{cell} {num(variant['cells'][cell]['rate'])}" for cell in CELLS)
        gloss = " (A2 + A1 gate)" if name == "S1" and is_plain_primary(arm) else ""
        lines += [
            f"**{name}**{gloss}: B = {variant['b_config']}, Van = {indexes['van']}, PMC = "
            f"{indexes['pmc']}; {variant['metric']} cells: {cells}.",
            "",
            *table(
                ["comparison", "difference", "95% CI", "b/c", "McNemar p"],
                comparison_rows(variant["comparisons"], holm=False),
            ),
        ]
    return lines


def section_gate(block: Mapping[str, Any]) -> list[str]:
    gate = block["gate"]
    headers = ["set", "gate", "escalated", "rate", *REASONS, *B_OUTCOME_LABELS.values()]
    rows = []
    for set_name in SETS:
        for gate_key, label in GATE_LABELS.items():
            stats = gate[set_name][gate_key]
            rows.append(
                [
                    set_name,
                    label,
                    f"{stats['n_escalated']}/{gate[set_name]['n']}",
                    num(stats["rate"]),
                    *(str(stats["reasons"][kind]) for kind in REASONS),
                    *(str(stats["b_outcomes"][kind]) for kind in B_OUTCOME_LABELS),
                ]
            )
    caps = [
        [phase, str(block["hit_cap"][phase]["n_rows"]), str(block["hit_cap"][phase]["n_hit_cap"])]
        for phase in PHASES
    ]
    return [
        "#### Gate diagnostics",
        "",
        "Firing signals of the escalated items (schema / ungrounded / contested and their "
        "combinations) and what the escalation call returned.",
        "",
        *table(headers, rows, text_columns=2),
        "Generations that hit the max_new_tokens cap:",
        "",
        *table(["phase", "rows", "hit the cap"], caps),
    ]


def section_cost(block: Mapping[str, Any], data: Mapping[str, Any]) -> list[str]:
    cost = block["cost"]
    rows = []
    for set_name in SETS:
        for name in data["configs"]:
            stats = cost[set_name][name]
            rows.append(
                [
                    set_name,
                    name,
                    num(stats["llm_calls_per_utt"], COST_DIGITS),
                    num(stats["prompt_tokens_per_utt"], COST_DIGITS),
                    num(stats["completion_tokens_per_utt"], COST_DIGITS),
                    num(stats["llm_sec_per_utt"], COST_DIGITS),
                ]
            )
    return [
        "#### Cost per utterance",
        "",
        f"Machine: {cost['machine']}; {cost['note']}. The B call counts whenever the config's gate "
        "escalated, also where S2 then discards its output.",
        "",
        *table(
            ["set", "config", "LLM calls", "prompt tokens", "completion tokens", "LLM s"],
            rows,
            text_columns=2,
        ),
        f"- ASR (R set): mean {num(cost['asr_sec_per_utt_R'], COST_DIGITS)} s per utterance.",
        "",
    ]


def section_arm(arm: str, results: Mapping[str, Any]) -> list[str]:
    block, data = results["arms"][arm], results["data"]
    return [
        f"### 3.{data['arms'].index(arm) + 1} {arm} ({block['model_id']})",
        "",
        *section_post_hoc(arm, block),
        *section_primary(block),
        *section_metrics(block, data),
        *section_sensitivity(arm, block),
        *section_gate(block),
        *section_cost(block, data),
    ]


# --------------------------------------------------------------------------- oracle, limits


def section_retrieval_cost(results: Mapping[str, Any]) -> list[str]:
    cost, data = results["retrieval_cost"], results["data"]
    index, timing = cost["index"], cost["timing"]
    gap = index["gap"]
    rows = []
    for name in INDEXES:
        entry = index["indexes"][name]
        rows.append(
            [
                name,
                str(entry["n_vectors"]),
                str(entry["n_calibration_text"]),
                num(entry["gap_norm"]),
                str(entry["file_bytes"]),
                num(entry["file_bytes_per_vector"], COST_DIGITS),
                str(entry["code_bytes_per_vector"]),
                num(entry["build_seconds"], COST_DIGITS),
            ]
        )

    def milliseconds(stage: str, stats: Mapping[str, Any]) -> list[str]:
        return [
            stage,
            str(stats["n"]),
            num(stats["mean"] * MS_PER_S, COST_DIGITS),
            num(stats["median"] * MS_PER_S, COST_DIGITS),
        ]

    stages = [milliseconds("encode (CLIP text encoder)", timing["encode_sec"])]
    stages += [
        milliseconds(key, timing["search_sec"][key]) for key in ("exact", *data["index_keys"])
    ]
    return [
        "## 4. Retrieval cost",
        "",
        "Index build figures and per-text wall-clock as written by `e2e.retrieval` "
        f"(`indexes_meta.json`, `rankings_timing.jsonl`); machine: {cost['machine']}; "
        f"{cost['note']}.",
        "",
        f"- Database {index['n_db']} x {index['dim']}, nlist {index['nlist']}, alpha "
        f"{index['alpha']}, seed {index['seed']}, faiss {index['faiss']} on "
        f"{index['faiss_threads']} thread(s).",
        f"- PMC gap norm: {num(gap['pmc_primary_norm'])} (primary calibration), "
        f"{num(gap['pmc_thesiscal_norm'])} (thesis protocol); norm of their difference "
        f"{num(gap['norm_of_difference'])}, cosine {num(gap['cosine_between'], COSINE_DIGITS)}.",
        *(f"- Calibration, {name}: {index['calibration'][name]}." for name in INDEXES),
        "",
        *table(
            [
                "index",
                "vectors",
                "calibration texts",
                "gap norm",
                "file bytes",
                "file bytes / vector",
                "code bytes / vector",
                "build s",
            ],
            rows,
        ),
        f"Per-query wall-clock over the {timing['n_texts']} texts that were scored (every executed "
        "query of every arm and config, the text oracle, the gold captions), in milliseconds; "
        "the median is robust to the first call's warm-up.",
        "",
        *table(["stage", "texts", "mean ms", "median ms"], stages),
    ]


def section_direct_oracle(results: Mapping[str, Any]) -> list[str]:
    data, oracle = results["data"], results["direct_query_oracle"]
    k = str(primary_k(data))
    rows = []
    for key in data["index_keys"]:
        metrics = oracle["by_index"][key]
        rows.append(
            [
                key,
                *(num(metrics["e2e_at_k"][str(value)]) for value in data["k_list"]),
                num(metrics["ann_fidelity"]),
            ]
        )
    return [
        "## 5. Reference row: direct-query oracle",
        "",
        f"The gold caption of each of the {oracle['n']} R items embedded as the query itself (no "
        "agent, no ASR): every item executes, so E2E@K equals Recall@K "
        f"(K = {', '.join(str(v) for v in data['k_list'])}; primary K = {k}).",
        "",
        *table(
            ["index@op", *(f"E2E@{v} = Recall@{v}" for v in data["k_list"]), "ANN fidelity"], rows
        ),
    ]


def section_limitations() -> list[str]:
    lines = ["## 6. Limitations", ""]
    lines += [f"- **{topic}.** {sentence}" for topic, sentence in LIMITATIONS]
    return [*lines, ""]


def section_deviations(results: Mapping[str, Any]) -> list[str]:
    deviations = results["deviations"]
    return [
        "## 7. Deviations from the pre-registration",
        "",
        *[f"- {heading}" for heading in deviations["headings"]],
        "",
        f"Full text: `DEVIATIONS.md` (sha256 {deviations['sha256'][:12]}). Each arm's generation "
        "device is in its cost table and in `arms.<arm>.generation_environment`.",
        "",
    ]


def section_provenance(results: Mapping[str, Any]) -> list[str]:
    provenance = results["provenance"]
    code = ", ".join(
        f"`{name}` {digest[:12]}" for name, digest in provenance["code_sha256"].items()
    )
    return [
        "## 8. Provenance",
        "",
        f"- Generated at {results['generated_at']} (schema version {results['schema_version']}); "
        f"git HEAD of the thesis repo `{provenance['git_head']}`.",
        f"- Python {provenance['python']}, numpy {provenance['numpy']}, jiwer {provenance['jiwer']}.",
        f"- Bootstrap: {provenance['bootstrap']}.",
        f"- {len(provenance['inputs_sha256'])} input files hashed (sha256 in e2e_results.json).",
        f"- Code sha256 (first 12): {code}.",
        "",
    ]


def render(results: Mapping[str, Any]) -> str:
    data = results["data"]
    lines = [
        "# PMC x SHARP end-to-end 2x2: results",
        "",
        f"Rendered from `{RESULTS_NAME}` only. Primary metric {data['primary_metric']} on the R "
        "set; contract: PREREG.md. Arms: " + ", ".join(f"`{arm}`" for arm in data["arms"]) + ".",
        "",
        *section_data(results),
        *section_asr(results),
        "## 3. Results per backbone",
        "",
    ]
    for arm in data["arms"]:
        lines += section_arm(arm, results)
    lines += [
        *section_retrieval_cost(results),
        *section_direct_oracle(results),
        *section_limitations(),
        *section_deviations(results),
        *section_provenance(results),
    ]
    return "\n".join(lines).rstrip("\n") + "\n"


# --------------------------------------------------------------------------- cli


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m e2e.report", description=__doc__.split("\n")[0]
    )
    parser.add_argument("--in", dest="source", type=Path, default=None, help="e2e_results.json")
    parser.add_argument("--out", type=Path, default=None, help="report.md")
    args = parser.parse_args(argv)
    source = args.source or config.RESULTS_DIR / RESULTS_NAME
    out = args.out or config.RESULTS_DIR / REPORT_NAME
    markdown = render(json.loads(source.read_text(encoding="utf-8")))  # nothing is written on error
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(markdown, encoding="utf-8")
    print(f"wrote {out} from {source}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
