"""Markdown report of the closed-loop (2-turn) experiment.

Run from the experiment root:  python -m e2e.report_cl [--in PATH] [--out PATH]
renders RESULTS_DIR/cl/report_cl.md from RESULTS_DIR/cl/cl_results.json and nothing else: every
number is read from that file (a missing key raises KeyError). This module imports neither SHARP
nor PMC code, and the prose makes claims about selection accuracy only (PREREG_CL sec. 0).
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from e2e import config
from e2e.report import interval, num, pvalue, signed, table

REPORT_NAME = "report_cl.md"
RESULTS_PATH = Path("cl") / "cl_results.json"
PRIMARY_CELLS = ("R|Van|A", "R|PMC|A", "R|Van|B", "R|PMC|B")
FAMILY_LABELS = {
    "H1_A": "H1' PMC effect, agent A: (PMC,A) - (Van,A)",
    "H2_Van": "H2' SHARP effect, Vanilla: (Van,B) - (Van,A)",
    "H4": "H4' both-retrieved stratum (gold in top-10 under both indexes): Select(PMC,A) - Select(Van,A)",
}
OTHER_LABELS = {
    "H1_B": "H1' PMC effect, agent B: (PMC,B) - (Van,B)",
    "H2_PMC": "H2' SHARP effect, PMC: (PMC,B) - (PMC,A)",
    "combined": "Combined: (PMC,B) - (Van,A)",
}
NO_INTERACTION = "no interaction detected"
INTERACTION_FOUND = "interval excludes 0"


def pair_cell(block: Mapping[str, Any]) -> str:
    return f"{num(block['rate'])} ({block['count']}/{block['n']})"


def summary_cell(block: Mapping[str, Any]) -> str:
    return f"{num(block['rate'])} {interval(block['ci'])} ({block['successes']}/{block['n']})"


def diff_row(label: str, comp: Mapping[str, Any], holm: bool) -> list[str]:
    return [
        label,
        str(comp["n"]),
        f"{signed(comp['diff'])} {interval(comp['ci'], plus=True)}",
        f"{comp['b']}/{comp['c']}",
        pvalue(comp["p_mcnemar"]),
        pvalue(comp["p_holm"]) if holm else "-",
    ]


def section_primary(arm: Mapping[str, Any]) -> list[str]:
    hyp = arm["hypotheses"]
    comps = hyp["comparisons"]
    lines = ["#### Select@10 per cell", ""]
    lines += table(
        ["cell", "Select@10 [95% CI] (successes/n)"],
        [[cell, summary_cell(hyp["cells"][cell])] for cell in PRIMARY_CELLS],
    )
    headers = ["comparison", "n", "diff [95% CI]", "b/c", "McNemar p", "Holm p"]
    rows = [diff_row(FAMILY_LABELS[k], comps[k], True) for k in hyp["holm_family"]]
    lines += ["#### Holm family (alpha " + num(hyp["holm_alpha"], 2) + ")", ""]
    lines += table(headers, rows)
    rows = [diff_row(OTHER_LABELS[k], comps[k], False) for k in OTHER_LABELS]
    h3 = comps["H3"]
    verdict = INTERACTION_FOUND if h3["ci_excludes_zero"] else NO_INTERACTION
    gain = comps["llm_gain_diff"]
    lines += ["#### Outside the Holm family", ""]
    lines += table(headers, rows)
    lines += [
        f"- H3' interaction (CI only): {signed(h3['diff'])} {interval(h3['ci'], plus=True)}, "
        f"{verdict}.",
        f"- LLM-gain difference [Select@10 - E2E@1](PMC,A) - (Van,A): {signed(gain['diff'])} "
        f"{interval(gain['ci'], plus=True)}.",
        "",
    ]
    return lines


def section_cells(arm: Mapping[str, Any]) -> list[str]:
    cells = arm["cells"]
    rows = []
    for cell in PRIMARY_CELLS:
        c = cells[cell]
        requery = c.get("requery")
        rows.append(
            [
                cell,
                str(c["n"]),
                num(c["select_at_10"]["rate"]),
                num(c["pool_term"]["rate"]),
                num(c["conditional_selection"]["rate"]),
                num(c["select_identity"]["pool_x_conditional"]),
                num(c["correct_decline"]["rate"]),
                num(c["false_decline"]["rate"]),
                num(c["invalid"]["rate"]),
                num(c["e2e_at_1"]["rate"]),
                signed(c["llm_gain"]["diff"]),
                "-" if requery is None else num(requery["rate"]["rate"]),
            ]
        )
    lines = [
        "#### Decomposition per cell",
        "",
        "Correct decline: NONE among items shown a list without the gold.",
        "",
    ]
    lines += table(
        ["cell", "n", "Select@10", "pool", "conditional", "pool x cond.", "correct decline",
         "false decline", "INVALID", "E2E@1", "LLM gain", "re-query rate"],
        rows,
    )  # fmt: skip
    outcomes = [
        [cell, *(str(cells[cell]["requery"]["outcomes"][k]) for k in
                 ("SELECT_gold", "SELECT_other", "NONE", "INVALID"))]
        for cell in ("R|Van|B", "R|PMC|B")
    ]  # fmt: skip
    lines += ["#### Re-query outcomes (condition B)", ""]
    lines += table(["cell", "SELECT gold", "SELECT other", "NONE", "INVALID"], outcomes)
    return lines


def section_controls(arm: Mapping[str, Any]) -> list[str]:
    lines = ["#### Controls (outside the Holm family)", ""]
    ctrl = {k: v for k, v in arm["controls"].items() if "cells" in v}
    if not ctrl:
        return [*lines, "No control cells in the input.", ""]
    rows = []
    for variant in sorted(ctrl):
        for cell, c in sorted(ctrl[variant]["cells"].items()):
            rows.append(
                [
                    cell,
                    num(c["select_at_10"]["rate"]),
                    num(c["conditional_selection"]["rate"]),
                    num(c["position_1_share"]["rate"]),
                ]
            )
    for cell in ("R|Van|A", "R|PMC|A"):
        c = arm["cells"][cell]
        rows.append(
            [
                cell + " (primary)",
                num(c["select_at_10"]["rate"]),
                num(c["conditional_selection"]["rate"]),
                num(c["position_1_share"]["rate"]),
            ]
        )
    lines += table(["cell", "Select@10", "conditional", "share at list position 1"], rows)
    for variant in sorted(ctrl):
        diff = ctrl[variant].get("pmc_minus_van")
        if diff:
            lines.append(
                f"- {variant}, (PMC,A) - (Van,A) over all items: {signed(diff['diff'])} "
                f"{interval(diff['ci'], plus=True)}, McNemar p {pvalue(diff['p_mcnemar'])} "
                f"(b/c {diff['b']}/{diff['c']})."
            )
    return [*lines, ""]


def section_diagnostics(arm: Mapping[str, Any]) -> list[str]:
    diag = arm["diagnostics"]
    lines = ["#### Diagnostics (no test)", ""]
    rows = [
        [cell, pair_cell(block)] for cell, block in diag["a_invalid_integer_literal"].items()
    ]
    lines += table(
        ["condition-A INVALID outputs naming select_image with an in-list id given as an integer literal or positional", "share"],
        rows,
    )
    rows = [[cell, pair_cell(block)] for cell, block in diag["n_set_none_share"].items()]
    lines += table(["N set, false search_images call, turn 2 in A: answered NONE", "share"], rows)
    return lines


def section_c3(arm: Mapping[str, Any]) -> list[str]:
    c3 = arm["controls"]["C3"]
    rows = [
        [
            name,
            summary_cell(block["e2e_at_1"]),
            summary_cell(block["e2e_at_10"]),
            num(block["ann_fidelity"]),
        ]
        for name, block in c3["indexes"].items()
    ]
    lines = [
        "#### C3 random-direction index (retrieval only, outside the Holm family)",
        "",
        "C3 tests whether any database shift helps (PREREG_CL sec. 7); agent-A queries, "
        f"{c3['n_items']} items, {c3['n_executed']} with an executed call.",
        "",
    ]
    lines += table(["index", "E2E@1 [95% CI]", "E2E@10 [95% CI]", "ANN fidelity"], rows)
    return [*lines, c3_caveat(c3), C3_SENTENCE, ""]


C3_SENTENCE = (
    "H1' compares the two indexes as built; C3 shows how much of an index-level gain a "
    "same-norm shift in a random direction already gives."
)


def c3_share(d_random: int, d_pmc: int) -> str:
    if d_pmc <= 0:
        return "n/a"
    if d_random <= 0:
        return "none"
    return f"{100 * d_random / d_pmc:.1f}%"


def c3_caveat(c3: Mapping[str, Any]) -> str:
    idx = c3["indexes"]
    van = idx["vanilla@norerank"]
    d = {
        (name, k): idx[key][f"e2e_at_{k}"]["successes"] - van[f"e2e_at_{k}"]["successes"]
        for name, key in (("r", "randdir@norerank"), ("p", "pmc_primary@norerank"))
        for k in (1, 10)
    }
    return (
        f"Relative to vanilla, randdir changes E2E@10 by {d['r', 10]:+d} and E2E@1 by "
        f"{d['r', 1]:+d} items (of {c3['n_items']}), against {d['p', 10]:+d} and {d['p', 1]:+d} "
        f"for pmc_primary; a database shift of the same norm in a random direction gives "
        f"{c3_share(d['r', 10], d['p', 10])} of PMC's E2E@10 gain and "
        f"{c3_share(d['r', 1], d['p', 1])} of its E2E@1 gain."
    )


def section_cost(arm: Mapping[str, Any]) -> list[str]:
    rows = [
        [cell, num(c["calls_per_item"], 3), str(c["prompt_tokens"]), str(c["completion_tokens"])]
        for cell, c in sorted(arm["cost"].items())
    ]
    run = arm["cost_run"]
    wall = run["wall_clock_sec_per_call"]
    lines = ["#### Cost (turn-2 calls)", "", *table(
        ["cell", "calls per item", "prompt tokens", "completion tokens"], rows)]  # fmt: skip
    lines += table(
        ["device", "wall-clock s/call mean", "median", "calls timed", "T2 cap hits", "T2R cap hits"],
        [
            [
                str(run["device"]),
                num(wall["mean"], 3),
                num(wall["median"], 3),
                str(wall["n"]),
                str(run["hit_cap"]["T2"]),
                str(run["hit_cap"]["T2R"]),
            ]
        ],
    )
    return [*lines, f"Wall-clock is {wall['note']}.", ""]


def render(results: Mapping[str, Any]) -> str:
    data = results["data"]
    lines = [
        "# PMC x SHARP closed-loop (2-turn) agent: results",
        "",
        f"Rendered from `cl_results.json` only (schema {results['schema_version']}, generated "
        f"{results['generated_at']}). Primary metric {data['primary_metric']} on the R manifest "
        f"({data['n_R']} items); contract: PREREG_CL.md. Arms: "
        + ", ".join(f"`{a}`" for a in data["arms"])
        + ".",
        "",
        "Item sets: primary cells, C1 and C2 use the R items left after the gate-2 exclusions "
        "(DEVIATIONS_CL.md CL-D1, CL-D2): "
        + "; ".join(
            f"`{a}` n = {results['arms'][a]['n_items']['primary_C1_C2']}, C4 n = "
            f"{results['arms'][a]['n_items']['C4']}"
            for a in data["arms"]
        )
        + "; excluded items are absent, not scored 0.",
        "",
        "Claim boundary: every language model here is frozen; the results concern grounded "
        "selection accuracy of the same model under different retrieval evidence or turn-1 "
        "arguments, not a change in the model.",
        "",
    ]
    for arm_name in data["arms"]:
        arm = results["arms"][arm_name]
        lines += [f"## `{arm_name}`", ""]
        for section in (section_primary, section_cells, section_controls, section_diagnostics,
                        section_c3, section_cost):  # fmt: skip
            lines += section(arm)
    prov = results["provenance"]
    code = ", ".join(f"{k} {v[:12]}" for k, v in prov["code_sha256"].items())
    lines += [
        "## Provenance",
        "",
        f"- {len(prov['inputs_sha256'])} input files hashed (sha256 in cl_results.json).",
        f"- Gate-2 exclusions (sha256 {prov['gate2_exclusions']['sha256'][:12]}): "
        f"all = {', '.join(prov['gate2_exclusions']['all'])}; "
        f"C4 additionally = {', '.join(prov['gate2_exclusions']['C4'])}.",
        f"- Code sha256 (first 12): {code}.",
        "",
    ]
    return "\n".join(lines).rstrip("\n") + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m e2e.report_cl", description=__doc__.split("\n")[0]
    )
    parser.add_argument("--in", dest="source", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    source = args.source or config.RESULTS_DIR / RESULTS_PATH
    out = args.out or config.RESULTS_DIR / "cl" / REPORT_NAME
    markdown = render(json.loads(source.read_text(encoding="utf-8")))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(markdown, encoding="utf-8")
    print(f"wrote {out} from {source}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
