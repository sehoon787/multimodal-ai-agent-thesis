"""Markdown report of SHARP on spoken BFCL v3 live (PREREG_SBL v1.1 secs 5-6).

    python -m bfcl_live.report [--in PATH] [--out PATH]

renders results/report_sbl.md from results/sbl_results.json and nothing else: every number and
every cited deviation heading is read from that file, and a missing key raises KeyError. It imports
no SHARP code. Its only fixed prose is the claim boundary of PREREG_SBL sec. 0 and the labels.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from . import common as C

REPORT_NAME = "report_sbl.md"
DIGITS = 4
NA = "n/a"
CLAIM_BOUNDARY = (
    "Claim boundary (PREREG_SBL sec. 0): all models and all SHARP settings are frozen; the speech is "
    "synthetic (one open TTS, eight voices, clean, no added noise); the items are English and come from "
    "the same benchmark family (BFCL), though not from SHARP's items; no claim about human speech or "
    "other languages is made."
)
CATEGORY = {"simple": "live_simple", "multiple": "live_multiple", "irrelevance": "live_irrelevance"}
METRIC = {"whole_call_accuracy": "whole-call accuracy", "false_call_rate": "false-call rate (lower is better)"}
HYPOTHESIS_TITLES = {
    "H1": "H1 (primary; Holm over the three backbones)",
    "H2": "H2 (pre-declared, outside Holm)",
    "H3": "H3 (pre-declared, outside Holm)",
}


def num(value: float | None, digits: int = DIGITS) -> str:
    return NA if value is None else f"{value:.{digits}f}"


def signed(value: float | None, digits: int = DIGITS) -> str:
    return NA if value is None else f"{value:+.{digits}f}"


def pvalue(value: float | None) -> str:
    if value is None:
        return "-"
    return f"<{10**-DIGITS:.{DIGITS}f}" if value < 10**-DIGITS else num(value)


def interval(pair: Sequence[float], plus: bool = False) -> str:
    fmt = signed if plus else num
    return f"[{fmt(pair[0])}, {fmt(pair[1])}]"


def count_cell(block: Mapping[str, Any] | None) -> str:
    return "-" if block is None else f"{num(block['rate'])} ({block['count']}/{block['n']})"


def rate_cell(block: Mapping[str, Any]) -> str:
    return f"{num(block['rate'])} {interval(block['ci'])} ({block['successes']}/{block['n']})"


def table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    """A pipe table; the first column is left-aligned, the others right-aligned."""
    for row in rows:
        if len(row) != len(headers):
            raise ValueError(f"table row {row} does not have {len(headers)} cells")
    rule = "|".join("---" if i == 0 else "---:" for i in range(len(headers)))
    return ["| " + " | ".join(headers) + " |", f"|{rule}|", *("| " + " | ".join(r) + " |" for r in rows), ""]


def knobs(config: Mapping[str, Any]) -> str:
    on = [name for name in ("decline_aware", "decline_option", "m1_guard") if config[name]]
    return f"`{config['task']}`, " + (", ".join(on) + " on" if on else "all knobs off")


# --------------------------------------------------------------------------- sections


def section_hypotheses(results: Mapping[str, Any]) -> list[str]:
    lines = ["## Hypotheses: SHARP - A per backbone", ""]
    for name, hyp in results["hypotheses"].items():
        holm = hyp["in_holm_family"]
        headers = ["backbone", "n", "SHARP - A [95% CI]", "b/c", "McNemar p", *(["Holm p", "reject"] if holm else []),
                   "prediction"]
        rows = []
        for arm, comp in hyp["by_arm"].items():
            extra = [pvalue(comp["p_holm"]), "yes" if comp["holm_reject"] else "no"] if holm else []
            rows.append([f"`{arm}`", str(comp["n"]), f"{signed(comp['diff'])} {interval(comp['ci'], plus=True)}",
                         f"{comp['b']}/{comp['c']}", pvalue(comp["p_mcnemar"]), *extra, comp["prediction"]])
        title = f"### {HYPOTHESIS_TITLES[name]}: {CATEGORY[hyp['category']]} {METRIC[hyp['metric']]}"
        lines += [title, "", *table(headers, rows)]
    alpha = results["data"]["holm_alpha"]
    lines += [f"b = items where SHARP has the metric's event and A does not, c = the reverse. Holm alpha {alpha}.", ""]
    return lines


def section_category(category: str, block: Mapping[str, Any]) -> list[str]:
    lines = [f"### {CATEGORY[category]}: {METRIC[block['metric']]}, n = {block['n']}; SHARP config "
             f"{knobs(block['config'])}", ""]
    no_call = block.get("no_call")
    headers = ["condition", "rate [95% CI] (events/n)", *(["no call"] if no_call else [])]
    rows = [[c, rate_cell(cell), *([count_cell(no_call[c])] if no_call else [])]
            for c, cell in block["conditions"].items()]
    lines += table(headers, rows)
    gap = block.get("asr_gap")
    if gap:
        diff = gap["oracle_minus_a"]
        lines += [f"ASR gap ORACLE - A: {signed(diff['diff'])} {interval(diff['ci'], plus=True)}; in items, "
                  f"ORACLE - A = {gap['oracle_minus_a_items']} and SHARP - A = {gap['sharp_minus_a_items']}; "
                  f"share of the gap SHARP recovers (descriptive): {num(gap['recovered_share'])}.", ""]
    d = block["diagnostics"]
    dev, reasons = d["sharp_dev"], d["escalation_reasons"]
    lines += table(
        ["escalation", "SHARP dev escalation", "guard rejections", "repairs", "harms", "A right at risk",
         "gate reasons (schema/ungrounded/contested)"],
        [[count_cell(d["escalation"]), f"{num(dev['escalation_rate'])} (`{dev['task']}`, n {dev['n']})",
          count_cell(d["guard_rejections"]), str(d["repairs"]), str(d["harms"]), count_cell(d["a_right_at_risk"]),
          f"{reasons['schema']}/{reasons['ungrounded']}/{reasons['contested']}"]],
    )
    cost_rows = [[c, num(k["calls_per_item"], 3), str(k["prompt_tokens"]), str(k["completion_tokens"])]
                 for c, k in block["cost"].items()]
    lines += table(["condition", "calls per item", "prompt tokens", "completion tokens"], cost_rows)
    return lines


def section_runs(runs: Mapping[str, Any]) -> list[str]:
    rows, notes = [], set()
    for name, run in runs.items():
        wall = run["wall_clock_sec_per_generation"]
        notes.add(wall["note"])
        rows.append([name, str(run["device"]), str(run["generations"]), str(run["prompt_tokens"]),
                     str(run["completion_tokens"]), str(run["hit_cap"]), num(wall["mean"], 3), num(wall["median"], 3)])
    lines = ["### Runs", "", *table(["pass", "device", "generations", "prompt tokens", "completion tokens",
                                      "cap hits", "s/generation mean", "median"], rows)]
    return [*lines, f"Wall-clock is {'; '.join(sorted(notes))}.", ""]


def render(results: Mapping[str, Any]) -> str:
    data, dev = results["data"], results["deviations"]
    sizes = ", ".join(f"{CATEGORY[c]} n = {n}" for c, n in data["n"].items())
    boot = data["bootstrap"]
    lines = [
        "# SHARP on spoken BFCL v3 live: results",
        "",
        f"Rendered from `sbl_results.json` only (schema {results['schema_version']}, generated "
        f"{results['generated_at']}). Contract: {results['prereg']}; deviations: `{dev['file']}` "
        f"(sha256 {dev['sha256'][:12]}), cited by heading at the end.",
        "",
        CLAIM_BOUNDARY,
        "",
        f"Items: {sizes}. Paired bootstrap over items: {boot['draws']} draws, seed {boot['seed']}, "
        f"percentiles {boot['ci_percentiles'][0]} and {boot['ci_percentiles'][1]}; exact two-sided McNemar. "
        f"No call: {data['no_call']}.",
        "",
        *section_hypotheses(results),
    ]
    for arm in data["arms"]:
        block = results["arms"][arm]
        lines += [f"## `{arm}`", ""]
        for category in data["categories"]:
            lines += section_category(category, block["categories"][category])
        lines += section_runs(block["runs"])
    prov = results["provenance"]
    code = ", ".join(f"{k} {v[:12]}" for k, v in prov["code_sha256"].items())
    lines += ["## Deviations cited", "", *(f"- {dev['file']}: \"{h}\"" for h in dev["headings"]), "",
              "## Provenance", "", f"- {len(prov['inputs_sha256'])} input files hashed (sha256 in sbl_results.json).",
              f"- Code sha256 (first 12): {code}.", ""]
    return "\n".join(lines).rstrip("\n") + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m bfcl_live.report", description=__doc__.splitlines()[0])
    parser.add_argument("--in", dest="source", type=Path, default=C.RESULTS / "sbl_results.json")
    parser.add_argument("--out", type=Path, default=C.RESULTS / REPORT_NAME)
    args = parser.parse_args(argv)
    markdown = render(json.loads(args.source.read_text(encoding="utf-8")))
    C.atomic_write_bytes(args.out, markdown.encode("utf-8"))
    print(f"[report] wrote {args.out} from {args.source}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
