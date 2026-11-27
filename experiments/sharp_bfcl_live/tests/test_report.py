"""report.py: the Markdown is rendered from sbl_results.json only (values, n per analysis, Holm
table, diagnostics, cited deviation headings), it imports no SHARP code, and it is deterministic."""

from __future__ import annotations

import copy
import subprocess
import sys
from pathlib import Path

import pytest

from bfcl_live import report


def test_report_shows_the_json_values(scored: dict) -> None:
    markdown = report.render(scored["json"])
    assert report.CLAIM_BOUNDARY in markdown
    h1 = next(line for line in markdown.splitlines() if line.startswith("| `qwen35_08b` | 6 |"))
    assert "+0.1667" in h1 and "| 1/0 |" in h1 and "| 1.0000 | 1.0000 | no | positive |" in h1
    assert "### H1 (primary; Holm over the three backbones): live_simple whole-call accuracy" in markdown
    assert "### H2 (pre-declared, outside Holm): live_irrelevance false-call rate (lower is better)" in markdown
    for arm in ("qwen35_08b", "llama3b", "qwen35_9b"):
        assert f"## `{arm}`" in markdown
    assert "### live_simple: whole-call accuracy, n = 6; SHARP config `bfcl_simple`, decline_option, m1_guard on" \
        in markdown
    assert "| SHARP | 0.8333 [" in markdown and "(5/6) | 0.1667 (1/6) |" in markdown
    assert "| 0.5000 (3/6) | 0.7200 (`bfcl_simple`, n 200) | 0.6667 (2/3) | 1 | 0 | 0.3333 (1/3) | 1/2/0 |" in markdown
    assert '- DEVIATIONS.md: "First heading (2026-11-26)"' in markdown
    assert "| pass2 | NVIDIA A100-SXM4-40GB |" in markdown and "volatile, per device" in markdown


def test_report_changes_with_the_json_and_needs_every_key(scored: dict) -> None:
    changed = copy.deepcopy(scored["json"])
    changed["hypotheses"]["H1"]["by_arm"]["qwen35_08b"]["diff"] = 0.123456
    changed["arms"]["llama3b"]["categories"]["multiple"]["conditions"]["A"]["rate"] = 0.987654
    markdown = report.render(changed)
    assert "| `qwen35_08b` | 6 | +0.1235 [" in markdown and "| A | 0.9877 [" in markdown
    for path in (("hypotheses",), ("deviations", "headings"), ("arms", "qwen35_9b", "runs")):
        broken = copy.deepcopy(scored["json"])
        node = broken
        for key in path[:-1]:
            node = node[key]
        del node[path[-1]]
        with pytest.raises(KeyError):
            report.render(broken)


def test_report_imports_no_sharp_code() -> None:
    code = ("import sys, bfcl_live.report; "
            "print(any(m == 'src' or m.startswith('src.') or m == 'bfcl_live.sharp_bridge' for m in sys.modules))")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                          cwd=Path(report.__file__).resolve().parents[1])
    assert done.stdout.strip() == "False"


def test_report_cli_is_deterministic(scored: dict, tmp_path: Path) -> None:
    first, second = tmp_path / "a.md", tmp_path / "b.md"
    for out in (first, second):
        assert report.main(["--in", str(scored["out"]), "--out", str(out)]) == 0
    assert first.read_bytes() == second.read_bytes() == report.render(scored["json"]).encode("utf-8")
