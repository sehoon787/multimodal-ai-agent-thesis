"""Replay on SHARP's own BFCL data (its gold records, N-best cache, generations, prompt dumps and
committed stage-3 results; no SBL test item): this package's A prompts, pass-2 gate and prompts,
and final calls reproduce SHARP byte for byte and number for number, from gold-free records
(PREREG v1.1) plus, on simple, the offered-function record that gives SHARP's bare signature."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from bfcl_live import final, prompts
from bfcl_live.conditions import NbestTrack, SharpConfig
from bfcl_live.records import gold_free
from bfcl_live.sharp_bridge import BFCL_GOLD_DIR, SHARP_ROOT, bfcl_stage3, vab_official

NBEST = SHARP_ROOT / ".cache" / "nbest" / "bfcl"
OUTPUTS = BFCL_GOLD_DIR / "gpu_outputs"
pytestmark = pytest.mark.skipif(not NBEST.is_dir(), reason="SHARP's BFCL N-best cache is not present")


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def by_utt(path: Path, field: str) -> dict[str, str]:
    return {row["utt_id"]: row[field] for row in jsonl(path)}


def sharp_records(category: str) -> list[dict]:
    rows = json.loads((BFCL_GOLD_DIR / f"bfcl_{category}_gold.json").read_text(encoding="utf-8"))
    return sorted(rows, key=lambda r: str(r["id"]))


def track(category: str) -> NbestTrack:
    return NbestTrack(NBEST / f"bfcl_{category}")


@pytest.mark.parametrize("category", ["simple", "irrelevance"])
def test_a_prompts_equal_sharps_dump(category: str) -> None:
    records = sharp_records(category)
    rows = prompts.pass1_rows(category, [gold_free(r) for r in records], {r["id"]: r["query"] for r in records},
                              track(category))
    ours = {row["uid"]: row["prompt"] for row in rows if f"SBL|{category}|A" in row["cells"]}
    assert ours == by_utt(BFCL_GOLD_DIR / f"a_prompts_bfcl_{category}_qwen35_08b.jsonl", "prompt")


@pytest.mark.parametrize(("category", "n_escalated"), [("simple", 296), ("irrelevance", 229)])
def test_pass2_reproduces_sharps_a2_escalation_dump_byte_for_byte(category: str, n_escalated: int) -> None:
    """SHARP's A2 dump: qwen35_08b's A outputs, the plain gate, decline_option on. Gold-free records
    throughout; live_simple's builder gets the offered-function record (SHARP's bare signature)."""
    records = {r["id"]: r for r in sharp_records(category)}
    a_out = by_utt(OUTPUTS / f"out_bfcl_{category}_qwen35_08b.jsonl", "output")
    config = SharpConfig(f"bfcl_{category}", decline_aware=False, decline_option=True)
    rows, decisions = prompts.pass2_rows(category, [gold_free(records[u]) for u in sorted(a_out)], a_out,
                                         track(category), config)
    ours = {row["uid"]: row["prompt"] for row in rows}
    sharp = by_utt(BFCL_GOLD_DIR / f"a2_escalation_bfcl_{category}_qwen35_08b.jsonl", "prompt")
    assert len(sharp) == n_escalated
    assert set(ours) == set(sharp) == {d["id"] for d in decisions if d["escalate"]}
    assert ours == sharp


def replay(category: str, result_file: str, config: SharpConfig) -> tuple[dict, dict]:
    """(SHARP's committed result, our numbers) for one committed stage-3 run."""
    committed = json.loads((BFCL_GOLD_DIR / result_file).read_text(encoding="utf-8"))
    a_path, b_path = (SHARP_ROOT / committed["provenance"]["argv"][i].replace("results/bfcl/", "results/sources/bfcl/")
                      for i in (4, 6))
    a_out, b_out = by_utt(a_path, "output"), by_utt(b_path, "output")
    records = {r["id"]: r for r in sharp_records(category)}
    finals, escalated = {}, 0
    for uid, a_raw in a_out.items():
        free = gold_free(records[uid])
        escalated += bfcl_stage3._escalates(track(category), uid, free, a_raw, decline_aware=config.decline_aware)
        finals[uid] = final.final_call(track(category), free, a_raw, b_out.get(uid), config)

    def metric(raw: str, rec: dict) -> float:  # the scorer reads the full record
        parsed = bfcl_stage3._model_output(raw)
        if category == "irrelevance":
            return float(vab_official.bfcl_emits_call(parsed, rec["functions"]))
        return float(vab_official.bfcl_ast_check(parsed, rec["functions"], rec["expected_tool_call"]))

    n = len(a_out)
    ours = {"n": escalated,
            "A": round(sum(metric(a_out[u], records[u]) for u in a_out) / n, 6),
            "B": round(sum(metric(finals[u], records[u]) for u in a_out) / n, 6)}
    return committed, ours


def test_final_calls_reproduce_sharps_simple_m1_result() -> None:
    """bfcl_simple, qwen35_08b, frozen config: decline_option + M1 guard."""
    committed, ours = replay("simple", "bfcl_simple_stage3_qwen35_08b_m1_results.json",
                             SharpConfig("bfcl_simple", decline_option=True, m1_guard=True))
    assert ours == {"n": committed["escalation"]["n"], "A": committed["whole_call_acc_A"],
                    "B": committed["whole_call_acc_B"]}


def test_final_calls_reproduce_sharps_irrelevance_decline_aware_result() -> None:
    """bfcl_irrelevance, qwen35_08b, decline-aware gate (scored on the A2 generation)."""
    committed, ours = replay("irrelevance", "bfcl_irrelevance_stage3_qwen35_08b_a1_results.json",
                             SharpConfig("bfcl_irrelevance", decline_aware=True))
    assert ours == {"n": committed["escalation"]["n"], "A": committed["false_call_rate_A"],
                    "B": committed["false_call_rate_B"]}
