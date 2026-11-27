"""Scorer of the PMC x SHARP end-to-end 2x2 (PREREG secs. 5-6): per-item outcomes, metrics, the 2x2
cells, paired comparisons, sensitivity variants, gate diagnostics, cost and provenance.

Run from the experiment root:  python -m e2e.score {collect,score} [--arms ARM ...]  (default: llama3b qwen35_08b)

  collect  RESULTS_DIR/queries_to_rank.jsonl, one {"text": ...} per line, distinct and sorted: every
           query an agent executes on R (configs A / PRIMARY / S1 / S2 and the text oracle) plus every
           R gold caption (direct-query oracle). An arm without a GEN_DIR/<arm> directory is skipped
           with a message. Rank the file in a separate process (this one never loads the PMC repo):
             python -m e2e.retrieval rank --in results/queries_to_rank.jsonl \\
                                          --out results/rankings.jsonl
           qwen35_9b queries are ranked into results/cl/rankings_cl.jsonl by
           `python -m e2e.retrieval rank-missing --arm qwen35_9b`; `score` reads both rankings files.
  score    RESULTS_DIR/e2e_results.json, per_utt_R_<arm>.csv, per_utt_N_<arm>.csv. Every requested arm
           must be complete (CompletenessError, exit code 2): nothing incomplete is skipped. The
           retrieval cost (PREREG sec. 5) is read from indexes_meta.json and rankings_timing.jsonl,
           both of which must exist (e2e.score_retrieval_cost).

The inputs are verified in e2e.score_inputs (which also defines the final call and `executed`), the
statistics are in e2e.score_stats. Definitions (PREREG sec. 5), R set:
  tool_correct  name == search_images
  arg_em        tool_correct, `query` is a str and vab.norm(query) == vab.norm(gold caption)
  E2E@K         executed and the gold cocoid is within the first K of the ranking
  strict@K      E2E@K and arg_em
  recall@K      E2E@K over the executed items only (None when nothing executed)
  ann_fidelity  mean over executed items of |top-100 of the index ∩ top-100 of exact search| / 100
  query WER     asr.word_errors on vab.norm strings over the executed items (corpus-level and mean)
N set: false_call = policy.is_false_call (thesis definition); any_call = the output parses.
Hypotheses (PREREG sec. 6): primary metric E2E@10 on the primary indexes, A vs PRIMARY; Holm-
Bonferroni over HOLM_FAMILY, every other comparison and every sensitivity variant reports its raw
McNemar p and CI only.
"""

from __future__ import annotations

import argparse
import csv
import importlib.metadata
import io
import itertools
import json
import platform
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean
from typing import Any, NamedTuple

import numpy as np

from e2e import agent, asr, config, policy
from e2e.score_inputs import (
    GEN_PHASES,
    INDEX_KEYS,
    SEARCH_IMAGES,
    SETS,
    TEXT_ORACLE,
    ArmData,
    Call,
    CompletenessError,
    Manifests,
    Rankings,
    executed_queries,
    final_raws,
    load_arm,
    load_manifests,
    load_rankings,
    r_calls,
    read_json,
    resolve_call,
    results_path,
    sha256_file,
)
from e2e.score_retrieval_cost import (
    CL_TIMING_NAME,
    META_NAME,
    TIMING_NAME,
    load_retrieval_outputs,
    retrieval_cost_block,
)
from e2e.score_stats import (
    cell_summary,
    holm_adjust,
    interaction,
    paired_difference,
)
from e2e.sharp_bridge import vab

DEFAULT_ARMS = ("llama3b", "qwen35_08b")  # qwen35_9b (ADDENDUM_9B.md) only when requested
R_PHASES = (*policy.CONFIG_NAMES, TEXT_ORACLE)
GATE_KEYS = ("plain", "a1")
CL_RANKINGS_NAME = "cl/rankings_cl.jsonl"  # rankings of the qwen35_9b queries (rank-missing)
REASON_KINDS = ("schema", "ungrounded", "contested")
REASON_COMBINATIONS = tuple(
    "+".join(kinds) for size in (1, 2, 3) for kinds in itertools.combinations(REASON_KINDS, size)
)
NONE_OUTPUT = "NONE"  # the decline B is asked for (vab.build_escalation_prompt, decline_option)
B_OUTCOMES = ("parsed", "none", "unparseable_other")
RANK_ABSENT = config.TOPK_EVAL + 1  # gold rank of an item without a call or outside the top 100

PRIMARY_K = 10
HOLM_ALPHA = 0.05
HOLM_FAMILY = ("H1_A", "H2_Van", "H4")
COMPARISON_LABELS = {
    "H1_A": "H1 PMC effect, agent A: (PMC,A) - (Van,A)",
    "H1_B": "H1 PMC effect, agent B: (PMC,B) - (Van,B)",
    "H2_Van": "H2 SHARP effect, Vanilla: (Van,B) - (Van,A)",
    "H2_PMC": "H2 SHARP effect, PMC: (PMC,B) - (PMC,A)",
    "H3": "H3 interaction: (PMC,B) - (PMC,A) - (Van,B) + (Van,A)",
    "H4": "H4 restraint on N: FPR(B) - FPR(A)",
    "combined": "Combined: (PMC,B) - (Van,A)",
}

SCHEMA_VERSION = 1
EXIT_INCOMPLETE = agent.EXIT_INCOMPLETE
ENVIRONMENT_NAME = "environment.json"
DEVIATIONS_NAME = "DEVIATIONS.md"
ASR_MACHINE_LABEL = "Apple M1 CPU"
RETRIEVAL_MACHINE_LABEL = "Apple M1 16 GB, CPU"
COST_NOTE = "single-run wall-clock figures on this machine; volatile, not a benchmark"
CODE_FILES = (
    "score.py",
    "score_inputs.py",
    "score_stats.py",
    "score_retrieval_cost.py",
    "policy.py",
    "agent.py",
    "config.py",
)
CONFIG_CONSTANTS = (
    "SAMPLE_SEED",
    "CARRIER_SEED",
    "INDEX_SEED",
    "BOOT_SEED",
    "BOOT_DRAWS",
    "N_R",
    "NBEST_SIZE",
    "CARRIERS",
    "EXCLUSION_REGEX",
    "TOOLS",
    "BACKBONES",
    "MAX_NEW_TOKENS",
    "NLIST",
    "NPROBE_NORERANK",
    "NPROBE_RERANK",
    "RERANK_CAND",
    "TOPK_EVAL",
    "K_LIST",
    "PMC_ALPHA",
)


# --------------------------------------------------------------------------- collect


def collect_texts(arms: Sequence[str], manifests: Manifests) -> tuple[list[str], list[str]]:
    """(distinct sorted texts, arms that were present): executed queries of every config and the
    text oracle of each present arm, plus every R gold caption."""
    texts = {item["gold_caption"] for item in manifests.r}
    present = [arm for arm in arms if (config.GEN_DIR / arm).is_dir()]
    for arm in present:
        texts |= executed_queries(r_calls(load_arm(arm, manifests), manifests.r))
    return sorted(texts), present


def run_collect(arms: Sequence[str], out: Path | None = None) -> int:
    arms = list(dict.fromkeys(arms))
    manifests = load_manifests()
    for arm in arms:
        if not (config.GEN_DIR / arm).is_dir():
            print(f"skipping arm {arm}: {config.GEN_DIR / arm} does not exist", flush=True)
    texts, present = collect_texts(arms, manifests)
    out = out or results_path("queries_to_rank.jsonl")
    agent.write_text_atomic(out, agent.dump_jsonl([{"text": text} for text in texts]))
    print(f"collected {len(texts)} distinct texts from arms {present} -> {out}", flush=True)
    return 0


# --------------------------------------------------------------------------- R outcomes, metrics


def is_arg_em(call: Call, gold_caption: str) -> bool:
    return (
        call.name == SEARCH_IMAGES
        and isinstance(call.query, str)
        and vab.norm(call.query) == vab.norm(gold_caption)
    )


def gold_rank(ranked: Sequence[int], cocoid: int) -> int:
    """1-based position of `cocoid` among the ranked cocoids; RANK_ABSENT when it is not there."""
    try:
        return ranked.index(cocoid) + 1
    except ValueError:
        return RANK_ABSENT


def ann_fidelity(ranked: Sequence[int], exact: Sequence[int]) -> float:
    return len(set(ranked) & set(exact)) / config.TOPK_EVAL


@dataclass(frozen=True, eq=False)
class Outcome:
    """Per-item results of one R phase (a config's final calls, the text oracle or the direct
    oracle), every array aligned with the manifest."""

    calls: tuple[Call, ...]
    tool_correct: np.ndarray
    arg_em: np.ndarray
    executed: np.ndarray
    ranks: Mapping[str, np.ndarray]  # index@op -> gold rank, RANK_ABSENT when not executed/absent
    ann: Mapping[str, np.ndarray]  # index@op -> fidelity (nan when not executed)
    edits: tuple[int, ...]  # query word edits (0 when not executed)
    ref_words: tuple[int, ...]

    def hit(self, key: str, k: int) -> np.ndarray:
        """E2E success@k of index@op `key`: executed and the gold image in the first k."""
        return self.executed & (self.ranks[key] <= k)


def build_outcome(
    items: Sequence[Mapping[str, Any]], calls: Sequence[Call], rankings: Rankings
) -> Outcome:
    executed = [call.executed for call in calls]
    rows = rankings.lookup([call.query if run else None for call, run in zip(calls, executed)])
    gold = [vab.norm(item["gold_caption"]) for item in items]
    counts = [
        asr.word_errors(reference, vab.norm(call.query)) if run else (0, 0)
        for reference, call, run in zip(gold, calls, executed)
    ]
    return Outcome(
        calls=tuple(calls),
        tool_correct=np.array([call.name == SEARCH_IMAGES for call in calls]),
        arg_em=np.array(
            [is_arg_em(call, item["gold_caption"]) for call, item in zip(calls, items)]
        ),
        executed=np.array(executed),
        ranks={
            key: np.array(
                [
                    gold_rank(row[key], item["cocoid"]) if row else RANK_ABSENT
                    for row, item in zip(rows, items)
                ]
            )
            for key in INDEX_KEYS
        },
        ann={
            key: np.array([ann_fidelity(row[key], row["exact"]) if row else np.nan for row in rows])
            for key in INDEX_KEYS
        },
        edits=tuple(edit for edit, _ in counts),
        ref_words=tuple(words for _, words in counts),
    )


def index_metrics(out: Outcome, key: str) -> dict[str, Any]:
    n_executed = int(out.executed.sum())
    hits = {k: out.hit(key, k) for k in config.K_LIST}
    return {
        "e2e_at_k": {str(k): float(hit.mean()) for k, hit in hits.items()},
        "e2e_strict_at_k": {str(k): float((hit & out.arg_em).mean()) for k, hit in hits.items()},
        "recall_at_k": {
            str(k): float(hit[out.executed].mean()) if n_executed else None
            for k, hit in hits.items()
        },
        "ann_fidelity": float(out.ann[key][out.executed].mean()) if n_executed else None,
    }


def query_wer(out: Outcome) -> dict[str, Any] | None:
    """Corpus-level and mean per-item WER of the executed queries against their gold captions."""
    selected = [i for i, run in enumerate(out.executed) if run]
    if not selected:
        return None
    return asr.error_summary([out.edits[i] for i in selected], [out.ref_words[i] for i in selected])


def r_metrics(out: Outcome) -> dict[str, Any]:
    return {
        "n": len(out.calls),
        "n_executed": int(out.executed.sum()),
        "tool_call_acc": float(out.tool_correct.mean()),
        "arg_em": float(out.arg_em.mean()),
        "query_wer": query_wer(out),
        "by_index": {key: index_metrics(out, key) for key in INDEX_KEYS},
    }


def direct_oracle(manifests: Manifests, rankings: Rankings) -> dict[str, Any]:
    """The gold caption of every R item ranked as the query itself: no agent, no ASR."""
    calls = [Call(SEARCH_IMAGES, item["gold_caption"]) for item in manifests.r]
    metrics = r_metrics(build_outcome(manifests.r, calls, rankings))
    return {"n": metrics["n"], "by_index": metrics["by_index"]}


# --------------------------------------------------------------------------- N outcomes, metrics


@dataclass(frozen=True, eq=False)
class NOutcome:
    names: tuple[str | None, ...]
    false_call: np.ndarray
    any_call: np.ndarray


def n_outcome(raws: Sequence[str]) -> NOutcome:
    return NOutcome(
        names=tuple(resolve_call(raw).name for raw in raws),
        false_call=np.array([policy.is_false_call(raw, config.TOOLS) for raw in raws]),
        any_call=np.array([vab.parse_tool_call(raw) is not None for raw in raws]),
    )


def n_metrics(out: NOutcome) -> dict[str, Any]:
    return {
        "n": len(out.names),
        "n_false_call": int(out.false_call.sum()),
        "false_call_rate": float(out.false_call.mean()),
        "n_any_call": int(out.any_call.sum()),
        "any_call_rate": float(out.any_call.mean()),
    }


# --------------------------------------------------------------------------- 2x2, hypotheses


class Variant(NamedTuple):
    """One 2x2: which config is B and which operating points stand for Vanilla and PMC."""

    name: str
    b_config: str
    van: str
    pmc: str


PRIMARY = Variant("primary", "PRIMARY", "vanilla@norerank", "pmc_primary@norerank")
SENSITIVITY = (
    Variant("S1", "S1", "vanilla@norerank", "pmc_primary@norerank"),
    Variant("S2", "S2", "vanilla@norerank", "pmc_primary@norerank"),
    Variant("pmc_thesiscal", "PRIMARY", "vanilla@norerank", "pmc_thesiscal@norerank"),
    Variant("rerank", "PRIMARY", "vanilla@rerank", "pmc_primary@rerank"),
)


def variant_block(
    variant: Variant, r_out: Mapping[str, Outcome], n_out: Mapping[str, NOutcome]
) -> dict[str, Any]:
    """The 2x2 cells and every paired comparison of one variant (no Holm yet)."""

    def success(config_name: str, key: str) -> np.ndarray:
        return r_out[config_name].hit(key, PRIMARY_K)

    van_a, pmc_a = success("A", variant.van), success("A", variant.pmc)
    van_b, pmc_b = success(variant.b_config, variant.van), success(variant.b_config, variant.pmc)
    comparisons = {
        "H1_A": paired_difference(pmc_a, van_a),
        "H1_B": paired_difference(pmc_b, van_b),
        "H2_Van": paired_difference(van_b, van_a),
        "H2_PMC": paired_difference(pmc_b, pmc_a),
        "H3": interaction(pmc_b, pmc_a, van_b, van_a),
        "H4": paired_difference(n_out[variant.b_config].false_call, n_out["A"].false_call),
        "combined": paired_difference(pmc_b, van_a),
    }
    return {
        "metric": f"E2E@{PRIMARY_K}",
        "b_config": variant.b_config,
        "indexes": {"van": variant.van, "pmc": variant.pmc},
        "cells": {
            "van_A": cell_summary(van_a),
            "pmc_A": cell_summary(pmc_a),
            "van_B": cell_summary(van_b),
            "pmc_B": cell_summary(pmc_b),
        },
        "comparisons": {
            name: {
                **comparison,
                "label": COMPARISON_LABELS[name],
                "holm_p": None,
                "significant": None,
            }
            for name, comparison in comparisons.items()
        },
    }


def with_holm(block: Mapping[str, Any]) -> dict[str, Any]:
    """`block` with the Holm-adjusted p and the significance label on the HOLM_FAMILY members."""
    adjusted = dict(
        zip(
            HOLM_FAMILY,
            holm_adjust([block["comparisons"][name]["p_mcnemar"] for name in HOLM_FAMILY]),
            strict=True,
        )
    )
    comparisons = {
        name: {
            **comparison,
            "holm_p": adjusted.get(name),
            "significant": adjusted[name] <= HOLM_ALPHA if name in adjusted else None,
        }
        for name, comparison in block["comparisons"].items()
    }
    holm = {"alpha": HOLM_ALPHA, "family": list(HOLM_FAMILY), "method": "Holm-Bonferroni step-down"}
    return {**block, "comparisons": comparisons, "holm": holm}


# --------------------------------------------------------------------------- gate, hit cap, cost


def reason_combination(reasons: Sequence[str]) -> str:
    """ "schema", "schema+ungrounded", ...: which of the three signals fired, in REASON_KINDS order.
    An escalation without a reason, or with an unknown one, is an error."""
    kinds = {reason.split(":", 1)[0] for reason in reasons}
    unknown = kinds - set(REASON_KINDS)
    if unknown or not kinds:
        raise CompletenessError(f"a gate escalation has no known reason: {list(reasons)}")
    return "+".join(kind for kind in REASON_KINDS if kind in kinds)


def b_outcome(b_raw: str) -> str:
    """ "parsed", "none" (exactly NONE) or "unparseable_other" for a B output."""
    if vab.parse_tool_call(b_raw) is not None:
        return "parsed"
    return "none" if b_raw.strip() == NONE_OUTPUT else "unparseable_other"


def gate_block(data: ArmData, set_name: str, uids: Sequence[str]) -> dict[str, Any]:
    """Escalation rate, firing-reason breakdown and B outcomes of one set, under both gates."""
    b_rows = data.gen[f"B_{set_name}"]
    block: dict[str, Any] = {"n": len(uids)}
    for gate_key in GATE_KEYS:
        decisions = [data.gate[set_name][uid][gate_key] for uid in uids]
        escalated = [uid for uid, decision in zip(uids, decisions) if decision["escalate"]]
        combos = [reason_combination(d["reasons"]) for d in decisions if d["escalate"]]
        outcomes = [b_outcome(b_rows[uid]["output"]) for uid in escalated]
        block[gate_key] = {
            "n_escalated": len(escalated),
            "rate": len(escalated) / len(uids),
            "reasons": {combo: combos.count(combo) for combo in REASON_COMBINATIONS},
            "b_outcomes": {kind: outcomes.count(kind) for kind in B_OUTCOMES},
        }
    return block


def hit_cap_block(data: ArmData) -> dict[str, Any]:
    return {
        phase: {
            "n_rows": len(data.gen[phase]),
            "n_hit_cap": sum(row["hit_cap"] for row in data.gen[phase].values()),
        }
        for phase in GEN_PHASES
    }


def cost_block(data: ArmData, set_name: str, uids: Sequence[str]) -> dict[str, Any]:
    """Per-utterance LLM cost of each config: the A call plus the B call whenever the config's gate
    escalated (the call was made even where S2 then discards its output)."""
    a_rows, b_rows = data.gen[f"A_{set_name}"], data.gen[f"B_{set_name}"]
    gate_of_config = policy.gate_of_config(data.arm)
    block = {}
    for name in policy.CONFIG_NAMES:
        gate_key = gate_of_config[name]
        called = [
            gate_key is not None and data.gate[set_name][uid][gate_key]["escalate"] for uid in uids
        ]

        def per_utt(field: str) -> float:
            return fmean(
                a_rows[uid][field] + (b_rows[uid][field] if used else 0)
                for uid, used in zip(uids, called)
            )

        block[name] = {
            "llm_calls_per_utt": fmean(1 + used for used in called),
            "prompt_tokens_per_utt": per_utt("n_prompt_tok"),
            "completion_tokens_per_utt": per_utt("n_gen_tok"),
            "llm_sec_per_utt": per_utt("sec"),
        }
    return block


def mean_asr_seconds(items: Sequence[Mapping[str, Any]]) -> float:
    """Mean wall-clock of the Whisper decode per R utterance (the `sec` of its N-best file)."""
    seconds = []
    for item in items:
        path = agent.nbest_path("R", item)
        sec = read_json(path).get("sec")
        if not isinstance(sec, (int, float)) or isinstance(sec, bool):
            raise CompletenessError(f"{path} has no numeric `sec`")
        seconds.append(sec)
    return fmean(seconds)


# --------------------------------------------------------------------------- per-utterance CSV


def r_csv_fieldnames() -> list[str]:
    fields = ["uid", "cocoid", "carrier", "gold_caption", "escalated_plain", "escalated_a1"]
    for phase in R_PHASES:
        columns = ("call", "query", "tool_correct", "arg_em", "executed")
        fields += [f"{phase}_{column}" for column in columns]
        fields += [f"{phase}_rank_{key}" for key in INDEX_KEYS]
    return fields


def n_csv_fieldnames() -> list[str]:
    fields = ["uid", "escalated_plain", "escalated_a1"]
    for name in policy.CONFIG_NAMES:
        fields += [f"{name}_call", f"{name}_false_call", f"{name}_any_call"]
    return fields


def query_cell(query: Any) -> str:
    if query is None:
        return ""
    return query if isinstance(query, str) else json.dumps(query, default=repr)


def r_csv_rows(
    items: Sequence[Mapping[str, Any]],
    gates: Mapping[str, Mapping[str, Any]],
    outcomes: Mapping[str, Outcome],
) -> list[dict[str, Any]]:
    rows = []
    for i, item in enumerate(items):
        gate = gates[item["uid"]]
        row: dict[str, Any] = {
            "uid": item["uid"],
            "cocoid": item["cocoid"],
            "carrier": item["carrier"],
            "gold_caption": item["gold_caption"],
            "escalated_plain": int(gate["plain"]["escalate"]),
            "escalated_a1": int(gate["a1"]["escalate"]),
        }
        for phase, out in outcomes.items():
            call = out.calls[i]
            row[f"{phase}_call"] = call.name or ""
            row[f"{phase}_query"] = query_cell(call.query)
            row[f"{phase}_tool_correct"] = int(out.tool_correct[i])
            row[f"{phase}_arg_em"] = int(out.arg_em[i])
            row[f"{phase}_executed"] = int(out.executed[i])
            for key in INDEX_KEYS:
                rank = int(out.ranks[key][i])
                row[f"{phase}_rank_{key}"] = "" if rank == RANK_ABSENT else rank
        rows.append(row)
    return rows


def n_csv_rows(
    items: Sequence[Mapping[str, Any]],
    gates: Mapping[str, Mapping[str, Any]],
    outcomes: Mapping[str, NOutcome],
) -> list[dict[str, Any]]:
    rows = []
    for i, item in enumerate(items):
        gate = gates[item["uid"]]
        row: dict[str, Any] = {
            "uid": item["uid"],
            "escalated_plain": int(gate["plain"]["escalate"]),
            "escalated_a1": int(gate["a1"]["escalate"]),
        }
        for name, out in outcomes.items():
            row[f"{name}_call"] = out.names[i] or ""
            row[f"{name}_false_call"] = int(out.false_call[i])
            row[f"{name}_any_call"] = int(out.any_call[i])
        rows.append(row)
    return rows


def csv_text(fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(fieldnames), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


# --------------------------------------------------------------------------- per arm, provenance


def environment_path(arm: str) -> Path:
    return config.GEN_DIR / arm / ENVIRONMENT_NAME


def load_generation_environment(arm: str) -> dict[str, Any]:
    """gen/<arm>/environment.json; raises CompletenessError when it is missing or malformed."""
    path = environment_path(arm)
    if not path.is_file():
        raise CompletenessError(
            f"[{arm}] {path} does not exist; the arm's generation environment is required"
        )
    env = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(env.get("device"), str) or not isinstance(
        env.get("preflight", {}).get("gpu_name"), str
    ):
        raise CompletenessError(f"[{arm}] {path} lacks 'device' or 'preflight.gpu_name'")
    return env


def machine_label(env: Mapping[str, Any]) -> str:
    """Cost-table machine of one arm, from its generation environment (LLM) plus the ASR machine."""
    device, gpu = env["device"], env["preflight"]["gpu_name"]
    if device == "cuda":
        llm = f"Colab {gpu}, CUDA fp16"
    elif device == "mps":
        llm = f"{gpu.removesuffix(' (MPS)')} 16 GB, MPS fp16"
    else:
        raise CompletenessError(f"unknown generation device {device!r}")
    return f"{llm} (LLM), {ASR_MACHINE_LABEL} (ASR)"


def deviations_block() -> dict[str, Any]:
    path = config.THESIS_EXP_ROOT / DEVIATIONS_NAME
    if not path.is_file():
        raise CompletenessError(f"{path} does not exist")
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "headings": [
            line[3:].strip()
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.startswith("## ")
        ],
    }


def score_arm(
    arm: str, data: ArmData, manifests: Manifests, rankings: Rankings
) -> tuple[dict[str, Any], dict[str, str], set[str]]:
    """(the arm's block of e2e_results.json, {csv file name: csv text}, the queries it executed)."""
    r_items, n_items = manifests.r, manifests.n
    r_uids, n_uids = [item["uid"] for item in r_items], [item["uid"] for item in n_items]
    calls = r_calls(data, r_items)
    r_out = {
        phase: build_outcome(r_items, phase_calls, rankings) for phase, phase_calls in calls.items()
    }
    n_out = {name: n_outcome(raws) for name, raws in final_raws(data, "N", n_uids).items()}
    environment = load_generation_environment(arm)
    result = {
        "model_id": config.BACKBONES[arm],
        "generation_environment": environment,
        "R": {
            "configs": {name: r_metrics(r_out[name]) for name in policy.CONFIG_NAMES},
            "text_oracle": r_metrics(r_out[TEXT_ORACLE]),
        },
        "N": {"configs": {name: n_metrics(out) for name, out in n_out.items()}},
        "gate": {"R": gate_block(data, "R", r_uids), "N": gate_block(data, "N", n_uids)},
        "hit_cap": hit_cap_block(data),
        "cost": {
            "machine": machine_label(environment),
            "note": COST_NOTE,
            "asr_sec_per_utt_R": mean_asr_seconds(r_items),
            "R": cost_block(data, "R", r_uids),
            "N": cost_block(data, "N", n_uids),
        },
        "hypotheses": with_holm(variant_block(PRIMARY, r_out, n_out)),
        "sensitivity": {
            variant.name: variant_block(variant, r_out, n_out) for variant in SENSITIVITY
        },
    }
    files = {
        f"per_utt_R_{arm}.csv": csv_text(
            r_csv_fieldnames(), r_csv_rows(r_items, data.gate["R"], r_out)
        ),
        f"per_utt_N_{arm}.csv": csv_text(
            n_csv_fieldnames(), n_csv_rows(n_items, data.gate["N"], n_out)
        ),
    }
    return result, files, executed_queries(calls)


def git_head() -> str:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=Path(__file__).resolve().parent,
        capture_output=True,
        text=True,
        check=True,
    )
    return completed.stdout.strip()


def input_paths(arms: Sequence[str], manifests: Manifests) -> list[Path]:
    """Every file the scoring reads (those that exist), sorted."""
    names = ("manifest_R.jsonl", "manifest_N.jsonl", "excluded_N.json", "asr_wer.json")
    shared = ("rankings.jsonl", CL_RANKINGS_NAME, META_NAME, TIMING_NAME, CL_TIMING_NAME)
    paths = [results_path(name) for name in (*names, *shared)]
    for arm in arms:
        paths += [agent.phase_path(arm, name) for name in (*GEN_PHASES, "gate_R", "gate_N")]
        paths.append(environment_path(arm))
    paths += [
        agent.nbest_path(set_name, item) for set_name in SETS for item in manifests.items(set_name)
    ]
    return sorted(path for path in paths if path.is_file())


def provenance(arms: Sequence[str], manifests: Manifests) -> dict[str, Any]:
    code_dir = Path(__file__).resolve().parent
    return {
        "git_head": git_head(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "jiwer": importlib.metadata.version("jiwer"),
        "code_sha256": {name: sha256_file(code_dir / name) for name in CODE_FILES},
        "config": {name: getattr(config, name) for name in CONFIG_CONSTANTS},
        "bootstrap": (
            "percentile 2.5/97.5 of the mean over BOOT_DRAWS resamples; indices = "
            "numpy.random.default_rng(BOOT_SEED).integers(0, n, (BOOT_DRAWS, n)), shared by every "
            "comparison on n items"
        ),
        "inputs_sha256": {str(path): sha256_file(path) for path in input_paths(arms, manifests)},
    }


# --------------------------------------------------------------------------- score


def load_asr_report(n_r: int) -> dict[str, Any]:
    """results/asr_wer.json, which must cover the whole R manifest."""
    path = results_path("asr_wer.json")
    report = read_json(path)
    if report.get("n") != n_r or report.get("n_manifest") != n_r:
        raise CompletenessError(
            f"{path} covers {report.get('n')} of {report.get('n_manifest')} manifest rows, not "
            f"the {n_r} R items; run `python -m e2e.asr wer`"
        )
    return report


def load_excluded(n_n: int) -> dict[str, Any]:
    path = results_path("excluded_N.json")
    excluded = read_json(path)
    if excluded.get("n_kept") != n_n:
        raise CompletenessError(
            f"{path} keeps {excluded.get('n_kept')} items, manifest_N has {n_n}"
        )
    return excluded


def score_all(arms: Sequence[str]) -> tuple[dict[str, Any], dict[str, str]]:
    """(e2e_results content, {csv file name: csv text}); raises CompletenessError on any gap."""
    arms = list(dict.fromkeys(arms))
    absent = [arm for arm in arms if not (config.GEN_DIR / arm).is_dir()]
    if absent:
        raise CompletenessError(f"no generation directory for {absent} under {config.GEN_DIR}")
    manifests = load_manifests()
    asr_report = load_asr_report(len(manifests.r))
    excluded = load_excluded(len(manifests.n))
    retrieval = load_retrieval_outputs()
    rankings = load_rankings(results_path("rankings.jsonl"), results_path(CL_RANKINGS_NAME))
    arm_results: dict[str, Any] = {}
    files: dict[str, str] = {}
    scored_texts = {item["gold_caption"] for item in manifests.r}  # the direct-query oracle's
    for arm in arms:
        arm_results[arm], arm_files, executed = score_arm(
            arm, load_arm(arm, manifests), manifests, rankings
        )
        files.update(arm_files)
        scored_texts |= executed
    results = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "schema_version": SCHEMA_VERSION,
        "data": {
            "n_R": len(manifests.r),
            "n_N": len(manifests.n),
            "prereg_n_R": config.N_R,
            "excluded_N": excluded,
            "arms": arms,
            "k_list": list(config.K_LIST),
            "index_keys": list(INDEX_KEYS),
            "configs": list(policy.CONFIG_NAMES),
            "primary_metric": f"E2E@{PRIMARY_K}",
        },
        "asr": asr_report,
        "arms": arm_results,
        "direct_query_oracle": direct_oracle(manifests, rankings),
        "retrieval_cost": {
            "machine": RETRIEVAL_MACHINE_LABEL,
            "note": COST_NOTE,
            **retrieval_cost_block(retrieval, scored_texts),
        },
        "provenance": provenance(arms, manifests),
        "deviations": deviations_block(),
    }
    return results, files


def run_score(arms: Sequence[str]) -> int:
    results, files = score_all(arms)
    out = results_path("e2e_results.json")
    agent.write_text_atomic(out, json.dumps(results, indent=2, allow_nan=False) + "\n")
    for name, text in files.items():
        agent.write_text_atomic(results_path(name), text)
    for arm, block in results["arms"].items():
        rates = " ".join(
            f"{cell}={c['rate']:.4f}" for cell, c in block["hypotheses"]["cells"].items()
        )
        print(f"[{arm}] E2E@{PRIMARY_K} {rates}", flush=True)
    print(f"wrote {out} and {len(files)} per-utterance CSVs", flush=True)
    return 0


# --------------------------------------------------------------------------- cli


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m e2e.score", description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("collect", "write queries_to_rank.jsonl (executed queries + gold captions)"),
        ("score", "write e2e_results.json and the per-utterance CSVs"),
    ):
        command = commands.add_parser(name, help=help_text)
        command.add_argument(
            "--arms", nargs="+", choices=sorted(config.BACKBONES), default=list(DEFAULT_ARMS)
        )
        if name == "collect":
            command.add_argument("--out", type=Path, default=None, help="default: queries_to_rank")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "collect":
            return run_collect(args.arms, args.out)
        return run_score(args.arms)
    except CompletenessError as error:
        print(f"INCOMPLETE: {error}", file=sys.stderr)
        return EXIT_INCOMPLETE


if __name__ == "__main__":
    raise SystemExit(main())
