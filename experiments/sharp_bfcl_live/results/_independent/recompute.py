#!/usr/bin/env python3
"""Independent recompute of SHARP on spoken BFCL v3 live (PREREG_SBL.md v1.1 + DEVIATIONS_SBL.md).

From raw files only it re-derives each item's record from the BFCL v3 live source and possible
answers, rebuilds every pass-1 and pass-2 prompt, re-runs SHARP's gate on gold-free records,
derives the final call of each condition and recomputes every pre-registered number. Nothing
under bfcl_live/ is imported or run. SHARP's own protocol functions (vab, vab_official,
bfcl_stage3) are loaded read-only from sharp_slu by file path; no bytecode is written.

  python -I -B recompute.py --arms qwen35_08b llama3b       phase 1: audits + recompute.json
  python -I -B recompute.py --compare ../sbl_results.json   phase 2: all arms + compare.md

Writes recompute.json, recompute_items.jsonl and (with --compare) compare.md beside this file.
Prints no metric value. Exit 0 when every audit and self-check (and every compared leaf) passes.
"""

from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import importlib
import importlib.util
import json
import math
import statistics
import sys
import warnings
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1]
DEFAULT_RESULTS = EXP / "results"
DEFAULT_DATA = Path("/Volumes/Barracuda/sharp_bfcl_live")
DEFAULT_SHARP = EXP.parents[2] / "icassp2027" / "current" / "sharp_slu"

ARMS = ("qwen35_08b", "llama3b", "qwen35_9b")
CATEGORIES = ("simple", "multiple", "irrelevance")  # PREREG sec. 2 order = manifest concatenation
CONDITIONS = ("A", "SHARP", "ORACLE")
PASSES = ("pass1", "pass2")
TASK = {"simple": "bfcl_simple", "multiple": "bfcl_simple", "irrelevance": "bfcl_irrelevance"}
KNOBS = ("decline_aware", "decline_option", "m1_guard")
METRIC = {"simple": "whole_call_accuracy", "multiple": "whole_call_accuracy",
          "irrelevance": "false_call_rate"}
EXPECTED_N = {"simple": 207, "multiple": 500, "irrelevance": 500}  # PREREG sec. 1
SAMPLE_SEED = {"multiple": 20261211, "irrelevance": 20261212}       # PREREG sec. 1
SINGLE_CALL = ("simple", "multiple")                                 # rule (e)
BARE_SIGNATURE = ("simple",)          # DEVIATIONS: live_simple B prompt shows the bare signature
GOLD_FIELDS = ("expected_tool_call", "query")  # DEVIATIONS: the gold-free copy also drops query
NBEST_SIZE = 5
CANDIDATE_IDS = [str(i) for i in range(10)]
BOOT_DRAWS, BOOT_SEED = 2000, 0
CI_Q = (Fraction(25, 1000), Fraction(975, 1000))
HOLM_FAMILY, HOLM_ALPHA = "H1", 0.05
HYPOTHESES = {"H1": "simple", "H2": "irrelevance", "H3": "multiple"}
PREDICTIONS = {  # PREREG sec. 6
    "H1": {"qwen35_08b": "positive", "llama3b": "near zero", "qwen35_9b": "positive"},
    "H2": {"qwen35_08b": "no change", "llama3b": "no change", "qwen35_9b": "decrease"},
    "H3": dict.fromkeys(ARMS, "same sign as H1"),
}
_OFF = dict.fromkeys(KNOBS, False)
PREREG_TABLE = {  # PREREG sec. 4 table; a knob the table does not name is off
    ("bfcl_simple", "qwen35_08b"): {**_OFF, "decline_option": True, "m1_guard": True},
    ("bfcl_simple", "llama3b"): {**_OFF, "decline_option": True, "m1_guard": True},
    ("bfcl_simple", "qwen35_9b"): dict(_OFF),
    ("bfcl_irrelevance", "qwen35_08b"): {**_OFF, "decline_aware": True},
    ("bfcl_irrelevance", "llama3b"): {**_OFF, "decline_aware": True},
    ("bfcl_irrelevance", "qwen35_9b"): {**_OFF, "decline_option": True},
}
REASON_KINDS = ("schema", "ungrounded", "contested")
FLOAT_TOL = 1e-9
SCHEMA = "sbl_independent_recompute/1"


# --------------------------------------------------------------------------- small helpers


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def prompt_key(prompt: str) -> str:
    """The cl contract's prompt_hash: sha256(prompt)[:16]."""
    return sha256_bytes(prompt.encode("utf-8"))[:16]


def safe_id(uid: str) -> str:
    if not uid or "/" in uid or "\\" in uid or uid.startswith("."):
        raise ValueError(f"unsafe item id {uid!r}")
    return uid


def count_block(count: int, n: int) -> dict[str, Any]:
    return {"n": n, "count": count, "rate": count / n if n else None}


def clone(record: Mapping[str, Any]) -> dict[str, Any]:
    """A private deep copy, so no SHARP function can alter a record another call sees."""
    return copy.deepcopy(dict(record))


class Ledger:
    """Every input read (resolved path -> sha256) and every audit check (name -> result)."""

    def __init__(self) -> None:
        self.files: dict[str, str] = {}
        self.checks: dict[str, dict[str, Any]] = {}

    def raw(self, path: Path) -> bytes:
        data = Path(path).read_bytes()
        self.files[str(Path(path).resolve())] = sha256_bytes(data)
        return data

    def json(self, path: Path) -> Any:
        return json.loads(self.raw(path).decode("utf-8"))

    def jsonl(self, path: Path) -> list[dict[str, Any]]:
        return [json.loads(line) for line in self.raw(path).decode("utf-8").splitlines() if line.strip()]

    def sha(self, path: Path) -> str:
        self.raw(path)
        return self.files[str(Path(path).resolve())]

    def check(self, name: str, ok: bool, **detail: Any) -> bool:
        if name in self.checks:
            raise KeyError(f"audit {name} recorded twice")
        self.checks[name] = {"pass": bool(ok), **detail}
        return bool(ok)


# --------------------------------------------------------------------------- SHARP, read-only


def load_sharp(root: Path) -> tuple[ModuleType, ModuleType, ModuleType]:
    """vab, vab_official and bfcl_stage3 from SHARP's own tree, without writing bytecode."""
    root = root.resolve()
    if "src" in sys.modules:
        raise RuntimeError(f"a 'src' package is already imported: {sys.modules['src']!r}")
    sys.dont_write_bytecode = True
    # vab.parse_tool_call ast-parses model outputs; a stray backslash in one only raises a SyntaxWarning
    warnings.filterwarnings("ignore", category=SyntaxWarning)
    saved = list(sys.path)
    sys.path.insert(0, str(root))
    try:
        vab = importlib.import_module("src.experiments.vab")
        vo = importlib.import_module("src.experiments.vab_official")
        spec = importlib.util.spec_from_file_location(
            "sharp_bfcl_stage3_readonly", root / "scripts" / "pipeline" / "bfcl_stage3.py")
        st3 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(st3)
    finally:
        sys.path[:] = saved
    for module in (vab, vo, st3):
        if root not in Path(module.__file__).resolve().parents:
            raise RuntimeError(f"{module.__name__} was loaded from {module.__file__}, outside {root}")
    if st3.vab is not vab or st3.vo is not vo:
        raise RuntimeError("bfcl_stage3 is bound to other vab / vab_official modules")
    return vab, vo, st3


def sharp_models(root: Path) -> dict[str, str]:
    """MODELS of SHARP's vab_colab_batch.py, read from its source (the script is not imported)."""
    tree = ast.parse((root / "scripts" / "pipeline" / "vab_colab_batch.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "MODELS" for t in node.targets):
            return ast.literal_eval(node.value)
    raise RuntimeError("MODELS not found in vab_colab_batch.py")


@dataclass(frozen=True)
class NbestDir:
    """The two track attributes bfcl_stage3's single-call helpers read (_transcripts, _call_str_any)."""

    root: Path
    is_multicall: bool = False

    def nbest_cache_path(self, utt_id: str) -> Path:
        return self.root / f"{safe_id(utt_id)}.json"


# --------------------------------------------------------------------------- items from raw files


@dataclass(frozen=True)
class Item:
    category: str
    uid: str
    record: Mapping[str, Any]     # from the BFCL source + possible answer; only the scorer reads gold
    gold_free: Mapping[str, Any]  # what every SHARP function before scoring receives
    one_best: str                 # the rank-0 candidate (DEVIATIONS)
    nbest: tuple[str, ...]        # the 5-best texts, rank order 0-4


def source_text(item: Mapping[str, Any]) -> tuple[str, bool]:
    """(final user message, rule (a): exactly one message and it is the user's)."""
    messages = [m for turn in item["question"] for m in turn]
    users = [m for m in messages if m.get("role") == "user"]
    return (users[-1]["content"] if users else ""), (len(messages) == 1 and len(users) == 1)


def build_record(source: Mapping[str, Any], answer: Mapping[str, Any] | None, category: str) -> dict[str, Any]:
    uid = safe_id(str(source["id"]))
    return {"id": uid, "query": source_text(source)[0], "functions": source.get("function") or [],
            "expected_tool_call": (answer or {}).get("ground_truth") or [], "path": f"wav/{category}/{uid}.wav"}


def sample_ids(eligible: Sequence[str], category: str) -> list[str]:
    """PREREG sec. 1: simple = every eligible id (sorted); multiple/irrelevance = first 500 of the
    sorted eligible ids shuffled by default_rng(seed).permutation."""
    pool = sorted(eligible)
    if category not in SAMPLE_SEED:
        return pool
    order = np.random.default_rng(SAMPLE_SEED[category]).permutation(len(pool))
    return [pool[i] for i in order[: EXPECTED_N[category]]]


def read_nbest(path: Path, uid: str) -> tuple[tuple[str, ...], str, list[str]]:
    """(texts in file order, file sha256, problems) of one SHARP N-best file."""
    if not path.is_file():
        return (), "", ["missing"]
    raw = path.read_bytes()
    doc = json.loads(raw.decode("utf-8"))
    cands = doc.get("candidates") or []
    problems = [name for name, bad in (
        ("utt_id", doc.get("utt_id") != uid),
        ("ranks", [c.get("rank") for c in cands] != list(range(NBEST_SIZE))),
        ("text", not all(isinstance(c.get("text"), str) for c in cands)),
    ) if bad]
    return tuple(c.get("text") for c in cands), sha256_bytes(raw), problems


def audit_records(led: Ledger, category: str, ids: list[str], manifest: list[dict[str, Any]],
                  committed: list[dict[str, Any]], built: dict[str, dict[str, Any]],
                  source: Mapping[str, Any], has_answers: bool, eligible: list[str]) -> None:
    tag = f"records.{category}"
    led.check(f"{tag}.count", len(ids) == len(set(ids)) == len(committed) == EXPECTED_N[category],
              manifest=len(ids), records=len(committed), expected=EXPECTED_N[category])
    led.check(f"{tag}.sorted_by_id_and_ids_equal_manifest", [r.get("id") for r in committed] == sorted(ids))
    led.check(f"{tag}.manifest_is_prereg_sample", sample_ids(eligible, category) == ids)
    missing = [u for u in ids if u not in source]
    led.check(f"{tag}.ids_in_bfcl_source", not missing, missing=missing[:5])
    not_single = [u for u in built if not source_text(source[u])[1]]
    led.check(f"{tag}.rule_a_one_user_message", not not_single, violations=not_single[:5])
    rows = {m["id"]: m for m in manifest}
    bad_text = [u for u in built if rows[u].get("text") != built[u]["query"] or rows[u].get("category") != category]
    led.check(f"{tag}.manifest_text_equals_source", not bad_text, differs=bad_text[:5])
    differs = [r.get("id") for r in committed if built.get(r.get("id")) != r]
    led.check(f"{tag}.records_equal_bfcl_source_and_possible_answer", not differs, differs=differs[:5])
    if category in SINGLE_CALL:
        bad = [u for u, r in built.items() if len(r["expected_tool_call"]) != 1]
        led.check(f"{tag}.rule_e_one_gold_call", not bad, violations=bad[:5])
    else:
        led.check(f"{tag}.no_gold", not has_answers and not any(r["expected_tool_call"] for r in built.values()))
    if category in BARE_SIGNATURE:
        bad = [u for u, r in built.items() if len(r["functions"]) != 1]
        led.check(f"{tag}.one_offered_function", not bad, violations=bad[:5])


def load_category(led: Ledger, data: Path, results: Path, category: str) -> tuple[list[Item], list[str]]:
    """Items of one category in manifest order, plus their N-best digest lines."""
    v3 = data / "data" / "v3"
    source = {r["id"]: r for r in led.jsonl(v3 / f"BFCL_v3_live_{category}.json")}
    answers_path = v3 / "possible_answer" / f"BFCL_v3_live_{category}.json"
    answers = {r["id"]: r for r in led.jsonl(answers_path)} if answers_path.is_file() else {}
    manifest = led.jsonl(results / f"manifest_{category}.jsonl")
    ids = [safe_id(m["id"]) for m in manifest]
    built = {u: build_record(source[u], answers.get(u), category) for u in ids if u in source}
    audit_records(led, category, ids, manifest, led.json(results / f"records_{category}.json"), built,
                  source, bool(answers), led.json(results / f"eligible_{category}.json"))
    items, digest_lines, bad = [], [], []
    for uid in (u for u in ids if u in built):
        texts, sha, problems = read_nbest(data / "nbest" / category / f"{uid}.json", uid)
        if problems:
            bad.append(f"{uid}:{','.join(problems)}")
            continue
        digest_lines.append(f"{uid} {sha}")
        record = built[uid]
        gold_free = clone({k: v for k, v in record.items() if k not in GOLD_FIELDS})
        items.append(Item(category, uid, record, gold_free, texts[0], texts))
    led.check(f"nbest.{category}.five_candidates_ranks_0_4", not bad, n=len(ids), bad=len(bad), examples=bad[:5])
    return items, digest_lines


# --------------------------------------------------------------------------- prompts and runs


def pass1_prompts(vab: ModuleType, items: Sequence[Item]) -> dict[tuple[str, str], str]:
    """PREREG sec. 4: A = build_bfcl_prompt(gold-free record, 1-best); ORACLE = same, source text."""
    prompts: dict[tuple[str, str], str] = {}
    for it in items:
        if set(GOLD_FIELDS) & set(it.gold_free):
            raise RuntimeError(f"{it.uid}: a gold field reached a prompt builder")
        prompts[(it.uid, "A")] = vab.build_bfcl_prompt(clone(it.gold_free), it.one_best)
        prompts[(it.uid, "ORACLE")] = vab.build_bfcl_prompt(clone(it.gold_free), it.record["query"])
    return prompts


def audit_prompt_file(led: Ledger, tag: str, rows: Sequence[Mapping[str, Any]],
                      mine: Mapping[tuple[str, str], str], category_of: Mapping[str, str]) -> None:
    """The file's (uid, condition) cells equal the rebuilt prompts byte for byte, one row per prompt."""
    cells: dict[tuple[str, str], Mapping[str, Any]] = {}
    bad_hash, bad_fixed, bad_label, repeated = [], [], [], []
    for row in rows:
        if prompt_key(row["prompt"]) != row["prompt_hash"]:
            bad_hash.append(row["prompt_hash"])
        if row.get("candidate_ids") != CANDIDATE_IDS or row.get("requery_eligible") is not False:
            bad_fixed.append(row["prompt_hash"])
        for label in row["cells"]:
            parts = label.split("|")
            if len(parts) != 3 or parts[0] != "SBL" or category_of.get(row["uid"]) != parts[1]:
                bad_label.append(label)
            key = (row["uid"], parts[-1])
            if key in cells:
                repeated.append(key)
            cells[key] = row
    missing, extra = sorted(set(mine) - set(cells)), sorted(set(cells) - set(mine))
    differ = sorted(k for k in set(mine) & set(cells) if cells[k]["prompt"] != mine[k])
    expected_rows = Counter(uid for uid, prompt in {(k[0], p) for k, p in mine.items()})
    led.check(f"{tag}.prompt_hash_is_sha256_16", not bad_hash, bad=bad_hash[:5])
    led.check(f"{tag}.placeholder_fields", not bad_fixed, bad=bad_fixed[:5])
    led.check(f"{tag}.cell_labels", not bad_label and not repeated, bad=bad_label[:5], repeated=repeated[:5])
    led.check(f"{tag}.rebuilt_prompts_equal", not missing and not extra and not differ, cells=len(mine),
              missing=missing[:5], extra=extra[:5], differ=differ[:5])
    led.check(f"{tag}.one_row_per_distinct_prompt", Counter(r["uid"] for r in rows) == expected_rows)


@dataclass(frozen=True)
class Run:
    t2: Mapping[str, Mapping[str, Any]]
    env: Mapping[str, Any]


def row_ok(row: Mapping[str, Any]) -> bool:
    ints = all(isinstance(row.get(k), int) and not isinstance(row.get(k), bool) and row[k] >= 0
               for k in ("n_prompt_tok", "n_gen_tok"))
    return (isinstance(row.get("output"), str) and ints and isinstance(row.get("hit_cap"), bool)
            and isinstance(row.get("sec"), (int, float)) and not isinstance(row.get("sec"), bool))


def load_run(led: Ledger, run_dir: Path, arm: str, prompts_path: Path,
             prompt_rows: Sequence[Mapping[str, Any]], model_id: str, tag: str) -> Run:
    """One pass of one backbone (T2.jsonl by prompt_hash, environment.json), audited."""
    rows = led.jsonl(run_dir / "T2.jsonl")
    t2: dict[str, Mapping[str, Any]] = {}
    repeated: list[str] = []
    for row in rows:
        if row["prompt_hash"] in t2:
            repeated.append(row["prompt_hash"])
        else:
            t2[row["prompt_hash"]] = row
    expected = {r["prompt_hash"] for r in prompt_rows}
    env = led.json(run_dir / "environment.json")
    led.check(f"{tag}.t2_one_row_per_prompt_hash", not repeated, repeated=repeated[:5])
    led.check(f"{tag}.t2_coverage_equals_prompt_hashes", set(t2) == expected,
              missing=sorted(expected - set(t2))[:5], extra=sorted(set(t2) - expected)[:5])
    led.check(f"{tag}.env_cl_prompts_sha256_equals_prompt_file",
              env.get("cl_prompts_sha256") == led.sha(prompts_path), prompts_file=prompts_path.name)
    led.check(f"{tag}.env_arm_and_stage", env.get("arm") == arm and env.get("stage") == "cl")
    led.check(f"{tag}.t2_model_id", all(r.get("model_id") == model_id for r in rows), model_id=model_id)
    led.check(f"{tag}.t2_row_types", all(row_ok(r) for r in rows))
    t2r = run_dir / "T2R.jsonl"
    led.check(f"{tag}.t2r_empty_no_requery", t2r.is_file() and not t2r.read_bytes().strip())
    eq_path = run_dir / f"equivalence_{arm}_cl_cuda.json"
    eq = led.json(eq_path) if eq_path.is_file() else {}
    outs = eq.get("outputs") or []
    led.check(f"{tag}.gate3_equivalence_pass", eq.get("pass") is True and eq.get("model_id") == model_id
              and eq.get("n") == eq.get("n_equal") == len(outs) > 0)
    led.check(f"{tag}.gate3_outputs_equal_t2",
              bool(outs) and all(o.get("uid") in t2 and t2[o["uid"]]["output"] == o.get("output") for o in outs))
    return Run(t2, env)


def output_of(run: Run, key: str, uid: str, condition: str) -> str:
    if key not in run.t2:
        raise RuntimeError(f"{uid} {condition}: prompt {key} has no generation")
    return run.t2[key]["output"]


def audit_gate_report(led: Ledger, tag: str, path: Path, arm: str, stage: str, prompts_path: Path) -> None:
    doc = led.json(path) if path.is_file() else {}
    led.check(f"{tag}.gate2_report_pass", doc.get("pass") is True and doc.get("arm") == arm
              and doc.get("stage") == stage and doc.get("prompts_sha256") == led.sha(prompts_path))


# --------------------------------------------------------------------------- SHARP's gate and B prompt


@dataclass(frozen=True)
class Gate:
    escalate: bool
    reasons: tuple[str, ...]
    b_prompt: str | None


def frozen_knobs(frozen_doc: Mapping[str, Any], category: str, arm: str) -> dict[str, bool]:
    config = frozen_doc["frozen"][TASK[category]][arm]["config"]
    if set(config) - set(KNOBS) or not all(isinstance(v, bool) for v in config.values()):
        raise RuntimeError(f"frozen config {TASK[category]}/{arm} has unknown or non-boolean knobs: {config}")
    return {k: bool(config.get(k, False)) for k in KNOBS}


def offered_call(gold_free: Mapping[str, Any]) -> dict[str, Any]:
    """DEVIATIONS (live_simple B prompt): the gold-free record plus a synthetic call naming its single
    OFFERED function with no arguments, so SHARP renders its bare signature. Never from the gold."""
    functions = gold_free.get("functions") or []
    if len(functions) != 1:
        raise ValueError(f"{gold_free.get('id')}: {len(functions)} offered functions; need exactly one")
    return {**clone(gold_free), "expected_tool_call": [{functions[0]["name"]: {}}]}


def run_gate(vab: ModuleType, st3: ModuleType, item: Item, a_raw: str, knobs: Mapping[str, bool],
             track: NbestDir) -> Gate:
    """PREREG sec. 4: should_escalate(parse(A), gold-free record, 5-best, fuzzy=True, decline_aware);
    if it escalates, build_escalation_prompt(record shown, 5-best, A's call, decline_option)."""
    texts = list(item.nbest)
    decision = vab.should_escalate(vab.parse_tool_call(a_raw), clone(item.gold_free), texts,
                                   fuzzy=True, decline_aware=knobs["decline_aware"])
    if not decision["escalate"]:
        return Gate(False, tuple(decision["reasons"]), None)
    shown = offered_call(item.gold_free) if item.category in BARE_SIGNATURE else clone(item.gold_free)
    prompt = vab.build_escalation_prompt(shown, texts, st3._call_str_any(track, a_raw),
                                         decline_option=knobs["decline_option"])
    return Gate(True, tuple(decision["reasons"]), prompt)


# --------------------------------------------------------------------------- context and one arm


@dataclass(frozen=True)
class Context:
    vab: ModuleType
    vo: ModuleType
    st3: ModuleType
    led: Ledger
    results: Path
    data: Path
    items: tuple[Item, ...]
    frozen_doc: Mapping[str, Any]
    frozen_path: Path
    models: Mapping[str, str]
    pass1_path: Path
    pass1_rows: tuple[Mapping[str, Any], ...]
    pass1_keys: Mapping[tuple[str, str], str]
    nbest_digest: str
    tracks: Mapping[str, NbestDir]


@dataclass(frozen=True)
class ArmResult:
    rows: list[dict[str, Any]]
    outputs: dict[tuple[str, str], str]
    runs: dict[str, Run]
    self_check: dict[str, Any]


def audit_decisions(ctx: Context, arm: str, knobs: Mapping[str, Mapping[str, bool]],
                    gates: Mapping[str, Gate], run1_path: Path) -> None:
    led, tag = ctx.led, f"{arm}.decisions"
    report = led.json(ctx.results / "prompts" / "pass2" / f"decisions_{arm}.json")
    entries = report.get("items", [])
    by_id = {d.get("id"): d for d in entries}
    led.check(f"{tag}.items_equal_manifest", report.get("arm") == arm and len(entries) == len(by_id)
              and set(by_id) == {it.uid for it in ctx.items})
    fields = ("category", "escalate", "reasons", "a_prompt_hash", "b_prompt_hash")
    disagree: dict[str, list[str]] = {f: [] for f in fields}
    for it in ctx.items:
        d, g = by_id.get(it.uid, {}), gates[it.uid]
        mine = {"category": it.category, "escalate": g.escalate, "reasons": list(g.reasons),
                "a_prompt_hash": ctx.pass1_keys[(it.uid, "A")],
                "b_prompt_hash": prompt_key(g.b_prompt) if g.escalate else None}
        for f in fields:
            if d.get(f) != mine[f] or (f == "escalate" and not isinstance(d.get(f), bool)):
                disagree[f].append(it.uid)
    for f in fields:
        led.check(f"{tag}.{f}_agree", not disagree[f], n=len(ctx.items), disagree=len(disagree[f]),
                  examples=disagree[f][:5])
    counts = {c: {"items": sum(it.category == c for it in ctx.items),
                  "escalated": sum(it.category == c and gates[it.uid].escalate for it in ctx.items)}
              for c in CATEGORIES}
    inputs = report.get("inputs", {})
    led.check(f"{tag}.counts_agree", report.get("counts") == counts)
    led.check(f"{tag}.configs_agree", inputs.get("configs") == {c: {"task": TASK[c], **knobs[c]} for c in CATEGORIES})
    led.check(f"{tag}.built_from_current_records", inputs.get("records")
              == {f"records_{c}.json": led.sha(ctx.results / f"records_{c}.json") for c in CATEGORIES})
    led.check(f"{tag}.built_from_current_pass1_prompts",
              (inputs.get("pass1_prompts") or {}).get("sha256") == led.sha(ctx.pass1_path))
    out1 = inputs.get("pass1_outputs") or {}
    led.check(f"{tag}.built_from_current_pass1_outputs", out1.get("sha256") == led.sha(run1_path)
              and Path(out1.get("file", "")).resolve() == run1_path.resolve())
    led.check(f"{tag}.built_from_current_frozen_config",
              (inputs.get("frozen_config") or {}).get("sha256") == led.sha(ctx.frozen_path))
    led.check(f"{tag}.built_from_current_nbest", inputs.get("nbest_sha256") == ctx.nbest_digest)


def score_output(vab: ModuleType, vo: ModuleType, st3: ModuleType, item: Item, raw: str) -> tuple[bool, bool, bool]:
    """(metric hit, no call, parse equals bfcl_stage3._model_output) of one final output, scored the
    way bfcl_stage3.compute scores it: simple/multiple bfcl_ast_check; irrelevance bfcl_emits_call."""
    parse = vab.parse_tool_call(raw)
    parsed = [{parse["name"]: parse["args"]}] if parse else None
    same = parsed == st3._model_output(raw)
    functions = copy.deepcopy(item.record["functions"])
    if item.category == "irrelevance":
        hit = bool(vo.bfcl_emits_call(parsed, functions))
    else:
        hit = bool(vo.bfcl_ast_check(parsed, functions, copy.deepcopy(item.record["expected_tool_call"])))
    return hit, parse is None, same


def finalize(ctx: Context, arm: str, knobs: Mapping[str, Mapping[str, bool]], runs: Mapping[str, Run],
             gates: Mapping[str, Gate]) -> tuple[list[dict[str, Any]], dict[tuple[str, str], str], dict[str, Any]]:
    """Final call per condition (PREREG sec. 4: SHARP = B when the gate escalated and, with the M1
    guard on, B passes vab.m1_accept; else A), scored; plus self-checks against SHARP's wiring."""
    vab, vo, st3 = ctx.vab, ctx.vo, ctx.st3
    rows, outputs, agree = [], {}, Counter()
    for it in ctx.items:
        k, g = knobs[it.category], gates[it.uid]
        hashes = {"A": ctx.pass1_keys[(it.uid, "A")], "ORACLE": ctx.pass1_keys[(it.uid, "ORACLE")],
                  "B": prompt_key(g.b_prompt) if g.escalate else None}
        a_raw = output_of(runs["pass1"], hashes["A"], it.uid, "A")
        b_raw = output_of(runs["pass2"], hashes["B"], it.uid, "B") if g.escalate else None
        guard = (bool(vab.m1_accept(vab.parse_tool_call(b_raw), clone(it.gold_free)))
                 if g.escalate and k["m1_guard"] else None)
        use_b = g.escalate and guard is not False
        final = {"A": a_raw, "SHARP": b_raw if use_b else a_raw,
                 "ORACLE": output_of(runs["pass1"], hashes["ORACLE"], it.uid, "ORACLE")}
        wired = st3._effective_b(ctx.tracks[it.category], it.uid, clone(it.gold_free), {it.uid: a_raw},
                                 {it.uid: b_raw} if g.escalate else {}, decline_aware=k["decline_aware"],
                                 m1_guard=k["m1_guard"])
        agree["effective_b"] += wired == final["SHARP"]
        with_gold = vab.should_escalate(vab.parse_tool_call(a_raw), clone(it.record), list(it.nbest),
                                        fuzzy=True, decline_aware=k["decline_aware"])
        agree["gate_gold_invariant"] += (with_gold["escalate"] == g.escalate and tuple(with_gold["reasons"]) == g.reasons)
        scored = {c: score_output(vab, vo, st3, it, final[c]) for c in CONDITIONS}
        agree["model_output"] += sum(s[2] for s in scored.values())
        outputs.update({(it.uid, c): final[c] for c in CONDITIONS})
        rows.append({"arm": arm, "id": it.uid, "category": it.category,
                     "prompt_hashes": {"A": [hashes["A"]], "SHARP": [hashes["A"]] + ([hashes["B"]] if g.escalate else []),
                                       "ORACLE": [hashes["ORACLE"]]},
                     "escalated": g.escalate, "reasons": list(g.reasons), "guard_accepts": guard,
                     "sharp_source": "B" if use_b else "A",
                     "hit": {c: scored[c][0] for c in CONDITIONS}, "no_call": {c: scored[c][1] for c in CONDITIONS}})
    n = len(ctx.items)
    check = {"items": n, "effective_b_agree": agree["effective_b"], "gate_gold_invariant": agree["gate_gold_invariant"],
             "model_output_agree": agree["model_output"], "model_output_n": n * len(CONDITIONS)}
    return rows, outputs, {**check, "pass": agree["effective_b"] == n and agree["gate_gold_invariant"] == n
                           and agree["model_output"] == n * len(CONDITIONS)}


def process_arm(ctx: Context, arm: str) -> ArmResult:
    led = ctx.led
    knobs = {c: frozen_knobs(ctx.frozen_doc, c, arm) for c in CATEGORIES}
    run_dirs = {p: ctx.data / "gen" / p / arm for p in PASSES}
    prompts2 = ctx.results / "prompts" / "pass2" / f"prompts_{arm}.jsonl"
    audit_gate_report(led, f"{arm}.pass1", ctx.results / "prompts" / "pass1" / f"gate_prompts_{arm}.json",
                      arm, "pass1", ctx.pass1_path)
    run1 = load_run(led, run_dirs["pass1"], arm, ctx.pass1_path, ctx.pass1_rows, ctx.models[arm], f"{arm}.pass1")
    gates = {it.uid: run_gate(ctx.vab, ctx.st3, it, output_of(run1, ctx.pass1_keys[(it.uid, "A")], it.uid, "A"),
                              knobs[it.category], ctx.tracks[it.category]) for it in ctx.items}
    rows2 = led.jsonl(prompts2)
    audit_prompt_file(led, f"{arm}.pass2_prompts", rows2,
                      {(u, "B"): g.b_prompt for u, g in gates.items() if g.escalate},
                      {it.uid: it.category for it in ctx.items})
    audit_gate_report(led, f"{arm}.pass2", ctx.results / "prompts" / "pass2" / f"gate_prompts_{arm}.json",
                      arm, "pass2", prompts2)
    audit_decisions(ctx, arm, knobs, gates, run_dirs["pass1"] / "T2.jsonl")
    run2 = load_run(led, run_dirs["pass2"], arm, prompts2, rows2, ctx.models[arm], f"{arm}.pass2")
    runs = {"pass1": run1, "pass2": run2}
    rows, outputs, check = finalize(ctx, arm, knobs, runs, gates)
    return ArmResult(rows, outputs, runs, check)


# --------------------------------------------------------------------------- statistics (own code)


def exact_percentile(sorted_sums: Sequence[int], n: int, q: Fraction) -> float:
    """Type-7 (linear) percentile of the means sorted_sums / n, computed on rationals."""
    h = (len(sorted_sums) - 1) * q
    lo = math.floor(h)
    hi = min(lo + 1, len(sorted_sums) - 1)
    return float(Fraction(sorted_sums[lo], n) + (h - lo) * Fraction(sorted_sums[hi] - sorted_sums[lo], n))


class Bootstrap:
    """PREREG sec. 6 paired bootstrap. Draw d resamples the n items (in sorted-id order) at the positions
    default_rng(0).integers(0, n, size=(2000, n))[d], one matrix per n shared by every statistic on those
    items; the CI is the 2.5/97.5 type-7 percentile of the 2,000 resampled means. Means come from
    per-draw multiplicity counts (integer sums); numpy.percentile is only a self-check."""

    def __init__(self) -> None:
        self._mats: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self.max_numpy_diff = 0.0
        self.calls = 0

    def _matrices(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        if n not in self._mats:
            idx = np.random.default_rng(BOOT_SEED).integers(0, n, size=(BOOT_DRAWS, n))
            mult = np.zeros((BOOT_DRAWS, n), dtype=np.int64)
            np.add.at(mult, (np.repeat(np.arange(BOOT_DRAWS), n), idx.ravel()), 1)
            if not (mult.sum(axis=1) == n).all():
                raise RuntimeError("bootstrap multiplicities do not sum to n")
            self._mats[n] = (idx, mult)
        return self._mats[n]

    def ci(self, values: Sequence[int]) -> list[float]:
        v = np.asarray(values, dtype=np.int64)
        idx, mult = self._matrices(len(v))
        sums = sorted(int(s) for s in mult @ v)
        ci = [exact_percentile(sums, len(v), q) for q in CI_Q]
        ref = np.percentile(v.astype(np.float64)[idx].mean(axis=1), [2.5, 97.5])
        self.max_numpy_diff = max(self.max_numpy_diff, *(abs(a - float(b)) for a, b in zip(ci, ref, strict=True)))
        self.calls += 1
        return ci


def mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided McNemar: min(1, 2 * P[Binom(b + c, 1/2) <= min(b, c)]); 1 without discordance."""
    d = b + c
    if d == 0:
        return 1.0
    tail = sum(math.comb(d, k) for k in range(min(b, c) + 1))
    return float(min(Fraction(1), Fraction(2 * tail, 2 ** d)))


def holm(p_values: Mapping[str, float], alpha: float) -> dict[str, dict[str, Any]]:
    """Holm step-down: adjusted p = running max of (m - j) * p_(j), capped at 1; a hypothesis is
    rejected while every smaller p_(j) <= alpha / (m - j)."""
    order = sorted(p_values, key=lambda arm: (p_values[arm], ARMS.index(arm)))
    m, running, rejecting, out = len(order), 0.0, True, {}
    for j, arm in enumerate(order):
        running = max(running, min(1.0, (m - j) * p_values[arm]))
        rejecting = rejecting and p_values[arm] <= alpha / (m - j)
        out[arm] = {"p_holm": running, "holm_reject": rejecting}
    return out


def rate_block(hits: Sequence[bool], boot: Bootstrap) -> dict[str, Any]:
    n, s = len(hits), sum(bool(h) for h in hits)
    return {"n": n, "successes": s, "rate": s / n, "ci": boot.ci([int(h) for h in hits])}


def diff_block(first: Sequence[bool], second: Sequence[bool], boot: Bootstrap) -> dict[str, Any]:
    delta = [int(a) - int(b) for a, b in zip(first, second, strict=True)]
    lo, hi = boot.ci(delta)
    return {"n": len(delta), "diff": sum(delta) / len(delta), "ci": [lo, hi], "ci_excludes_zero": lo > 0 or hi < 0}


def paired_block(first: Sequence[bool], second: Sequence[bool], boot: Bootstrap) -> dict[str, Any]:
    """first - second; b = #(first and not second), c = #(second and not first)."""
    b = sum(1 for x, y in zip(first, second, strict=True) if x and not y)
    c = sum(1 for x, y in zip(first, second, strict=True) if y and not x)
    return {**diff_block(first, second, boot), "b": b, "c": c, "p_mcnemar": mcnemar_p(b, c)}


# --------------------------------------------------------------------------- result blocks


def sharp_dev(frozen_doc: Mapping[str, Any], task: str, arm: str) -> dict[str, Any]:
    config = frozen_doc["frozen"][task][arm]["config"]
    entries = [e for e in frozen_doc["dev_grid"][task][arm] if e["config"] == config]
    if len(entries) != 1:
        raise RuntimeError(f"dev_grid {task}/{arm}: {len(entries)} entries for {config}")
    e = entries[0]
    return {"task": task, "n": e["n"], "escalation_rate": e["escalation_rate"], "A": e["A"], "B": e["B"]}


def cost_block(rows: Sequence[Mapping[str, Any]], runs: Mapping[str, Run], condition: str) -> dict[str, Any]:
    """Generations a condition consumes (A, ORACLE: one; SHARP: A, plus B when escalated)."""
    gens = [runs[PASSES[min(i, 1)]].t2[key] for r in rows for i, key in enumerate(r["prompt_hashes"][condition])]
    return {"calls": len(gens), "calls_per_item": len(gens) / len(rows),
            "prompt_tokens": sum(int(g["n_prompt_tok"]) for g in gens),
            "completion_tokens": sum(int(g["n_gen_tok"]) for g in gens)}


def run_block(run: Run) -> dict[str, Any]:
    rows = list(run.t2.values())
    secs = [float(r["sec"]) for r in rows]
    return {"device": (run.env.get("preflight") or {}).get("gpu_name") or run.env.get("device"),
            "generations": len(rows), "prompt_tokens": sum(int(r["n_prompt_tok"]) for r in rows),
            "completion_tokens": sum(int(r["n_gen_tok"]) for r in rows),
            "hit_cap": sum(1 for r in rows if r.get("hit_cap") is True),
            "wall_clock_sec_per_generation": {"n": len(secs), "mean": math.fsum(secs) / len(secs) if secs else None,
                                              "median": statistics.median(secs) if secs else None}}


def category_block(category: str, rows: Sequence[Mapping[str, Any]], knobs: Mapping[str, bool],
                   frozen_doc: Mapping[str, Any], arm: str, runs: Mapping[str, Run], boot: Bootstrap) -> dict[str, Any]:
    rows = sorted(rows, key=lambda r: r["id"])  # records order (sorted id): fixes the bootstrap positions
    n = len(rows)
    hits = {c: [r["hit"][c] for r in rows] for c in CONDITIONS}
    right = {c: [(not h) if category == "irrelevance" else h for h in hits[c]] for c in CONDITIONS}
    escalated = [r["escalated"] for r in rows]
    n_esc = sum(escalated)
    diagnostics = {
        "escalation": count_block(n_esc, n),
        "sharp_dev": sharp_dev(frozen_doc, TASK[category], arm),
        "guard_rejections": (count_block(sum(r["guard_accepts"] is False for r in rows), n_esc)
                             if knobs["m1_guard"] else None),
        "repairs": sum(1 for a, s in zip(right["A"], right["SHARP"], strict=True) if not a and s),
        "harms": sum(1 for a, s in zip(right["A"], right["SHARP"], strict=True) if a and not s),
        "a_right_at_risk": count_block(sum(1 for e, a in zip(escalated, right["A"], strict=True) if e and a), n_esc),
        "escalation_reasons": {kind: sum(1 for r in rows if r["escalated"]
                                         and any(x.startswith(f"{kind}:") for x in r["reasons"]))
                               for kind in REASON_KINDS},
        **({"sharp_dev_bfcl_simple": sharp_dev(frozen_doc, "bfcl_simple", arm)} if category == "irrelevance" else {}),
    }
    block = {"n": n, "metric": METRIC[category], "config": {"task": TASK[category], **knobs},
             "conditions": {c: rate_block(hits[c], boot) for c in CONDITIONS}, "diagnostics": diagnostics,
             "cost": {c: cost_block(rows, runs, c) for c in CONDITIONS}}
    if category == "irrelevance":
        return block
    gained = sum(hits["SHARP"]) - sum(hits["A"])
    gap = sum(hits["ORACLE"]) - sum(hits["A"])
    return {**block,
            "no_call": {c: count_block(sum(r["no_call"][c] for r in rows), n) for c in CONDITIONS},
            "asr_gap": {"oracle_minus_a": diff_block(hits["ORACLE"], hits["A"], boot),
                        "sharp_minus_a_items": gained, "oracle_minus_a_items": gap,
                        "recovered_share": gained / gap if gap > 0 else None}}


def hypotheses(results: Mapping[str, ArmResult], arms: Sequence[str], boot: Bootstrap) -> dict[str, Any]:
    out = {}
    for name, category in HYPOTHESES.items():
        by_arm = {}
        for arm in arms:
            rows = sorted((r for r in results[arm].rows if r["category"] == category), key=lambda r: r["id"])
            by_arm[arm] = {**paired_block([r["hit"]["SHARP"] for r in rows], [r["hit"]["A"] for r in rows], boot),
                           "prediction": PREDICTIONS[name][arm]}
        extra: dict[str, Any] = {}
        if name == HOLM_FAMILY:
            adjusted = holm({a: by_arm[a]["p_mcnemar"] for a in arms}, HOLM_ALPHA)
            by_arm = {a: {**by_arm[a], **adjusted[a]} for a in arms}
            extra = {"holm_family_arms": list(arms), "holm_family_complete": tuple(arms) == ARMS}
        out[name] = {"category": category, "metric": METRIC[category], "comparison": "SHARP - A",
                     "in_holm_family": name == HOLM_FAMILY, "by_arm": by_arm, **extra}
    return out


def scipy_mcnemar_check(hyp: Mapping[str, Any]) -> dict[str, Any]:
    """Self-check: our exact McNemar against scipy.stats.binomtest (two-sided, p = 1/2)."""
    try:
        from scipy.stats import binomtest
    except ImportError:
        return {"pass": None, "note": "scipy unavailable"}
    diffs = []
    for block in hyp.values():
        for r in block["by_arm"].values():
            if r["b"] + r["c"]:
                scipy_p = float(binomtest(min(r["b"], r["c"]), r["b"] + r["c"], 0.5).pvalue)
                diffs.append(abs(r["p_mcnemar"] - scipy_p))
    worst = max(diffs, default=0.0)
    return {"pass": bool(worst <= 1e-12), "max_abs_diff": worst, "n": len(diffs)}


# --------------------------------------------------------------------------- phase-2 comparison


def leaves(obj: Any, path: tuple = ()) -> Iterator[tuple[tuple, Any]]:
    if isinstance(obj, dict) and obj:
        for key, value in obj.items():
            yield from leaves(value, path + (key,))
    elif isinstance(obj, list) and obj:
        for i, value in enumerate(obj):
            yield from leaves(value, path + (i,))
    else:
        yield path, obj


def fmt_path(path: tuple) -> str:
    out = ""
    for p in path:
        out += f"[{p}]" if isinstance(p, int) else ("." if out else "") + str(p)
    return out


def verdict(mine: Any, theirs: Any) -> str:
    if isinstance(mine, bool) or isinstance(theirs, bool):
        return "MATCH" if isinstance(mine, bool) and isinstance(theirs, bool) and mine == theirs else "MISMATCH"
    if isinstance(mine, (int, float)) and isinstance(theirs, (int, float)):
        if mine == theirs:
            return "MATCH"
        return "MATCH(tol)" if abs(mine - theirs) <= FLOAT_TOL else "MISMATCH"
    return "MATCH" if mine == theirs else "MISMATCH"


def cell(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False).replace("|", "\\|")


def compare_finals(results_dir: Path, arm: str, result: ArmResult) -> list[str]:
    path = results_dir / "final" / f"final_{arm}.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    table = {(r["id"], r["condition"]): r for r in rows}
    mine = {r["id"]: r for r in result.rows}
    lines = [f"| final_{arm}.jsonl rows | {cell(3 * len(mine))} | {cell(len(rows))} | "
             f"{'MATCH' if len(rows) == len(table) == 3 * len(mine) else 'MISMATCH'} |"]
    for cond in CONDITIONS:
        checks = {"output": lambda u, t, c=cond: t["output"] == result.outputs[(u, c)],
                  "prompt_hashes": lambda u, t, c=cond: t["prompt_hashes"] == mine[u]["prompt_hashes"][c]}
        if cond == "SHARP":
            checks.update({"escalated": lambda u, t: t.get("escalated") is mine[u]["escalated"],
                           "b_present": lambda u, t: t.get("b_present") is mine[u]["escalated"],
                           "guard_accepts": lambda u, t: t.get("guard_accepts") == mine[u]["guard_accepts"]
                           and type(t.get("guard_accepts")) is type(mine[u]["guard_accepts"])})
        for field, same in checks.items():
            equal = sum(1 for u in mine if (u, cond) in table and same(u, table[(u, cond)]))
            lines.append(f"| final_{arm}.{cond}.{field} (items equal) | {cell(len(mine))} | {cell(equal)} | "
                         f"{'MATCH' if equal == len(mine) else 'MISMATCH'} |")
    return lines


def compare(mine: Mapping[str, Any], theirs: Mapping[str, Any], led: Ledger, results_dir: Path,
            arm_results: Mapping[str, ArmResult]) -> tuple[list[str], Counter]:
    mine_leaves = dict(leaves(mine))
    tally: Counter = Counter()
    lines = ["| path | yours | JSON | verdict |", "|---|---|---|---|"]
    compared = set()
    for section in ("data", "hypotheses", "arms", "deviations"):
        for path, value in leaves(theirs.get(section, {}), (section,)):
            if path[-1] == "note" or path[:2] == ("data", "no_call"):
                continue
            compared.add(path)
            if path not in mine_leaves:
                v = "MISSING_IN_MINE"
                lines.append(f"| {fmt_path(path)} | - | {cell(value)} | {v} |")
            else:
                v = verdict(mine_leaves[path], value)
                lines.append(f"| {fmt_path(path)} | {cell(mine_leaves[path])} | {cell(value)} | {v} |")
            tally[v] += 1
    lines += ["", "## Inputs the scorer read, hashed now", "", "| path | now | JSON | verdict |", "|---|---|---|---|"]
    for p, sha in sorted((theirs.get("provenance") or {}).get("inputs_sha256", {}).items()):
        now = sha256_bytes(Path(p).read_bytes()) if Path(p).is_file() else None
        v = "MATCH" if now == sha else "MISMATCH"
        tally[v] += 1
        read = "read by recompute" if str(Path(p).resolve()) in led.files else "not read by recompute"
        lines.append(f"| provenance.inputs_sha256[{p}] ({read}) | {cell(now)} | {cell(sha)} | {v} |")
    lines += ["", "## Final calls: results/final/final_<arm>.jsonl vs recompute", "",
              "| field | yours | final file | verdict |", "|---|---|---|---|"]
    for arm, result in arm_results.items():
        for line in compare_finals(results_dir, arm, result):
            tally[line.rsplit("|", 2)[-2].strip()] += 1
            lines.append(line)
    only = [fmt_path(p) for p in mine_leaves if p and p[0] in ("data", "hypotheses", "arms", "deviations")
            and p not in compared]
    lines += ["", "## Leaves only in recompute.json (no counterpart in the scorer JSON)", ""] + [f"- {p}" for p in only]
    return lines, tally


# --------------------------------------------------------------------------- main


def build(args: argparse.Namespace, arms: tuple[str, ...]) -> tuple[dict[str, Any], Context, dict[str, ArmResult]]:
    vab, vo, st3 = load_sharp(args.sharp_root)
    led = Ledger()
    sharp = args.sharp_root.resolve()
    frozen_path = sharp / "docs" / "DEV_FROZEN_CONFIG.json"
    frozen_doc = led.json(frozen_path)
    for task, arm in PREREG_TABLE:
        led.check(f"frozen_config.{task}.{arm}.equals_prereg_table",
                  frozen_knobs(frozen_doc, "simple" if task == "bfcl_simple" else "irrelevance", arm)
                  == PREREG_TABLE[(task, arm)])
    items, digest_lines = [], []
    for category in CATEGORIES:
        cat_items, cat_lines = load_category(led, args.data_root, args.results_dir, category)
        items += cat_items
        digest_lines += cat_lines
    pass1_path = args.results_dir / "prompts" / "pass1" / "prompts.jsonl"
    pass1_rows = led.jsonl(pass1_path)
    mine1 = pass1_prompts(vab, items)
    audit_prompt_file(led, "pass1_prompts", pass1_rows, mine1, {it.uid: it.category for it in items})
    ctx = Context(vab, vo, st3, led, args.results_dir, args.data_root, tuple(items), frozen_doc, frozen_path,
                  sharp_models(sharp), pass1_path, tuple(pass1_rows), {k: prompt_key(p) for k, p in mine1.items()},
                  sha256_bytes("\n".join(digest_lines).encode("utf-8")),
                  {c: NbestDir(args.data_root / "nbest" / c) for c in CATEGORIES})
    arm_results: dict[str, ArmResult] = {}
    for arm in arms:
        try:
            arm_results[arm] = process_arm(ctx, arm)
            led.check(f"{arm}.recompute_completed", True)
        except (RuntimeError, KeyError, ValueError) as error:  # inconsistent inputs: record, skip the arm
            led.check(f"{arm}.recompute_completed", False, error=f"{type(error).__name__}: {error}")
    arms = tuple(a for a in arms if a in arm_results)
    boot = Bootstrap()
    arm_blocks = {}
    for arm in arms:
        knobs = {c: frozen_knobs(frozen_doc, c, arm) for c in CATEGORIES}
        res = arm_results[arm]
        arm_blocks[arm] = {"categories": {c: category_block(c, [r for r in res.rows if r["category"] == c], knobs[c],
                                                            frozen_doc, arm, res.runs, boot) for c in CATEGORIES},
                           "runs": {p: run_block(res.runs[p]) for p in PASSES}}
    hyp = hypotheses(arm_results, arms, boot)
    prereg, deviations = EXP / "PREREG_SBL.md", EXP / "DEVIATIONS_SBL.md"
    dev_lines = led.raw(deviations).decode("utf-8").splitlines()
    failed = [name for name, c in led.checks.items() if not c["pass"]]
    self_checks = {"by_arm": {a: arm_results[a].self_check for a in arms},
                   "percentile_exact_vs_numpy": {"pass": boot.max_numpy_diff <= 1e-12,
                                                 "max_abs_diff": boot.max_numpy_diff, "n_cis": boot.calls},
                   "mcnemar_vs_scipy": scipy_mcnemar_check(hyp)}
    out = {
        "schema": SCHEMA,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "arms_computed": list(arms),
        "phase": 2 if arms == ARMS else 1,
        "contract": {"prereg": {"file": prereg.name, "sha256": led.sha(prereg)},
                     "deviations": {"file": deviations.name, "sha256": led.sha(deviations)},
                     "frozen_config": {"file": str(frozen_path), "sha256": led.sha(frozen_path)}},
        "conventions": CONVENTIONS,
        "data": {"arms": list(arms), "categories": list(CATEGORIES), "conditions": list(CONDITIONS),
                 "n": {c: sum(it.category == c for it in items) for c in CATEGORIES}, "metrics": METRIC,
                 "bootstrap": {"draws": BOOT_DRAWS, "seed": BOOT_SEED, "ci_percentiles": [2.5, 97.5]},
                 "holm_family": HOLM_FAMILY, "holm_alpha": HOLM_ALPHA},
        "audits": {"n_checks": len(led.checks), "n_pass": len(led.checks) - len(failed), "failed": failed,
                   "checks": led.checks},
        "self_checks": self_checks,
        "hypotheses": hyp,
        "arms": arm_blocks,
        "deviations": {"file": deviations.name, "sha256": led.sha(deviations),
                       "headings": [line[3:].strip() for line in dev_lines if line.startswith("## ")]},
        "provenance": {"inputs_sha256": dict(sorted(led.files.items())), "nbest_digest": ctx.nbest_digest,
                       "nbest_digest_rule": "sha256 of '<id> <sha256(file)>' lines joined by newline, "
                                            "category then manifest order",
                       "sharp_code_sha256": {rel: sha256_bytes((sharp / rel).read_bytes()) for rel in SHARP_FILES},
                       "script_sha256": sha256_bytes(Path(__file__).read_bytes())},
    }
    return out, ctx, arm_results


SHARP_FILES = ("src/experiments/vab.py", "src/experiments/vab_official.py", "scripts/pipeline/bfcl_stage3.py",
               "scripts/pipeline/vab_colab_batch.py", "docs/DEV_FROZEN_CONFIG.json")
CONVENTIONS = {
    "records": "rebuilt from <data>/data/v3/BFCL_v3_live_<c>.json (final user message, function list as given) "
               "and possible_answer ground_truth ([] for irrelevance); gold-free copy drops expected_tool_call and query",
    "one_best": "N-best candidate with rank 0 (files audited to list ranks 0-4 in order); 5-best = texts in that order",
    "gate": "vab.should_escalate(vab.parse_tool_call(A), gold-free record, 5-best, fuzzy=True, decline_aware=frozen)",
    "b_prompt": "vab.build_escalation_prompt(shown, 5-best, bfcl_stage3._call_str_any(A), decline_option=frozen); "
                "shown = gold-free record, plus for live_simple a synthetic call naming the single offered function",
    "final_sharp": "B if escalated and (m1_guard off or vab.m1_accept(parse(B), gold-free record)) else A; "
                   "cross-checked against bfcl_stage3._effective_b",
    "scoring": "parsed = [{name: args}] of vab.parse_tool_call or None; simple/multiple vab_official.bfcl_ast_check"
               "(parsed, functions, gold); irrelevance vab_official.bfcl_emits_call(parsed, functions); "
               "no call = nothing parses",
    "item_order": "sorted item id within a category (records order)",
    "bootstrap": "default_rng(0).integers(0, n, size=(2000, n)) per n; means from multiplicity counts; "
                 "CI = type-7 2.5/97.5 percentiles computed exactly on rationals",
    "mcnemar": "exact two-sided min(1, 2*BinomCDF(min(b,c); b+c, 1/2)); b = #(SHARP and not A), c = #(A and not SHARP)",
    "holm": "step-down over the computed arms of H1; adjusted p = running max of (m-j)*p_(j); reject while "
            "p_(j) <= alpha/(m-j)",
    "correct": "simple/multiple: hit; irrelevance: no false call (repairs, harms, A right at risk use it)",
}


def write_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--compare", type=Path, default=None, help="results/sbl_results.json (phase 2)")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--sharp-root", type=Path, default=DEFAULT_SHARP)
    parser.add_argument("--out-dir", type=Path, default=HERE)
    args = parser.parse_args(argv)
    arms = tuple(a for a in ARMS if a in args.arms)
    if args.compare is not None and (arms != ARMS or not args.compare.is_file()):
        parser.error("--compare needs all three arms and an existing scorer JSON")
    result, ctx, arm_results = build(args, arms)
    if args.compare is not None and tuple(arm_results) != ARMS:
        print("[compare] skipped: not every arm was recomputed (see audits)")
        args.compare = None
    out_dir = args.out_dir
    write_atomic(out_dir / "recompute.json",
                 (json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))
    items = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n"
                    for a in arm_results for r in arm_results[a].rows)
    write_atomic(out_dir / "recompute_items.jsonl", items.encode("utf-8"))
    audits = result["audits"]
    sc = result["self_checks"]
    sc_ok = bool(sc["by_arm"]) and all(c["pass"] for c in sc["by_arm"].values()) \
        and sc["percentile_exact_vs_numpy"]["pass"] and sc["mcnemar_vs_scipy"]["pass"] is not False
    print(f"[recompute] arms requested: {', '.join(arms)}; recomputed: {', '.join(result['arms_computed'])}")
    print(f"[recompute] audits: {audits['n_pass']}/{audits['n_checks']} pass"
          + (f"; FAILED: {', '.join(audits['failed'])}" if audits["failed"] else ""))
    print(f"[recompute] self-checks: {'pass' if sc_ok else 'FAIL'} (effective_b, model_output, gate gold "
          f"invariance, exact vs numpy percentile, McNemar vs scipy)")
    print(f"[recompute] wrote {out_dir / 'recompute.json'} and {out_dir / 'recompute_items.jsonl'}")
    ok = not audits["failed"] and sc_ok
    if args.compare is not None:
        theirs = json.loads(args.compare.read_text(encoding="utf-8"))
        lines, tally = compare(result, theirs, ctx.led, args.results_dir, arm_results)
        head = ["# Independent recompute vs scorer JSON", "",
                f"- recompute.json sha256: {sha256_bytes((out_dir / 'recompute.json').read_bytes())}",
                f"- scorer JSON: {args.compare} sha256 {sha256_bytes(args.compare.read_bytes())}",
                f"- float tolerance {FLOAT_TOL}: MATCH = identical, MATCH(tol) = within tolerance",
                f"- totals: {dict(sorted(tally.items()))}", ""]
        write_atomic(out_dir / "compare.md", ("\n".join(head + lines) + "\n").encode("utf-8"))
        bad = sum(v for k, v in tally.items() if not k.startswith("MATCH"))
        print(f"[compare] {sum(tally.values())} compared: {dict(sorted(tally.items()))} -> {out_dir / 'compare.md'}")
        ok = ok and bad == 0
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
