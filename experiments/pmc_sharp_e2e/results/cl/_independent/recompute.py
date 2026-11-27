#!/usr/bin/env python3
"""Independent recompute of the closed-loop (turn-2) results and of the qwen35_9b turn-1 hypothesis
rows of the PMC x SHARP end-to-end experiment, from raw files, and a leaf-by-leaf comparison with
the scorer JSONs.

    PYTHONPATH=<experiment root> python results/cl/_independent/recompute.py run \
        [--arms ARM ...] [--skip-turn1-9b]
    PYTHONPATH=<experiment root> python results/cl/_independent/recompute.py compare

`run` writes recompute.json next to this file; `compare` writes compare.md (one line per compared
quantity: path, this recompute, the scorer JSON, verdict). Neither prints a metric value.

Project imports are limited to e2e.turn2 (the frozen PREREG_CL sec. 4 parse, membership gate and
re-query prompt) and SHARP's vab through e2e.sharp_bridge (parse_tool_call; should_escalate and the
turn-1 prompt builders for the input audits only). Nothing comes from e2e.score_cl, report_cl,
score, score_inputs, score_stats, policy, report or turn2_prompts: the final turn-1 call, the cell
outcomes, the bootstrap and its percentile, the exact McNemar (rational arithmetic) and Holm are
implemented here.

Protocol: PREREG_CL.md v1.2 secs. 1, 4-7 (turn 2); DEVIATIONS_CL.md CL-D1, CL-D2 (exclusions) and
"Scorer notes before the scoring run" (correct-decline denominator = items shown a list; H2'
diagnostic counts integer and positional ids), CL-D3 (control C3: random-direction index,
retrieval only; turn-2 cost additions); ADDENDUM_9B.md (9B PRIMARY = A2 prompt + plain gate);
PREREG.md v1.2 secs. 3, 5, 6 (turn 1).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

from e2e import turn2
from e2e.sharp_bridge import vab

HERE = Path(__file__).resolve().parent
EXP_ROOT = HERE.parents[2]
RESULTS = EXP_ROOT / "results"
DATA_ROOT = Path("/Volumes/Barracuda/pmc_sharp_e2e")
RECOMPUTE_JSON = HERE / "recompute.json"
COMPARE_MD = HERE / "compare.md"
CL_RESULTS_JSON = RESULTS / "cl" / "cl_results.json"
C3_RANKINGS = RESULTS / "cl" / "rankings_c3.jsonl"
C3_META = RESULTS / "cl" / "c3_meta.json"
INDEXES_META = RESULTS / "indexes_meta.json"
PMC_FEATURES = EXP_ROOT.parents[2] / "cikm2026" / "current" / "pmc_crossmodal" / "data" / "features"
FEATURE_STEM = "mscoco_karpathy_val5k_clip_{modality}_seed42"
E2E_RESULTS_JSON = RESULTS / "e2e_results.json"

ARMS = ("qwen35_08b", "llama3b", "qwen35_9b")
MODEL_IDS = {
    "qwen35_08b": "Qwen/Qwen3.5-0.8B",
    "llama3b": "meta-llama/Llama-3.2-3B-Instruct",
    "qwen35_9b": "Qwen/Qwen3.5-9B",
}
# Gate whose escalations the condition-B (PRIMARY) turn-1 call uses: PREREG v1.2 sec. 3 (A2 prompt +
# decline-aware A1 gate) for the two small arms, ADDENDUM_9B.md (A2 prompt + plain gate) for 9B.
PRIMARY_GATE = {"qwen35_08b": "a1", "llama3b": "a1", "qwen35_9b": "plain"}
C4_ARMS = ("llama3b",)  # PREREG_CL sec. 7
T1_ARM = "qwen35_9b"

INDEX_KEY = {"Van": "vanilla@norerank", "PMC": "pmc_primary@norerank"}  # PREREG_CL sec. 5
EXACT_KEY = "exact"
C3_KEY = "randdir@norerank"  # CL-D3: random-direction index, norerank operating point
C3_SEED, C3_DIM = 42, 512  # PREREG_CL sec. 7; CL-D3 fixes the draw: standard_normal(512)
C3_INDEXES = (C3_KEY, INDEX_KEY["Van"], INDEX_KEY["PMC"])
GAP_NORM_TOL = 1e-6  # float32 gap recomputation vs indexes_meta.json
C3_INDEX_FILE = DATA_ROOT / "indexes" / "pmc_randdir.faiss"
C3_META_CONSTANTS = {"rng_seed": C3_SEED, "alpha": 1.0, "nlist": 71, "index_seed": 42}  # CL-D3
TOP_K = 10
RANKING_LEN = 100
N_BEST = 5
BOOT_SEED, BOOT_DRAWS, CI_Q = 0, 2000, (2.5, 97.5)  # PREREG_CL sec. 6, PREREG v1.2 sec. 6
HOLM_ALPHA = 0.05
FAMILY = ("H1_A", "H2_Van", "H4")  # Holm family keys of both protocols
SHUFFLE_SEED, ORACLE_SEED = 20261126, 20261127  # PREREG_CL sec. 7 (C1, C2)
PRIMARY_CELLS = ("R|Van|A", "R|PMC|A", "R|Van|B", "R|PMC|B")
ACTIONS = ("SELECT", "NONE", "INVALID")
STRATUM = "gold in top-10 under both indexes"
IDENTITY_TOL = 1e-12
COMPARE_TOL = 1e-12
LABEL_KEYS = ("label", "stratum", "method", "note")  # text labels, not quantities: never compared
MAX_EXAMPLES = 5
TOOL_OUTPUT_PREFIX = "Tool output: "

SEARCH_IMAGES = "search_images"
TOOLS = [  # PREREG v1.2 sec. 3 (descriptions incl. the v1.2 `query` wording)
    {
        "name": "search_images",
        "description": (
            "Search the user's photo library for images that match a natural-language description."
        ),
        "parameters": {
            "type": "dict",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "A natural-language description of the images to find.",
                }
            },
            "required": ["query"],
        },
    },
    {
        "name": "search_audio",
        "description": (
            "Search the sound library for audio clips that match a natural-language description "
            "of a sound."
        ),
        "parameters": {
            "type": "dict",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "A natural-language description of the sound to find.",
                }
            },
            "required": ["query"],
        },
    },
]
TOOL_NAMES = tuple(tool["name"] for tool in TOOLS)


class InputError(RuntimeError):
    """An input is missing or structurally inconsistent: nothing is written."""


# --------------------------------------------------------------------------- reading


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise InputError(f"{path} does not exist")
    text = path.read_bytes().decode("utf-8")
    return [json.loads(line) for line in text.split("\n") if line.strip()]


def index_rows(rows: Iterable[Mapping[str, Any]], key: str, where: str) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for row in rows:
        if row[key] in out:
            raise InputError(f"{where}: {key} {row[key]!r} repeats")
        out[row[key]] = dict(row)
    return out


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(violations: Sequence[Any], **detail: Any) -> dict[str, Any]:
    """An integrity check: pass iff there is no violation (examples are ids, never metrics)."""
    return {
        "pass": not violations,
        "violations": len(violations),
        "examples": [str(v) for v in list(violations)[:MAX_EXAMPLES]],
        **detail,
    }


def load_exclusions(path: Path, manifest_r: Sequence[Mapping[str, Any]]) -> dict[str, list[str]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    uids = {item["uid"] for item in manifest_r}
    out = {}
    for key in ("all", "C4"):
        if not isinstance(raw.get(key), list) or not set(raw[key]) <= uids:
            raise InputError(f"{path}: `{key}` is not a list of manifest_R uids")
        out[key] = list(raw[key])
    return out


def load_rankings(
    paths: Sequence[Path], keys: Sequence[str] = (EXACT_KEY, *INDEX_KEY.values())
) -> dict[str, dict[str, list[int]]]:
    """query text -> {key: top-100 cocoids}; a text in two files must rank identically."""
    rows: dict[str, dict[str, list[int]]] = {}
    for path in paths:
        seen: set[str] = set()
        for number, row in enumerate(read_jsonl(path), 1):
            text = row["text"]
            if sha256_text(text) != row["text_sha256"] or text in seen:
                raise InputError(f"{path}:{number}: bad text_sha256 or repeated text")
            seen.add(text)
            lists = {key: row[key] for key in keys}
            for key, ranked in lists.items():
                ok = len(ranked) == RANKING_LEN and len(set(ranked)) == RANKING_LEN and all(
                    isinstance(c, int) and not isinstance(c, bool) for c in ranked
                )
                if not ok:
                    raise InputError(f"{path}:{number}: `{key}` is not {RANKING_LEN} cocoids")
            if text in rows and rows[text] != lists:
                raise InputError(f"{path}:{number}: text ranked differently in another file")
            rows.setdefault(text, lists)
    return rows


def top10(rankings: Mapping[str, Mapping[str, list[int]]], query: str, index: str) -> list[str]:
    row = rankings.get(query)
    if row is None:
        raise InputError(f"no ranking row for executed query {query!r}")
    return [str(cocoid) for cocoid in row[INDEX_KEY[index]][:TOP_K]]


def load_descriptions(path: Path) -> dict[str, str]:
    rows = read_jsonl(path)
    out = {str(row["cocoid"]): row["description"] for row in rows}
    if len(out) != len(rows):
        raise InputError(f"{path} repeats a cocoid")
    return out


def nbest_texts(path: Path, uid: str) -> list[str]:
    if not path.is_file():
        raise InputError(f"{path} does not exist")
    data = json.loads(path.read_text(encoding="utf-8"))
    candidates = data.get("candidates", [])
    if data.get("utt_id", uid) != uid or len(candidates) != N_BEST:
        raise InputError(f"{path} is not a {N_BEST}-best list for {uid}")
    return [candidate["text"] for candidate in candidates]


def transcripts_r(item: Mapping[str, Any], nbest_dir: Path) -> list[str]:
    """PREREG v1.2 sec. 2: the carrier is prefixed to every hypothesis, first character lowered."""
    texts = nbest_texts(nbest_dir / f"{item['uid']}.json", item["uid"])
    return [f"{item['carrier']} {text[:1].lower()}{text[1:]}" for text in texts]


def transcripts_n(item: Mapping[str, Any]) -> list[str]:
    return nbest_texts(Path(item["nbest_path"]), item["uid"])


# --------------------------------------------------------------------------- statistics (own)

_INDEX_CACHE: dict[int, np.ndarray] = {}
_PERCENTILE_GAPS: list[float] = []  # |own percentile - numpy percentile|, self-check only
_MCNEMAR_GAPS: list[float] = []  # relative |own exact p - scipy binomtest p|, self-check only


def boot_indices(n: int) -> np.ndarray:
    """(BOOT_DRAWS, n) item indices = default_rng(BOOT_SEED).integers(0, n, (BOOT_DRAWS, n)): the
    v1.2 scorer's construction, which PREREG_CL sec. 6 names. One matrix per n."""
    if n not in _INDEX_CACHE:
        _INDEX_CACHE[n] = np.random.default_rng(BOOT_SEED).integers(0, n, size=(BOOT_DRAWS, n))
    return _INDEX_CACHE[n]


def percentile_linear(ascending: np.ndarray, q: float) -> float:
    """Linear-interpolation percentile (Hyndman-Fan type 7), two-sided lerp."""
    position = (len(ascending) - 1) * (q / 100)
    low = math.floor(position)
    high = min(low + 1, len(ascending) - 1)
    t = position - low
    a, b = float(ascending[low]), float(ascending[high])
    return b - (b - a) * (1 - t) if t >= 0.5 else a + (b - a) * t


def bootstrap_ci(values: np.ndarray) -> list[float] | None:
    """Percentile 95% CI of the item mean over the resampled items (integer sums, then / n)."""
    n = len(values)
    if n == 0:
        return None
    sums = values.astype(np.int64)[boot_indices(n)].sum(axis=1)
    means = np.sort(sums / n)
    ci = [percentile_linear(means, q) for q in CI_Q]
    reference = np.percentile(means, CI_Q)
    _PERCENTILE_GAPS.extend(abs(own - float(ref)) for own, ref in zip(ci, reference))
    return ci


def rate(count: int, n: int) -> float | None:
    return count / n if n else None


def count_block(count: int, n: int) -> dict[str, Any]:
    return {"n": int(n), "count": int(count), "rate": rate(int(count), int(n))}


def cell_summary(hits: np.ndarray) -> dict[str, Any]:
    successes = int(hits.sum())
    return {
        "n": len(hits),
        "successes": successes,
        "rate": rate(successes, len(hits)),
        "ci": bootstrap_ci(hits),
    }


def mean_with_ci(values: np.ndarray) -> dict[str, Any]:
    ci = bootstrap_ci(values)
    return {
        "n": len(values),
        "diff": rate(int(values.sum()), len(values)),
        "ci": ci,
        "ci_excludes_zero": None if ci is None else bool(ci[0] > 0 or ci[1] < 0),
    }


def mcnemar_exact(b: int, c: int) -> float:
    """Exact two-sided McNemar: min(1, 2 * P[Binom(b + c, 1/2) <= min(b, c)]), 1 without pairs."""
    n = b + c
    if n == 0:
        return 1.0
    tail = Fraction(sum(math.comb(n, k) for k in range(min(b, c) + 1)), 2**n)
    p = float(min(Fraction(1), 2 * tail))
    reference = min(1.0, float(_binomtest(min(b, c), n)))
    _MCNEMAR_GAPS.append(abs(p - reference) / max(reference, 1e-300))
    return p


def _binomtest(k: int, n: int) -> float:
    from scipy.stats import binomtest  # noqa: PLC0415  (self-check only)

    return binomtest(k, n, 0.5, alternative="two-sided").pvalue


def as_int(values: np.ndarray) -> np.ndarray:
    return values.astype(np.int64)


def paired(first: np.ndarray, second: np.ndarray) -> dict[str, Any]:
    """first - second on paired binary outcomes: mean, bootstrap CI, discordant b/c, McNemar."""
    delta = as_int(first) - as_int(second)
    b, c = int((delta == 1).sum()), int((delta == -1).sum())
    return {**mean_with_ci(delta), "b": b, "c": c, "p_mcnemar": mcnemar_exact(b, c)}


def interaction(pmc_b: np.ndarray, pmc_a: np.ndarray, van_b: np.ndarray, van_a: np.ndarray) -> dict:
    delta = (as_int(pmc_b) - as_int(pmc_a)) - (as_int(van_b) - as_int(van_a))
    return {**mean_with_ci(delta), "b": None, "c": None, "p_mcnemar": None}


def holm(p_values: Sequence[float], alpha: float) -> tuple[list[float], list[bool]]:
    """Holm step-down: adjusted p (running max of (m - j) * p_(j)) and the sequential rejections
    (reject p_(j) while p_(j) <= alpha / (m - j), j = 0, 1, ... in ascending p order)."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: (p_values[i], i))
    adjusted, reject = [0.0] * m, [False] * m
    running = 0.0
    for step, i in enumerate(order):
        running = max(running, min(1.0, (m - step) * p_values[i]))
        adjusted[i] = running
    for step, i in enumerate(order):
        if p_values[i] > alpha / (m - step):
            break
        reject[i] = True
    return adjusted, reject


# --------------------------------------------------------------------------- turn 1


@dataclass(frozen=True)
class Call:
    name: str | None
    query: Any

    @property
    def executed(self) -> bool:
        """PREREG v1.2 sec. 5: search_images with a non-empty string query."""
        return self.name == SEARCH_IMAGES and isinstance(self.query, str) and self.query != ""


def first_call(raw: str) -> Call:
    """The first call SHARP's parser finds; a declared tool's first positional argument is its
    `query` (its only parameter), and a keyword `query` takes precedence over it."""
    parsed = vab.parse_tool_call(raw)
    if parsed is None:
        return Call(None, None)
    name, args = parsed["name"], parsed["args"]
    if "query" in args:
        return Call(name, args["query"])
    if name in TOOL_NAMES and 0 in args:
        return Call(name, args[0])
    return Call(name, None)


def is_false_call(raw: str) -> bool:
    """PREREG v1.2 sec. 5, N set: the output parses to a call whose name is a declared tool."""
    parsed = vab.parse_tool_call(raw)
    return parsed is not None and parsed["name"] in TOOL_NAMES


def call_text(raw: str) -> str:
    """The A call as the escalation prompt shows it (SHARP bfcl_stage3 `_call_str` convention)."""
    parsed = vab.parse_tool_call(raw)
    if not parsed:
        return "<unparseable>"
    arguments = ", ".join(f"{key}={value!r}" for key, value in parsed["args"].items())
    return f"[{parsed['name']}({arguments})]"


def record(uid: str) -> dict[str, Any]:
    return {"id": uid, "functions": copy.deepcopy(TOOLS)}


@dataclass(frozen=True)
class Turn1:
    """One arm and set: final turn-1 raw output and call per uid under configs A and PRIMARY."""

    raws: Mapping[str, Mapping[str, str]]
    calls: Mapping[str, Mapping[str, Call]]
    checks: Mapping[str, Any]


def gate_decisions(a_raw: str, uid: str, transcripts: Sequence[str]) -> tuple[bool, bool]:
    """(plain, A1) escalation of SHARP's gate recomputed from the A output (PREREG v1.2 sec. 3)."""
    return tuple(
        bool(
            vab.should_escalate(
                vab.parse_tool_call(a_raw), record(uid), list(transcripts),
                fuzzy=True, decline_aware=decline_aware,
            )["escalate"]
        )
        for decline_aware in (False, True)
    )  # fmt: skip


def load_turn1(
    arm: str, set_name: str, items: Sequence[Mapping[str, Any]],
    transcripts: Mapping[str, Sequence[str]], gen_root: Path,
) -> Turn1:  # fmt: skip
    arm_dir = gen_root / arm
    a_rows, b_rows, gates = (
        index_rows(read_jsonl(arm_dir / f"{phase}_{set_name}.jsonl"), "uid", f"{arm} {phase}")
        for phase in ("A", "B", "gate")
    )
    uids = [item["uid"] for item in items]
    if set(a_rows) != set(uids) or set(gates) != set(uids):
        raise InputError(f"[{arm}] A_{set_name} / gate_{set_name} rows do not cover manifest_{set_name}")
    model_id = MODEL_IDS[arm]
    meta_bad = [
        f"{phase}:{row['uid']}"
        for phase, rows in (("A", a_rows), ("B", b_rows))
        for row in rows.values()
        if row["model_id"] != model_id or row["phase"] != f"{phase}_{set_name}"
        or not isinstance(row["output"], str)
    ]
    plain_set = {uid for uid in uids if gates[uid]["plain"]["escalate"]}
    b_set_bad = sorted(set(b_rows) ^ plain_set)
    gate_bad, a_hash_bad, b_hash_bad = [], [], []
    for uid in uids:
        a_raw, ts = a_rows[uid]["output"], transcripts[uid]
        stored = (bool(gates[uid]["plain"]["escalate"]), bool(gates[uid]["a1"]["escalate"]))
        if gate_decisions(a_raw, uid, ts) != stored:
            gate_bad.append(uid)
        prompt_a = vab.build_bfcl_prompt(record(uid), ts[0])
        if vab.prompt_hash(prompt_a, model_id) != a_rows[uid]["prompt_hash"]:
            a_hash_bad.append(uid)
        if uid in b_rows:
            prompt_b = vab.build_escalation_prompt(
                record(uid), list(ts), call_text(a_raw), decline_option=True
            )
            if vab.prompt_hash(prompt_b, model_id) != b_rows[uid]["prompt_hash"]:
                b_hash_bad.append(uid)
    gate_key = PRIMARY_GATE[arm]
    raws: dict[str, dict[str, str]] = {}
    for uid in uids:
        a_raw = a_rows[uid]["output"]
        take_b = bool(gates[uid][gate_key]["escalate"]) and uid in b_rows
        raws[uid] = {"A": a_raw, "PRIMARY": b_rows[uid]["output"] if take_b else a_raw}
    calls = {uid: {cfg: first_call(raw) for cfg, raw in pair.items()} for uid, pair in raws.items()}
    checks = {
        "rows_model_phase": check(meta_bad, n=len(a_rows) + len(b_rows)),
        "b_rows_equal_plain_gate_escalations": check(b_set_bad, n=len(b_rows)),
        "gate_file_equals_recomputed_gate": check(gate_bad, n=len(uids)),
        "a_rows_from_rebuilt_prompt_a": check(a_hash_bad, n=len(uids)),
        "b_rows_from_rebuilt_escalation_prompt": check(b_hash_bad, n=len(b_rows)),
    }
    return Turn1(raws, calls, checks)


# --------------------------------------------------------------------------- turn-2 audits


def cell_parts(cell: str) -> tuple[str, str, str, str | None]:
    parts = cell.split("|")
    if len(parts) not in (3, 4) or parts[0] not in ("R", "N") or parts[1] not in INDEX_KEY:
        raise InputError(f"malformed cell {cell!r}")
    return parts[0], parts[1], parts[2], (parts[3] if len(parts) == 4 else None)


def c1_permutations(n_items: int) -> list[list[int]]:
    rng = np.random.default_rng(SHUFFLE_SEED)
    return [[int(i) for i in rng.permutation(TOP_K)] for _ in range(n_items)]


def c2_positions(n_items: int) -> list[int]:
    rng = np.random.default_rng(ORACLE_SEED)
    return [int(rng.integers(0, TOP_K)) for _ in range(n_items)]


def shown_candidates(prompt: str) -> list[dict[str, str]] | None:
    lines = [line for line in prompt.split("\n") if line.startswith(TOOL_OUTPUT_PREFIX)]
    return json.loads(lines[0][len(TOOL_OUTPUT_PREFIX):]) if len(lines) == 1 else None


Expected = dict[tuple[str, str], tuple[list[str], str, str]]  # (uid, cell) -> ids, query, request


def expected_cells(
    arm: str, manifest_r: Sequence[Mapping[str, Any]], manifest_n: Sequence[Mapping[str, Any]],
    exclusions: Mapping[str, Sequence[str]], t1_r: Turn1, t1_n: Turn1,
    rankings: Mapping[str, Any], tr_r: Mapping[str, Sequence[str]], tr_n: Mapping[str, Sequence[str]],
) -> Expected:  # fmt: skip
    """Every (uid, cell) the protocol needs, derived from the turn-1 generations, the frozen
    rankings and the seeded draws (drawn over all 1,000 items in manifest order, CL-D1)."""
    perms, positions = c1_permutations(len(manifest_r)), c2_positions(len(manifest_r))
    drop_all, drop_c4 = set(exclusions["all"]), set(exclusions["C4"])
    out: Expected = {}
    for position, item in enumerate(manifest_r):
        uid, gold = item["uid"], str(item["cocoid"])
        if uid in drop_all:
            continue
        for condition, config in (("A", "A"), ("B", "PRIMARY")):
            call = t1_r.calls[uid][config]
            if not call.executed:
                continue
            for index in INDEX_KEY:
                base = top10(rankings, call.query, index)
                entry = (call.query, tr_r[uid][0])
                out[(uid, f"R|{index}|{condition}")] = (base, *entry)
                if condition != "A":
                    continue
                out[(uid, f"R|{index}|A|C1")] = ([base[p] for p in perms[position]], *entry)
                oracle = list(base) if gold in base else [
                    gold if i == positions[position] else image for i, image in enumerate(base)
                ]
                out[(uid, f"R|{index}|A|C2")] = (oracle, *entry)
                if arm in C4_ARMS and uid not in drop_c4:
                    out[(uid, f"R|{index}|A|C4")] = (base, *entry)
    for item in manifest_n:
        call = t1_n.calls[item["uid"]]["A"]
        if call.executed:
            for index in INDEX_KEY:
                out[(item["uid"], f"N|{index}|A")] = (
                    top10(rankings, call.query, index), call.query, tr_n[item["uid"]][0]
                )
    return out


def audit_prompts(
    rows: Sequence[Mapping[str, Any]], expected: Expected, descriptions: Mapping[str, str]
) -> dict[str, Any]:
    """The prompts file against the independently derived expectations (PREREG_CL secs. 3, 4, 7)."""
    hash_bad, shown_bad, eligible_bad, cell_bad, query_bad, request_bad, desc_bad = (
        [], [], [], [], [], [], []
    )
    seen: set[tuple[str, str]] = set()
    for row in rows:
        prompt, ids = row["prompt"], list(row["candidate_ids"])
        if row["prompt_hash"] != sha256_text(prompt)[:16]:
            hash_bad.append(row["prompt_hash"])
        shown = shown_candidates(prompt)
        if shown is None or [c.get("image_id") for c in shown] != ids or any(
            set(c) != {"image_id", "description"} for c in shown
        ):
            shown_bad.append(row["prompt_hash"])
        if row["requery_eligible"] != any(cell_parts(c)[2] == "B" for c in row["cells"]):
            eligible_bad.append(row["prompt_hash"])
        for cell in row["cells"]:
            key = (row["uid"], cell)
            want = expected.get(key)
            if key in seen or want is None:
                cell_bad.append(f"{row['uid']} {cell} {'repeated' if key in seen else 'unexpected'}")
                seen.add(key)
                continue
            seen.add(key)
            want_ids, query, request = want
            if ids != want_ids:
                cell_bad.append(f"{row['uid']} {cell} ids")
            if f"\nPrevious tool call: [{SEARCH_IMAGES}(query={json.dumps(query, ensure_ascii=False)})]\n" not in prompt:
                query_bad.append(f"{row['uid']} {cell}")
            if f"\nUser query: {request}\n" not in prompt:
                request_bad.append(f"{row['uid']} {cell}")
            if cell_parts(cell)[3] != "C4" and shown is not None and any(
                c.get("description") != descriptions.get(c.get("image_id")) for c in shown
            ):
                desc_bad.append(f"{row['uid']} {cell}")
    missing = sorted(f"{uid} {cell} missing" for uid, cell in set(expected) - seen)
    return {
        "prompt_hash_is_sha256_prefix": check(hash_bad, n=len(rows)),
        "tool_output_ids_equal_candidate_ids": check(shown_bad, n=len(rows)),
        "requery_eligible_iff_B_cell": check(eligible_bad, n=len(rows)),
        "cells_and_candidates_equal_rederived": check(cell_bad + missing, n=len(expected)),
        "previous_call_line_is_turn1_query": check(query_bad, n=len(seen)),
        "user_query_line_is_turn1_request": check(request_bad, n=len(seen)),
        "descriptions_equal_captioner_output_non_C4": check(desc_bad, n=len(seen)),
    }


def audit_generations(
    arm: str, rows: Sequence[Mapping[str, Any]], t2: Mapping[str, dict], t2r: Mapping[str, dict]
) -> dict[str, Any]:
    prompts: dict[str, tuple[str, tuple[str, ...], bool]] = {}
    conflict = []
    for row in rows:
        key, entry = row["prompt_hash"], (row["prompt"], tuple(row["candidate_ids"]))
        if key in prompts and prompts[key][:2] != entry:
            conflict.append(key)
        eligible = bool(row["requery_eligible"]) or (key in prompts and prompts[key][2])
        prompts[key] = (*entry, eligible)
    model_id = MODEL_IDS[arm]
    field_bad = [
        f"{name}:{key}"
        for name, table in (("T2", t2), ("T2R", t2r))
        for key, row in table.items()
        if row.get("model_id") != model_id or not isinstance(row.get("output"), str)
        or any(not isinstance(row.get(f), int) or row[f] < 0 for f in ("n_prompt_tok", "n_gen_tok"))
    ]
    fired = {
        key for key, (_, ids, eligible) in prompts.items()
        if eligible and key in t2
        and turn2.membership_gate(turn2.parse_turn2(t2[key]["output"], ids, vab.parse_tool_call))
    }  # fmt: skip
    requery_bad = [
        key for key in set(t2r) & set(prompts) & set(t2)
        if t2r[key].get("requery_prompt_hash")
        != sha256_text(turn2.build_turn2_requery_prompt(prompts[key][0], t2[key]["output"]))[:16]
    ]  # fmt: skip
    return {
        "shared_hash_same_prompt": check(conflict, n=len(prompts)),
        "t2_covers_every_prompt": check(sorted(set(prompts) - set(t2)), n=len(prompts)),
        "t2_no_stray_rows": check(sorted(set(t2) - set(prompts)), n=len(t2)),
        "t2r_exactly_eligible_invalid": check(sorted(fired ^ set(t2r)), n=len(t2r)),
        "t2r_requery_prompt_hash": check(sorted(requery_bad), n=len(t2r)),
        "row_fields_model_id": check(field_bad, n=len(t2) + len(t2r)),
    }


# --------------------------------------------------------------------------- turn-2 scoring


@dataclass(frozen=True)
class Outcome:
    """Final turn-2 outcome of one item in one cell (PREREG_CL sec. 4)."""

    has_turn2: bool
    action: str | None
    image_id: str | None
    ids: tuple[str, ...]
    fired: bool
    requery_action: str | None
    first_raw: str | None
    calls: int
    prompt_tokens: int
    completion_tokens: int


NO_TURN2 = Outcome(False, None, None, (), False, None, None, 0, 0, 0)


def evaluate(row: Mapping[str, Any], condition: str, t2: Mapping, t2r: Mapping) -> Outcome:
    """A: the T2 parse is final. B: T2, and if that parse is INVALID on a re-query-eligible row the
    T2R parse is final (membership gate, per cell)."""
    ids = tuple(row["candidate_ids"])
    first = t2.get(row["prompt_hash"])
    if first is None:
        raise InputError(f"no T2 row for prompt_hash {row['prompt_hash']}")
    final = turn2.parse_turn2(first["output"], ids, vab.parse_tool_call)
    calls, p_tok, g_tok = 1, first["n_prompt_tok"], first["n_gen_tok"]
    fired, requery_action = False, None
    if condition == "B" and row["requery_eligible"] and turn2.membership_gate(final):
        again = t2r.get(row["prompt_hash"])
        if again is None:
            raise InputError(f"membership gate fired, no T2R row for {row['prompt_hash']}")
        final = turn2.parse_turn2(again["output"], ids, vab.parse_tool_call)
        fired, requery_action = True, final["action"]
        calls, p_tok, g_tok = 2, p_tok + again["n_prompt_tok"], g_tok + again["n_gen_tok"]
    return Outcome(
        True, final["action"], final["image_id"], ids, fired, requery_action, first["output"],
        calls, p_tok, g_tok,
    )  # fmt: skip


def outcome_arrays(outcomes: Sequence[Outcome], golds: Sequence[str]) -> dict[str, np.ndarray]:
    pairs = list(zip(outcomes, golds, strict=True))
    return {
        "select": np.array([o.action == "SELECT" and o.image_id == g for o, g in pairs], bool),
        "pool": np.array([g in o.ids for o, g in pairs], bool),
        "e1": np.array([len(o.ids) > 0 and o.ids[0] == g for o, g in pairs], bool),
        "none": np.array([o.action == "NONE" for o, _ in pairs], bool),
        "invalid": np.array([o.action == "INVALID" for o, _ in pairs], bool),
        "turn2": np.array([o.has_turn2 for o, _ in pairs], bool),
    }


def r_cell_metrics(cell: str, outcomes: Sequence[Outcome], golds: Sequence[str]) -> dict:
    a = outcome_arrays(outcomes, golds)
    select, pool, none = a["select"], a["pool"], a["none"]
    n, n_turn2, n_pool, n_select = len(outcomes), int(a["turn2"].sum()), int(pool.sum()), int(select.sum())
    conditional = rate(n_select, n_pool)
    product = None if conditional is None else (n_pool / n) * conditional
    chosen = [o for o in outcomes if o.action == "SELECT"]
    block: dict[str, Any] = {
        "n": n,
        "n_turn2": n_turn2,
        "select_at_10": cell_summary(select),
        "pool_term": cell_summary(pool),
        "conditional_selection": count_block(n_select, n_pool),
        "select_identity": {
            "pool_x_conditional": product,
            "select_rate": n_select / n,
            "holds": abs((product if product is not None else 0.0) - n_select / n) < IDENTITY_TOL,
        },
        # NONE among the items shown a list without the gold: no-turn-2 items saw no list (open
        # question B, adopted: DEVIATIONS_CL.md "Scorer notes before the scoring run").
        "correct_decline": count_block(int((none & ~pool).sum()), int((a["turn2"] & ~pool).sum())),
        "false_decline": count_block(int((none & pool).sum()), n_pool),
        "invalid": count_block(int(a["invalid"].sum()), n_turn2),
        "position_1_share": count_block(sum(o.image_id == o.ids[0] for o in chosen), len(chosen)),
    }
    _, _, condition, variant = cell_parts(cell)
    if variant is None:
        block["e2e_at_1"] = cell_summary(a["e1"])
        block["llm_gain"] = mean_with_ci(as_int(select) - as_int(a["e1"]))
    if condition == "B":
        fired = [(o, g) for o, g in zip(outcomes, golds) if o.fired]
        block["requery"] = {
            "rate": count_block(len(fired), n_turn2),
            "outcomes": {
                "SELECT_gold": sum(o.action == "SELECT" and o.image_id == g for o, g in fired),
                "SELECT_other": sum(o.action == "SELECT" and o.image_id != g for o, g in fired),
                "NONE": sum(o.requery_action == "NONE" for o, _ in fired),
                "INVALID": sum(o.requery_action == "INVALID" for o, _ in fired),
            },
        }
    return block


def cost_block(outcomes: Sequence[Outcome]) -> dict[str, Any]:
    calls = sum(o.calls for o in outcomes)
    return {
        "calls": calls,
        "calls_per_item": calls / len(outcomes),
        "prompt_tokens": sum(o.prompt_tokens for o in outcomes),
        "completion_tokens": sum(o.completion_tokens for o in outcomes),
    }


def select_image_args(raw: str | None) -> dict | None:
    parsed = vab.parse_tool_call(raw or "")
    return parsed["args"] if parsed is not None and parsed["name"] == "select_image" else None


def int_in_list(value: Any, ids: Sequence[str]) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and str(value) in ids


def positional_in_list(value: Any, ids: Sequence[str]) -> bool:
    return int_in_list(value, ids) or (isinstance(value, str) and value.strip() in ids)


def literal_or_positional_id(outcome: Outcome) -> bool:
    """H2' diagnostic, PREREG_CL sec. 6 wording (open question A, adopted): an in-list id given as
    an integer literal (keyword or positional) or as a positional string."""
    args = select_image_args(outcome.first_raw)
    if args is None:
        return False
    return int_in_list(args.get("image_id"), outcome.ids) or positional_in_list(
        args.get(0), outcome.ids
    )


def keyword_precedence_id(outcome: Outcome) -> bool:
    """Extra: as above, but a present `image_id` keyword hides any positional argument."""
    args = select_image_args(outcome.first_raw)
    if args is None:
        return False
    if "image_id" in args:
        return int_in_list(args["image_id"], outcome.ids)
    return positional_in_list(args.get(0), outcome.ids)


def literal_int_v0(outcome: Outcome) -> bool:
    """Extra, superseded first scorer reading: the `image_id` value (else the first positional
    argument) is an integer naming a listed id; a positional string is not counted."""
    args = select_image_args(outcome.first_raw)
    if args is None:
        return False
    return int_in_list(args["image_id"] if "image_id" in args else args.get(0), outcome.ids)


def score_cl_arm(
    arm: str, manifest_r: Sequence[Mapping[str, Any]], exclusions: Mapping[str, Sequence[str]],
    rows: Sequence[Mapping[str, Any]], t2: Mapping, t2r: Mapping,
) -> tuple[dict[str, Any], dict[str, Any]]:  # fmt: skip
    """(block mirroring cl_results.json arms.<arm>, extra readings that are not compared)."""
    gold = {item["uid"]: str(item["cocoid"]) for item in manifest_r}  # manifest order
    main = [uid for uid in gold if uid not in set(exclusions["all"])]
    c4 = [uid for uid in main if uid not in set(exclusions["C4"])]
    by_cell: dict[str, dict[str, Mapping[str, Any]]] = {}
    for row in rows:
        for cell in row["cells"]:
            cell_parts(cell)
            if row["uid"] in by_cell.setdefault(cell, {}):
                raise InputError(f"two prompt rows for ({cell}, {row['uid']})")
            by_cell[cell][row["uid"]] = row
    r_out: dict[str, tuple[list[Outcome], list[str]]] = {}
    n_out: dict[str, list[Outcome]] = {}
    ignored: dict[str, int] = {}
    for cell, cell_rows in sorted(by_cell.items()):
        item_set, _, condition, variant = cell_parts(cell)
        if item_set == "N":
            n_out[cell] = [evaluate(cell_rows[u], condition, t2, t2r) for u in sorted(cell_rows)]
            continue
        if set(cell_rows) - set(gold):
            raise InputError(f"{cell}: uids outside manifest_R")
        uids = c4 if variant == "C4" else main
        skipped = len(set(cell_rows) - set(uids))
        if skipped:
            ignored[cell] = skipped
        outcomes = [
            evaluate(cell_rows[u], condition, t2, t2r) if u in cell_rows else NO_TURN2 for u in uids
        ]
        r_out[cell] = (outcomes, [gold[u] for u in uids])
    metrics = {cell: r_cell_metrics(cell, *pair) for cell, pair in r_out.items()}
    arrays = {cell: outcome_arrays(*pair) for cell, pair in r_out.items()}
    block = {
        "n_items": {"primary_C1_C2": len(main), "C4": len(c4)},
        "excluded_rows_ignored": ignored,
        "cells": {
            **metrics,
            **{
                cell: {"n": len(outs), **{a.lower(): count_block(sum(o.action == a for o in outs), len(outs)) for a in ACTIONS}}
                for cell, outs in n_out.items()
            },
        },
        "hypotheses": cl_hypotheses(arrays),
        "controls": cl_controls(metrics, arrays),
        "diagnostics": cl_diagnostics(r_out, n_out, literal_or_positional_id),
        "cost": {
            **{cell: cost_block(outs) for cell, (outs, _) in r_out.items()},
            **{cell: cost_block(outs) for cell, outs in n_out.items()},
        },
    }
    def literal_block(reading: Any) -> dict[str, Any]:
        return cl_diagnostics(r_out, n_out, reading)["a_invalid_integer_literal"]

    extra = {
        "a_invalid_id_keyword_precedence": literal_block(keyword_precedence_id),
        "a_invalid_integer_literal_v0_int_only": literal_block(literal_int_v0),
        "correct_decline_v0_incl_no_turn2": {
            cell: count_block(int((a["none"] & ~a["pool"]).sum()), int((~a["pool"]).sum()))
            for cell, a in arrays.items()
        },
    }
    return block, extra


def cl_hypotheses(arrays: Mapping[str, Mapping[str, np.ndarray]]) -> dict[str, Any]:
    missing = [cell for cell in PRIMARY_CELLS if cell not in arrays]
    if missing:
        raise InputError(f"primary cells without prompt rows: {missing}")
    van_a, pmc_a, van_b, pmc_b = (arrays[cell]["select"] for cell in PRIMARY_CELLS)
    both = arrays["R|Van|A"]["pool"] & arrays["R|PMC|A"]["pool"]
    family = {
        "H1_A": paired(pmc_a, van_a),
        "H2_Van": paired(van_b, van_a),
        "H4": {**paired(pmc_a[both], van_a[both]), "stratum": STRATUM},
    }
    adjusted, reject = holm([family[key]["p_mcnemar"] for key in FAMILY], HOLM_ALPHA)
    for key, p_holm, rejected in zip(FAMILY, adjusted, reject):
        family[key] = {**family[key], "p_holm": p_holm, "holm_reject": rejected}
    gain_pmc = as_int(pmc_a) - as_int(arrays["R|PMC|A"]["e1"])
    gain_van = as_int(van_a) - as_int(arrays["R|Van|A"]["e1"])
    return {
        "cells": {cell: cell_summary(arrays[cell]["select"]) for cell in PRIMARY_CELLS},
        "holm_family": list(FAMILY),
        "holm_alpha": HOLM_ALPHA,
        "comparisons": {
            **family,
            "H3": interaction(pmc_b, pmc_a, van_b, van_a),
            "H1_B": paired(pmc_b, van_b),
            "H2_PMC": paired(pmc_b, pmc_a),
            "combined": paired(pmc_b, van_a),
            "llm_gain_diff": mean_with_ci(gain_pmc - gain_van),
        },
    }


def cl_controls(metrics: Mapping[str, dict], arrays: Mapping[str, Mapping[str, np.ndarray]]) -> dict:
    out: dict[str, Any] = {}
    for variant in ("C1", "C2", "C4"):
        cells = sorted(cell for cell in metrics if cell_parts(cell)[3] == variant)
        if not cells:
            continue
        out[variant] = {"cells": {cell: metrics[cell] for cell in cells}}
        van, pmc = f"R|Van|A|{variant}", f"R|PMC|A|{variant}"
        if variant != "C1" and van in arrays and pmc in arrays:  # C1: side by side only (sec. 7)
            out[variant]["pmc_minus_van"] = paired(arrays[pmc]["select"], arrays[van]["select"])
    return out


def cl_diagnostics(r_out: Mapping, n_out: Mapping, is_literal: Any) -> dict[str, Any]:
    literal: dict[str, Any] = {}
    pooled_n = pooled_hits = 0
    for cell in ("R|Van|A", "R|PMC|A"):
        if cell in r_out:
            invalid = [o for o in r_out[cell][0] if o.action == "INVALID"]
            hits = sum(bool(is_literal(o)) for o in invalid)
            literal[cell] = count_block(hits, len(invalid))
            pooled_n, pooled_hits = pooled_n + len(invalid), pooled_hits + hits
    literal["pooled"] = count_block(pooled_hits, pooled_n)
    return {
        "a_invalid_integer_literal": literal,
        "n_set_none_share": {
            cell: count_block(sum(o.action == "NONE" for o in outs), len(outs))
            for cell, outs in n_out.items()
        },
    }


# --------------------------------------------------------------------------- C3, cost extras


def retrieval_block(
    calls: Sequence[Call], golds: Sequence[int], rankings: Mapping[str, Mapping[str, list[int]]],
    key: str,
) -> dict[str, Any]:  # fmt: skip
    """E2E@1 / E2E@10 of one index for the agent-A final queries (no executed call: 0) with the cell
    CI construction, and ANN fidelity = mean over executed items of |top-100 & exact top-100| / 100
    (PREREG v1.2 sec. 5), as the exactly rounded rational."""
    hits1, hits10, overlap = [], [], []
    for call, gold in zip(calls, golds, strict=True):
        if not call.executed:
            hits1.append(False)
            hits10.append(False)
            continue
        row = rankings.get(call.query)
        if row is None:
            raise InputError(f"no {key} ranking for executed query {call.query!r}")
        ranked = row[key]
        hits1.append(ranked[0] == gold)
        hits10.append(gold in ranked[:TOP_K])
        overlap.append(len(set(ranked) & set(row[EXACT_KEY])))
    fidelity = Fraction(sum(overlap), RANKING_LEN * len(overlap)) if overlap else None
    return {
        "e2e_at_1": cell_summary(np.array(hits1, bool)),
        "e2e_at_10": cell_summary(np.array(hits10, bool)),
        "ann_fidelity": None if fidelity is None else float(fidelity),
    }


def c3_control(
    manifest_r: Sequence[Mapping[str, Any]], exclusions: Mapping[str, Sequence[str]], t1_r: Turn1,
    rankings: Mapping[str, Any], rankings_c3: Mapping[str, Any],
) -> dict[str, Any]:  # fmt: skip
    """CL-D3 / PREREG_CL sec. 7 C3 on the primary items (CL-D1 exclusion applied)."""
    items = [item for item in manifest_r if item["uid"] not in set(exclusions["all"])]
    calls = [t1_r.calls[item["uid"]]["A"] for item in items]
    golds = [int(item["cocoid"]) for item in items]
    sources = {C3_KEY: rankings_c3, INDEX_KEY["Van"]: rankings, INDEX_KEY["PMC"]: rankings}
    return {
        "n_items": len(items),
        "n_executed": sum(call.executed for call in calls),
        "indexes": {key: retrieval_block(calls, golds, sources[key], key) for key in C3_INDEXES},
    }


def c3_checks(
    block: Mapping[str, Any], cells: Mapping[str, Any], t1_r: Turn1,
    manifest_r: Sequence[Mapping[str, Any]], rankings: Mapping[str, Any],
    rankings_c3: Mapping[str, Any],
) -> dict[str, Any]:  # fmt: skip
    """C3 inputs: the exact lists equal the frozen ones; the vanilla / pmc_primary rows equal the
    pool term and E2E@1 the turn-2 cells read from their prompt rows."""
    queries = {
        t1_r.calls[item["uid"]]["A"].query
        for item in manifest_r
        if t1_r.calls[item["uid"]]["A"].executed
    }
    exact_bad = [q for q in queries if q in rankings and rankings_c3[q][EXACT_KEY] != rankings[q][EXACT_KEY]]
    cell_bad = [
        f"{label} {name}"
        for label, index in INDEX_KEY.items()
        for name, cell_key in (("e2e_at_10", "pool_term"), ("e2e_at_1", "e2e_at_1"))
        if block["indexes"][index][name]["successes"] != cells[f"R|{label}|A"][cell_key]["successes"]
    ]
    return {
        "c3_exact_lists_equal_frozen_exact": check(sorted(exact_bad), n=len(queries)),
        "c3_van_pmc_rows_equal_cell_pool_and_e1": check(cell_bad, n=4),
    }


def unit_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return (matrix / np.maximum(norms, 1e-12)).astype(np.float32)


def pmc_primary_gap(manifest_r: Sequence[Mapping[str, Any]]) -> np.ndarray:
    """g = mean(T_cal) - mean(DB) in float32 (PREREG v1.2 sec. 4): both feature sets row-normalized,
    T_cal = the caption rows of the 4,000 images outside R."""
    ids = json.loads((PMC_FEATURES / f"{FEATURE_STEM.format(modality='image')}.json").read_text())
    text_ids = json.loads((PMC_FEATURES / f"{FEATURE_STEM.format(modality='text')}.json").read_text())
    if ids != text_ids:
        raise InputError("image and text feature sidecars list different cocoids")
    image = unit_rows(np.load(PMC_FEATURES / f"{FEATURE_STEM.format(modality='image')}.npy").astype(np.float32))
    text = unit_rows(np.load(PMC_FEATURES / f"{FEATURE_STEM.format(modality='text')}.npy").astype(np.float32))
    in_r = {int(item["cocoid"]) for item in manifest_r}
    calibration = np.array([i for i, cocoid in enumerate(ids) if int(cocoid) not in in_r])
    if len(calibration) != len(ids) - len(in_r):
        raise InputError("calibration set size is not the number of images outside R")
    return (text[calibration].mean(axis=0) - image.mean(axis=0)).astype(np.float32)


def c3_direction(gap_norm: float) -> np.ndarray:
    """CL-D3: default_rng(42).standard_normal(512), unit length, scaled to the gap norm (float64)."""
    draw = np.random.default_rng(C3_SEED).standard_normal(C3_DIM)
    return draw / np.linalg.norm(draw) * gap_norm


def c3_direction_values(manifest_r: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    gap_norm = json.loads(INDEXES_META.read_text(encoding="utf-8"))["gap"]["pmc_primary_norm"]
    gap = pmc_primary_gap(manifest_r).astype(np.float64)
    direction = c3_direction(gap_norm)
    as_float32 = direction.astype(np.float32).astype(np.float64)
    return {
        "indexes_meta_gap_norm": gap_norm,
        "gap_norm_recomputed": float(np.linalg.norm(gap)),
        "direction_norm": float(np.linalg.norm(direction)),
        "direction_norm_float32": float(np.linalg.norm(as_float32)),
        "cosine_with_gap": float(direction @ gap / (np.linalg.norm(direction) * np.linalg.norm(gap))),
        "direction_sha256_float32": hashlib.sha256(direction.astype(np.float32).tobytes()).hexdigest(),
        "direction_first3": [float(v) for v in direction[:3]],
    }


def c3_meta_check(mine: Mapping[str, Any]) -> dict[str, Any]:
    """Own draw (c3_direction_values) vs results/cl/c3_meta.json, key by key."""
    gap_ok = abs(mine["gap_norm_recomputed"] - mine["indexes_meta_gap_norm"]) <= GAP_NORM_TOL
    block: dict[str, Any] = {
        "gap_norm_recomputed_equals_indexes_meta": check([] if gap_ok else ["differ"], tol=GAP_NORM_TOL),
    }
    if not C3_META.is_file():
        block["c3_meta_present"] = check([f"{C3_META} does not exist"])
        return block
    meta = json.loads(C3_META.read_text(encoding="utf-8"))
    pairs = {  # c3_meta key -> own value
        "direction_norm": mine["direction_norm"],
        "cosine_to_pmc_primary_gap": mine["cosine_with_gap"],
        "pmc_primary_gap_norm": mine["indexes_meta_gap_norm"],
        **C3_META_CONSTANTS,
    }
    verdicts = {key: [own, meta.get(key), verdict(own, meta.get(key))] for key, own in pairs.items()}
    block["c3_meta_equals_own_draw"] = check(
        [key for key, (_, _, v) in verdicts.items() if v not in ("MATCH", "MATCH~")],
        values={key: {"own": own, "c3_meta": theirs, "verdict": v} for key, (own, theirs, v) in verdicts.items()},
    )
    file_sha = sha256_file(C3_INDEX_FILE) if C3_INDEX_FILE.is_file() else None
    block["c3_index_file_sha256_equals_meta"] = check(
        [] if file_sha is not None and file_sha == meta.get("index_sha256") else ["differ or missing"],
        path=str(C3_INDEX_FILE),
    )
    return block


def cost_extras(run_dir: Path, t2: Mapping[str, dict], t2r: Mapping[str, dict]) -> dict[str, Any]:
    """CL-D3 cost additions: GPU of the turn-2 run, per-call wall-clock over every T2 and T2R row,
    and the rows that hit the 128-token cap."""
    environment = json.loads((run_dir / "environment.json").read_text(encoding="utf-8"))
    seconds = [row["sec"] for row in (*t2.values(), *t2r.values())]
    if not seconds or any(isinstance(s, bool) or not isinstance(s, (int, float)) or s < 0 for s in seconds):
        raise InputError(f"{run_dir}: a T2/T2R row has no valid `sec`")
    ordered = sorted(seconds)
    middle = len(ordered) // 2
    median = ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2
    return {
        "device": environment["preflight"]["gpu_name"],
        "wall_clock_sec_per_call": {
            "n": len(seconds),
            "mean": math.fsum(seconds) / len(seconds),
            "median": median,
        },
        "hit_cap": {
            "T2": sum(row.get("hit_cap") is True for row in t2.values()),
            "T2R": sum(row.get("hit_cap") is True for row in t2r.values()),
        },
    }


# --------------------------------------------------------------------------- turn 1, 9B rows


def turn1_hypotheses(
    t1_r: Turn1, t1_n: Turn1, manifest_r: Sequence[Mapping[str, Any]],
    manifest_n: Sequence[Mapping[str, Any]], rankings: Mapping[str, Any],
) -> dict[str, Any]:  # fmt: skip
    """e2e_results.json arms.qwen35_9b.hypotheses: E2E@10 on the R set (1,000), No-Call FPR on N."""

    def e2e10(config: str, index: str) -> np.ndarray:
        hits = []
        for item in manifest_r:
            call = t1_r.calls[item["uid"]][config]
            hits.append(call.executed and str(item["cocoid"]) in top10(rankings, call.query, index))
        return np.array(hits, bool)

    van_a, pmc_a = e2e10("A", "Van"), e2e10("A", "PMC")
    van_b, pmc_b = e2e10("PRIMARY", "Van"), e2e10("PRIMARY", "PMC")
    false_a, false_b = (
        np.array([is_false_call(t1_n.raws[item["uid"]][cfg]) for item in manifest_n], bool)
        for cfg in ("A", "PRIMARY")
    )
    comparisons = {
        "H1_A": paired(pmc_a, van_a),
        "H1_B": paired(pmc_b, van_b),
        "H2_Van": paired(van_b, van_a),
        "H2_PMC": paired(pmc_b, pmc_a),
        "H3": interaction(pmc_b, pmc_a, van_b, van_a),
        "H4": paired(false_b, false_a),
        "combined": paired(pmc_b, van_a),
    }
    adjusted, reject = holm([comparisons[key]["p_mcnemar"] for key in FAMILY], HOLM_ALPHA)
    holm_of = {key: (p, r) for key, p, r in zip(FAMILY, adjusted, reject)}
    return {
        "metric": f"E2E@{TOP_K}",
        "b_config": "PRIMARY",
        "indexes": {"van": INDEX_KEY["Van"], "pmc": INDEX_KEY["PMC"]},
        "cells": {
            "van_A": cell_summary(van_a),
            "pmc_A": cell_summary(pmc_a),
            "van_B": cell_summary(van_b),
            "pmc_B": cell_summary(pmc_b),
        },
        "comparisons": {
            key: {
                **comp,
                "holm_p": holm_of[key][0] if key in holm_of else None,
                "significant": holm_of[key][1] if key in holm_of else None,
            }
            for key, comp in comparisons.items()
        },
        "holm": {"alpha": HOLM_ALPHA, "family": list(FAMILY)},
    }


# --------------------------------------------------------------------------- run


def frozen_helper_checks(manifest_r: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Own seeded draws equal the frozen e2e/turn2.py helpers; own TOOLS equal e2e.config.TOOLS."""
    from e2e import config  # noqa: PLC0415  (constants module; used for this equality only)

    n = len(manifest_r)
    return {
        "c1_draws_equal_turn2_helper": check(
            [] if c1_permutations(n) == turn2.shuffle_permutations(n) else ["differ"], n=n
        ),
        "c2_draws_equal_turn2_helper": check(
            [] if c2_positions(n) == turn2.oracle_positions(n) else ["differ"], n=n
        ),
        "tools_equal_config": check([] if TOOLS == config.TOOLS else ["differ"]),
    }


def run(arms: Sequence[str], cl_run_dir: str, gen_root: Path, nbest_dir: Path, skip_t1: bool) -> int:
    manifest_r = read_jsonl(RESULTS / "manifest_R.jsonl")
    manifest_n = read_jsonl(RESULTS / "manifest_N.jsonl")
    exclusions_path = RESULTS / "cl" / "gate2_exclusions.json"
    exclusions = load_exclusions(exclusions_path, manifest_r)
    ranking_paths = [RESULTS / "rankings.jsonl", RESULTS / "cl" / "rankings_cl.jsonl"]
    rankings = load_rankings(ranking_paths)
    descriptions = load_descriptions(RESULTS / "cl" / "descriptions.jsonl")
    rankings_c3 = (
        load_rankings([C3_RANKINGS], keys=(EXACT_KEY, C3_KEY)) if C3_RANKINGS.is_file() else None
    )
    tr_r = {item["uid"]: transcripts_r(item, nbest_dir) for item in manifest_r}
    tr_n = {item["uid"]: transcripts_n(item) for item in manifest_n}
    inputs = [RESULTS / "manifest_R.jsonl", RESULTS / "manifest_N.jsonl", exclusions_path,
              RESULTS / "cl" / "descriptions.jsonl", *ranking_paths]  # fmt: skip
    out: dict[str, Any] = {
        "schema": "pmc_sharp_e2e independent recompute v1",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "cl_results": {"arms": {}},
        "e2e_results": {"arms": {}},
        "extra": {},
        "skipped": {},
        "checks": {"frozen_helpers": frozen_helper_checks(manifest_r)},
    }
    turn1: dict[str, tuple[Turn1, Turn1]] = {}
    for arm in list(dict.fromkeys(arms)):
        t1_r = load_turn1(arm, "R", manifest_r, tr_r, gen_root)
        t1_n = load_turn1(arm, "N", manifest_n, tr_n, gen_root)
        turn1[arm] = (t1_r, t1_n)
        prompts_path = RESULTS / "cl" / f"prompts_turn2_{arm}.jsonl"
        rows = read_jsonl(prompts_path)
        expected = expected_cells(
            arm, manifest_r, manifest_n, exclusions, t1_r, t1_n, rankings, tr_r, tr_n
        )
        checks: dict[str, Any] = {
            "turn1_R": t1_r.checks,
            "turn1_N": t1_n.checks,
            "prompts": audit_prompts(rows, expected, descriptions),
        }
        inputs += [prompts_path] + [gen_root / arm / f"{p}_{s}.jsonl" for p in ("A", "B", "gate") for s in ("R", "N")]
        run_dir = Path(cl_run_dir.format(arm=arm))
        if (run_dir / "T2.jsonl").is_file():
            t2 = index_rows(read_jsonl(run_dir / "T2.jsonl"), "prompt_hash", f"{arm} T2")
            t2r_path = run_dir / "T2R.jsonl"
            t2r = index_rows(read_jsonl(t2r_path), "prompt_hash", f"{arm} T2R") if t2r_path.is_file() else {}
            checks["generations"] = audit_generations(arm, rows, t2, t2r)
            block, extra = score_cl_arm(arm, manifest_r, exclusions, rows, t2, t2r)
            block["cost_run"] = cost_extras(run_dir, t2, t2r)
            inputs.append(run_dir / "environment.json")
            if rankings_c3 is not None:
                c3 = c3_control(manifest_r, exclusions, t1_r, rankings, rankings_c3)
                block["controls"] = {**block["controls"], "C3": c3}
                checks["c3"] = c3_checks(c3, block["cells"], t1_r, manifest_r, rankings, rankings_c3)
            else:
                out["skipped"][f"{arm} C3"] = f"{C3_RANKINGS} does not exist"
            out["cl_results"]["arms"][arm] = block
            out["extra"][arm] = extra
            inputs += [run_dir / "T2.jsonl", t2r_path]
        else:
            out["skipped"][arm] = f"turn 2 not scored: {run_dir / 'T2.jsonl'} does not exist"
        out["checks"][arm] = checks
    if not skip_t1:
        if T1_ARM not in turn1:
            turn1[T1_ARM] = (
                load_turn1(T1_ARM, "R", manifest_r, tr_r, gen_root),
                load_turn1(T1_ARM, "N", manifest_n, tr_n, gen_root),
            )
            out["checks"][f"{T1_ARM}_turn1_only"] = {
                "turn1_R": turn1[T1_ARM][0].checks, "turn1_N": turn1[T1_ARM][1].checks
            }
            inputs += [gen_root / T1_ARM / f"{p}_{s}.jsonl" for p in ("A", "B", "gate") for s in ("R", "N")]
        out["e2e_results"]["arms"][T1_ARM] = {
            "hypotheses": turn1_hypotheses(*turn1[T1_ARM], manifest_r, manifest_n, rankings)
        }
    c3_values = c3_direction_values(manifest_r)
    out["extra"]["c3_direction"] = c3_values
    out["checks"]["c3_direction"] = c3_meta_check(c3_values)
    inputs += [INDEXES_META, C3_RANKINGS, C3_META]
    out["checks"]["statistics"] = {
        "own_percentile_equals_numpy": check(
            [] if max(_PERCENTILE_GAPS, default=0.0) == 0.0 else ["differ"],
            n=len(_PERCENTILE_GAPS), max_abs_gap=max(_PERCENTILE_GAPS, default=0.0),
        ),
        "own_mcnemar_equals_scipy_binomtest": check(
            [] if max(_MCNEMAR_GAPS, default=0.0) < 1e-9 else ["differ"],
            n=len(_MCNEMAR_GAPS), max_rel_gap=max(_MCNEMAR_GAPS, default=0.0),
        ),
    }
    out["inputs_sha256"] = {str(p): sha256_file(p) for p in sorted(set(inputs)) if p.is_file()}
    out["code_sha256"] = sha256_file(Path(__file__))
    RECOMPUTE_JSON.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    report_status(out)
    return 0


def failed_checks(tree: Mapping[str, Any], prefix: str = "") -> list[str]:
    failed = []
    for key, value in tree.items():
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(value, Mapping) and "pass" in value:
            failed += [] if value["pass"] else [path]
        elif isinstance(value, Mapping):
            failed += failed_checks(value, path)
    return failed


def count_checks(tree: Mapping[str, Any]) -> int:
    return sum(
        1 if isinstance(v, Mapping) and "pass" in v else count_checks(v) if isinstance(v, Mapping) else 0
        for v in tree.values()
    )


def report_status(out: Mapping[str, Any]) -> None:
    """Status only: which sections were computed and which integrity checks failed. No metric."""
    for arm, block in out["cl_results"]["arms"].items():
        print(f"[{arm}] turn 2 recomputed: {len(block['cells'])} cells", flush=True)
    for arm, why in out["skipped"].items():
        print(f"[{arm}] {why}", flush=True)
    for arm in out["e2e_results"]["arms"]:
        print(f"[{arm}] turn-1 hypothesis rows recomputed", flush=True)
    failed = failed_checks(out["checks"])
    print(f"integrity checks: {count_checks(out['checks']) - len(failed)}/{count_checks(out['checks'])} pass", flush=True)
    for path in failed:
        print(f"  FAILED {path}", flush=True)
    print(f"wrote {RECOMPUTE_JSON}", flush=True)


# --------------------------------------------------------------------------- compare


def flatten(value: Any, path: str, out: dict[str, Any]) -> None:
    if isinstance(value, Mapping):
        if not value:
            out[path] = {}
        for key, sub in value.items():
            if key not in LABEL_KEYS:
                flatten(sub, f"{path}.{key}" if path else str(key), out)
    elif isinstance(value, list):
        if not value:
            out[path] = []
        for i, sub in enumerate(value):
            flatten(sub, f"{path}[{i}]", out)
    else:
        out[path] = value


def verdict(mine: Any, theirs: Any) -> str:
    if isinstance(mine, bool) or isinstance(theirs, bool):
        return "MATCH" if type(mine) is type(theirs) and mine == theirs else "MISMATCH"
    if isinstance(mine, (int, float)) and isinstance(theirs, (int, float)):
        if mine == theirs:
            return "MATCH"
        return "MATCH~" if abs(mine - theirs) <= COMPARE_TOL * max(1.0, abs(theirs)) else "MISMATCH"
    return "MATCH" if mine == theirs else "MISMATCH"


def shown(value: Any) -> str:
    return repr(value) if isinstance(value, float) else json.dumps(value)


def compare_tree(section: str, mine: Any, theirs: Any) -> list[tuple[str, str, str, str]]:
    flat_mine: dict[str, Any] = {}
    flat_theirs: dict[str, Any] = {}
    flatten(mine, section, flat_mine)
    flatten(theirs, section, flat_theirs)
    lines = []
    for path in sorted(set(flat_mine) | set(flat_theirs)):
        if path not in flat_theirs:
            lines.append((path, shown(flat_mine[path]), "-", "ABSENT IN JSON"))
        elif path not in flat_mine:
            lines.append((path, "-", shown(flat_theirs[path]), "NOT RECOMPUTED"))
        else:
            lines.append((path, shown(flat_mine[path]), shown(flat_theirs[path]),
                          verdict(flat_mine[path], flat_theirs[path])))  # fmt: skip
    return lines


def md_cell(text: str) -> str:
    return text.replace("|", "\\|")


def compare(recompute_path: Path, cl_path: Path, e2e_path: Path, out_path: Path) -> int:
    mine = json.loads(recompute_path.read_text(encoding="utf-8"))
    sections: dict[str, list[tuple[str, str, str, str]]] = {}
    sources = {str(recompute_path): sha256_file(recompute_path)}
    if cl_path.is_file():
        theirs = json.loads(cl_path.read_text(encoding="utf-8"))
        sources[str(cl_path)] = sha256_file(cl_path)
        for arm in sorted(set(mine["cl_results"]["arms"]) | set(theirs["arms"])):
            sections[f"cl {arm}"] = compare_tree(
                f"arms.{arm}", mine["cl_results"]["arms"].get(arm), theirs["arms"].get(arm)
            )
    t1_mine = mine["e2e_results"]["arms"].get(T1_ARM)
    if t1_mine is not None and e2e_path.is_file():
        theirs = json.loads(e2e_path.read_text(encoding="utf-8"))
        sources[str(e2e_path)] = sha256_file(e2e_path)
        sections[f"turn-1 {T1_ARM}"] = compare_tree(
            f"arms.{T1_ARM}.hypotheses", t1_mine["hypotheses"],
            theirs["arms"][T1_ARM]["hypotheses"],
        )
    kinds = ("MATCH", "MATCH~", "MISMATCH", "NOT RECOMPUTED", "ABSENT IN JSON")
    text = [
        "# Independent recompute vs scorer JSON",
        "",
        f"Generated {datetime.now(timezone.utc).isoformat(timespec='seconds')} by "
        "results/cl/_independent/recompute.py compare.",
        "",
        "Verdicts: MATCH = identical value; MATCH~ = |diff| <= 1e-12 x max(1, |JSON|); MISMATCH;",
        "NOT RECOMPUTED = leaf only in the scorer JSON; ABSENT IN JSON = leaf only in this recompute.",
        f"Keys {', '.join(LABEL_KEYS)} hold text labels and are not compared.",
        "",
        "Sources (sha256):",
        *[f"- `{path}` {digest}" for path, digest in sources.items()],
        "",
        "## Summary",
        "",
        "| section | leaves | " + " | ".join(kinds) + " |",
        "|---|---|" + "---|" * len(kinds),
    ]
    for name, lines in sections.items():
        counts = [sum(line[3] == kind for line in lines) for kind in kinds]
        text.append(f"| {name} | {len(lines)} | " + " | ".join(map(str, counts)) + " |")
    problems = [(name, line) for name, lines in sections.items() for line in lines
                if line[3] not in ("MATCH", "MATCH~")]  # fmt: skip
    text += ["", "## Not MATCH (every line whose verdict is not MATCH / MATCH~)", ""]
    text += ["| path | yours | JSON | verdict |", "|---|---|---|---|"]
    text += [f"| `{md_cell(p)}` | {md_cell(m)} | {md_cell(t)} | {v} |" for _, (p, m, t, v) in problems]
    if not problems:
        text.append("| (none) | | | |")
    for name, lines in sections.items():
        text += ["", f"## {name}: every compared quantity", "", "| path | yours | JSON | verdict |",
                 "|---|---|---|---|"]  # fmt: skip
        text += [f"| `{md_cell(p)}` | {md_cell(m)} | {md_cell(t)} | {v} |" for p, m, t, v in lines]
    out_path.write_text("\n".join(text) + "\n", encoding="utf-8")
    for name, lines in sections.items():
        counts = {kind: sum(line[3] == kind for line in lines) for kind in kinds}
        print(f"[{name}] {len(lines)} leaves: {counts}", flush=True)
    print(f"wrote {out_path}", flush=True)
    return 0


# --------------------------------------------------------------------------- cli


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run_cmd = commands.add_parser("run", help="write recompute.json")
    run_cmd.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    run_cmd.add_argument("--cl-run-dir", default=str(DATA_ROOT / "gen" / "cl" / "{arm}"))
    run_cmd.add_argument("--gen-root", type=Path, default=DATA_ROOT / "gen")
    run_cmd.add_argument("--nbest-r", type=Path, default=DATA_ROOT / "nbest" / "R")
    run_cmd.add_argument("--skip-turn1-9b", action="store_true")
    cmp_cmd = commands.add_parser("compare", help="write compare.md")
    cmp_cmd.add_argument("--recompute", type=Path, default=RECOMPUTE_JSON)
    cmp_cmd.add_argument("--cl-results", type=Path, default=CL_RESULTS_JSON)
    cmp_cmd.add_argument("--e2e-results", type=Path, default=E2E_RESULTS_JSON)
    cmp_cmd.add_argument("--out", type=Path, default=COMPARE_MD)
    args = parser.parse_args(argv)
    try:
        if args.command == "run":
            return run(args.arms, args.cl_run_dir, args.gen_root, args.nbest_r, args.skip_turn1_9b)
        return compare(args.recompute, args.cl_results, args.e2e_results, args.out)
    except InputError as error:
        print(f"INPUT ERROR: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
