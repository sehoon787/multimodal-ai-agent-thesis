"""Verified inputs of the scorer (e2e.score): manifests, generation rows, gate files, final calls and
the rankings file. Nothing incomplete passes: every check raises CompletenessError.

For one arm (`load_arm`): each R/N uid has an A row and each R uid a text-oracle row; every row was
generated from the prompt rebuilt from the current N-bests (agent.gate_item for A, the escalation
prompt for B, agent.textoracle_prompt); both gates recomputed from the A outputs equal the gate
files; exactly the plain-gate escalations have a B row. A rankings row is required for every
executed query (`Rankings.lookup`). results/rankings.jsonl rows are keyed by the sha256 of the
query's UTF-8 bytes (e2e.retrieval_core).

Final call = vab.parse_tool_call(policy.final_raw(...)); positional arguments are resolved against
the called tool's signature (vab._resolve_positional). As everywhere in SHARP it is the FIRST call
of the output. `executed` means: name == search_images and `query` is a non-empty str.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

from e2e import agent, config, policy
from e2e.sharp_bridge import vab

SETS = agent.SETS
SEARCH_IMAGES = "search_images"
TEXT_ORACLE = "textoracle"
GEN_PHASES = ("A_R", "A_N", "A_textoracle_R", "B_R", "B_N")
ROW_KEYS = (
    "uid",
    "phase",
    "prompt_hash",
    "model_id",
    "output",
    "n_prompt_tok",
    "n_gen_tok",
    "hit_cap",
    "sec",
)
INDEX_NAMES = ("vanilla", "pmc_primary", "pmc_thesiscal")  # e2e.retrieval_core
OPS = ("norerank", "rerank")
INDEX_KEYS = tuple(f"{name}@{op}" for name in INDEX_NAMES for op in OPS)
RANK_KEYS = ("exact", *INDEX_KEYS)


class CompletenessError(RuntimeError):
    """An input of the scorer is missing, stale or inconsistent: nothing is scored."""


# --------------------------------------------------------------------------- small helpers


def sha256_hex(text: str) -> str:
    """The rankings key of a query: sha256 of its UTF-8 bytes."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path) -> Any:
    if not path.is_file():
        raise CompletenessError(f"{path} does not exist")
    return json.loads(path.read_text(encoding="utf-8"))


def results_path(name: str) -> Path:
    return config.RESULTS_DIR / name


def as_stored(row: Mapping[str, Any]) -> Any:
    """`row` as it reads back from a jsonl file written by agent.dump_jsonl."""
    return json.loads(json.dumps(row, default=repr))


def check_uids(where: str, have: Iterable[str], want: Sequence[str], hint: str) -> None:
    """Raise unless `have` and `want` are the same uids."""
    have_set = set(have)
    missing = [uid for uid in want if uid not in have_set]
    extra = sorted(have_set - set(want))
    if missing or extra:
        raise CompletenessError(
            f"{where}: {len(missing)} missing (e.g. {missing[:3]}), {len(extra)} unexpected "
            f"(e.g. {extra[:3]}); {hint}"
        )


# --------------------------------------------------------------------------- manifests


@dataclass(frozen=True)
class Manifests:
    r: tuple[dict[str, Any], ...]
    n: tuple[dict[str, Any], ...]

    def items(self, set_name: str) -> tuple[dict[str, Any], ...]:
        return self.r if set_name == "R" else self.n


def check_manifest(set_name: str, rows: Sequence[Mapping[str, Any]]) -> None:
    where = f"manifest_{set_name}.jsonl"
    uids = [row["uid"] for row in rows]
    if not rows:
        raise CompletenessError(f"{where} has no rows")
    if len(set(uids)) != len(uids):
        raise CompletenessError(f"{where} repeats a uid")
    if set_name == "N":
        return
    for row in rows:
        if not (isinstance(row["cocoid"], int) and not isinstance(row["cocoid"], bool)):
            raise CompletenessError(f"{where}: cocoid of {row['uid']} is not an int")
        if not vab.norm(row["gold_caption"]):
            raise CompletenessError(f"{where}: gold caption of {row['uid']} is empty after norm")


def load_manifests() -> Manifests:
    r, n = (tuple(agent.load_manifest(set_name)) for set_name in SETS)
    check_manifest("R", r)
    check_manifest("N", n)
    return Manifests(r, n)


# --------------------------------------------------------------------------- one arm


def check_row_types(path: Path, row: Mapping[str, Any]) -> None:
    def number(value: Any) -> bool:
        return isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0

    ok = (
        isinstance(row["output"], str)
        and isinstance(row["hit_cap"], bool)
        and number(row["n_prompt_tok"])
        and number(row["n_gen_tok"])
        and number(row["sec"])
    )
    if not ok:
        raise CompletenessError(f"{path}: row of {row['uid']} has a malformed field")


def read_phase(arm: str, phase: str) -> dict[str, dict[str, Any]]:
    """The checked rows of one generation file by uid ({} when the file does not exist)."""
    path = agent.phase_path(arm, phase)
    rows: dict[str, dict[str, Any]] = {}
    for row in agent.read_generation_rows(path):
        missing = [key for key in ROW_KEYS if key not in row]
        if missing:
            raise CompletenessError(f"{path}: row of {row.get('uid')} lacks {missing}")
        if row["phase"] != phase or row["model_id"] != config.BACKBONES[arm]:
            raise CompletenessError(
                f"{path}: row of {row['uid']} is phase {row['phase']!r}, model {row['model_id']!r}"
            )
        if row["uid"] in rows:
            raise CompletenessError(f"{path}: uid {row['uid']} appears twice")
        check_row_types(path, row)
        rows[row["uid"]] = row
    return rows


def read_gate_file(arm: str, set_name: str) -> dict[str, dict[str, Any]]:
    path = agent.phase_path(arm, f"gate_{set_name}")
    if not path.is_file():
        raise CompletenessError(
            f"{path} does not exist; run `python -m e2e.agent gate --arm {arm} --set {set_name}`"
        )
    rows: dict[str, dict[str, Any]] = {}
    for row in agent.read_jsonl(path):
        if row["uid"] in rows:
            raise CompletenessError(f"{path}: uid {row['uid']} appears twice")
        rows[row["uid"]] = row
    return rows


@dataclass(frozen=True)
class ArmData:
    """One arm's verified generations and gate decisions."""

    arm: str
    gen: Mapping[str, Mapping[str, dict[str, Any]]]  # phase -> uid -> row
    gate: Mapping[str, Mapping[str, dict[str, Any]]]  # set -> uid -> gate row


def recompute_gates(
    arm: str,
    set_name: str,
    items: Sequence[Mapping[str, Any]],
    a_rows: Mapping[str, Mapping[str, Any]],
    stored: Mapping[str, Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Recompute both gates of every item from its A output and N-best and require them to equal
    the gate file. Returns the escalation row (prompt_hash, prompt) of every plain-gate escalation."""
    escalation: dict[str, dict[str, Any]] = {}
    for item in items:
        uid = item["uid"]
        transcripts = agent.transcripts_for(set_name, item)
        if transcripts is None:
            raise CompletenessError(f"[{arm}] no N-best file for {set_name} item {uid}")
        try:
            gate_row, escalation_row = agent.gate_item(
                a_rows[uid], transcripts, config.BACKBONES[arm]
            )
        except agent.StaleRowError as error:
            raise CompletenessError(f"[{arm}] A_{set_name}: {error}") from error
        if as_stored(gate_row) != stored[uid]:
            raise CompletenessError(
                f"[{arm}] gate_{set_name}: the stored decision for {uid} differs from the one "
                f"recomputed from its A output and N-best: stored {stored[uid]}, recomputed "
                f"{as_stored(gate_row)}"
            )
        if escalation_row is not None:
            escalation[uid] = escalation_row
    return escalation


def check_b_rows(
    arm: str,
    set_name: str,
    b_rows: Mapping[str, Mapping[str, Any]],
    escalation: Mapping[str, Mapping[str, Any]],
) -> None:
    """B rows exist for exactly the plain-gate escalations, each from the current escalation prompt."""
    check_uids(
        f"[{arm}] B_{set_name} rows vs the plain-gate escalations",
        b_rows,
        list(escalation),
        f"run `python -m e2e.agent gen-B --arm {arm} --set {set_name}`",
    )
    stale = [
        uid for uid, row in b_rows.items() if row["prompt_hash"] != escalation[uid]["prompt_hash"]
    ]
    if stale:
        raise CompletenessError(
            f"[{arm}] B_{set_name}: {len(stale)} row(s) were generated from another escalation "
            f"prompt (e.g. {stale[:3]})"
        )


def check_textoracle_rows(
    arm: str, items: Sequence[Mapping[str, Any]], rows: Mapping[str, Mapping[str, Any]]
) -> None:
    check_uids(
        f"[{arm}] A_textoracle_R rows",
        rows,
        [item["uid"] for item in items],
        f"run `python -m e2e.agent gen-textoracle --arm {arm}`",
    )
    model_id = config.BACKBONES[arm]
    stale = [
        item["uid"]
        for item in items
        if rows[item["uid"]]["prompt_hash"]
        != vab.prompt_hash(agent.textoracle_prompt(item), model_id)
    ]
    if stale:
        raise CompletenessError(
            f"[{arm}] A_textoracle_R: {len(stale)} row(s) were generated from another prompt "
            f"(e.g. {stale[:3]})"
        )


def load_arm(arm: str, manifests: Manifests) -> ArmData:
    """Read and verify everything an arm contributes; raises CompletenessError on any gap."""
    gen = {phase: read_phase(arm, phase) for phase in GEN_PHASES}
    gates: dict[str, dict[str, dict[str, Any]]] = {}
    for set_name in SETS:
        items = manifests.items(set_name)
        uids = [item["uid"] for item in items]
        check_uids(
            f"[{arm}] A_{set_name} rows",
            gen[f"A_{set_name}"],
            uids,
            f"run `python -m e2e.agent gen-A --arm {arm} --set {set_name}`",
        )
        stored = read_gate_file(arm, set_name)
        check_uids(
            f"[{arm}] gate_{set_name} rows",
            stored,
            uids,
            f"run `python -m e2e.agent gate --arm {arm} --set {set_name}`",
        )
        escalation = recompute_gates(arm, set_name, items, gen[f"A_{set_name}"], stored)
        check_b_rows(arm, set_name, gen[f"B_{set_name}"], escalation)
        gates[set_name] = stored
    check_textoracle_rows(arm, manifests.r, gen["A_textoracle_R"])
    return ArmData(arm, gen, gates)


# --------------------------------------------------------------------------- calls


class Call(NamedTuple):
    """The first call of a final raw output: its name and its `query` argument (None when absent)."""

    name: str | None
    query: Any

    @property
    def executed(self) -> bool:
        return self.name == SEARCH_IMAGES and isinstance(self.query, str) and self.query != ""


def resolve_call(raw: str) -> Call:
    """Parse `raw`; positional arguments are mapped onto the called tool's declared parameters."""
    parsed = vab.parse_tool_call(raw)
    if parsed is None:
        return Call(None, None)
    signature = next((tool for tool in config.TOOLS if tool["name"] == parsed["name"]), {})
    args = vab._resolve_positional(parsed["args"], signature)
    return Call(parsed["name"], args.get("query"))


def final_raws(data: ArmData, set_name: str, uids: Sequence[str]) -> dict[str, list[str]]:
    """Final raw output of every uid under each config (R adds the text oracle), in `uids` order."""
    a_rows, b_rows = data.gen[f"A_{set_name}"], data.gen[f"B_{set_name}"]
    gates = data.gate[set_name]

    def raw(name: str, uid: str) -> str:
        b_row = b_rows.get(uid)
        return policy.final_raw(
            name,
            a_rows[uid]["output"],
            b_row["output"] if b_row else None,
            gates[uid]["plain"],
            gates[uid]["a1"],
            policy.record(uid),
            config.PRIMARY_BY_ARM[data.arm],
        )

    raws = {name: [raw(name, uid) for uid in uids] for name in policy.CONFIG_NAMES}
    if set_name == "R":
        text_oracle_rows = data.gen["A_textoracle_R"]
        raws[TEXT_ORACLE] = [text_oracle_rows[uid]["output"] for uid in uids]
    return raws


def r_calls(data: ArmData, items: Sequence[Mapping[str, Any]]) -> dict[str, list[Call]]:
    """The final call of every R item under each config and the text oracle."""
    raws = final_raws(data, "R", [item["uid"] for item in items])
    return {phase: [resolve_call(raw) for raw in outputs] for phase, outputs in raws.items()}


def executed_queries(calls: Mapping[str, Sequence[Call]]) -> set[str]:
    """The distinct queries of the calls that execute search_images, over every phase."""
    return {call.query for phase_calls in calls.values() for call in phase_calls if call.executed}


# --------------------------------------------------------------------------- rankings


@dataclass(frozen=True)
class Rankings:
    """results/rankings.jsonl rows by sha256 of the query text."""

    rows: Mapping[str, Mapping[str, Any]]

    def lookup(self, texts: Sequence[str | None]) -> list[Mapping[str, Any] | None]:
        """The row of every text (None stays None); raises if a text has no row."""
        missing = [text for text in texts if text is not None and sha256_hex(text) not in self.rows]
        if missing:
            raise CompletenessError(
                f"{len(missing)} executed quer{'y' if len(missing) == 1 else 'ies'} without a "
                f"rankings row (e.g. {missing[:3]}); run `python -m e2e.score collect`, then "
                "`python -m e2e.retrieval rank` (qwen35_9b texts: "
                "`python -m e2e.retrieval rank-missing --arm qwen35_9b`)"
            )
        return [None if text is None else self.rows[sha256_hex(text)] for text in texts]


def check_ranking_row(where: str, row: Mapping[str, Any]) -> None:
    if not isinstance(row.get("text"), str) or sha256_hex(row["text"]) != row.get("text_sha256"):
        raise CompletenessError(f"{where}: text_sha256 does not match its text")
    for key in RANK_KEYS:
        ranked = row.get(key)
        ok = (
            isinstance(ranked, list)
            and len(ranked) == config.TOPK_EVAL
            and len(set(ranked)) == len(ranked)
            and all(isinstance(cocoid, int) and not isinstance(cocoid, bool) for cocoid in ranked)
        )
        if not ok:
            raise CompletenessError(f"{where}: `{key}` is not {config.TOPK_EVAL} distinct cocoids")


def load_rankings(path: Path, *extra_paths: Path) -> Rankings:
    """`path` (required) plus every `extra_paths` file that exists (results/cl/rankings_cl.jsonl).
    A text in two files must have identical rankings; within one file a repeat is an error."""
    rows = dict(read_rankings_file(path))
    for extra in extra_paths:
        if not extra.is_file():
            continue
        for digest, row in read_rankings_file(extra).items():
            if digest in rows and any(rows[digest][key] != row[key] for key in RANK_KEYS):
                raise CompletenessError(f"{extra} ranks text_sha256 {digest} differently from {path}")
            rows.setdefault(digest, row)
    return Rankings(rows)


def read_rankings_file(path: Path) -> dict[str, Mapping[str, Any]]:
    if not path.is_file():
        raise CompletenessError(
            f"{path} does not exist; run `python -m e2e.score collect`, then "
            "`python -m e2e.retrieval rank --in results/queries_to_rank.jsonl "
            "--out results/rankings.jsonl`"
        )
    rows: dict[str, Mapping[str, Any]] = {}
    for number, line in enumerate(path.read_bytes().decode("utf-8").split("\n"), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        check_ranking_row(f"{path}:{number}", row)
        if row["text_sha256"] in rows:
            raise CompletenessError(f"{path}:{number} repeats text_sha256 {row['text_sha256']}")
        rows[row["text_sha256"]] = row
    return rows
