#!/usr/bin/env python3
"""Turn-2 generation of the closed-loop experiment for one arm (PREREG_CL secs. 4, 8, 9), on the
generation path of turn 1: e2e.agent.LocalRunner (fp16 on SHARP_SLU_DEVICE, greedy,
max_new_tokens 128, enable_thinking=False for Qwen3.5). colab/driver.py --stage cl runs it on the
VM from the unpacked bundle; it runs the same way on the Mac.

  python colab/cl_gen.py equivalence --arm ARM --prompts P --out FILE
  python colab/cl_gen.py t2  --arm ARM --prompts P --out-dir DIR [--limit K]
  python colab/cl_gen.py t2r --arm ARM --prompts P --out-dir DIR [--limit K]

P is results/cl/prompts_turn2_<arm>.jsonl (e2e.turn2_prompts): rows {prompt_hash, prompt, uid,
cells, candidate_ids, requery_eligible} with prompt_hash = sha256(prompt)[:16]. A prompt shared by
several rows is generated once. --limit K takes the first K unique prompts in file order (smoke).

  equivalence  the first 10 unique prompts through the local runner and through
               vab_colab_batch.generate (e2e.sharp_bridge.generate), byte for byte -> FILE
  t2           every unique prompt once -> DIR/T2.jsonl
               {prompt_hash, output, n_prompt_tok, n_gen_tok, hit_cap, sec, model_id}
  t2r          one re-query (turn2.build_turn2_requery_prompt) for every requery_eligible prompt
               whose T2 output parses INVALID (turn2.parse_turn2 with vab.parse_tool_call)
               -> DIR/T2R.jsonl {prompt_hash, requery_prompt_hash, output, n_prompt_tok, ...}

Both phases are resume-safe: a prompt_hash already in the file is skipped; a row that belongs to
no prompt of P (or a re-query row whose prompt no longer matches its T2 output) is an error, never
mixed in; a torn last line (a VM lost mid-write) is dropped before anything is appended. A progress
line every 25 rows gives the elapsed seconds.

Everything above the commands loads neither thesis repo's `src` (e2e.config and e2e.turn2 only),
so the launcher, validate_gen.py and tests/common import it; e2e.agent and SHARP's vab are
imported by the commands.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import os
import sys
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Protocol

EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
if str(EXPERIMENT_ROOT) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_ROOT))

from e2e import config, turn2  # noqa: E402 - neither loads a thesis repo's `src`

T2_FILE, T2R_FILE = "T2.jsonl", "T2R.jsonl"
EQUIVALENCE_N = 10
PROGRESS_EVERY = 25
HASH_CHARS = 16
PROMPT_KEYS = ("prompt_hash", "prompt", "uid", "cells", "candidate_ids", "requery_eligible")
MAX_LISTED = 5  # prompt hashes named per problem

ParseFn = Callable[[str], Mapping[str, Any] | None]
Out = Callable[[str], None]


def say(message: str) -> None:
    print(message, flush=True)


class PromptsError(ValueError):
    """The prompts file breaks the contract of e2e.turn2_prompts."""


class StaleRowError(RuntimeError):
    """A written row belongs to no prompt of the prompts file, or to an older T2 output."""


class Generation(Protocol):
    output: str
    n_prompt_tok: int
    n_gen_tok: int
    hit_cap: bool
    sec: float


class Runner(Protocol):
    def generate(self, prompt: str) -> Generation: ...


# --------------------------------------------------------------------------- the prompts


@dataclass(frozen=True)
class Prompt:
    """One unique turn-2 prompt: what T2 generates once."""

    prompt_hash: str
    prompt: str
    candidate_ids: tuple[str, ...]
    requery_eligible: bool


@dataclass(frozen=True)
class Job:
    """One generation. `key` is the row's prompt_hash: the T2 prompt's, also for a re-query."""

    key: str
    prompt: str
    extra: tuple[tuple[str, str], ...] = ()  # fields written right after prompt_hash


def prompt_hash(text: str) -> str:
    """The producer's key (e2e.turn2_prompts.prompt_hash): sha256(text)[:16] in hex."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:HASH_CHARS]


def default_prompts(arm: str) -> Path:
    """results/cl/prompts_turn2_<arm>.jsonl: what e2e.turn2_prompts writes, e2e.score_cl reads."""
    return Path(config.RESULTS_DIR) / "cl" / f"prompts_turn2_{arm}.jsonl"


def row_problem(row: Any) -> str | None:
    """Why one prompts row breaks the contract, or None."""
    if not isinstance(row, dict) or not set(PROMPT_KEYS) <= set(row):
        return f"a row needs the keys {', '.join(PROMPT_KEYS)}"
    ids, cells = row["candidate_ids"], row["cells"]
    checks = {
        "prompt is not a non-empty string": isinstance(row["prompt"], str) and bool(row["prompt"]),
        "uid is not a string": isinstance(row["uid"], str),
        f"candidate_ids is not a list of {turn2.K} strings": (
            isinstance(ids, list) and len(ids) == turn2.K and all(isinstance(i, str) for i in ids)
        ),
        "cells is not a non-empty list of strings": (
            isinstance(cells, list) and bool(cells) and all(isinstance(c, str) for c in cells)
        ),
        "requery_eligible is not a boolean": isinstance(row["requery_eligible"], bool),
    }
    failed = [problem for problem, ok in checks.items() if not ok]
    if failed:
        return failed[0]
    if row["prompt_hash"] != prompt_hash(row["prompt"]):
        return "prompt_hash is not sha256(prompt)[:16]"
    return None


def read_prompts(path: Path) -> list[dict[str, Any]]:
    """Every row of a prompts file, each checked (PromptsError names the first bad line)."""
    if not path.is_file():
        raise PromptsError(f"{path} does not exist")
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise PromptsError(f"{path.name} line {number}: not JSON ({error.msg})") from None
        problem = row_problem(row)
        if problem:
            raise PromptsError(f"{path.name} line {number}: {problem}")
        rows.append(row)
    if not rows:
        raise PromptsError(f"{path} holds no prompt")
    return rows


def unique_prompts(rows: Iterable[Mapping[str, Any]]) -> list[Prompt]:
    """One Prompt per prompt_hash, in file order. Rows sharing a hash must share the prompt and
    its ids; the prompt is re-query eligible when any of them is (score_cl reads one T2 row per
    hash, for every row that has it)."""
    merged: dict[str, Prompt] = {}
    for row in rows:
        key, ids = row["prompt_hash"], tuple(row["candidate_ids"])
        first = merged.get(key)
        if first is None:
            merged[key] = Prompt(key, row["prompt"], ids, row["requery_eligible"])
        elif (first.prompt, first.candidate_ids) != (row["prompt"], ids):
            raise PromptsError(f"two different prompts share prompt_hash {key}")
        elif row["requery_eligible"] and not first.requery_eligible:
            merged[key] = replace(first, requery_eligible=True)
    return list(merged.values())


def load_prompts(path: Path) -> list[Prompt]:
    return unique_prompts(read_prompts(path))


def summary(path: Path) -> dict[str, int]:
    """What the launcher prints about a prompts file: rows, unique and re-query eligible prompts."""
    rows = read_prompts(path)
    prompts = unique_prompts(rows)
    return {
        "rows": len(rows),
        "unique": len(prompts),
        "requery_eligible": sum(p.requery_eligible for p in prompts),
    }


def requery_jobs(
    prompts: Iterable[Prompt], t2: Mapping[str, Mapping[str, Any]], parse_fn: ParseFn
) -> list[Job]:
    """The membership gate of condition B (PREREG_CL sec. 4): one re-query for every eligible
    prompt whose T2 output parses INVALID. Every prompt given must have its T2 row."""
    jobs = []
    for prompt in prompts:
        if not prompt.requery_eligible:
            continue
        output = t2[prompt.prompt_hash]["output"]
        if turn2.membership_gate(turn2.parse_turn2(output, prompt.candidate_ids, parse_fn)):
            requery = turn2.build_turn2_requery_prompt(prompt.prompt, output)
            extra = (("requery_prompt_hash", prompt_hash(requery)),)
            jobs.append(Job(prompt.prompt_hash, requery, extra))
    return jobs


# --------------------------------------------------------------------------- generation files


def write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".tmp")
    partial.write_text(text, encoding="utf-8")
    os.replace(partial, path)


def parse_row(line: str) -> dict[str, Any] | None:
    """A written row, or None for a line that is not one (torn by a lost VM)."""
    try:
        row = json.loads(line)
    except json.JSONDecodeError:
        return None
    return row if isinstance(row, dict) and isinstance(row.get("prompt_hash"), str) else None


def load_rows(path: Path, out: Out = say) -> list[dict[str, Any]]:
    """Rows written so far ([] before the first write). Unreadable lines are dropped from the
    file and a missing final newline is restored, so that what is appended next follows intact
    lines only."""
    if not path.is_file():
        return []
    text = path.read_text(encoding="utf-8")
    parsed = [(line, parse_row(line)) for line in text.splitlines() if line.strip()]
    kept = [(line, row) for line, row in parsed if row is not None]
    if len(kept) != len(parsed) or (text and not text.endswith("\n")):
        out(f"WARNING {path.name}: {len(parsed) - len(kept)} unreadable line(s) dropped")
        write_text_atomic(path, "".join(line + "\n" for line, _ in kept))
    return [row for _, row in kept]


def stale_keys(rows: Iterable[Mapping[str, Any]], allowed: Mapping[str, Job]) -> list[str]:
    """Keys of written rows that belong to no allowed job, or whose extra fields differ."""
    return [
        row["prompt_hash"]
        for row in rows
        if row["prompt_hash"] not in allowed
        or any(row.get(name) != value for name, value in allowed[row["prompt_hash"]].extra)
    ]


def generate_rows(
    path: Path,
    jobs: Sequence[Job],
    allowed: Mapping[str, Job],
    runner_factory: Callable[[], Runner],
    model_id: str,
    label: str,
    out: Out = say,
) -> tuple[int, int]:
    """Append one row per job whose key is not in `path` yet; a written row that is not in
    `allowed` raises StaleRowError. The runner is built once, and only if something is pending.
    The file exists afterwards even when nothing was generated. Returns (n_written, n_skipped)."""
    rows = load_rows(path, out)
    stale = stale_keys(rows, allowed)
    if stale:
        raise StaleRowError(
            f"{path}: {len(stale)} row(s) belong to no current prompt (e.g. {stale[0]}); move "
            "the file away to regenerate"
        )
    done = {row["prompt_hash"] for row in rows}
    pending = [job for job in jobs if job.key not in done]
    skipped = len(jobs) - len(pending)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    if not pending:
        out(f"{label}: nothing to do ({skipped} already written)")
        return 0, skipped
    runner = runner_factory()
    started = time.perf_counter()
    with path.open("a", encoding="utf-8") as handle:
        for n_written, job in enumerate(pending, start=1):
            generation = runner.generate(job.prompt)
            row = {
                "prompt_hash": job.key,
                **dict(job.extra),
                "output": generation.output,
                "n_prompt_tok": generation.n_prompt_tok,
                "n_gen_tok": generation.n_gen_tok,
                "hit_cap": generation.hit_cap,
                "sec": round(generation.sec, 4),
                "model_id": model_id,
            }
            handle.write(json.dumps(row) + "\n")
            handle.flush()
            if n_written % PROGRESS_EVERY == 0 or n_written == len(pending):
                elapsed = time.perf_counter() - started
                out(
                    f"{label}: {n_written}/{len(pending)} written ({skipped} skipped), "
                    f"{elapsed:.0f} s elapsed, last call {generation.sec:.2f} s"
                )
    out(f"{label}: done, {len(pending)} written, {skipped} skipped")
    return len(pending), skipped


# --------------------------------------------------------------------------- the phases


def run_t2(
    arm: str,
    prompts: Sequence[Prompt],
    out_dir: Path,
    limit: int | None,
    runner_factory: Callable[[], Runner],
    model_id: str,
    out: Out = say,
) -> tuple[int, int]:
    """T2: every unique prompt (the first `limit`) once, into out_dir/T2.jsonl."""
    allowed = {p.prompt_hash: Job(p.prompt_hash, p.prompt) for p in prompts}
    jobs = [allowed[p.prompt_hash] for p in prompts[:limit]]
    label = f"[{arm}] T2"
    out(f"{label}: {len(jobs)} of {len(prompts)} unique prompts")
    return generate_rows(out_dir / T2_FILE, jobs, allowed, runner_factory, model_id, label, out)


def run_t2r(
    arm: str,
    prompts: Sequence[Prompt],
    out_dir: Path,
    limit: int | None,
    runner_factory: Callable[[], Runner],
    model_id: str,
    parse_fn: ParseFn,
    out: Out = say,
) -> tuple[int, int]:
    """T2R: the re-queries of the first `limit` prompts, into out_dir/T2R.jsonl. Their T2 rows
    must all be there."""
    t2 = {row["prompt_hash"]: row for row in load_rows(out_dir / T2_FILE, out)}
    selected = prompts[:limit]
    missing = [p.prompt_hash for p in selected if p.prompt_hash not in t2]
    if missing:
        raise StaleRowError(
            f"{out_dir / T2_FILE} has no row for {len(missing)} prompt(s) (e.g. {missing[0]}): "
            "run t2 first"
        )
    generated = [p for p in prompts if p.prompt_hash in t2]
    allowed = {job.key: job for job in requery_jobs(generated, t2, parse_fn)}
    chosen = {p.prompt_hash for p in selected}
    jobs = [job for job in allowed.values() if job.key in chosen]
    label = f"[{arm}] T2R"
    eligible = sum(p.requery_eligible for p in selected)
    out(f"{label}: {len(jobs)} re-queries ({eligible} of {len(selected)} prompts eligible)")
    return generate_rows(out_dir / T2R_FILE, jobs, allowed, runner_factory, model_id, label, out)


# --------------------------------------------------------------------------- the checks of a run


def index_rows(
    rows: Iterable[Mapping[str, Any]],
) -> tuple[dict[str, Mapping[str, Any]], list[str]]:
    """(rows by prompt_hash, the hashes that occur more than once)."""
    by_key: dict[str, Mapping[str, Any]] = {}
    repeated = []
    for row in rows:
        if row["prompt_hash"] in by_key:
            repeated.append(row["prompt_hash"])
        by_key[row["prompt_hash"]] = row
    return by_key, repeated


def listed(name: str, what: str, keys: Iterable[str]) -> str:
    keys = sorted(keys)
    return f"{name}: {what} {len(keys)} row(s) (e.g. {keys[:MAX_LISTED]})"


def coverage_problems(
    name: str, expected: Iterable[str], rows: Mapping[str, Any], repeated: Sequence[str]
) -> list[str]:
    expected = set(expected)
    found = [
        ("missing for", expected - set(rows)),
        ("unexpected:", set(rows) - expected),
        ("repeated prompt_hash in", repeated),
    ]
    return [listed(name, what, keys) for what, keys in found if keys]


def field_problems(
    name: str, rows: Iterable[Mapping[str, Any]], model_id: str, cap: int
) -> list[str]:
    """Rows whose fields are not what LocalRunner writes for this arm with this token cap."""
    wrong: dict[str, list[str]] = {"model_id": [], "fields": [], "hit_cap": [], "no token": []}
    for row in rows:
        key, n_prompt, n_gen = row["prompt_hash"], row.get("n_prompt_tok"), row.get("n_gen_tok")
        if row.get("model_id") != model_id:
            wrong["model_id"].append(key)
        counts = [n for n in (n_prompt, n_gen) if isinstance(n, int) and not isinstance(n, bool)]
        if not (
            isinstance(row.get("output"), str)
            and len(counts) == 2
            and n_prompt >= 1
            and 0 <= n_gen <= cap
            and isinstance(row.get("hit_cap"), bool)
            and isinstance(row.get("sec"), (int, float))
        ):
            wrong["fields"].append(key)
            continue
        if row["hit_cap"] != (n_gen >= cap):
            wrong["hit_cap"].append(key)
        if not row["output"].strip() and n_gen == 0:  # empty AND nothing generated: not a model's
            wrong["no token"].append(key)
    messages = {
        "model_id": "not this arm's model in",
        "fields": "missing or malformed fields in",
        "hit_cap": f"hit_cap disagreeing with n_gen_tok >= {cap} in",
        "no token": "an empty output with no generated token in",
    }
    return [listed(name, messages[kind], keys) for kind, keys in wrong.items() if keys]


def check_rows(
    prompts: Sequence[Prompt],
    t2_rows: Sequence[Mapping[str, Any]],
    t2r_rows: Sequence[Mapping[str, Any]],
    model_id: str,
    parse_fn: ParseFn,
    cap: int = config.MAX_NEW_TOKENS,
) -> tuple[list[str], dict[str, Any]]:
    """(problems, report) of one phase's rows against its prompts: exactly one T2 row per unique
    prompt; T2R exactly for the eligible prompts whose T2 output parses INVALID, each generated
    from the re-query prompt of that output; every row from this arm's model with consistent
    counts. An empty output is reported (the model produced only a stop token) and is a problem
    only when no token was generated at all."""
    t2, t2_repeated = index_rows(t2_rows)
    t2r, t2r_repeated = index_rows(t2r_rows)
    problems = coverage_problems("T2", (p.prompt_hash for p in prompts), t2, t2_repeated)
    problems += field_problems("T2", t2_rows, model_id, cap)
    covered = [p for p in prompts if p.prompt_hash in t2]
    jobs = {job.key: job for job in requery_jobs(covered, t2, parse_fn)}
    problems += coverage_problems("T2R", jobs, t2r, t2r_repeated)
    problems += field_problems("T2R", t2r_rows, model_id, cap)
    mismatched = [key for key in set(jobs) & set(t2r) if stale_keys([t2r[key]], jobs)]
    if mismatched:
        problems.append(
            listed("T2R", "a requery_prompt_hash that is not the re-query of", mismatched)
        )
    actions = {action: 0 for action in ("SELECT", "NONE", "INVALID")}
    for p in covered:
        actions[
            turn2.parse_turn2(t2[p.prompt_hash]["output"], p.candidate_ids, parse_fn)["action"]
        ] += 1
    report = {
        "prompts": len(prompts),
        "rows": {"T2": len(t2_rows), "T2R": len(t2r_rows)},
        "requery": {
            "eligible": sum(p.requery_eligible for p in prompts),
            "eligible_invalid": len(jobs),
            "rows": len(t2r_rows),
        },
        "t2_actions": actions,
        "hit_cap": {
            "T2": sum(row.get("hit_cap") is True for row in t2_rows),
            "T2R": sum(row.get("hit_cap") is True for row in t2r_rows),
        },
        "empty_outputs": {
            name: [row["prompt_hash"] for row in rows if not str(row.get("output", "")).strip()]
            for name, rows in (("T2", t2_rows), ("T2R", t2r_rows))
        },
    }
    return problems, report


# --------------------------------------------------------------------------- commands (SHARP)


def equivalence(arm: str, prompts: Sequence[Prompt], out_path: Path, out: Out = say) -> int:
    """PREREG_CL gate 3 on this device: the first EQUIVALENCE_N unique prompts through
    sharp_bridge.generate (vab_colab_batch.generate) and through the local runner. Writes the
    report (e2e.agent's format, keyed by prompt_hash) and returns 1 unless all are identical."""
    from e2e import agent  # noqa: PLC0415 - loads SHARP's src

    if len(prompts) < EQUIVALENCE_N:
        raise PromptsError(
            f"the equivalence check needs {EQUIVALENCE_N} prompts, the file has {len(prompts)}"
        )
    device = os.environ.setdefault("SHARP_SLU_DEVICE", agent.DEFAULT_DEVICE)
    jobs = [agent.Job(p.prompt_hash, p.prompt) for p in prompts[:EQUIVALENCE_N]]
    sharp_outputs = agent.run_sharp_generate(arm, jobs)
    agent.release_accelerator()
    runner = agent.LocalRunner(arm)
    local_outputs = {job.uid: runner.generate(job.prompt).output for job in jobs}
    report = {
        **agent.equivalence_report(arm, device, jobs, sharp_outputs, local_outputs),
        "stage": "cl",
        "key": "prompt_hash",
    }
    write_text_atomic(out_path, json.dumps(report, indent=2) + "\n")
    out(f"[{arm}] turn-2 equivalence: {report['n_equal']}/{report['n']} byte-identical on {device}")
    if report["mismatches"]:
        print(f"FIRST MISMATCH: {json.dumps(report['mismatches'][0], indent=2)}", file=sys.stderr)
        return 1
    return 0


def positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"{text} is not a positive integer")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cl_gen.py", description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("equivalence", "local runner vs vab_colab_batch.generate on 10 turn-2 prompts"),
        ("t2", "every unique turn-2 prompt -> T2.jsonl"),
        ("t2r", "one re-query of each eligible INVALID prompt -> T2R.jsonl"),
    ):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--arm", required=True, choices=sorted(config.BACKBONES))
        command.add_argument("--prompts", type=Path, required=True)
        if name == "equivalence":
            command.add_argument("--out", type=Path, required=True)
        else:
            command.add_argument("--out-dir", type=Path, required=True)
            command.add_argument("--limit", type=positive_int, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    from e2e import agent  # noqa: PLC0415 - loads SHARP's src
    from e2e.sharp_bridge import vab, vab_colab_batch  # noqa: PLC0415

    for name, value in agent.LOAD_ENVIRONMENT.items():
        os.environ.setdefault(name, value)
    model_id = vab_colab_batch.MODELS[args.arm]  # what LocalRunner loads
    factory = functools.partial(agent.LocalRunner, args.arm)
    try:
        prompts = load_prompts(args.prompts)
        if args.command == "equivalence":
            return equivalence(args.arm, prompts, args.out)
        if args.command == "t2":
            run_t2(args.arm, prompts, args.out_dir, args.limit, factory, model_id)
        else:
            parse = vab.parse_tool_call
            run_t2r(args.arm, prompts, args.out_dir, args.limit, factory, model_id, parse)
    except (PromptsError, StaleRowError) as error:
        print(f"[cl_gen][FAIL] {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
