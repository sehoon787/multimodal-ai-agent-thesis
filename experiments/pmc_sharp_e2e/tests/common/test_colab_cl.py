"""--stage cl (turn 2 of the closed-loop experiment) on CPU with synthetic data: the generator's
pure rules (colab/cl_gen.py: prompts contract, T2, T2R, resume, row checks) with a stub parser and
a scripted runner; the driver's turn-2 phases against a stub generator in a synthetic bundle; the
launcher's plan, upload, validation and dry run against the fakes of test_colab_launch; and, in a
subprocess that loads SHARP, the generator's command line and validate_gen.py --stage cl with the
real vab.parse_tool_call. No model, no network, no Colab."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import subprocess
import sys
import tarfile
import textwrap
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pytest
from colab_support import (
    ARM,
    COLAB_DIR,
    EXPERIMENT_ROOT,
    MODEL_ID,
    Harness,
    core,
    driver,
    make_bundle,
    synthetic_files,
    tar_bytes,
)
from test_colab_launch import (
    LLAMA,
    REPORT,
    RUN_ID,
    SESSION,
    TESTS,
    TOKEN,
    Clock,
    FakeColab,
    FakeKeepAlive,
    done,
)

import cl_gen  # noqa: E402  (colab/ is on sys.path through colab_support)
import launch_plan as lp  # noqa: E402
import launcher  # noqa: E402
from e2e import turn2, turn2_prompts

IDS = [str(100 + i) for i in range(10)]
OUTPUTS = (  # T2 output by item index % 4: SELECT, NONE, an id not in the list, unparseable
    "[select_image(image_id='101')]",
    "NONE",
    "[select_image(image_id='7')]",
    "I would pick the third one",
)
REQUERY_OUTPUT = "[select_image(image_id='104')]"
SUBPROCESS_TIMEOUT_S = 600


def stub_parse(raw: str) -> dict[str, Any] | None:
    """vab.parse_tool_call for the `[name(key='value')]` shape only (tests/common: no SHARP)."""
    match = re.search(r"\[(\w+)\((\w+)=['\"]([^'\"]*)['\"]\)\]", raw)
    return {"name": match[1], "args": {match[2]: match[3]}} if match else None


def prompt_rows(
    n: int, eligible: Callable[[int], bool] = lambda i: i % 2 == 0, tag: str = "p"
) -> list[dict[str, Any]]:
    rows = []
    for i in range(n):
        prompt = f"turn-2 prompt {tag}{i}\nTool output: {json.dumps(IDS)}\n"
        rows.append(
            {
                "prompt_hash": cl_gen.prompt_hash(prompt),
                "prompt": prompt,
                "uid": f"r{i}_{i}",
                "cells": ["R|Van|B" if eligible(i) else "R|Van|A"],
                "candidate_ids": IDS,
                "requery_eligible": eligible(i),
            }
        )
    return rows


def write_prompts(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def write_gate(prompts: Path, changes: dict[str, Any] | None = None, arm: str = "llama3b") -> Path:
    """e2e.turn2_prompts' gate-2 report beside `prompts`: a pass for exactly that file unless
    `changes` say otherwise (a value None drops the key)."""
    report = {
        "arm": arm,
        "pass": True,
        "prompts_sha256": core.sha256_file(prompts),
        **(changes or {}),
    }
    gate = prompts.parent / f"gate_prompts_{arm}.json"
    gate.write_text(json.dumps({k: v for k, v in report.items() if v is not None}))
    return gate


def read(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


@dataclass(frozen=True)
class Gen:
    output: str
    n_prompt_tok: int = 40
    n_gen_tok: int = 9
    hit_cap: bool = False
    sec: float = 0.01


class Recorder:
    """A scripted runner factory: counts model builds and records every prompt it is given."""

    def __init__(self) -> None:
        self.builds = 0
        self.prompts: list[str] = []

    def factory(self) -> Recorder:
        self.builds += 1
        return self

    def generate(self, prompt: str) -> Gen:
        self.prompts.append(prompt)
        if "Your previous output was" in prompt:
            return Gen(REQUERY_OUTPUT)
        index = int(re.search(r"turn-2 prompt \D*(\d+)", prompt)[1])
        return Gen(OUTPUTS[index % len(OUTPUTS)])


def quiet(_line: str) -> None:
    pass


def t2(prompts: list[cl_gen.Prompt], folder: Path, runner: Recorder, limit: int | None = None):
    return cl_gen.run_t2(ARM, prompts, folder, limit, runner.factory, MODEL_ID, quiet)


def t2r(prompts: list[cl_gen.Prompt], folder: Path, runner: Recorder, limit: int | None = None):
    return cl_gen.run_t2r(ARM, prompts, folder, limit, runner.factory, MODEL_ID, stub_parse, quiet)


# --------------------------------------------------------------------------- the prompts contract


def test_the_row_key_is_the_producers_prompt_hash() -> None:
    for text in ("", "a prompt", "é\n" * 3):
        assert cl_gen.prompt_hash(text) == turn2_prompts.prompt_hash(text)


@pytest.mark.parametrize(
    "damage, fragment",
    [
        (lambda row: "{oops", "not JSON"),
        (lambda row: json.dumps({k: v for k, v in row.items() if k != "cells"}), "a row needs"),
        (lambda row: json.dumps({**row, "prompt_hash": "0" * 16}), "prompt_hash is not sha256"),
        (lambda row: json.dumps({**row, "candidate_ids": IDS[:9]}), "list of 10 strings"),
        (lambda row: json.dumps({**row, "requery_eligible": 1}), "not a boolean"),
        (lambda row: json.dumps({**row, "cells": []}), "cells is not a non-empty"),
    ],
    ids=["json", "key", "hash", "ids", "eligible", "cells"],
)
def test_a_prompts_file_is_checked_line_by_line(tmp_path: Path, damage, fragment: str) -> None:
    rows = prompt_rows(3)
    path = write_prompts(tmp_path / "p.jsonl", rows)
    assert [row["uid"] for row in cl_gen.read_prompts(path)] == ["r0_0", "r1_1", "r2_2"]
    lines = [json.dumps(row) for row in rows]
    lines[1] = damage(rows[1])
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(cl_gen.PromptsError, match=f"line 2: .*{fragment}"):
        cl_gen.read_prompts(path)


def test_a_missing_or_empty_prompts_file_is_refused(tmp_path: Path) -> None:
    with pytest.raises(cl_gen.PromptsError, match="does not exist"):
        cl_gen.read_prompts(tmp_path / "none.jsonl")
    (tmp_path / "empty.jsonl").write_text("\n")
    with pytest.raises(cl_gen.PromptsError, match="holds no prompt"):
        cl_gen.read_prompts(tmp_path / "empty.jsonl")


def test_a_prompt_shared_by_two_items_is_generated_once() -> None:
    first, second = prompt_rows(2, eligible=lambda i: False)
    twin = {**first, "uid": "r9_9", "cells": ["R|PMC|B"], "requery_eligible": True}
    prompts = cl_gen.unique_prompts([first, second, twin])
    assert [p.prompt_hash for p in prompts] == [first["prompt_hash"], second["prompt_hash"]]
    assert prompts[0].requery_eligible is True  # eligible as soon as one row sharing it is
    with pytest.raises(cl_gen.PromptsError, match="share prompt_hash"):
        cl_gen.unique_prompts([first, {**first, "candidate_ids": IDS[::-1]}])


# --------------------------------------------------------------------------- T2


def test_t2_writes_one_row_per_prompt_with_a_progress_line_every_25(tmp_path: Path) -> None:
    prompts = cl_gen.unique_prompts(prompt_rows(60))
    runner, lines = Recorder(), []
    written = cl_gen.run_t2(ARM, prompts, tmp_path, None, runner.factory, MODEL_ID, lines.append)
    rows = read(tmp_path / cl_gen.T2_FILE)
    assert written == (60, 0) and runner.builds == 1
    assert [row["prompt_hash"] for row in rows] == [p.prompt_hash for p in prompts]
    assert list(rows[0]) == [
        "prompt_hash", "output", "n_prompt_tok", "n_gen_tok", "hit_cap", "sec", "model_id"
    ]  # fmt: skip
    assert rows[1] == {
        "prompt_hash": prompts[1].prompt_hash, "output": "NONE", "n_prompt_tok": 40,
        "n_gen_tok": 9, "hit_cap": False, "sec": 0.01, "model_id": MODEL_ID,
    }  # fmt: skip
    progress = [line for line in lines if " written (" in line]
    assert [re.search(r": (\d+/\d+) written", line)[1] for line in progress] == [
        "25/60",
        "50/60",
        "60/60",
    ]
    assert all(re.search(r"\(0 skipped\), \d+ s elapsed", line) for line in progress)


def test_t2_resumes_where_it_stopped_and_builds_no_model_when_nothing_is_left(
    tmp_path: Path,
) -> None:
    prompts = cl_gen.unique_prompts(prompt_rows(5))
    runner = Recorder()
    assert t2(prompts, tmp_path, runner, limit=2) == (2, 0)  # a smoke-sized first run
    assert t2(prompts, tmp_path, runner) == (3, 2)
    rows = read(tmp_path / cl_gen.T2_FILE)
    assert [row["prompt_hash"] for row in rows] == [p.prompt_hash for p in prompts]
    builds = runner.builds
    assert t2(prompts, tmp_path, runner) == (0, 5) and runner.builds == builds


def test_a_torn_last_line_is_dropped_and_its_prompt_generated_again(tmp_path: Path) -> None:
    prompts = cl_gen.unique_prompts(prompt_rows(4))
    t2(prompts, tmp_path, Recorder(), limit=2)
    path = tmp_path / cl_gen.T2_FILE
    path.write_text(path.read_text() + '{"prompt_hash": "' + prompts[2].prompt_hash + '", "out')
    lines: list[str] = []
    assert cl_gen.run_t2(ARM, prompts, tmp_path, 3, Recorder().factory, MODEL_ID, lines.append) == (
        1,
        2,
    )
    assert "1 unreadable line(s) dropped" in " ".join(lines)
    path.write_text(path.read_text().rstrip("\n"))  # a whole last row, its newline lost
    assert t2(prompts, tmp_path, Recorder()) == (1, 3)
    assert [row["prompt_hash"] for row in read(path)] == [p.prompt_hash for p in prompts]


def test_rows_of_another_prompts_file_are_never_mixed_in(tmp_path: Path) -> None:
    t2(cl_gen.unique_prompts(prompt_rows(2)), tmp_path, Recorder())
    other = cl_gen.unique_prompts(prompt_rows(2, tag="other"))
    with pytest.raises(cl_gen.StaleRowError, match="belong to no current prompt"):
        t2(other, tmp_path, Recorder())


# --------------------------------------------------------------------------- T2R


def test_t2r_requeries_exactly_the_eligible_prompts_whose_t2_output_is_invalid(
    tmp_path: Path,
) -> None:
    prompts = cl_gen.unique_prompts(prompt_rows(8, eligible=lambda i: i < 6))
    runner = Recorder()
    t2(prompts, tmp_path, runner)
    assert t2r(prompts, tmp_path, runner) == (2, 0)
    first = {row["prompt_hash"]: row for row in read(tmp_path / cl_gen.T2_FILE)}
    rows = read(tmp_path / cl_gen.T2R_FILE)
    # eligible: items 0-5; INVALID: 2 (id not listed), 3 (unparseable); 6 and 7 are A-only
    expected = [prompts[2], prompts[3]]
    assert [row["prompt_hash"] for row in rows] == [p.prompt_hash for p in expected]
    requeries = [
        turn2.build_turn2_requery_prompt(p.prompt, first[p.prompt_hash]["output"]) for p in expected
    ]
    assert [row["requery_prompt_hash"] for row in rows] == [
        cl_gen.prompt_hash(q) for q in requeries
    ]
    assert runner.prompts[-2:] == requeries  # the model was given the re-query prompts
    assert list(rows[0])[:3] == ["prompt_hash", "requery_prompt_hash", "output"]
    assert rows[0]["output"] == REQUERY_OUTPUT and rows[0]["model_id"] == MODEL_ID
    assert t2r(prompts, tmp_path, runner) == (0, 2)  # resume-safe


def test_t2r_leaves_an_empty_file_when_no_prompt_needs_a_requery(tmp_path: Path) -> None:
    prompts = cl_gen.unique_prompts(prompt_rows(2, eligible=lambda i: True))  # SELECT, NONE
    runner = Recorder()
    t2(prompts, tmp_path, runner)
    assert t2r(prompts, tmp_path, runner) == (0, 0) and runner.builds == 1
    assert (tmp_path / cl_gen.T2R_FILE).read_text() == ""


def test_t2r_needs_the_t2_row_of_every_prompt_it_covers(tmp_path: Path) -> None:
    prompts = cl_gen.unique_prompts(prompt_rows(4))
    t2(prompts, tmp_path, Recorder(), limit=1)
    with pytest.raises(cl_gen.StaleRowError, match="run t2 first"):
        t2r(prompts, tmp_path, Recorder())
    assert t2r(prompts, tmp_path, Recorder(), limit=1) == (0, 0)  # the smoke subset is complete


def test_a_requery_row_of_an_older_t2_output_is_refused(tmp_path: Path) -> None:
    prompts = cl_gen.unique_prompts(prompt_rows(4, eligible=lambda i: True))
    t2(prompts, tmp_path, Recorder())
    t2r(prompts, tmp_path, Recorder())
    path = tmp_path / cl_gen.T2_FILE
    rows = read(path)
    rows[2] = {**rows[2], "output": "still not a call"}  # a T2 regenerated since: new re-query
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(cl_gen.StaleRowError, match="belong to no current prompt"):
        t2r(prompts, tmp_path, Recorder())


# --------------------------------------------------------------------------- the checks of a phase


@pytest.fixture
def phase(tmp_path: Path) -> tuple[list[cl_gen.Prompt], list[dict], list[dict]]:
    prompts = cl_gen.unique_prompts(prompt_rows(8, eligible=lambda i: i < 6))
    runner = Recorder()
    t2(prompts, tmp_path, runner)
    t2r(prompts, tmp_path, runner)
    return prompts, read(tmp_path / cl_gen.T2_FILE), read(tmp_path / cl_gen.T2R_FILE)


def check(prompts, t2_rows, t2r_rows):
    return cl_gen.check_rows(prompts, t2_rows, t2r_rows, MODEL_ID, stub_parse)


def test_a_complete_phase_passes_and_is_counted(phase) -> None:
    prompts, t2_rows, t2r_rows = phase
    problems, report = check(prompts, t2_rows, t2r_rows)
    assert problems == []
    assert report["prompts"] == 8 and report["rows"] == {"T2": 8, "T2R": 2}
    assert report["requery"] == {"eligible": 6, "eligible_invalid": 2, "rows": 2}
    assert report["t2_actions"] == {"SELECT": 2, "NONE": 2, "INVALID": 4}
    assert report["hit_cap"] == {"T2": 0, "T2R": 0}
    assert report["empty_outputs"] == {"T2": [], "T2R": []}
    smoke_t2r = [row for row in t2r_rows if row["prompt_hash"] == prompts[2].prompt_hash]
    assert check(prompts[:3], t2_rows[:3], smoke_t2r)[0] == []  # a smoke phase: the first 3


def edit(rows: list[dict], index: int, **changes: Any) -> list[dict]:
    return [{**row, **changes} if i == index else row for i, row in enumerate(rows)]


@pytest.mark.parametrize(
    "damage, fragment",
    [
        (lambda a, b: (a[:-1], b), "T2: missing for 1 row"),
        (lambda a, b: (a + [{**a[0], "prompt_hash": "f" * 16}], b), "T2: unexpected: 1 row"),
        (lambda a, b: (a + [a[0]], b), "T2: repeated prompt_hash in 1 row"),
        (lambda a, b: (a, b[:-1]), "T2R: missing for 1 row"),
        (lambda a, b: (a, b + [{**b[0], "prompt_hash": a[0]["prompt_hash"]}]), "T2R: unexpected"),
        (lambda a, b: (a, edit(b, 0, requery_prompt_hash="0" * 16)), "not the re-query of"),
        (lambda a, b: (edit(a, 0, model_id="someone/else"), b), "not this arm's model"),
        (lambda a, b: (edit(a, 0, hit_cap=True), b), "hit_cap disagreeing"),
        (lambda a, b: (edit(a, 0, n_gen_tok=129), b), "missing or malformed fields"),
        (lambda a, b: (a, edit(b, 0, output=None)), "missing or malformed fields"),
        (lambda a, b: (edit(a, 6, output="", n_gen_tok=0), b), "empty output with no generated"),
    ],
    ids=[
        "t2-missing", "t2-extra", "t2-repeated", "t2r-missing", "t2r-extra", "requery-hash",
        "model", "hit-cap", "over-cap", "no-output", "empty-no-token",
    ],
)  # fmt: skip
def test_every_kind_of_damage_is_named(phase, damage, fragment: str) -> None:
    prompts, t2_rows, t2r_rows = phase
    problems, _ = check(prompts, *damage(t2_rows, t2r_rows))
    assert any(fragment in problem for problem in problems), problems


def test_an_empty_output_from_a_stop_token_is_listed_not_refused(phase) -> None:
    prompts, t2_rows, t2r_rows = phase
    damaged = edit(t2_rows, 6, output="", n_gen_tok=1)  # item 6: INVALID either way, A-only
    problems, report = check(prompts, damaged, t2r_rows)
    assert problems == [] and report["empty_outputs"]["T2"] == [prompts[6].prompt_hash]


# --------------------------------------------------------------------------- the driver


STUB_CL_GEN = '''\
"""Stub of colab/cl_gen.py: the commands and files the driver relies on, no model."""
import argparse
import json
import os
import sys
from pathlib import Path


def read(path):
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_rows(path, jobs, label):
    done = {row["prompt_hash"] for row in read(path)}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    with path.open("a") as handle:
        for key, extra in jobs:
            if key in done:
                continue
            row = {"prompt_hash": key, **extra, "output": "[select_image(image_id='7')]",
                   "n_prompt_tok": 40, "n_gen_tok": 9, "hit_cap": False, "sec": 0.0,
                   "model_id": "org/fake-model"}
            handle.write(json.dumps(row) + "\\n")
            handle.flush()
            print(f"[fakearm] {label}: wrote {key}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command")
    for flag in ("--arm", "--prompts", "--out", "--out-dir"):
        parser.add_argument(flag)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    print(f"turn2 {args.command}; device {os.environ['SHARP_SLU_DEVICE']}", flush=True)
    if os.environ.get("FAKE_FAIL") == args.command:
        print("boom: " + args.command, file=sys.stderr)
        sys.exit(3)
    prompts = []
    for row in read(Path(args.prompts)):
        if row["prompt_hash"] not in [p["prompt_hash"] for p in prompts]:
            prompts.append(row)
    if args.command == "equivalence":
        ok = os.environ.get("FAKE_EQUIV") != "fail"
        report = {"arm": args.arm, "model_id": "org/fake-model",
                  "device": os.environ["SHARP_SLU_DEVICE"], "n": 10, "n_equal": 10 if ok else 9,
                  "pass": ok, "mismatches": [] if ok else [{"uid": "u"}], "outputs": [],
                  "stage": "cl", "key": "prompt_hash"}
        Path(args.out).write_text(json.dumps(report))
        sys.exit(0 if ok else 1)
    folder = Path(args.out_dir)
    chosen = prompts[: args.limit]
    if args.command == "t2":
        write_rows(folder / "T2.jsonl", [(p["prompt_hash"], {}) for p in chosen], "T2")
    elif args.command == "t2r":
        first = {row["prompt_hash"] for row in read(folder / "T2.jsonl")}
        jobs = [(p["prompt_hash"], {"requery_prompt_hash": "r" + p["prompt_hash"][1:]})
                for p in chosen if p["requery_eligible"] and p["prompt_hash"] in first]
        write_rows(folder / "T2R.jsonl", jobs, "T2R")
    else:
        sys.exit(f"unknown command {args.command}")


main()
'''


@pytest.fixture
def cl_harness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Harness, list[str]]:
    """A Harness whose bundle has the stub generator, the packed prompts of 6 items uploaded,
    and the driver arguments that point at them."""
    harness = Harness(tmp_path, monkeypatch)
    harness.bundle = make_bundle(tmp_path, {**synthetic_files(), core.CL_GEN_REL: STUB_CL_GEN})
    data = "".join(json.dumps(row) + "\n" for row in prompt_rows(6)).encode()
    harness.content.mkdir(parents=True)
    upload = harness.content / core.CL_PROMPTS_UPLOAD
    upload.write_bytes(gzip.compress(data))
    digest = hashlib.sha256(data).hexdigest()
    return harness, ["--stage", "cl", "--cl-prompts", str(upload), "--cl-prompts-sha256", digest]


def cl_layout(harness: Harness) -> Any:
    return core.Layout(harness.content, ARM, "cpu", core.CL_STAGE)


def cl_rows(harness: Harness, phase: str, name: str) -> list[dict[str, Any]]:
    path = cl_layout(harness).cl_dir(phase) / f"{name}.jsonl"
    return read(path) if path.is_file() else []


def test_the_cl_stage_runs_equivalence_then_t2_and_t2r_in_both_phases(cl_harness) -> None:
    harness, args = cl_harness
    run = harness.run(*args, "--limit", "2", "--auto-go")
    layout = cl_layout(harness)
    log = run.log()
    assert run.code == 0, log
    for phase in core.PHASES:
        assert re.findall(rf"\[driver\] {phase}/(.+?) done; turn-2 rows", log) == ["T2", "T2R"]
    assert "gen-A" not in log and "gate R" not in log  # no turn-1 stage ran
    smoke = {name: len(cl_rows(harness, "smoke", name)) for name in core.CL_FILES}
    full = {name: len(cl_rows(harness, "full", name)) for name in core.CL_FILES}
    assert smoke == {"T2": 2, "T2R": 1} and full == {"T2": 6, "T2R": 3}  # eligible: items 0, 2, 4
    status = run.status()
    assert status["rows"] == {"smoke": 3, "full": 9} and status["final"]["status"] == "ALL_DONE"
    record = json.loads(layout.env_record.read_text())
    assert record["stage"] == "cl" and record["cl_prompts_sha256"] == args[-1]
    assert layout.equivalence_json.name == f"equivalence_{ARM}_cl_cpu.json"
    assert json.loads(layout.equivalence_json.read_text())["stage"] == "cl"
    upload = Path(args[args.index("--cl-prompts") + 1])
    assert layout.cl_prompts.read_bytes() == gzip.decompress(upload.read_bytes())
    with tarfile.open(layout.sync_tar, "r:gz") as archive:
        names = set(archive.getnames())
    assert names == {
        "progress.log", "environment.json", f"equivalence_{ARM}_cl_cpu.json",
        *(f"{p}/gen/cl/{ARM}/{name}.jsonl" for p in core.PHASES for name in core.CL_FILES),
    }  # fmt: skip


def test_prompts_that_differ_from_the_launchers_digest_stop_before_any_weight(
    cl_harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    harness, args = cl_harness
    monkeypatch.setattr(driver, "download_weights", lambda *a: pytest.fail("weights fetched"))
    run = harness.run(*args[:-1], "0" * 64, "--auto-go")
    assert run.code == 1 and "differ from the launcher's" in run.status()["final"]["reason"]


def test_a_failed_turn2_equivalence_stops_before_t2(cl_harness) -> None:
    harness, args = cl_harness
    run = harness.run(*args, "--auto-go", env={"FAKE_EQUIV": "fail"})
    final = run.status()["final"]
    assert run.code == 1 and final["reason"].startswith("EQUIVALENCE FAIL: 9/10 identical")
    assert cl_rows(harness, "smoke", "T2") == []


def test_a_failing_turn2_phase_is_a_failed_final_status(cl_harness) -> None:
    harness, args = cl_harness
    run = harness.run(*args, "--auto-go", env={"FAKE_FAIL": "t2r"})
    assert run.code == 1 and "smoke/T2R failed (exit 3)" in run.status()["final"]["reason"]
    assert len(cl_rows(harness, "smoke", "T2")) == 6  # the cl smoke default (20) covers all 6


def test_resumed_turn2_rows_are_restored_and_not_generated_again(cl_harness, tmp_path) -> None:
    harness, args = cl_harness
    first = prompt_rows(6)[0]["prompt_hash"]
    row = {"prompt_hash": first, "output": "RESUMED", "n_prompt_tok": 1, "n_gen_tok": 1}
    member = f"full/gen/cl/{ARM}/T2.jsonl"
    resume = tar_bytes({member: (json.dumps(row) + "\n").encode()}, tmp_path / "resume.tar.gz")
    run = harness.run(*args, "--limit", "2", "--auto-go", "--resume", str(resume))
    assert run.code == 0, run.log()
    full = cl_rows(harness, "full", "T2")
    assert [r["prompt_hash"] for r in full] == [r["prompt_hash"] for r in prompt_rows(6)]
    assert full[0]["output"] == "RESUMED" and full[1]["output"] != "RESUMED"
    assert cl_rows(harness, "smoke", "T2")[0]["output"] != "RESUMED"


def test_a_cl_resume_archive_may_only_hold_turn2_rows(cl_harness, tmp_path) -> None:
    harness, args = cl_harness
    resume = tar_bytes({f"full/gen/{ARM}/A_R.jsonl": b"{}\n"}, tmp_path / "resume.tar.gz")
    run = harness.run(*args, "--limit", "2", "--auto-go", "--resume", str(resume))
    assert run.code == 1 and "not generation rows" in run.status()["final"]["reason"]
    assert cl_rows(harness, "full", "T2") == []


def test_the_cl_options_need_the_prompts_and_their_digest() -> None:
    with pytest.raises(SystemExit):
        driver.parse_options(["--arm", ARM, "--stage", "cl"])
    with pytest.raises(SystemExit):
        driver.parse_options(
            ["--arm", ARM, "--stage", "cl", "--cl-prompts", "p.gz", "--cl-prompts-sha256", "ab"]
        )
    digest = "a" * 64
    opts = driver.parse_options(
        ["--arm", ARM, "--stage", "cl", "--cl-prompts", "p.gz", "--cl-prompts-sha256", digest]
    )
    assert (opts.stage, opts.limit, opts.cl_prompts_sha256) == ("cl", 20, digest)
    assert driver.parse_options(["--arm", ARM]).limit == core.SMOKE_LIMIT == 5


# --------------------------------------------------------------------------- the launcher


CL_REPORT = {
    "rows": {"T2": 12, "T2R": 2},
    "t2_actions": {"SELECT": 6, "NONE": 3, "INVALID": 3},
    "requery": {"eligible": 6, "eligible_invalid": 2, "rows": 2},
    "empty_outputs": {"T2": [], "T2R": []},
    "hit_cap": {"T2": 0, "T2R": 0},
    "equivalence": {"n": 10, "n_equal": 10, "device": "cuda"},
    "environment": {"transformers": "5.14.1", "gpu": "NVIDIA L4"},
}


def cl_plan(tmp_path: Path, **changes: Any) -> lp.Plan:
    prompts = write_prompts(tmp_path / f"prompts_turn2_{LLAMA}.jsonl", prompt_rows(12))
    plan = lp.Plan(
        arm=LLAMA, gpu="L4", session=SESSION, run_id=RUN_ID, run_dir=tmp_path / "run",
        bundle=make_bundle(tmp_path), driver_path=COLAB_DIR / "driver.py", poll_s=30.0,
        smoke_limit=core.CL_SMOKE_LIMIT, stage=core.CL_STAGE, cl_prompts=prompts,
        cl_prompts_sha256=core.sha256_file(prompts),
    )  # fmt: skip
    write_gate(prompts)
    return replace(plan, **changes)


@dataclass
class ClLaunch:
    plan: lp.Plan
    colab: FakeColab
    launcher: launcher.Launcher
    events: list[str]
    out: list[str]
    validations: list[dict[str, Any]]
    install_root: Path

    @property
    def output(self) -> str:
        return "\n".join(self.out)


def cl_launch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **changes: Any) -> ClLaunch:
    install_root = tmp_path / "install"
    monkeypatch.setattr(launcher, "INSTALL_ROOT", install_root)
    monkeypatch.setattr(launcher, "PULL_S", 0)
    plan = cl_plan(tmp_path, **changes)
    events: list[str] = []
    out: list[str] = []
    validations: list[dict[str, Any]] = []
    clock = Clock()
    colab = FakeColab(
        events,
        [{"state": "stage", "rows_total": 10}, {"state": "awaiting_go"}],
        [{"state": "stage", "rows_total": 50}, {"state": "final", "final": done()}],
        {"progress.log": b"log\n"},
        now=clock.wall,
    )

    def validate(arm: str, run_dir: Path, phase: str, limit: int | None, device: str, **kw):
        validations.append({"phase": phase, "limit": limit, **kw})
        return CL_REPORT

    la = launcher.Launcher(
        plan, colab, FakeKeepAlive(events), validate=validate, read_token_fn=lambda: TOKEN,
        sleep=clock.sleep, monotonic=clock.monotonic, now=clock.wall, out=out.append,
    )  # fmt: skip
    return ClLaunch(plan, colab, la, events, out, validations, install_root)


def test_a_cl_launch_uploads_the_packed_prompts_and_validates_turn2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = cl_launch(tmp_path, monkeypatch)
    assert w.launcher.run() == lp.EXIT_OK, w.output
    assert [e for e in w.events if e.startswith("upload:")] == [
        "upload:bundle.tar.gz", "upload:pmc_driver.py", "upload:pmc_driver_core.py",
        "upload:pmc_cl_prompts.jsonl.gz", "upload:pmc_start.py", "upload:pmc_go",
    ]  # fmt: skip
    assert (
        gzip.decompress(w.colab.uploads[core.CL_PROMPTS_UPLOAD]) == w.plan.cl_prompts.read_bytes()
    )
    script = w.colab.uploads["pmc_start.py"].decode()
    assert "'--stage', 'cl'" in script and "'--limit', '20'" in script
    assert f"'--cl-prompts', '/content/{core.CL_PROMPTS_UPLOAD}'" in script
    assert f"'--cl-prompts-sha256', '{w.plan.cl_prompts_sha256}'" in script
    assert w.validations == [
        {"phase": "smoke", "limit": 20, "stage": "cl", "prompts": w.plan.cl_prompts},
        {"phase": "full", "limit": None, "stage": "cl", "prompts": w.plan.cl_prompts},
    ]
    gen = w.plan.run_dir / "full" / "gen" / "cl" / LLAMA
    assert f"cp -n {gen}/*.jsonl {w.install_root / 'cl' / LLAMA}/" in w.output
    assert "T2 actions" in w.output and "re-queries" in w.output
    record = json.loads((w.plan.run_dir / "plan.json").read_text())
    assert record["stage"] == "cl" and record["cl_prompts_sha256"] == w.plan.cl_prompts_sha256


def test_prompts_edited_after_the_plan_are_never_uploaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = cl_launch(tmp_path, monkeypatch)
    w.plan.cl_prompts.write_text(w.plan.cl_prompts.read_text() + "\n")
    assert w.launcher.run() == lp.EXIT_USAGE
    assert "upload:pmc_cl_prompts.jsonl.gz" not in w.events
    assert "upload:pmc_start.py" not in w.events and "stop" in w.events  # released
    assert "changed since the plan was made" in w.output


def test_a_lost_cl_run_says_how_to_resume_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    w = cl_launch(tmp_path, monkeypatch)
    w.colab.snapshot = {f"full/gen/cl/{LLAMA}/T2.jsonl": b'{"prompt_hash": "x"}\n'}
    w.colab.faults["gone_after"] = 2
    assert w.launcher.run() == lp.EXIT_LOST
    assert f"--arm {LLAMA} --stage cl --resume-from {w.plan.run_dir}" in w.output


def test_the_default_stage_keeps_its_arguments_layout_and_plan_record(tmp_path: Path) -> None:
    plan = lp.Plan(
        arm=LLAMA, gpu="L4", session="s", run_id="r1", run_dir=tmp_path, bundle=tmp_path,
        driver_path=tmp_path,
    )  # fmt: skip
    args = lp.driver_args(plan, with_resume=False)
    assert "--stage" not in args and not any(arg.startswith("--cl-") for arg in args)
    assert plan.layout == core.Layout(Path("/content"), LLAMA, "cuda")
    assert plan.layout.equivalence_json.name == f"equivalence_{LLAMA}_cuda.json"
    digest = "a" * 64
    cl = replace(plan, stage="cl", cl_prompts=tmp_path / "p.jsonl", cl_prompts_sha256=digest)
    assert lp.driver_args(cl, with_resume=False) == [
        *args, "--stage", "cl", "--cl-prompts", "/content/pmc_cl_prompts.jsonl.gz",
        "--cl-prompts-sha256", digest,
    ]  # fmt: skip
    assert lp.resume_folder(LLAMA) == f"full/gen/{LLAMA}"


def test_the_default_stage_plan_record_has_no_turn2_field(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = cl_launch(
        tmp_path, monkeypatch, stage=core.DEFAULT_STAGE, cl_prompts=None, cl_prompts_sha256=None
    )
    w.launcher._validate = lambda *args: REPORT  # the turn-1 report, called as before
    assert w.launcher.run() == lp.EXIT_OK, w.output
    record = json.loads((w.plan.run_dir / "plan.json").read_text())
    assert not {"stage", "cl_prompts", "cl_prompts_sha256"} & set(record)
    assert "upload:pmc_cl_prompts.jsonl.gz" not in w.events


def parse(tmp_path: Path, *extra: str) -> Any:
    return launcher.build_parser().parse_args(
        ["--arm", LLAMA, "--out-root", str(tmp_path / "out"), *extra]
    )


def test_make_plan_for_cl_names_its_run_and_digests_the_prompts(tmp_path: Path) -> None:
    prompts = write_prompts(tmp_path / "p.jsonl", prompt_rows(12))
    plan = launcher.make_plan(parse(tmp_path, "--stage", "cl", "--prompts", str(prompts)), now=0.0)
    assert plan.run_dir.name.startswith(f"{LLAMA}_cl_")
    assert plan.session.startswith("pmc-sweep-cl-llama3b-") and lp.SESSION_NAME.fullmatch(
        plan.session
    )
    assert (plan.stage, plan.smoke_limit, plan.cl_prompts) == ("cl", 20, prompts)
    assert plan.cl_prompts_sha256 == core.sha256_file(prompts)
    nine_b = launcher.make_plan(
        launcher.build_parser().parse_args(
            ["--arm", "qwen35_9b", "--stage", "cl", "--out-root", str(tmp_path / "o2")]
        ),
        now=0.0,
    )
    assert lp.SESSION_NAME.fullmatch(nine_b.session)  # the longest arm name still fits
    assert nine_b.cl_prompts == cl_gen.default_prompts("qwen35_9b")
    default = launcher.make_plan(parse(tmp_path / "d"), now=0.0)
    assert (default.stage, default.smoke_limit, default.cl_prompts) == ("default", 5, None)
    assert "_cl_" not in default.run_dir.name and "-cl-" not in default.session


def test_prompts_belong_to_the_cl_stage_and_a_cl_resume_needs_turn2_rows(tmp_path: Path):
    with pytest.raises(lp.PreflightError, match="--prompts belongs to --stage cl"):
        launcher.make_plan(parse(tmp_path, "--prompts", str(tmp_path / "p.jsonl")))
    earlier = tmp_path / "earlier"
    (earlier / "full" / "gen" / LLAMA).mkdir(parents=True)  # turn-1 rows only
    with pytest.raises(lp.PreflightError, match="has no full/gen/cl/llama3b"):
        launcher.make_plan(parse(tmp_path, "--stage", "cl", "--resume-from", str(earlier)))


def test_a_cl_resume_uploads_the_earlier_turn2_rows_only(tmp_path: Path) -> None:
    folder = tmp_path / "earlier" / "full" / "gen" / "cl" / LLAMA
    folder.mkdir(parents=True)
    for name in ("T2", "T2R", "notes"):
        (folder / f"{name}.jsonl").write_text("{}\n")
    archive_path = tmp_path / "resume.tar.gz"
    assert lp.build_resume_tar(tmp_path / "earlier", LLAMA, archive_path, core.CL_STAGE) == 2
    with tarfile.open(archive_path, "r:gz") as archive:
        assert sorted(archive.getnames()) == [
            f"full/gen/cl/{LLAMA}/T2.jsonl",
            f"full/gen/cl/{LLAMA}/T2R.jsonl",
        ]


def test_the_prompts_check_names_what_is_wrong(tmp_path: Path) -> None:
    plan = cl_plan(tmp_path)
    assert lp.prompts_report(plan) == ([], {"rows": 12, "unique": 12, "requery_eligible": 6})
    missing = replace(plan, cl_prompts=tmp_path / "none.jsonl", cl_prompts_sha256=None)
    assert "turn-2 prompts not found" in lp.prompts_report(missing)[0][0]
    few = write_prompts(tmp_path / "few.jsonl", prompt_rows(3))
    small = replace(plan, cl_prompts=few, cl_prompts_sha256=core.sha256_file(few))
    assert "the equivalence check needs 10" in lp.prompts_report(small)[0][0]
    bad = write_prompts(tmp_path / "bad.jsonl", [{**prompt_rows(1)[0], "prompt_hash": "0" * 16}])
    broken = replace(plan, cl_prompts=bad, cl_prompts_sha256=core.sha256_file(bad))
    assert "break the contract" in lp.prompts_report(broken)[0][0]
    plan.cl_prompts.write_text("changed\n")
    assert "changed since the plan" in lp.prompts_report(plan)[0][0]


GATE_FAILURES = [
    ("missing", lambda gate, prompts: gate.unlink(), "does not exist"),
    ("not JSON", lambda gate, prompts: gate.write_text("{oops"), "is not valid JSON"),
    ("not an object", lambda gate, prompts: gate.write_text("[]"), "is not a JSON object"),
    ("pass false", lambda gate, prompts: write_gate(prompts, {"pass": False}), "pass=false"),
    ("no pass", lambda gate, prompts: write_gate(prompts, {"pass": None}), "pass=null"),
    (
        "wrong arm",
        lambda gate, prompts: write_gate(prompts, {"arm": "qwen35_9b"}),
        "is for arm 'qwen35_9b'",
    ),
    (
        "no digest",
        lambda gate, prompts: write_gate(prompts, {"prompts_sha256": None}),
        "prompts_sha256=None is not",
    ),
    (
        "other digest",
        lambda gate, prompts: write_gate(prompts, {"prompts_sha256": "0" * 64}),
        "prompts_sha256=" + "0" * 64 + " is not",
    ),
]


@pytest.mark.parametrize("case, damage, fragment", GATE_FAILURES, ids=[c[0] for c in GATE_FAILURES])
def test_a_cl_launch_needs_gate_2_passed_for_exactly_its_prompts_file(
    tmp_path: Path, case: str, damage, fragment: str
) -> None:
    plan = cl_plan(tmp_path)
    gate = tmp_path / f"gate_prompts_{LLAMA}.json"
    assert lp.prompts_report(plan)[0] == []  # a pass for exactly this file: ready
    damage(gate, plan.cl_prompts)
    problems, counts = lp.prompts_report(plan)
    assert len(problems) == 1 and counts["unique"] == 12, problems
    assert problems[0].startswith(f"gate 2 not passed for {LLAMA}: {gate} ")
    assert fragment in problems[0] and problems[0].endswith(lp.BUILD_HINT)


def test_a_gate_that_fails_in_several_ways_names_each(tmp_path: Path) -> None:
    plan = cl_plan(tmp_path)
    write_gate(plan.cl_prompts, {"pass": False, "prompts_sha256": None})
    problems = lp.prompts_report(plan)[0]
    assert [p.split(".json ", 1)[1].split(" ")[0] for p in problems] == [
        "pass=false",
        "prompts_sha256=None",
    ]


def test_the_cl_dry_run_is_not_ready_until_gate_2_passed_for_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    env, _ = fake_account(tmp_path, monkeypatch)
    prompts = write_prompts(tmp_path / "p.jsonl", prompt_rows(12))
    gate = write_gate(prompts, {"prompts_sha256": None})  # written before the builder named it
    code = dry_run(tmp_path, env, "--stage", "cl", "--prompts", str(prompts))
    shown = capsys.readouterr().out
    assert code == lp.EXIT_USAGE and "prompts    NOT READY" in shown
    assert f"gate 2 not passed for {LLAMA}: {gate} prompts_sha256=None" in shown
    assert "12 rows, 12 unique prompts" in shown  # the file itself is usable
    write_gate(prompts)
    assert dry_run(tmp_path, env, "--stage", "cl", "--prompts", str(prompts)) == lp.EXIT_OK
    assert "prompts    OK" in capsys.readouterr().out


def fake_account(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[dict[str, str], Path]:
    """The real wrapper over the fakes (as in test_colab_launch): one other tool's runtime."""
    home = tmp_path / "fake_home"
    home.mkdir()
    (home / "endpoints.json").write_text(
        json.dumps([{"endpoint": "ep-1", "accelerator": "L4", "session": None}])
    )
    monkeypatch.setenv("FAKE_COLAB_HOME", str(home))
    env = {
        **os.environ, "COLAB": f"{sys.executable} {TESTS / 'fake_colab.py'}", "COLAB_PY": sys.executable,
        "COLAB_SAFETY_DIR": str(TESTS / "fake_safety"), "COLAB_CLIENT_FACTORY": "fake_state:make",
        "PYTHONPATH": str(TESTS), "HOME": str(tmp_path), "HF_TOKEN": TOKEN,
    }  # fmt: skip
    return env, home


def dry_run(tmp_path: Path, env: dict[str, str], *extra: str) -> int:
    bundle = tmp_path / "bundle.tar.gz"
    bundle.write_bytes(b"x")
    return launcher.main(
        ["--arm", LLAMA, "--dry-run", "--out-root", str(tmp_path / "out"), "--bundle", str(bundle),
         "--driver", str(tmp_path / "drv" / "driver.py"), *extra], env=env)  # fmt: skip


def test_the_cl_dry_run_prints_the_turn2_plan_and_allocates_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    env, home = fake_account(tmp_path, monkeypatch)
    prompts = write_prompts(tmp_path / "p.jsonl", prompt_rows(12))
    write_gate(prompts)
    code = dry_run(tmp_path, env, "--stage", "cl", "--prompts", str(prompts))
    shown = capsys.readouterr().out
    assert code == lp.EXIT_OK, shown
    assert f"stage      cl (turn 2: T2, then T2R) on {prompts}: 12 rows, 12 unique" in shown
    assert f"equivalence_{LLAMA}_cl_cuda.json" in shown and "smoke (20 prompts)" in shown
    for check_name in ("prompts", "bundle", "token", "colab cli", "guards", "account"):
        assert f"{check_name:<10} OK" in shown, shown
    command = next(line for line in shown.splitlines() if line.startswith("  would run  "))
    assert "--session pmc-sweep-cl-llama3b-" in command and "--coexist-endpoint ep-1" in command
    assert not (tmp_path / "out").exists() and not (home / "calls.jsonl").exists()
    assert not list(home.glob("*/session.json"))  # nothing allocated


def test_the_cl_dry_run_says_what_is_wrong_with_the_prompts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    env, _ = fake_account(tmp_path, monkeypatch)
    code = dry_run(tmp_path, env, "--stage", "cl", "--prompts", str(tmp_path / "none.jsonl"))
    shown = capsys.readouterr().out
    assert code == lp.EXIT_USAGE and "prompts    NOT READY" in shown
    assert "turn-2 prompts not found" in shown and "not usable" in shown
    assert dry_run(tmp_path, env) == lp.EXIT_OK  # the default stage: no turn-2 line at all
    assert "turn 2" not in capsys.readouterr().out


# --------------------------------------------------------------------------- with SHARP


PROBE = r"""
    import json, os, shutil, subprocess, sys
    from pathlib import Path

    work, colab_dir = Path(sys.argv[1]), sys.argv[2]
    os.environ.update(RESULTS_DIR=str(work / "results"), SHARP_ROOT=sys.argv[3])
    sys.path.insert(0, colab_dir)
    from e2e import agent, config, turn2
    from e2e.sharp_bridge import vab
    import cl_gen, validate_gen

    ARM = "qwen35_08b"
    IDS = [str(100 + i) for i in range(10)]
    MARKERS = ("zebraselect", "zebranone", "zebrabadid", "zebrajunk")
    OUTPUT = {"zebraselect": "[select_image(image_id='103')]", "zebranone": "NONE",
              "zebrabadid": "[select_image(image_id='999')]", "zebrajunk": "I pick the third one"}

    def row(i):
        request = f"Find pictures of a {MARKERS[i % 4]} number {i}"
        cands = [{"image_id": c, "description": f"photo {c}"} for c in IDS]
        prompt = turn2.build_turn2_prompt(request, "search_images", request, cands,
                                          system_text=vab.BFCL_SYSTEM_PROMPT)
        eligible = i % 3 != 2
        return {"prompt_hash": cl_gen.prompt_hash(prompt), "prompt": prompt, "uid": f"r{i}_{i}",
                "cells": ["R|Van|A", "R|Van|B"] if eligible else ["R|PMC|A"],
                "candidate_ids": IDS, "requery_eligible": eligible}

    prompts = work / "results" / "cl" / f"prompts_turn2_{ARM}.jsonl"
    prompts.parent.mkdir(parents=True)
    prompts.write_text("".join(json.dumps(row(i), ensure_ascii=False) + "\n" for i in range(12)))

    class FakeRunner:
        def __init__(self, arm):
            pass
        def generate(self, prompt):
            if "Your previous output was" in prompt:
                return agent.Generation("[select_image(image_id='101')]", 900, 11, False, 0.1)
            marker = next(m for m in MARKERS if m in prompt)
            return agent.Generation(OUTPUT[marker], 800, 10, False, 0.1)

    agent.LocalRunner = FakeRunner
    agent.run_sharp_generate = lambda arm, jobs: {j.uid: FakeRunner(arm).generate(j.prompt).output
                                                  for j in jobs}
    agent.release_accelerator = lambda: None

    run = work / "run"
    for phase, limit in (("smoke", 4), ("full", None)):
        folder = run / phase / "gen" / "cl" / ARM
        cap = ["--limit", str(limit)] if limit else []
        for command in ("t2", "t2r"):
            argv = [command, "--arm", ARM, "--prompts", str(prompts), "--out-dir", str(folder), *cap]
            assert cl_gen.main(argv) == 0, command
    os.environ["SHARP_SLU_DEVICE"] = "cuda"
    report = run / f"equivalence_{ARM}_cl_cuda.json"
    assert cl_gen.main(["equivalence", "--arm", ARM, "--prompts", str(prompts), "--out", str(report)]) == 0
    import hashlib
    (run / "environment.json").write_text(json.dumps({
        "arm": ARM, "device": "cuda", "python": "3.12.0", "stage": "cl",
        "cl_prompts_sha256": hashlib.sha256(prompts.read_bytes()).hexdigest(),
        "packages": {"transformers": "5.14.1", "huggingface_hub": "1.26.0", "torch": "2.9.0"},
        "preflight": {"cuda_available": True, "gpu_name": "NVIDIA L4", "torch_cuda": "12.6"}}))

    def rows(path):
        return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]

    def write(path, items):
        path.write_text("".join(json.dumps(r) + "\n" for r in items))

    def variant(name, damage=None):
        target = work / name
        shutil.copytree(run, target)
        if damage:
            damage(target)
        return target

    def gen(target, name, phase="full"):
        return target / phase / "gen" / "cl" / ARM / f"{name}.jsonl"

    def edit(target, name, index, **changes):
        items = rows(gen(target, name))
        items[index] = {**items[index], **changes}
        write(gen(target, name), items)

    def json_edit(path, **changes):
        path.write_text(json.dumps({**json.loads(path.read_text()), **changes}))

    first = {r["prompt_hash"]: r for r in rows(gen(run, "T2"))}
    by_index = [row(i)["prompt_hash"] for i in range(12)]
    cases = {
        "full_ok": (variant("c_full"), "full", None),
        "smoke_ok": (variant("c_smoke"), "smoke", 4),
        "smoke_without_limit": (variant("c_smoke_all"), "smoke", None),
        "missing_t2": (variant("c_t2", lambda t: write(gen(t, "T2"), rows(gen(t, "T2"))[:-1])), "full", None),
        "extra_t2r": (variant("c_t2r", lambda t: write(gen(t, "T2R"), rows(gen(t, "T2R")) + [
            {**rows(gen(t, "T2R"))[0], "prompt_hash": by_index[0]}])), "full", None),
        "requery_hash": (variant("c_rq", lambda t: edit(t, "T2R", 0, requery_prompt_hash="0" * 16)), "full", None),
        "wrong_model": (variant("c_model", lambda t: edit(t, "T2", 1, model_id="someone/else")), "full", None),
        "torn_line": (variant("c_torn", lambda t: gen(t, "T2").write_text(gen(t, "T2").read_text() + '{"prompt')), "full", None),
        "digest": (variant("c_digest", lambda t: json_edit(t / "environment.json", cl_prompts_sha256="0" * 64)), "full", None),
        "turn1_equivalence": (variant("c_eq1", lambda t: json_edit(t / f"equivalence_{ARM}_cl_cuda.json", stage=None)), "full", None),
        "failed_equivalence": (variant("c_eq", lambda t: json_edit(t / f"equivalence_{ARM}_cl_cuda.json", **{"pass": False})), "full", None),
        "empty_stop_token": (variant("c_empty", lambda t: edit(t, "T2", 2, output="", n_gen_tok=1)), "full", None),
        "empty_no_token": (variant("c_none", lambda t: edit(t, "T2", 2, output="", n_gen_tok=0)), "full", None),
    }
    results = {"t2r_rows": {phase: len(rows(gen(run, "T2R", phase))) for phase in ("smoke", "full")},
               "t2_model": sorted({r["model_id"] for r in first.values()}),
               "equivalence": json.loads(report.read_text())}
    for name, (target, phase, limit) in cases.items():
        try:
            out = validate_gen.validate_cl(ARM, target, phase, limit, "cuda", prompts)
            results[name] = {"ok": True, "report": out}
        except validate_gen.ValidationError as error:
            results[name] = {"ok": False, "message": str(error)}

    def cli(target, *extra):
        done = subprocess.run(
            [sys.executable, colab_dir + "/validate_gen.py", "--stage", "cl", "--arm", ARM,
             "--run-dir", str(target), "--phase", "full", "--expect-device", "cuda", *extra],
            capture_output=True, text=True, env={**os.environ}, check=False)
        last = done.stdout.strip().splitlines()[-1:] if done.stdout.strip() else []
        return {"code": done.returncode, "stdout": last, "stderr": done.stderr.strip()[-300:]}
    results["cli_ok"] = cli(work / "c_full")  # the default prompts path: RESULTS_DIR/cl/
    results["cli_bad"] = cli(work / "c_t2", "--prompts", str(prompts))
    print(json.dumps(results))
"""


@pytest.fixture(scope="module")
def outcomes(tmp_path_factory: pytest.TempPathFactory) -> dict:
    work = tmp_path_factory.mktemp("cl_validate")
    drop = {"SHARP_ROOT", "RESULTS_DIR", "NBEST_R_DIR", "GEN_DIR", "PYTHONPATH", "SHARP_SLU_DEVICE"}
    env = {key: value for key, value in os.environ.items() if key not in drop}
    from e2e import config  # noqa: PLC0415 - config imports neither thesis repo

    done_ = subprocess.run(  # noqa: S603 - our own interpreter and probe code
        [sys.executable, "-c", textwrap.dedent(PROBE), str(work), str(COLAB_DIR), str(config.SHARP_ROOT)],
        cwd=EXPERIMENT_ROOT, env=env, capture_output=True, text=True,
        timeout=SUBPROCESS_TIMEOUT_S, check=False,
    )  # fmt: skip
    assert done_.returncode == 0, done_.stderr
    return json.loads(done_.stdout.strip().splitlines()[-1])


def test_the_generator_cli_writes_what_the_validator_accepts(outcomes: dict) -> None:
    # items 0-11; INVALID: index % 4 in (2, 3); eligible: index % 3 != 2 -> re-queried 3, 6, 7, 10
    assert outcomes["t2r_rows"] == {"smoke": 1, "full": 4}
    assert outcomes["t2_model"] == ["Qwen/Qwen3.5-0.8B"]
    equivalence = outcomes["equivalence"]
    assert equivalence["pass"] and equivalence["n"] == 10 and equivalence["stage"] == "cl"
    report = outcomes["full_ok"]["report"]
    assert outcomes["full_ok"]["ok"] and report["stage"] == "cl" and report["phase"] == "full"
    assert report["rows"] == {"T2": 12, "T2R": 4} and report["prompts"] == 12
    assert report["requery"] == {"eligible": 8, "eligible_invalid": 4, "rows": 4}
    assert report["t2_actions"] == {"SELECT": 3, "NONE": 3, "INVALID": 6}
    assert report["equivalence"] == {"n": 10, "n_equal": 10, "device": "cuda"}
    assert report["environment"]["gpu"] == "NVIDIA L4"
    smoke = outcomes["smoke_ok"]
    assert smoke["ok"] and smoke["report"]["rows"] == {"T2": 4, "T2R": 1}


@pytest.mark.parametrize(
    "case, fragment",
    [
        ("smoke_without_limit", "T2: missing for 8 row"),
        ("missing_t2", "T2: missing for 1 row"),
        ("extra_t2r", "T2R: unexpected: 1 row"),
        ("requery_hash", "not the re-query of"),
        ("wrong_model", "not this arm's model"),
        ("torn_line", "is not JSON"),
        ("digest", "generated from prompts with sha256"),
        ("turn1_equivalence", "not a turn-2"),
        ("failed_equivalence", "not a pass"),
        ("empty_no_token", "empty output with no generated token"),
    ],
)
def test_every_kind_of_turn2_damage_is_refused(outcomes: dict, case: str, fragment: str) -> None:
    assert outcomes[case]["ok"] is False
    assert fragment in outcomes[case]["message"], outcomes[case]["message"]


def test_an_empty_output_from_a_stop_token_is_flagged_and_accepted(outcomes: dict) -> None:
    case = outcomes["empty_stop_token"]
    assert case["ok"] and len(case["report"]["empty_outputs"]["T2"]) == 1


def test_the_cl_command_line_says_it_in_exit_codes(outcomes: dict) -> None:
    ok, bad = outcomes["cli_ok"], outcomes["cli_bad"]
    assert ok["code"] == 0 and json.loads(ok["stdout"][0])["stage"] == "cl"
    assert bad["code"] == 1 and bad["stdout"] == [] and "[validate][FAIL]" in bad["stderr"]
