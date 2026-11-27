"""colab/driver.py: the VM-side orchestration, run in-process against a synthetic bundle whose agent
is a stub (no model, no torch). The driver's real subprocess handling, status protocol, sync
tarball, GO handshake, watchdog and unassign order are exercised; the real e2e.agent is covered by
the local validation run (see colab/README.md)."""

from __future__ import annotations

import json
import os
import re
import tarfile
import threading
from pathlib import Path
from typing import Any

import pytest
from colab_support import (
    ARM,
    DriverRun,
    Harness,
    bundle_tools,
    core,
    driver,
    make_bundle,
    synthetic_files,
    tar_bytes,
    wait_until,
)

TOKEN = "hf_" + "Qz7" * 12  # looks like a real token and appears nowhere else
STAGES = ["gen-A R", "gen-A N", "gen-textoracle", "gate R", "gate N", "gen-B R", "gen-B N"]


@pytest.fixture
def harness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Harness:
    return Harness(tmp_path, monkeypatch)


@pytest.fixture(scope="module")
def completed(tmp_path_factory: pytest.TempPathFactory) -> DriverRun:
    """One full run (smoke 2 items, then everything) with a token delivered, shared by the tests
    that only read its results."""
    tmp_path = tmp_path_factory.mktemp("completed")
    with pytest.MonkeyPatch.context() as monkeypatch:
        harness = Harness(tmp_path, monkeypatch)
        harness.content.mkdir(parents=True)
        harness.layout.token_file.write_text(TOKEN + "\n")
        return harness.run("--limit", "2", "--auto-go")


def stage_order(log: str, phase: str) -> list[str]:
    return re.findall(rf"\[driver\] {phase}/(.+?) done; generation rows", log)


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


# --------------------------------------------------------------------------- a full run


def test_both_phases_run_every_stage_in_dependency_order(completed: DriverRun) -> None:
    assert completed.code == 0
    log = completed.log()
    assert stage_order(log, "smoke") == STAGES
    assert stage_order(log, "full") == STAGES
    assert completed.status()["final"]["status"] == "ALL_DONE"


def test_smoke_rows_are_limited_and_full_rows_are_complete(completed: DriverRun) -> None:
    smoke = {name: len(completed.rows("smoke", name)) for name in core.GEN_FILES}
    full = {name: len(completed.rows("full", name)) for name in core.GEN_FILES}
    # the stub escalates every other gated item (index 0, 2, ...)
    assert smoke == {"A_R": 2, "A_N": 2, "A_textoracle_R": 2, "B_R": 1, "B_N": 1}
    assert full == {"A_R": 3, "A_N": 3, "A_textoracle_R": 3, "B_R": 2, "B_N": 2}
    assert completed.status()["rows"] == {"smoke": 8, "full": 13}


def test_status_protocol(completed: DriverRun) -> None:
    status = completed.status()
    assert (status["schema"], status["run_id"], status["arm"], status["state"]) == (
        1,
        "t-1",
        ARM,
        "final",
    )
    assert status["started_ts"] <= status["progress_ts"] <= status["updated_ts"]
    assert status["rows_total"] == 21 and status["final"]["reason"]
    assert (completed.layout.out / "DRIVER_DONE").read_text().strip() == "ALL_DONE"


def test_sync_tarball_holds_every_result_and_no_partial_file(completed: DriverRun) -> None:
    with tarfile.open(completed.layout.sync_tar, "r:gz") as archive:
        names = set(archive.getnames())
    expected = {"progress.log", "environment.json", f"equivalence_{ARM}_cpu.json"}
    for phase in core.PHASES:
        expected |= {f"{phase}/gen/{ARM}/{name}.jsonl" for name in core.GEN_FILES}
        expected |= {
            f"{phase}/gen/{ARM}/{name}.jsonl"
            for name in ("gate_R", "gate_N", "esc_prompts_R", "esc_prompts_N")
        }
    assert names == expected
    assert not list(completed.layout.out.glob("*.tmp"))


def test_token_reaches_the_stages_but_no_file(completed: DriverRun) -> None:
    assert not completed.layout.token_file.exists()
    assert "token visible: True" in completed.log()
    leaked = [name for name, data in completed.every_text_file().items() if TOKEN.encode() in data]
    assert leaked == []
    record = json.loads(completed.layout.env_record.read_text())
    assert record["hf_token"] == "set" and TOKEN not in json.dumps(record)


def test_a_token_a_stage_prints_never_reaches_a_log(harness: Harness) -> None:
    harness.content.mkdir(parents=True)
    harness.layout.token_file.write_text(TOKEN + "\n")
    run = harness.run("--limit", "2", "--run", "smoke", env={"FAKE_LEAK": "1"})
    assert run.code == 0 and "leaked token: ***" in run.log()
    assert [name for name, data in run.every_text_file().items() if TOKEN.encode() in data] == []


def test_environment_record_is_whitelisted(completed: DriverRun) -> None:
    record = json.loads(completed.layout.env_record.read_text())
    assert set(record["env"]) == {"SHARP_SLU_DEVICE", "HF_HOME", "HF_DEACTIVATE_ASYNC_LOAD"}
    assert record["env"]["SHARP_SLU_DEVICE"] == "cpu"  # what the stages ran under, not None
    assert record["env"]["HF_DEACTIVATE_ASYNC_LOAD"] == "1"
    assert record["env"]["HF_HOME"] == str(completed.content.parent / "hf")  # --hf-home
    assert record["pinned"] == driver.PINNED_PACKAGES and record["device"] == "cpu"
    assert record["bundle_manifest"]["n_files"] and record["driver_sha256"] == core.sha256_file(
        Path(driver.__file__)
    )


def test_manifest_n_points_into_the_bundle_and_nothing_else_changes(completed: DriverRun) -> None:
    shipped = (completed.layout.exp_root / "results" / "manifest_N.jsonl").read_text().splitlines()
    local = (completed.layout.results_dir / "manifest_N.jsonl").read_text().splitlines()
    nbest_dir = completed.layout.bundle_dir / core.NBEST_N_REL
    for before, after in zip(shipped, local, strict=True):
        old, new = json.loads(before), json.loads(after)
        assert new["nbest_path"] == str(nbest_dir / f"{old['uid']}.json")
        assert {**new, "nbest_path": old["nbest_path"]} == old
    for name in ("manifest_R.jsonl", "excluded_N.json"):
        assert (completed.layout.results_dir / name).read_bytes() == (
            completed.layout.exp_root / "results" / name
        ).read_bytes()


# --------------------------------------------------------------------------- phases and stops


def test_smoke_only_stops_after_the_smoke_phase(harness: Harness) -> None:
    run = harness.run("--limit", "2", "--run", "smoke")
    assert run.code == 0 and run.status()["final"]["status"] == "SMOKE_ONLY_DONE"
    assert len(run.rows("smoke", "A_R")) == 2 and run.rows("full", "A_R") == []


def test_equivalence_failure_stops_before_any_generation(harness: Harness) -> None:
    run = harness.run("--auto-go", env={"FAKE_EQUIV": "fail"})
    final = run.status()["final"]
    assert run.code == 1 and final["status"] == "FAILED"
    assert final["reason"].startswith("EQUIVALENCE FAIL: 9/10 identical")
    assert stage_order(run.log(), "smoke") == []
    assert json.loads(run.layout.equivalence_json.read_text())["pass"] is False
    assert run.rows("smoke", "A_R") == []


def test_a_failing_stage_is_a_failed_final_status(harness: Harness) -> None:
    run = harness.run("--auto-go", env={"FAKE_FAIL": "gate N"})
    final = run.status()["final"]
    assert run.code == 1 and final["status"] == "FAILED"
    assert "smoke/gate N failed (exit 3)" in final["reason"]
    assert "boom: gate N" in run.log()
    assert run.rows("full", "A_R") == []


def test_unknown_arm_fails_before_pip_and_weights(harness: Harness) -> None:
    harness.monkeypatch.setattr(
        driver, "download_weights", lambda *a: pytest.fail("weights fetched")
    )
    run = harness.run("--auto-go", arm="ghost")
    assert run.code == 1
    assert "unknown arm 'ghost'" in run.status()["final"]["reason"]


def test_stall_kills_the_stage_and_ends_stalled(harness: Harness) -> None:
    run = harness.run("--auto-go", "--stall-min", "0.03", env={"FAKE_HANG": "gen-A R"})
    final = run.status()["final"]
    assert run.code == 1 and final["status"] == "STALLED"
    assert "smoke/gen-A R" in final["reason"]
    pid = int((run.layout.results_dir / "hang.pid").read_text())
    assert not pid_alive(pid)


def test_the_time_budget_ends_the_run(harness: Harness) -> None:
    run = harness.run("--auto-go", "--max-minutes", "0.0005", env={"FAKE_DELAY": "0.5"})
    assert run.status()["final"]["status"] == "TIMEOUT" and run.code == 1


def test_go_gate_holds_the_full_phase_until_the_launcher_says_go(harness: Harness) -> None:
    outcome: dict[str, int] = {}
    thread = threading.Thread(
        target=lambda: outcome.update(code=driver.main(harness.argv("--limit", "2")))
    )
    thread.start()
    status_path = harness.layout.status_path

    def awaiting() -> bool:
        return (
            status_path.is_file() and json.loads(status_path.read_text())["state"] == "awaiting_go"
        )

    wait_until(awaiting)
    waiting = DriverRun(0, harness.content, harness.layout)
    assert len(waiting.rows("smoke", "A_R")) == 2 and waiting.rows("full", "A_R") == []
    with tarfile.open(harness.layout.sync_tar, "r:gz") as archive:  # the launcher pulls this
        assert f"smoke/gen/{ARM}/A_R.jsonl" in archive.getnames()
    harness.layout.go_file.write_text("go\n")
    thread.join(60)
    assert outcome["code"] == 0
    assert len(waiting.rows("full", "A_R")) == 3 and not harness.layout.go_file.exists()


def test_no_go_in_time_ends_the_run(harness: Harness) -> None:
    run = harness.run("--limit", "2", "--go-timeout-min", "0.01")
    assert run.status()["final"]["status"] == "GO_TIMEOUT" and run.code == 1
    assert run.rows("full", "A_R") == []


# --------------------------------------------------------------------------- unassign order


def test_final_status_is_written_before_the_runtime_is_unassigned(harness: Harness) -> None:
    marker = harness.tmp_path / "unassigned"
    harness.monkeypatch.setattr(
        driver, "UNASSIGN_CODE", f"import pathlib; pathlib.Path({str(marker)!r}).write_text('x')"
    )
    run = harness.run("--limit", "2", "--auto-go", unassign=True)
    assert marker.exists()
    log = run.log()
    assert log.index("FINAL ALL_DONE") < log.index("runtime.unassign() called")


def test_a_failed_run_also_ends_in_unassign(harness: Harness) -> None:
    marker = harness.tmp_path / "unassigned"
    harness.monkeypatch.setattr(
        driver, "UNASSIGN_CODE", f"import pathlib; pathlib.Path({str(marker)!r}).write_text('x')"
    )
    run = harness.run("--auto-go", unassign=True, env={"FAKE_FAIL": "gen-A R"})
    assert run.code == 1 and marker.exists()


def test_local_mode_never_unassigns_and_skips_pip(harness: Harness) -> None:
    marker = harness.tmp_path / "unassigned"
    harness.monkeypatch.setattr(
        driver, "UNASSIGN_CODE", f"import pathlib; pathlib.Path({str(marker)!r}).write_text('x')"
    )
    harness.monkeypatch.setattr(driver, "ensure_packages", lambda ctx: pytest.fail("pip ran"))
    argv = ["--local", "--arm", ARM, "--device", "cpu", "--content-root", str(harness.content),
            "--bundle", str(harness.bundle), "--hf-home", str(harness.tmp_path / "hf"),
            "--run", "smoke", "--limit", "2", "--grace-s", "30"]  # fmt: skip
    assert driver.main(argv) == 0
    assert not marker.exists()
    log = (harness.content / "pmc_out" / ARM / "progress.log").read_text()
    assert "not unassigning" in log


def test_pip_step_runs_unless_disabled(harness: Harness) -> None:
    calls: list[int] = []
    harness.monkeypatch.setattr(driver, "ensure_packages", lambda ctx: calls.append(1))
    harness.run("--limit", "2", "--run", "smoke", pip=True)
    assert calls == [1]


FAKE_COLABTOOLS = {
    "httplib2.py": "class HttpLib2Error(Exception):\n    pass\n",
    "google/__init__.py": "",
    "google/colab/__init__.py": "",
    "google/colab/errors.py": "class RuntimeManagementError(Exception):\n    pass\n",
    "google/colab/runtime.py": (
        "import os\nfrom google.colab import errors\n"
        "def unassign():\n    mode = os.environ['FAKE_UNASSIGN']\n"
        "    if mode == 'refused':\n        raise errors.RuntimeManagementError('no VM')\n"
        "    if mode == 'unreachable':\n        raise ConnectionRefusedError()\n"
        "    if mode == 'frontend':\n        raise AttributeError('no kernel')\n"
    ),
}


@pytest.mark.parametrize(
    "mode, expected",
    [
        ("ok", "runtime.unassign() called: UNASSIGN_REQUESTED"),
        ("frontend", "called: UNASSIGN_REQUESTED (frontend call failed: AttributeError)"),
        ("refused", "failed: refused: no VM"),
        ("unreachable", "failed: could not reach the runtime service: ConnectionRefusedError"),
    ],
)
def test_unassign_reads_colabtools_outcomes_truthfully(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, expected: str
) -> None:
    """colabtools POSTs the unassign first and only then asks the notebook frontend to disconnect,
    which cannot work in this child process; only the first step decides the outcome."""
    for name, text in FAKE_COLABTOOLS.items():
        (tmp_path / "fake" / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "fake" / name).write_text(text)
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "fake"))
    monkeypatch.setenv("FAKE_UNASSIGN", mode)
    assert expected in driver.unassign_runtime()


def test_unassign_never_raises_and_cannot_hang(monkeypatch: pytest.MonkeyPatch) -> None:
    assert driver.unassign_runtime().startswith("runtime.unassign() failed")  # no google.colab here
    monkeypatch.setattr(driver, "UNASSIGN_CODE", "import time; time.sleep(30)")
    assert "did not complete" in driver.unassign_runtime(timeout_s=0.3)


# --------------------------------------------------------------------------- resume, weights, pid


def make_resume(tmp_path: Path, rows: list[dict[str, Any]], member: str) -> Path:
    data = "".join(json.dumps(row) + "\n" for row in rows).encode()
    return tar_bytes({member: data}, tmp_path / "resume.tar.gz")


def test_resumed_rows_are_restored_and_not_generated_again(harness: Harness) -> None:
    done = {
        "uid": "r0_0",
        "phase": "A_R",
        "prompt_hash": "hr0_0",
        "model_id": "m",
        "output": "RESUMED",
    }
    resume = make_resume(harness.tmp_path, [done], f"full/gen/{ARM}/A_R.jsonl")
    run = harness.run("--limit", "2", "--auto-go", "--resume", str(resume))
    rows = run.rows("full", "A_R")
    assert [row["uid"] for row in rows] == ["r0_0", "r1_1", "r2_2"]
    assert rows[0]["output"] == "RESUMED" and rows[1]["output"] != "RESUMED"
    assert run.rows("smoke", "A_R")[0]["output"] != "RESUMED"


def test_a_resume_archive_may_only_hold_generation_rows(harness: Harness) -> None:
    resume = make_resume(harness.tmp_path, [{"uid": "x"}], "evil.txt")
    run = harness.run("--limit", "2", "--auto-go", "--resume", str(resume))
    assert run.status()["final"]["status"] == "FAILED"
    assert "not generation rows" in run.status()["final"]["reason"]
    assert run.rows("full", "A_R") == []


def test_weights_are_retried_but_a_gated_repo_fails_at_once(harness: Harness) -> None:
    counter = harness.tmp_path / "attempts"
    flaky = (
        f"import pathlib, sys\np = pathlib.Path({str(counter)!r})\n"
        "n = int(p.read_text()) + 1 if p.exists() else 1\np.write_text(str(n))\n"
        "sys.exit('transient') if n < 3 else print('WEIGHTS_PATH /ok')"
    )
    harness.monkeypatch.setattr(driver, "DOWNLOAD_CODE", flaky)
    assert harness.run("--limit", "2", "--run", "smoke").code == 0
    assert counter.read_text() == "3"


def test_gated_repo_stops_without_retrying(harness: Harness) -> None:
    counter = harness.tmp_path / "attempts"
    gated = (
        f"import pathlib, sys\np = pathlib.Path({str(counter)!r})\n"
        "n = int(p.read_text()) + 1 if p.exists() else 1\np.write_text(str(n))\n"
        "sys.exit('huggingface_hub.errors.GatedRepoError: 403 Forbidden')"
    )
    harness.monkeypatch.setattr(driver, "DOWNLOAD_CODE", gated)
    run = harness.run("--limit", "2", "--run", "smoke")
    assert run.code == 1 and "gated repo" in run.status()["final"]["reason"]
    assert counter.read_text() == "1"


def test_a_second_driver_is_refused_while_the_first_lives(harness: Harness) -> None:
    pid_file = harness.layout.pid_file
    pid_file.parent.mkdir(parents=True)
    pid_file.write_text(f"{os.getppid()}\n")  # the process that started pytest is alive
    run = harness.run("--limit", "2", "--run", "smoke")
    assert run.code == 1 and "another driver is running" in run.status()["final"]["reason"]


# --------------------------------------------------------------------------- unpack


def test_unpack_removes_a_stale_tree_and_verifies_every_file(tmp_path: Path) -> None:
    layout = core.Layout(tmp_path / "content", ARM, "cpu")
    stale = layout.bundle_dir / "left_over.txt"
    stale.parent.mkdir(parents=True)
    stale.write_text("from an earlier session")
    header = core.unpack_bundle(make_bundle(tmp_path), layout, {})
    assert not stale.exists() and header["format"] == "1"
    assert core.verify_tree(layout.bundle_dir) == []
    (layout.exp_root / "e2e" / "agent.py").write_text("tampered")
    (layout.bundle_dir / "extra.py").write_text("x")
    assert core.verify_tree(layout.bundle_dir) == [
        f"changed: {core.EXP_REL}/e2e/agent.py",
        "unexpected: extra.py",
    ]


def test_unpack_refuses_a_bundle_that_does_not_match_its_manifest(tmp_path: Path) -> None:
    files = synthetic_files()
    entries = [bundle_tools.Entry.of(rel, text.encode()) for rel, text in sorted(files.items())]
    lying = [
        bundle_tools.Entry(e.relpath, e.data, "0" * 64) if e.relpath.endswith("config.py") else e
        for e in entries
    ]
    path = tmp_path / "bad.tar.gz"
    bundle_tools.write_bundle(entries, bundle_tools.format_manifest(lying), path)
    layout = core.Layout(tmp_path / "content", ARM, "cpu")
    with pytest.raises(core.StepFailure, match="differs from its manifest"):
        core.unpack_bundle(path, layout, {})


def test_unpack_refuses_members_outside_the_bundle_directory(tmp_path: Path) -> None:
    path = tar_bytes({"evil/x.txt": b"x"}, tmp_path / "evil.tar.gz")
    with pytest.raises(core.StepFailure, match="outside pmc_bundle"):
        core.unpack_bundle(path, core.Layout(tmp_path / "content", ARM, "cpu"), {})


def test_unpack_refuses_a_bundle_built_with_another_driver(tmp_path: Path) -> None:
    files = synthetic_files()
    files[core.DRIVER_REL] += "# another driver\n"
    layout = core.Layout(tmp_path / "content", ARM, "cpu")
    running = {core.DRIVER_REL: Path(driver.__file__)}  # the copy that is executing
    with pytest.raises(core.StepFailure, match="differs from the one in the bundle"):
        core.unpack_bundle(make_bundle(tmp_path, files), layout, running)


def test_a_missing_n_best_file_in_the_bundle_is_found_before_any_gpu_work(tmp_path: Path) -> None:
    files = synthetic_files()
    del files[f"{core.NBEST_N_REL}/irrelevance_1.json"]
    layout = core.Layout(tmp_path / "content", ARM, "cpu")
    core.unpack_bundle(make_bundle(tmp_path, files), layout, {})
    with pytest.raises(core.StepFailure, match="1 N N-best file"):
        core.localize_results(layout)


# --------------------------------------------------------------------------- options, pip, env


def test_local_mode_needs_a_content_root_and_disables_pip_and_unassign(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        driver.parse_options(["--arm", ARM, "--local"])
    opts = driver.parse_options(
        ["--arm", ARM, "--local", "--content-root", str(tmp_path), "--grace-s", "60"]
    )
    assert (opts.no_pip, opts.no_unassign, opts.grace_s) == (True, True, 0.0)
    assert opts.bundle == tmp_path / "bundle.tar.gz" and opts.hf_home == tmp_path / "hf_home"


def test_defaults_are_the_colab_ones(monkeypatch: pytest.MonkeyPatch) -> None:
    opts = driver.parse_options(["--arm", ARM, "--grace-s", "300"])
    assert opts.content_root == Path("/content") and opts.device == "cuda" and opts.run == "both"
    assert (opts.no_pip, opts.no_unassign, opts.grace_s, opts.limit) == (False, False, 300.0, 5)
    assert opts.stall_s == 20 * 60 and opts.sync_s == core.RESULT_SYNC_S


@pytest.mark.parametrize("arm", ["Llama 3B", "../x", "", "a-b"])
def test_an_arm_must_be_a_plain_key(arm: str) -> None:
    with pytest.raises(SystemExit):
        driver.parse_options(["--arm", arm])


@pytest.mark.parametrize("flag", ["--limit", "--full-limit"])
def test_limits_must_be_positive(flag: str) -> None:
    with pytest.raises(SystemExit):
        driver.parse_options(["--arm", ARM, flag, "0"])


def test_pip_installs_exactly_both_pins_only_when_one_is_missing(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    versions = {"transformers": "4.0.0", "huggingface_hub": "1.26.0", "accelerate": "1.16.0"}
    commands: list[list[str]] = []

    def fake_pip(ctx: Any, command: Any) -> None:
        commands.append(list(command))
        versions.update(transformers="5.14.1", huggingface_hub="1.26.0")

    monkeypatch.setattr(driver, "installed_version", lambda name: versions.get(name))
    monkeypatch.setattr(driver, "_pip", fake_pip)
    ctx = context_for(harness)
    driver.ensure_packages(ctx)
    assert len(commands) == 1
    assert commands[0][-2:] == ["transformers==5.14.1", "huggingface_hub==1.26.0"]
    assert "-q" in commands[0] and commands[0][1:3] == ["-m", "pip"]
    driver.ensure_packages(ctx)  # now satisfied: nothing more to install
    assert len(commands) == 1


def test_pip_that_leaves_a_pin_unmet_is_a_failure(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(driver, "installed_version", lambda name: "0.0.1")
    monkeypatch.setattr(driver, "_pip", lambda ctx, command: None)
    with pytest.raises(core.StepFailure, match="pinned packages not installed"):
        driver.ensure_packages(context_for(harness))


def test_accelerate_is_installed_only_when_missing_or_too_old(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    versions: dict[str, str | None] = {**driver.PINNED_PACKAGES, "accelerate": None}
    commands: list[list[str]] = []
    monkeypatch.setattr(driver, "installed_version", lambda name: versions.get(name))
    monkeypatch.setattr(driver, "_pip", lambda ctx, command: commands.append(list(command)))
    driver.ensure_packages(context_for(harness))
    assert commands[0][-1] == "accelerate>=1.1.0"
    versions["accelerate"] = "1.0.2"
    driver.ensure_packages(context_for(harness))
    assert len(commands) == 2
    versions["accelerate"] = "1.16.0"
    driver.ensure_packages(context_for(harness))
    assert len(commands) == 2


def context_for(harness: Harness) -> Any:
    layout = harness.layout
    log = core.Log(layout.log_path)
    opts = driver.parse_options(
        ["--arm", ARM, "--content-root", str(harness.content), "--device", "cpu"]
    )
    return driver.Context(opts, layout, log, core.Status(layout.status_path, "t", ARM), 1e12)


def test_stage_env_points_every_path_into_the_content_root(harness: Harness) -> None:
    ctx = context_for(harness)
    env = driver.stage_env(ctx, "smoke")
    content = str(harness.content)
    assert env["SHARP_SLU_DEVICE"] == "cpu" and env["HF_DEACTIVATE_ASYNC_LOAD"] == "1"
    for name in ("SHARP_ROOT", "RESULTS_DIR", "NBEST_R_DIR", "GEN_DIR", "HF_HOME"):
        assert env[name].startswith(content), name
    assert env["GEN_DIR"].endswith("/smoke/gen") and env["NBEST_R_DIR"].endswith("data/nbest/R")
    assert "HF_HUB_OFFLINE" not in env
    local = driver.Context(
        driver.parse_options(["--arm", ARM, "--local", "--content-root", content]),
        ctx.layout, ctx.log, ctx.status, 1e12,
    )  # fmt: skip
    assert driver.stage_env(local, "full")["HF_HUB_OFFLINE"] == "1"


def test_the_manifest_round_trips(tmp_path: Path) -> None:
    entries = [bundle_tools.Entry.of(rel, text.encode()) for rel, text in synthetic_files().items()]
    text = bundle_tools.format_manifest(sorted(entries, key=lambda entry: entry.relpath))
    header, files = core.parse_manifest(text)
    assert files == {entry.relpath: entry.sha256 for entry in entries}
    assert header["n_files"] == str(len(entries)) and header["format"] == "1"
    with pytest.raises(ValueError, match="no 'files:' section"):
        core.parse_manifest("bundle: x\n")
    with pytest.raises(ValueError, match="line 3"):
        core.parse_manifest("bundle: x\nfiles:\nnot a hash line\n")
