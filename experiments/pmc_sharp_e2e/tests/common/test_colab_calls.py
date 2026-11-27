"""colab/colab_calls.py: the 0.8.0 CLI and acl2027's guarded allocation as the launcher drives them.
The wrapper against a recording subprocess runner and against the faithful fakes (fake_colab.py,
fake_safety/launch_session.py, fake_state.py); the keep-alive supervisor with fake and real
processes; list_endpoints.py as a subprocess. No `colab` subcommand and no guard script of
acl2027 is ever run, and nothing reaches the network."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from colab_support import COLAB_DIR

import colab_calls  # noqa: E402  (colab/ is on sys.path through colab_support)
import list_endpoints  # noqa: E402
from colab_calls import (  # noqa: E402
    AllocationRaced,
    Colab,
    KeepAliveProcess,
    LaunchError,
    SessionGone,
)

TESTS = Path(__file__).resolve().parent
FAKE_COLAB = TESTS / "fake_colab.py"
FAKE_SAFETY = TESTS / "fake_safety"
ENV = {"COLAB": "colab-x --flag", "COLAB_PY": "python-x", "COLAB_SAFETY_DIR": "/safety"}


class Runner:
    """Records subprocess.run calls and answers them."""

    def __init__(
        self, answer: Callable[[list[str]], subprocess.CompletedProcess] | None = None
    ) -> None:
        self.calls: list[tuple[list[str], dict]] = []
        self.answer = answer or (
            lambda command: subprocess.CompletedProcess(command, 0, "ok\n", "")
        )

    def __call__(self, command: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        self.calls.append((command, kwargs))
        return self.answer(command)


def replying(code: int, out: str = "", err: str = "") -> Runner:
    return Runner(lambda command: subprocess.CompletedProcess(command, code, out, err))


# --------------------------------------------------------------------------- which CLI


def test_the_unsigned_0_6_0_cli_is_never_a_default() -> None:
    """It keeps no sign-in and would start a fresh OAuth flow: only the 0.8.0 toolbundle is used."""
    defaults = [colab_calls.DEFAULT_COLAB, colab_calls.DEFAULT_PYTHON, colab_calls.CLI_DIR]
    assert all("toolbundle-colab-cli080" in str(path) for path in defaults)
    assert all("colab_official_cli_venv" not in str(path) for path in defaults)
    assert colab_calls.colab_command({}) == [str(colab_calls.DEFAULT_COLAB)]
    assert colab_calls.helper_python({}) == str(colab_calls.DEFAULT_PYTHON)
    assert colab_calls.SAFETY_DIR.name == "colab_safety_20261124"
    assert "acl2027" in str(colab_calls.SAFETY_DIR)


def test_cli_problems_names_what_is_missing(tmp_path: Path) -> None:
    problems = colab_calls.cli_problems(
        {
            "COLAB": str(tmp_path / "colab"),
            "COLAB_PY": str(tmp_path / "py"),
            "COLAB_SAFETY_DIR": str(tmp_path),
        }  # fmt: skip
    )
    text = "\n".join(problems)
    assert "not at" in text and "COLAB_PY" in text and "launch_session.py is missing" in text
    assert (
        colab_calls.cli_problems(
            {
                "COLAB": sys.executable,
                "COLAB_PY": sys.executable,
                "COLAB_SAFETY_DIR": str(FAKE_SAFETY),
            }
        )
        == []
    )


# --------------------------------------------------------------------------- the VM verbs


def test_every_call_has_a_timeout_no_stdin_and_a_quiet_environment(tmp_path: Path) -> None:
    runner = Runner()
    colab = Colab({**ENV, "PYTHONPATH": "kept"}, "sess", run=runner)
    colab.upload(tmp_path / "a", Path("/content/a"))
    colab.download(Path("/content/b"), tmp_path / "b")
    colab.exec_file(tmp_path / "c")
    colab.stop()
    verbs = [call[0][2] for call in runner.calls]
    assert verbs == ["upload", "download", "exec", "stop"]
    assert all(call[0][:2] == ["colab-x", "--flag"] for call in runner.calls)
    for _, kwargs in runner.calls:
        assert kwargs["timeout"] > 0 and kwargs["stdin"] is subprocess.DEVNULL
        env = kwargs["env"]
        assert env["COLAB_CLI_AUTO_UPDATE"] == "0" and env["PYTHONDONTWRITEBYTECODE"] == "1"
        assert env["NO_COLOR"] == "1" and env["PYTHONPATH"] == "kept"
    assert runner.calls[2][0][3:] == ["-s", "sess", "-f", str(tmp_path / "c"), "--timeout", "180"]


def test_a_vanished_session_is_told_apart_from_a_failed_call(tmp_path: Path) -> None:
    gone = "[colab] Session 'sess' not found.\n"
    for verb in ("upload", "download", "exec_file"):
        colab = Colab(ENV, "sess", run=replying(1, gone))
        args = {
            "upload": (tmp_path / "a", Path("/content/a")),
            "download": (Path("/content/a"), tmp_path / "a"),
            "exec_file": (tmp_path / "a",),
        }[verb]
        with pytest.raises(SessionGone, match="runtime is gone"):
            getattr(colab, verb)(*args)
    other = Colab(ENV, "sess", run=replying(1, "[colab] Session 'other' not found.\n"))
    assert other.download(Path("/content/a"), tmp_path / "a") is False  # not ours: a plain failure
    assert SessionGone.exit_code == 4 and issubclass(SessionGone, LaunchError)


def test_stop_is_a_success_for_a_session_the_cli_does_not_know() -> None:
    assert Colab(ENV, "s", run=replying(0, "[colab] Session 's' not found.\n")).stop() is True
    assert Colab(ENV, "s", run=replying(1, "", "ColabRequestError")).stop() is False


def test_exec_needs_the_marker_the_cell_prints_because_colab_exits_0_on_a_cell_error(
    tmp_path: Path,
) -> None:
    out = Colab(ENV, "s", run=replying(0, "", "Traceback (most recent call last)")).exec_file(
        tmp_path / "cell.py"
    )
    assert "PMC_DRIVER_STARTED" not in out and "Traceback" in out


def test_a_timed_out_call_is_an_error_result_not_a_hang(tmp_path: Path) -> None:
    def hang(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    colab = Colab(ENV, "s", run=hang)
    assert colab.download(Path("/content/x"), tmp_path / "x") is False
    with pytest.raises(LaunchError, match="timed out"):
        colab.upload(tmp_path / "a", Path("/content/a"))


# --------------------------------------------------------------------------- guarded allocation

ACK = {
    "status": "ARMED", "session_id": "pmc-sweep-x", "accelerator": "L4", "gpu": "NVIDIA L4",
    "remote_guard": True, "local_guard": True, "deadline_epoch": 1.0e10,
}  # fmt: skip


def test_the_allocation_is_launch_session_with_sweep_fast_and_every_live_endpoint(
    tmp_path: Path,
) -> None:
    colab = Colab(ENV, "pmc-sweep-x", run=Runner())
    argv = colab.allocation_argv("L4", 120.0, ["ep-b", "ep-a"], tmp_path / "g")
    assert argv == [
        "python-x", "/safety/launch_session.py",
        "--session", "pmc-sweep-x", "--accelerator", "L4", "--minutes", "120", "--sweep-fast",
        "--coexist-endpoint", "ep-b", "--coexist-endpoint", "ep-a",
        "--output", str(tmp_path / "g"),
    ]  # fmt: skip
    assert "-P" not in argv  # the guard scripts import their siblings: their folder must be first
    assert "--new" not in argv and "colab" not in " ".join(argv[:2])
    assert colab.allocation_argv("A100", 45.5, [], tmp_path)[7] == "45.5"


def test_a_successful_allocation_returns_the_ack_and_remembers_the_guard_folder(
    tmp_path: Path,
) -> None:
    runner = replying(0, "noise\n" + json.dumps(ACK) + "\n")
    colab = Colab(ENV, "pmc-sweep-x", run=runner)
    assert colab.allocate("L4", 120, ["e1"], tmp_path / "g") == ACK
    assert colab.guard_dir == tmp_path / "g"
    command, kwargs = runner.calls[0]
    assert command[1] == "/safety/launch_session.py" and kwargs["timeout"] == 300
    assert kwargs["env"]["PYTHONDONTWRITEBYTECODE"] == "1"  # acl2027's folder is never written to


def test_a_refusal_before_allocating_is_a_race_and_only_that_is(tmp_path: Path) -> None:
    race = "usage: launch_session.py ...\nlaunch_session.py: error: Foreign runtime or assignment count limit\n"
    with pytest.raises(AllocationRaced):
        Colab(ENV, "s", run=replying(2, "", race)).allocate("L4", 120, [], tmp_path)
    for text in ("error: Session name already exists", "error: Use a fresh output directory"):
        with pytest.raises(LaunchError) as raised:
            Colab(ENV, "s", run=replying(2, "", text)).allocate("L4", 120, [], tmp_path)
        assert not isinstance(raised.value, AllocationRaced)  # a different refusal is not retried


def test_a_failed_allocation_shows_the_sanitised_receipt_and_remembers_the_guard(
    tmp_path: Path,
) -> None:
    guard = tmp_path / "g"
    guard.mkdir()
    (guard / "failure.json").write_text(
        json.dumps({"error_type": "ColabRequestError", "http_status": 412})
    )
    colab = Colab(
        ENV, "s", run=replying(1, "", "Guarded launch failed; inspect sanitized failure receipt")
    )
    with pytest.raises(LaunchError, match="412.*GPU slots are full") as raised:
        colab.allocate("L4", 120, [], guard)
    assert not isinstance(raised.value, AllocationRaced)
    assert colab.guard_dir == guard  # the guard may be armed: the release must signal it


def test_an_allocation_that_times_out_still_leaves_the_guard_to_be_signalled(
    tmp_path: Path,
) -> None:
    def hang(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    colab = Colab(ENV, "s", run=hang)
    with pytest.raises(LaunchError, match="timed out"):
        colab.allocate("L4", 120, [], tmp_path / "g")
    assert colab.guard_dir == tmp_path / "g"


def test_the_guard_folder_is_remembered_before_launch_session_runs_so_ctrl_c_can_release_it(
    tmp_path: Path,
) -> None:
    def interrupted(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        raise KeyboardInterrupt

    colab = Colab(ENV, "s", run=interrupted)
    with pytest.raises(KeyboardInterrupt):
        colab.allocate("L4", 120, [], tmp_path / "g")
    assert colab.guard_dir == tmp_path / "g"  # the local guard may be armed: it can be signalled
    colab.signal_guards(remote=False)
    assert (tmp_path / "g" / colab_calls.LOCAL_DONE).is_file()


def test_the_done_file_upload_has_a_short_timeout(tmp_path: Path) -> None:
    runner = Runner()
    colab = Colab(ENV, "sess", run=runner)
    colab.guard_dir = tmp_path
    colab.signal_guards(remote=True)
    assert runner.calls[0][1]["timeout"] == colab_calls.DONE_UPLOAD_TIMEOUT_S == 60


def test_the_ack_is_the_last_json_object_launch_session_printed() -> None:
    assert colab_calls.parse_ack("a\n{bad json\n" + json.dumps(ACK) + "\ntrailing\n") == ACK
    with pytest.raises(LaunchError, match="no guard acknowledgement"):
        colab_calls.parse_ack("nothing useful\n[1, 2]\n")


def test_the_guard_scripts_still_take_the_flags_this_launcher_passes() -> None:
    env = {"COLAB_PY": sys.executable, "COLAB_SAFETY_DIR": str(FAKE_SAFETY)}
    assert Colab(env, "s").guard_problems() == []  # `--help`: no import of the CLI, no account
    help_text = "usage: x\n  --session --accelerator --minutes --sweep-fast --output\n"
    problems = Colab(ENV, "s", run=replying(0, help_text)).guard_problems()
    assert problems == ["launch_session.py no longer takes --coexist-endpoint"]
    assert "failed" in Colab(ENV, "s", run=replying(1, "", "boom")).guard_problems()[0]


def test_the_fake_launch_session_has_the_real_flags() -> None:
    """The stand-in the other tests allocate through must not drift from acl2027's grammar."""
    real = Path(colab_calls.SAFETY_DIR / "launch_session.py")
    if not real.is_file():
        pytest.skip("acl2027's launch_session.py is not on this machine")
    text = real.read_text()
    declared = set(re.findall(r"add_argument\(\s*['\"](--[a-z0-9-]+)", text))
    assert set(colab_calls.GUARD_FLAGS) <= declared  # every flag the launcher passes exists there
    assert set(colab_calls.GUARD_FLAGS) <= set(
        re.findall(
            r"add_argument\(\s*['\"](--[a-z0-9-]+)", (FAKE_SAFETY / "launch_session.py").read_text()
        )
    )  # and in the stand-in the other tests allocate through
    assert colab_calls.RACE_MESSAGE in text  # the refusal the launcher retries


# --------------------------------------------------------------------------- the guards' done files


def test_the_local_guard_is_signalled_on_every_release_the_remote_one_only_after_a_failed_stop(
    tmp_path: Path,
) -> None:
    runner = Runner()
    colab = Colab(ENV, "sess", run=runner)
    colab.signal_guards(remote=True)  # no allocation yet: no guard folder, still no crash
    assert [c[0][2] for c in runner.calls] == ["upload"]
    runner.calls.clear()
    colab.guard_dir = tmp_path
    colab.signal_guards(remote=False)
    assert (tmp_path / colab_calls.LOCAL_DONE).is_file() and runner.calls == []
    colab.signal_guards(remote=True)
    upload = runner.calls[0][0]
    assert upload[2:4] == ["upload", "-s"] and upload[-1] == "/content/acl_job.done"


def test_a_release_whose_runtime_is_gone_does_not_fail_on_the_remote_done_file(
    tmp_path: Path,
) -> None:
    colab = Colab(ENV, "sess", run=replying(1, "[colab] Session 'sess' not found.\n"))
    colab.guard_dir = tmp_path
    colab.signal_guards(remote=True)  # SessionGone is swallowed: the deadline guards remain
    assert (tmp_path / colab_calls.LOCAL_DONE).is_file()


# --------------------------------------------------------------------------- the account (read-only)


@pytest.fixture
def account(tmp_path: Path) -> tuple[Colab, Path]:
    home = tmp_path / "home"
    home.mkdir()
    (home / "endpoints.json").write_text(
        json.dumps(
            [
                {"endpoint": "ep-theirs", "accelerator": "A100", "session": None},
                {"endpoint": "ep-ours", "accelerator": "L4", "session": "pmc-sweep-x"},
            ]
        )
    )
    (home / "pmc-sweep-x").mkdir()
    (home / "pmc-sweep-x" / "session.json").write_text(
        json.dumps({"name": "pmc-sweep-x", "endpoint": "ep-ours", "accelerator": "L4"})
    )
    env = {
        **os.environ, "COLAB_PY": sys.executable, "COLAB_CLIENT_FACTORY": "fake_state:make",
        "FAKE_COLAB_HOME": str(home), "PYTHONPATH": str(TESTS),
    }  # fmt: skip
    return Colab(env, "pmc-sweep-x"), home


def test_live_endpoints_lists_every_runtime_and_who_owns_it(account: tuple[Colab, Path]) -> None:
    colab, home = account
    rows = colab.live_endpoints()
    assert rows == [
        {"endpoint": "ep-theirs", "accelerator": "A100", "session": None},
        {"endpoint": "ep-ours", "accelerator": "L4", "session": "pmc-sweep-x"},
    ]
    assert not (home / "calls.jsonl").exists()  # no CLI verb: one listing, nothing else


def test_the_listing_carries_no_token_and_no_url(account: tuple[Colab, Path]) -> None:
    colab, _ = account
    text = json.dumps(colab.live_endpoints())
    assert "token" not in text.lower() and "http" not in text.lower()


def test_a_listing_that_fails_says_so_instead_of_returning_nothing(
    tmp_path: Path, account: tuple[Colab, Path]
) -> None:
    colab, home = account
    (home / "endpoints.json").write_text("{not json")
    with pytest.raises(LaunchError, match="could not list.*signed in"):
        colab.live_endpoints()


def test_describe_maps_endpoints_to_local_sessions() -> None:
    from types import SimpleNamespace as NS

    rows = list_endpoints.describe(
        [NS(endpoint="e1", accelerator=NS(name="L4")), NS(endpoint="e2", accelerator="H100")],
        {"mine": NS(endpoint="e1")},
    )
    assert rows == [
        {"endpoint": "e1", "accelerator": "L4", "session": "mine"},
        {"endpoint": "e2", "accelerator": "H100", "session": None},
    ]


# --------------------------------------------------------------------------- the fake CLI


@pytest.fixture
def fake_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Colab, Path]:
    """The real wrapper talking to tests/common/fake_colab.py, whose argument grammar is the
    real CLI's, with a session allocated through the fake launch_session.py."""
    home = tmp_path / "fake_home"
    home.mkdir()
    monkeypatch.setenv("FAKE_COLAB_HOME", str(home))
    env = {
        **os.environ, "COLAB": f"{sys.executable} {FAKE_COLAB}", "COLAB_PY": sys.executable,
        "COLAB_SAFETY_DIR": str(FAKE_SAFETY),
    }  # fmt: skip
    colab = Colab(env, "pmc-sweep-s1")
    colab.allocate("L4", 120, [], tmp_path / "guard")
    return colab, home


def test_the_wrapper_speaks_the_cli_grammar_for_every_verb(
    fake_cli: tuple[Colab, Path], tmp_path: Path
) -> None:
    colab, home = fake_cli
    local = tmp_path / "a.txt"
    local.write_text("hello")
    remote = home / "pmc-sweep-s1" / "content" / "a.txt"
    colab.upload(local, remote)
    pulled = tmp_path / "pulled.txt"
    assert colab.download(remote, pulled) and pulled.read_text() == "hello"
    assert colab.download(home / "pmc-sweep-s1" / "missing", tmp_path / "x") is False
    cell = tmp_path / "cell.py"
    cell.write_text("print('PMC_DRIVER_STARTED pid=1')")
    assert "PMC_DRIVER_STARTED" in colab.exec_file(cell)
    assert colab.stop() is True
    assert colab.stop() is True  # the real CLI exits 0 for a session it does not know
    verbs = [json.loads(line) for line in (home / "calls.jsonl").read_text().splitlines()]
    assert [v[0] for v in verbs] == ["upload", "download", "download", "exec", "stop", "stop"]
    assert verbs[3][1:] == ["-s", "pmc-sweep-s1", "-f", str(cell), "--timeout", "180"]


def test_the_launcher_never_calls_colab_new(fake_cli: tuple[Colab, Path], tmp_path: Path) -> None:
    colab, home = fake_cli
    done = subprocess.run(
        [sys.executable, str(FAKE_COLAB), "new", "-s", "x", "--gpu", "L4"],
        capture_output=True, text=True, env={**os.environ, "FAKE_COLAB_HOME": str(home)},
        check=False,
    )  # fmt: skip
    assert done.returncode == 2 and "invalid choice" in done.stderr  # the fake has no `new`


def test_a_session_that_vanished_is_session_gone_through_the_real_fake_cli(
    fake_cli: tuple[Colab, Path], tmp_path: Path
) -> None:
    colab, home = fake_cli
    (home / "pmc-sweep-s1" / "session.json").unlink()  # the runtime was reaped
    with pytest.raises(SessionGone):
        colab.download(home / "x", tmp_path / "x")


def test_the_cli_history_holds_cell_code_but_only_paths_for_files(
    fake_cli: tuple[Colab, Path], tmp_path: Path
) -> None:
    """Why the HF token travels in an uploaded FILE: `colab exec` logs the full code and output of
    every cell (commands/execution.py: history.log_event(.., 'execution', {code, outputs})), while
    upload and download log only their paths (commands/files.py)."""
    colab, home = fake_cli
    secret = tmp_path / "secret.txt"
    secret.write_text("SECRET-IN-A-FILE")
    colab.upload(secret, home / "pmc-sweep-s1" / "content" / "secret.txt")
    cell = tmp_path / "cell.py"
    cell.write_text("print('SECRET-IN-A-CELL')")
    colab.exec_file(cell)
    log = (home / "history" / "pmc-sweep-s1.jsonl").read_text()
    assert "SECRET-IN-A-CELL" in log and "SECRET-IN-A-FILE" not in log


def test_the_fake_refuses_what_the_real_cli_would(
    fake_cli: tuple[Colab, Path], tmp_path: Path
) -> None:
    colab, home = fake_cli
    with pytest.raises(LaunchError, match="not found"):  # local file missing
        colab.upload(tmp_path / "nope", home / "pmc-sweep-s1" / "x")
    done = subprocess.run(
        [sys.executable, str(FAKE_COLAB), "exec", "-s", "pmc-sweep-s1", "--not-a-flag"],
        capture_output=True, text=True, env={**os.environ, "FAKE_COLAB_HOME": str(home)},
        check=False,
    )  # fmt: skip
    assert done.returncode == 2 and "unrecognized arguments" in done.stderr


def test_the_fake_launch_session_refuses_what_the_real_one_refuses(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    (home / "endpoints.json").write_text(
        json.dumps([{"endpoint": "ep-1", "accelerator": "L4", "session": None}])
    )
    env = {**os.environ, "COLAB_PY": sys.executable, "COLAB_SAFETY_DIR": str(FAKE_SAFETY),
           "FAKE_COLAB_HOME": str(home)}  # fmt: skip
    colab = Colab(env, "pmc-sweep-s1")
    with pytest.raises(AllocationRaced):  # ep-1 was not named with --coexist-endpoint
        colab.allocate("L4", 120, [], tmp_path / "g1")
    ack = colab.allocate("L4", 120, ["ep-1"], tmp_path / "g2")
    assert ack["status"] == "ARMED" and ack["session_id"] == "pmc-sweep-s1"
    with pytest.raises(LaunchError):  # the session name is taken now
        Colab(env, "pmc-sweep-s1").allocate("L4", 120, ["ep-1", "ep-new"], tmp_path / "g3")
    plain = Colab(env, "no-such-policy-name")
    with pytest.raises(LaunchError, match="sweep"):
        plain.allocate("L4", 120, ["ep-1", "e"], tmp_path / "g4")


# --------------------------------------------------------------------------- the keep-alive supervisor


class FakeProc:
    """A Popen stand-in: `alive` until terminated; `exit_code` once it ended on its own."""

    def __init__(self, command: list[str], **kwargs: Any) -> None:
        self.command, self.kwargs = command, kwargs
        self.exit_code: int | None = None
        self.terminated = self.killed = False
        self.stubborn = False

    def poll(self) -> int | None:
        return self.exit_code

    def terminate(self) -> None:
        self.terminated = True
        if not self.stubborn:
            self.exit_code = 0

    def kill(self) -> None:
        self.killed = True
        self.exit_code = -9

    def wait(self, timeout: float | None = None) -> int:
        if self.exit_code is None:
            raise subprocess.TimeoutExpired(self.command, timeout or 0)
        return self.exit_code


class Supervisor:
    """KeepAliveProcess over fake processes, a fake clock, and a status file the test writes."""

    def __init__(self, tmp_path: Path) -> None:
        self.procs: list[FakeProc] = []
        self.now = 0.0
        self.run_dir = tmp_path
        self.keepalive = KeepAliveProcess(
            {"COLAB_PY": "python-x"}, "pmc-sweep-x", tmp_path, interval_s=60.0,
            popen=self.popen, sleep=self.sleep, monotonic=lambda: self.now,
        )  # fmt: skip

    def popen(self, command: list[str], **kwargs: Any) -> FakeProc:
        proc = FakeProc(command, **kwargs)
        self.procs.append(proc)
        return proc

    def sleep(self, seconds: float) -> None:
        self.now += seconds
        if self.write_on_sleep:
            self.write(**self.write_on_sleep)
            self.write_on_sleep = None

    write_on_sleep: dict | None = None

    def write(self, **status: Any) -> None:
        (self.run_dir / "keepalive.json").write_text(json.dumps(status))


def test_the_supervisor_starts_our_keep_alive_only_and_waits_for_its_first_ping(
    tmp_path: Path,
) -> None:
    s = Supervisor(tmp_path)
    s.write_on_sleep = {"state": "running", "pings": 1, "last_code": "200"}
    s.keepalive.start()
    (proc,) = s.procs
    assert proc.command[:3] == ["python-x", "-P", str(COLAB_DIR / "keepalive.py")]
    pairs = dict(zip(proc.command[3::2], proc.command[4::2], strict=False))
    assert pairs["--session"] == "pmc-sweep-x" and pairs["--interval"] == "60"
    assert pairs["--parent-pid"] == str(os.getpid())  # it ends when this launcher does
    assert pairs["--log"] == str(tmp_path / "keepalive.log")
    assert proc.kwargs["start_new_session"] is True and proc.kwargs["stdin"] is subprocess.DEVNULL
    assert proc.kwargs["env"]["PYTHONDONTWRITEBYTECODE"] == "1"


def test_a_keep_alive_that_never_reports_stops_the_launch(tmp_path: Path) -> None:
    s = Supervisor(tmp_path)
    with pytest.raises(LaunchError, match="did not report a first ping"):
        s.keepalive.start()
    assert s.procs[0].terminated  # and it is not left running
    (tmp_path / "second").mkdir()
    s2 = Supervisor(tmp_path / "second")
    original = s2.popen

    def dies(command: list[str], **kwargs: Any) -> FakeProc:
        proc = original(command, **kwargs)
        proc.exit_code = 1
        return proc

    s2.keepalive._popen = dies
    with pytest.raises(LaunchError, match="did not report a first ping"):
        s2.keepalive.start()
    assert s2.now < 5  # an early exit is noticed at once, not after the whole arming wait


def test_lost_means_session_gone_so_the_launcher_falls_back_to_resume(tmp_path: Path) -> None:
    s = Supervisor(tmp_path)
    s.keepalive._spawn()  # a spawn removes the previous process's status file
    s.write(state="running", pings=5, last_code="200", consecutive_failures=0)
    assert s.keepalive.check()["pings"] == 5
    s.write(state="lost", pings=8, last_code="404", consecutive_failures=3)
    with pytest.raises(SessionGone, match="3 times in a row.*404"):
        s.keepalive.check()


def test_a_keep_alive_that_dies_without_a_word_is_restarted_twice_then_given_up(
    tmp_path: Path,
) -> None:
    s = Supervisor(tmp_path)
    s.keepalive._spawn()
    for expected in (2, 3):
        s.procs[-1].exit_code = 139  # crashed: no `stopped`, no `lost`
        s.keepalive.check()
        assert len(s.procs) == expected
    s.procs[-1].exit_code = 139
    with pytest.raises(SessionGone, match="keeps dying"):
        s.keepalive.check()
    assert len(s.procs) == 3


def test_a_keep_alive_that_stopped_on_purpose_is_not_restarted(tmp_path: Path) -> None:
    s = Supervisor(tmp_path)
    s.keepalive._spawn()
    s.write(state="stopped", pings=2)
    s.procs[-1].exit_code = 0
    s.keepalive.check()
    assert len(s.procs) == 1


def test_stop_is_idempotent_and_kills_what_will_not_stop(tmp_path: Path) -> None:
    s = Supervisor(tmp_path)
    s.keepalive.stop()  # never started: nothing to do
    s.keepalive._spawn()
    s.procs[0].stubborn = True
    s.keepalive.stop()
    assert s.procs[0].terminated and s.procs[0].killed
    s.keepalive.stop()  # already dead
    assert len(s.procs) == 1


def test_the_real_process_is_started_checked_and_stopped_by_the_supervisor(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    (home / "pmc-sweep-x").mkdir(parents=True)
    (home / "pmc-sweep-x" / "session.json").write_text(
        json.dumps({"name": "pmc-sweep-x", "endpoint": "ep-ours", "accelerator": "L4"})
    )
    env = {
        **os.environ, "COLAB_PY": sys.executable, "COLAB_CLIENT_FACTORY": "fake_state:make",
        "COLAB": f"{sys.executable} {FAKE_COLAB}",
        "FAKE_COLAB_HOME": str(home), "PYTHONPATH": str(TESTS),
    }  # fmt: skip
    keepalive = KeepAliveProcess(env, "pmc-sweep-x", tmp_path, interval_s=0.2)
    keepalive.start()
    try:
        deadline = time.monotonic() + 20
        while (keepalive.check() or {}).get("pings", 0) < 3 and time.monotonic() < deadline:
            time.sleep(0.05)
        assert keepalive.check()["pings"] >= 3
    finally:
        keepalive.stop()
    assert keepalive.status()["state"] == "stopped"
    requests = (home / "keepalive_requests.jsonl").read_text().splitlines()
    assert {json.loads(r)["url"] for r in requests} == {
        "https://colab.example.test/tun/m/ep-ours/keep-alive/"
    }


# --------------------------------------------------------------------------- shared allocation lock


def test_the_allocation_lock_is_held_during_launch_session_and_removed_after(
    tmp_path: Path, private_allocation_lock: Path
) -> None:
    seen: list[bool] = []

    def answer(command: list[str]) -> subprocess.CompletedProcess:
        seen.append(private_allocation_lock.is_dir())
        return subprocess.CompletedProcess(command, 0, json.dumps(ACK), "")

    Colab(ENV, "s", run=Runner(answer)).allocate("L4", 120, [], tmp_path / "g")
    assert seen == [True] and not private_allocation_lock.exists()


def test_the_allocation_lock_is_removed_when_the_allocation_fails(
    tmp_path: Path, private_allocation_lock: Path
) -> None:
    with pytest.raises(LaunchError):
        Colab(ENV, "s", run=replying(1, "", "boom")).allocate("L4", 120, [], tmp_path / "g")
    assert not private_allocation_lock.exists()


class Clock:
    def __init__(self) -> None:
        self.t, self.sleeps = 10_000.0, []

    def now(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.t += seconds


def test_a_fresh_lock_held_by_someone_else_is_waited_for_then_given_up(
    tmp_path: Path, private_allocation_lock: Path
) -> None:
    private_allocation_lock.mkdir(parents=True)
    clock = Clock()
    os.utime(private_allocation_lock, (clock.t, clock.t))
    def sleep(seconds: float) -> None:
        clock.sleep(seconds)
        os.utime(private_allocation_lock, (clock.t, clock.t))  # a live holder keeps it fresh

    runner = replying(0, json.dumps(ACK))
    colab = Colab(ENV, "s", run=runner, sleep=sleep, now=clock.now, say=lambda _m: None)
    with pytest.raises(LaunchError, match="gave up after 30 min"):
        colab.allocate("L4", 120, [], tmp_path / "g")
    assert runner.calls == [] and set(clock.sleeps) == {15.0}
    assert private_allocation_lock.is_dir()  # someone else's fresh lock is never removed


def test_a_lock_released_while_waiting_lets_us_allocate(
    tmp_path: Path, private_allocation_lock: Path
) -> None:
    private_allocation_lock.mkdir(parents=True)
    clock = Clock()
    os.utime(private_allocation_lock, (clock.t, clock.t))

    def sleep(seconds: float) -> None:
        clock.sleep(seconds)
        private_allocation_lock.rmdir()

    runner = replying(0, json.dumps(ACK))
    colab = Colab(ENV, "s", run=runner, sleep=sleep, now=clock.now, say=lambda _m: None)
    assert colab.allocate("L4", 120, [], tmp_path / "g") == ACK
    assert len(runner.calls) == 1 and not private_allocation_lock.exists()


def test_a_lock_older_than_20_minutes_is_stale_and_removed(
    tmp_path: Path, private_allocation_lock: Path
) -> None:
    private_allocation_lock.mkdir(parents=True)
    clock = Clock()
    os.utime(private_allocation_lock, (clock.t - 21 * 60, clock.t - 21 * 60))
    runner = replying(0, json.dumps(ACK))
    colab = Colab(ENV, "s", run=runner, sleep=clock.sleep, now=clock.now, say=lambda _m: None)
    assert colab.allocate("L4", 120, [], tmp_path / "g") == ACK
    assert clock.sleeps == [] and not private_allocation_lock.exists()


def test_a_503_is_unavailable_exit_3_and_is_not_retried(tmp_path: Path) -> None:
    runner = replying(1, "", "ColabRequestError: HTTP 503 on POST /tun/m/assign")
    with pytest.raises(colab_calls.AllocationUnavailable, match="retry later") as raised:
        Colab(ENV, "s", run=runner).allocate("L4", 120, [], tmp_path / "g")
    assert raised.value.exit_code == 3 and len(runner.calls) == 1
    assert not isinstance(raised.value, AllocationRaced)


def test_calls_on_one_session_are_serialised_by_a_file_lock(tmp_path: Path) -> None:
    import fcntl  # noqa: PLC0415

    lock = tmp_path / "s.lock"
    colab = Colab(ENV, "s", run=replying(0, "ok"), lock_path=lock)
    with lock.open("a") as other:
        fcntl.flock(other, fcntl.LOCK_EX)
        with pytest.raises(LaunchError, match="held"):
            with colab_calls.session_lock(lock, wait_s=0.3):
                pass
    assert colab.stop() is True  # free again


def test_the_supervisor_passes_the_exec_arguments_and_the_240_s_interval(
    tmp_path: Path,
) -> None:
    s = Supervisor(tmp_path)
    s.write_on_sleep = {"state": "running", "pings": 1, "last_code": "200"}
    s.keepalive.start()
    command = s.procs[0].command
    pairs = dict(zip(command[3::2], command[4::2], strict=False))
    assert pairs["--colab"] == "colab-x" or "colab" in pairs["--colab"]
    assert pairs["--exec-lock"] == str(colab_calls.session_lock_path("pmc-sweep-x"))
    assert colab_calls.KEEPALIVE_INTERVAL_S == 240.0


# --------------------------------------------------------------------------- slow kernel connects

NOT_FOUND_LINE = "[colab] Download failed: File or directory not found: /content/pmc_driver.log\n"


def test_only_colab_exec_waits_60_s_for_the_kernel(tmp_path: Path) -> None:
    runner = Runner()
    colab = Colab(ENV, "sess", run=runner)
    colab.exec_file(tmp_path / "c")
    colab.upload(tmp_path / "a", Path("/content/a"))
    colab.download(Path("/content/b"), tmp_path / "b")
    colab.absent(Path("/content/d"))
    colab.stop()
    colab.guard_problems()
    with pytest.raises(LaunchError):  # launch_session.py: the runner prints no acknowledgement
        colab.allocate("L4", 120, [], tmp_path / "g")
    with pytest.raises(LaunchError):  # list_endpoints.py: no JSON either
        colab.live_endpoints()
    assert colab_calls.KERNEL_REQUEST_TIMEOUT_S == 60
    for command, kwargs in runner.calls:
        is_exec = command[:3] == ["colab-x", "--flag", "exec"]
        assert (kwargs["env"].get("REQUEST_TIMEOUT") == "60") is is_exec, command
        assert is_exec or "REQUEST_TIMEOUT" not in kwargs["env"], command
    assert sum(command[2:3] == ["exec"] for command, _ in runner.calls) == 1
    assert len(runner.calls) == 8  # every call above reached the runner


def test_an_exec_that_hits_its_timeout_is_told_apart_from_other_failures(tmp_path: Path) -> None:
    def hang(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    with pytest.raises(colab_calls.ExecTimeout, match="colab exec failed: timed out after 240 s"):
        Colab(ENV, "s", run=hang).exec_file(tmp_path / "c")
    with pytest.raises(LaunchError, match="Connection was lost") as failed:
        Colab(ENV, "s", run=replying(1, "", "Connection was lost.")).exec_file(tmp_path / "c")
    assert not isinstance(failed.value, colab_calls.ExecTimeout)
    assert issubclass(colab_calls.ExecTimeout, LaunchError)  # every handler of today still applies


def test_absent_means_the_vm_answered_404_and_nothing_else(tmp_path: Path) -> None:
    log = Path("/content/pmc_driver.log")
    assert Colab(ENV, "s", run=replying(1, NOT_FOUND_LINE)).absent(log) is True
    assert Colab(ENV, "s", run=replying(0, "[colab] Downloaded 'x' to 'y'\n")).absent(log) is False
    lost = replying(1, "[colab] Download failed: Connection was lost.\n")
    assert Colab(ENV, "s", run=lost).absent(log) is False  # unknown is not absent

    def hang(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    assert Colab(ENV, "s", run=hang).absent(log) is False
    with pytest.raises(SessionGone):
        Colab(ENV, "s", run=replying(1, "[colab] Session 's' not found.\n")).absent(log)
    runner = Runner(lambda command: subprocess.CompletedProcess(command, 1, NOT_FOUND_LINE, ""))
    Colab(ENV, "s", run=runner).absent(log, timeout_s=30)
    assert runner.calls[0][0][2:6] == ["download", "-s", "s", str(log)]
    assert runner.calls[0][1]["timeout"] == 30


def test_absent_against_the_fake_cli_that_answers_like_the_real_one(
    account: tuple[Colab, Path],
) -> None:
    _, home = account
    env = {**os.environ, "COLAB": f"{sys.executable} {FAKE_COLAB}", "FAKE_COLAB_HOME": str(home)}
    colab = Colab(env, "pmc-sweep-x")
    log = home / "pmc-sweep-x" / "content" / "pmc_driver.log"
    assert colab.absent(log) is True
    log.parent.mkdir(parents=True)
    log.write_text("started\n")
    assert colab.absent(log) is False


def test_the_keep_alive_is_told_to_wait_60_s_for_the_kernel(tmp_path: Path) -> None:
    s = Supervisor(tmp_path)
    s.write_on_sleep = {"state": "running", "pings": 1, "last_code": "200"}
    s.keepalive.start()
    command = s.procs[0].command
    assert command[command.index("--request-timeout") + 1] == "60"
