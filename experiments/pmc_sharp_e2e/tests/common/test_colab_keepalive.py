"""colab/keepalive.py: the tunnel keep-alive that stops runtimes from vanishing ~22 minutes after
their assignment (CLI 0.8.0 sends none). The loop is tested with an injected client and clock; the
process, started the way the launcher starts it, against tests/common/fake_state.py. No network,
no colab_cli, no real clock."""

from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from colab_support import COLAB_DIR

import keepalive  # noqa: E402  (colab/ is on sys.path through colab_support)

TESTS = Path(__file__).resolve().parent
OURS, THEIRS = "gpu-l4-s-ours-1", "gpu-a100-s-theirs-2"
URL_OURS = f"https://colab.example.test/tun/m/{OURS}/keep-alive/"


class Clock:
    """A clock the fake sleep advances."""

    def __init__(self) -> None:
        self.now = 1000.0
        self.sleeps: list[float] = []

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class Network:
    """A CLI State stand-in. `codes` scripts the status of each request (last one repeats);
    `requests` records every URL asked for."""

    def __init__(self, codes: list[int | str], stored: dict[str, str] | None = None) -> None:
        self.codes, self.requests = codes, []
        self.stored = {"ours": OURS, "someone": THEIRS} if stored is None else stored
        self.kwargs_supported = True

    def state(self) -> Any:
        network = self

        def issue(url: str, **kwargs: Any) -> None:
            if not network.kwargs_supported and kwargs:
                raise TypeError("_issue_request() got an unexpected keyword argument")
            index = len(network.requests)
            network.requests.append(url)
            code = network.codes[min(index, len(network.codes) - 1)]
            if code == "boom":
                raise ConnectionError("the network is down")
            for hook in [kwargs["hooks"]["response"]] if "hooks" in kwargs else []:
                hook(SimpleNamespace(status_code=code))
            if code >= 400:
                raise http_error(code)

        client = SimpleNamespace(colab_domain="https://colab.example.test", _issue_request=issue)
        store = SimpleNamespace(
            get=lambda name: (
                SimpleNamespace(endpoint=network.stored[name]) if name in network.stored else None
            )
        )
        return SimpleNamespace(client=client, store=store)


def http_error(code: int) -> Exception:
    """What the CLI's `_issue_request` raises for a status of 400 or more."""
    error = Exception(f"HTTP {code}")
    error.response = SimpleNamespace(status_code=code)  # type: ignore[attr-defined]
    return error


def run_loop(
    network: Network,
    *,
    pings: int | None = None,
    stop_after: Callable[[keepalive.KeepAlive], bool] | None = None,
    **options: Any,
) -> tuple[str, keepalive.KeepAlive, list[str], list[dict], Clock]:
    clock = Clock()
    lines: list[str] = []
    published: list[dict] = []
    holder: dict[str, keepalive.KeepAlive] = {}

    def stopped() -> bool:
        return holder["ka"].pings >= pings if pings is not None else False

    ka = keepalive.KeepAlive(
        network.state,
        "ours",
        log=lines.append,
        publish=published.append,
        stopped=stopped,
        now=lambda: clock.now,
        sleep=clock.sleep,
        **options,
    )
    holder["ka"] = ka
    return ka.run(), ka, lines, published, clock


# --------------------------------------------------------------------------- the loop


def test_it_pings_our_endpoint_every_interval_and_nobody_elses() -> None:
    network = Network([200])
    result, ka, lines, _, clock = run_loop(network, pings=4)
    assert result == "stopped" and ka.pings == 4
    assert network.requests == [URL_OURS] * 4  # THEIRS is in the store and is never asked for
    assert keepalive.INTERVAL_S == 240.0 and keepalive.MAX_FAILURES == 3
    assert sum(clock.sleeps) >= 3 * 240.0  # one interval between pings (the last one is cut short)
    assert all(" 200 ok" in line and "ours" in line for line in lines[:4])


def test_every_response_code_is_logged_and_a_success_resets_the_count() -> None:
    network = Network([200, 503, 200, 404, 404, 200])
    result, ka, lines, _, _ = run_loop(network, pings=6)
    assert result == "stopped"
    codes = [line.split()[2:] for line in lines]
    assert codes == [
        ["200", "ok"],
        ["503", "FAIL", "1/3"],
        ["200", "ok"],
        ["404", "FAIL", "1/3"],
        ["404", "FAIL", "2/3"],
        ["200", "ok"],
    ]
    assert ka.failures == 0 and ka.last_code == "200" and ka.last_ok


def test_three_failures_in_a_row_mean_the_runtime_is_lost() -> None:
    network = Network([200, 404, 404, 404, 200])
    result, ka, lines, published, clock = run_loop(network)
    assert result == "lost" and ka.pings == 4  # it gives up; it does not ping a 5th time
    assert published[-1]["state"] == "lost" and published[-1]["consecutive_failures"] == 3
    assert published[-1]["last_code"] == "404" and published[-1]["pings"] == 4
    assert lines[-1].endswith("404 FAIL 3/3")
    assert len(clock.sleeps) > 0 and clock.now < 1000.0 + 3 * 240.0 + 1  # no wait after the 3rd


def test_two_failures_are_survived() -> None:
    result, ka, _, published, _ = run_loop(Network([404, 404, 200]), pings=3)
    assert result == "stopped" and ka.failures == 0
    assert [p["state"] for p in published] == ["running", "running", "running", "stopped"]


def test_a_failure_that_is_not_an_http_status_logs_its_class() -> None:
    result, _, lines, _, _ = run_loop(Network(["boom"]))
    assert result == "lost" and all("ConnectionError FAIL" in line for line in lines)


def test_a_session_the_store_no_longer_knows_is_a_failure_never_a_guess() -> None:
    network = Network([200], stored={"someone": THEIRS})  # ours was stopped or pruned
    result, _, lines, _, _ = run_loop(network)
    assert result == "lost" and network.requests == []  # THEIRS was not pinged in its place
    assert all("LookupError FAIL" in line for line in lines)


def test_a_client_without_keyword_arguments_still_pings() -> None:
    network = Network([200])
    network.kwargs_supported = False
    result, ka, lines, _, _ = run_loop(network, pings=2)
    assert result == "stopped" and ka.last_ok and network.requests == [URL_OURS] * 2
    assert lines[0].split()[2] == "ok"  # no hook, so no exact code: it says what it knows


def test_the_exact_status_code_comes_from_the_response_hook() -> None:
    _, _, lines, _, _ = run_loop(Network([204]), pings=1)
    assert lines[0].split()[2:] == ["204", "ok"]


def test_it_stops_when_the_launcher_is_gone() -> None:
    clock, alive = Clock(), {"yes": True}
    network = Network([200])

    def sleep(seconds: float) -> None:
        clock.sleep(seconds)
        if len(network.requests) >= 2:
            alive["yes"] = False  # the launcher died during the second pause

    ka = keepalive.KeepAlive(
        network.state, "ours", log=lambda _: None, now=lambda: clock.now, sleep=sleep,
        parent_alive=lambda: alive["yes"],
    )  # fmt: skip
    assert ka.run() == "stopped" and len(network.requests) == 2


def test_a_pause_looks_at_the_stop_flag_every_second_not_once_a_minute() -> None:
    clock, flag = Clock(), {"stop": False}

    def sleep(seconds: float) -> None:
        clock.sleep(seconds)
        flag["stop"] = clock.now >= 1003.0

    ka = keepalive.KeepAlive(
        Network([200]).state, "ours", log=lambda _: None, now=lambda: clock.now, sleep=sleep,
        stopped=lambda: flag["stop"],
    )  # fmt: skip
    assert ka.run() == "stopped" and clock.now <= 1004.0
    assert max(clock.sleeps) <= keepalive.TICK_S


def test_the_status_says_what_the_launcher_reads() -> None:
    _, ka, _, published, _ = run_loop(Network([200]), pings=1)
    status = published[0]
    assert set(status) == {
        "session", "pid", "state", "pings", "last_code", "last_ok", "consecutive_failures",
        "updated_ts",
    }  # fmt: skip
    assert status["session"] == "ours" and status["pid"] == os.getpid()


# --------------------------------------------------------------------------- the process


def setup(tmp_path: Path, interval: str = "0.2", **env: str) -> tuple[list[str], dict[str, str]]:
    """The keep-alive's command line (--parent-pid is @PARENT@) and environment, over a fake
    Colab home that knows our session and someone else's."""
    home = tmp_path / "home"
    for name, endpoint, accelerator in (("ours", OURS, "L4"), ("theirs", THEIRS, "A100")):
        (home / name).mkdir(parents=True, exist_ok=True)
        (home / name / "session.json").write_text(
            json.dumps({"name": name, "endpoint": endpoint, "accelerator": accelerator})
        )
    command = [
        sys.executable, "-P", str(COLAB_DIR / "keepalive.py"),
        "--session", "ours", "--log", str(tmp_path / "keepalive.log"),
        "--status", str(tmp_path / "keepalive.json"), "--parent-pid", "@PARENT@",
        "--interval", interval, "--client-factory", "fake_state:make",
    ]  # fmt: skip
    return command, {**os.environ, "FAKE_COLAB_HOME": str(home), "PYTHONPATH": str(TESTS), **env}


def spawn(tmp_path: Path, **env: str) -> Any:
    command, environment = setup(tmp_path, **env)
    command = [str(os.getpid()) if part == "@PARENT@" else part for part in command]
    return subprocess.Popen(command, env=environment, stdout=subprocess.DEVNULL)


def wait_for(condition: Callable[[], bool], seconds: float = 20.0) -> None:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if condition():
            return
        time.sleep(0.05)
    raise AssertionError("timed out")


def status_of(tmp_path: Path) -> dict:
    try:
        return json.loads((tmp_path / "keepalive.json").read_text())
    except (OSError, ValueError):
        return {}


def test_the_process_pings_logs_and_stops_on_sigterm(tmp_path: Path) -> None:
    proc = spawn(tmp_path)
    try:
        wait_for(lambda: status_of(tmp_path).get("pings", 0) >= 3)
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=15) == keepalive.EXIT_STOPPED
    finally:
        if proc.poll() is None:
            proc.kill()
    assert status_of(tmp_path)["state"] == "stopped"
    log = (tmp_path / "keepalive.log").read_text().splitlines()
    assert len(log) >= 3 and all(line.split()[1:] == ["ours", "200", "ok"] for line in log)
    requests = (tmp_path / "home" / "keepalive_requests.jsonl").read_text().splitlines()
    assert {json.loads(r)["url"] for r in requests} == {URL_OURS}  # theirs was never pinged


def test_the_process_reports_lost_after_three_failed_pings_and_exits(tmp_path: Path) -> None:
    proc = spawn(tmp_path, FAKE_KEEPALIVE_CODES="404")
    try:
        assert proc.wait(timeout=30) == keepalive.EXIT_LOST
    finally:
        if proc.poll() is None:
            proc.kill()
    status = status_of(tmp_path)
    assert status["state"] == "lost" and status["consecutive_failures"] == 3
    assert (tmp_path / "keepalive.log").read_text().count("404 FAIL") == 3


def test_the_process_ends_when_the_launcher_that_started_it_dies(tmp_path: Path) -> None:
    command, environment = setup(tmp_path)
    parent = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import json, os, subprocess, sys, time\n"
            "command = [str(os.getpid()) if p == '@PARENT@' else p for p in json.loads(sys.argv[1])]\n"
            "child = subprocess.Popen(command, stdout=subprocess.DEVNULL)\n"
            "print(child.pid, flush=True)\n"
            "time.sleep(60)\n",
            json.dumps(command),
        ],
        stdout=subprocess.PIPE,
        text=True,
        env=environment,
    )
    child = int(parent.stdout.readline())  # type: ignore[union-attr]

    def alive() -> bool:
        state = subprocess.run(
            ["ps", "-o", "stat=", "-p", str(child)], capture_output=True, text=True, check=False
        ).stdout.strip()
        return bool(state) and not state.startswith("Z")

    try:
        wait_for(lambda: status_of(tmp_path).get("pings", 0) >= 1)
        parent.kill()  # SIGKILL: no chance to stop its child politely
        parent.wait()
        wait_for(lambda: not alive(), seconds=20)
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.kill(child, signal.SIGKILL)
    assert status_of(tmp_path)["state"] == "stopped"


def test_an_unknown_session_name_never_borrows_another_sessions_endpoint(tmp_path: Path) -> None:
    proc = spawn(tmp_path, FAKE_KEEPALIVE_CODES="200")
    proc.terminate()
    proc.wait(timeout=15)
    command = [
        sys.executable, "-P", str(COLAB_DIR / "keepalive.py"), "--session", "nobody",
        "--log", str(tmp_path / "x.log"), "--status", str(tmp_path / "x.json"),
        "--parent-pid", str(os.getpid()), "--interval", "0.2", "--max-failures", "1",
        "--client-factory", "fake_state:make",
    ]  # fmt: skip
    env = {**os.environ, "FAKE_COLAB_HOME": str(tmp_path / "home"), "PYTHONPATH": str(TESTS)}
    done = subprocess.run(command, env=env, timeout=30, check=False)
    assert done.returncode == keepalive.EXIT_LOST
    assert "LookupError" in (tmp_path / "x.log").read_text()


def test_the_script_runs_without_colab_cli_and_without_its_folder_on_the_path() -> None:
    """`-P`: the helper cannot import its neighbours, and must not need to."""
    done = subprocess.run(
        [sys.executable, "-P", str(COLAB_DIR / "keepalive.py"), "--help"],
        capture_output=True, text=True, timeout=30, check=False,
        cwd="/",
    )  # fmt: skip
    assert done.returncode == 0 and "--parent-pid" in done.stdout


@pytest.mark.parametrize("name", ["keepalive.py", "list_endpoints.py"])
def test_the_helpers_are_self_contained(name: str) -> None:
    text = (COLAB_DIR / name).read_text()
    imports = [line for line in text.splitlines() if line.startswith(("import ", "from "))]
    allowed = {"__future__", "argparse", "contextlib", "fcntl", "importlib", "json", "os", "re",
               "shlex", "signal", "subprocess", "sys", "time",
               "collections.abc", "pathlib", "typing", "urllib.parse"}  # fmt: skip
    for line in imports:
        module = line.split()[1]
        assert module in allowed, f"{name} imports {module}: it runs with -P and cannot import it"


REAL_CLIENT_CHECK = r"""
import json, sys
from types import SimpleNamespace
sys.path.insert(0, sys.argv[1])
import keepalive
from colab_cli.client import Client, Prod

class Session:
    def __init__(self, code):
        self.code, self.calls = code, []

    def request(self, method, url, headers=None, params=None, **kwargs):
        response = SimpleNamespace(ok=self.code < 400, status_code=self.code, reason="r", text="",
                                   headers={}, request=SimpleNamespace(headers={}))
        self.calls.append([method, url, dict(params or {}), sorted(kwargs)])
        hooks = kwargs.get("hooks", {}).get("response", [])
        for hook in hooks if isinstance(hooks, list) else [hooks]:
            hook(response)
        return response

out = {}
for code in (200, 204, 404):
    session = Session(code)
    state = SimpleNamespace(
        client=Client(Prod(), session),
        store=SimpleNamespace(get=lambda name: SimpleNamespace(endpoint="gpu-l4-s-mine")),
    )
    lines = []
    ok = keepalive.KeepAlive(lambda: state, "mine", log=lines.append).ping()
    out[code] = [ok, lines[0].split(" ", 1)[1], session.calls]
print(json.dumps(out))
"""


def test_the_loop_works_with_the_real_cli_clients_own_request_code_and_no_network() -> None:
    """acl2027's toolbundle interpreter, the real `Client._issue_request` (headers, `authuser`,
    ColabRequestError for a bad status, extra keyword arguments passed on to the HTTP session) and a
    fake HTTP session: the URL, the exact codes from the response hook and from the error."""
    python = Path("/tmp/toolbundle-colab-cli080-20261121/bin/python")
    if not python.exists():
        pytest.skip("the 0.8.0 toolbundle is not on this machine")
    done = subprocess.run(
        [str(python), "-P", "-c", REAL_CLIENT_CHECK, str(COLAB_DIR)],
        capture_output=True, text=True, timeout=120, check=False,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    out = json.loads(done.stdout.strip().splitlines()[-1])
    url = "https://colab.research.google.com/tun/m/gpu-l4-s-mine/keep-alive/"
    assert out["200"][:2] == [True, "mine 200 ok"] and out["204"][:2] == [True, "mine 204 ok"]
    assert out["404"][:2] == [False, "mine 404 FAIL 1/3"]
    for code in ("200", "204", "404"):
        assert out[code][2] == [["GET", url, {"authuser": "0"}, ["hooks"]]]


# --------------------------------------------------------------------------- the exec cell


FAKE_COLAB = TESTS / "fake_colab.py"


def test_the_cell_holds_no_secret_and_prints_the_marker() -> None:
    assert "TOKEN" not in keepalive.CELL_CODE.upper() and "hf_" not in keepalive.CELL_CODE
    done = subprocess.run(
        [sys.executable, "-c", keepalive.CELL_CODE], capture_output=True, text=True, check=True
    )
    assert keepalive.CELL_MARKER.search(done.stdout)


def test_an_exec_verdict_replaces_the_get_and_busy_changes_nothing() -> None:
    results = iter([("fail", "x"), ("busy", ""), ("fail", "y"), ("fail", "z")])
    lines: list[str] = []
    state = Network([200]).state()
    ka = keepalive.KeepAlive(
        lambda: state, "ours", log=lines.append, run_cell=lambda: next(results)
    )
    assert [ka.ping() for _ in range(4)] == [False, True, False, False]
    assert ka.failures == 3 and "skipped" in lines[1] and "exec=fail" in lines[3]


def test_the_exec_runs_on_our_session_through_the_lock_and_is_logged(tmp_path: Path) -> None:
    command, environment = setup(tmp_path)
    command = [str(os.getpid()) if p == "@PARENT@" else p for p in command]
    command += [
        "--colab", f"{sys.executable} {FAKE_COLAB}", "--exec-lock", str(tmp_path / "x.lock"),
    ]
    proc = subprocess.Popen(command, env=environment, stdout=subprocess.DEVNULL)
    try:
        wait_for(lambda: status_of(tmp_path).get("pings", 0) >= 2)
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=15) == keepalive.EXIT_STOPPED
    finally:
        if proc.poll() is None:
            proc.kill()
    log = (tmp_path / "keepalive.log").read_text().splitlines()
    assert all("exec=ok get=200" in line and line.endswith("ok") for line in log)
    calls = [json.loads(c) for c in (tmp_path / "home" / "calls.jsonl").read_text().splitlines()]
    assert calls and all(c[:2] == ["exec", "-s"] and c[2] == "ours" for c in calls)
    history = (tmp_path / "home" / "history" / "ours.jsonl").read_text()
    assert history.count("keepalive") >= 2 and "THEIRS" not in history


def test_three_failed_execs_in_a_row_are_lost(tmp_path: Path) -> None:
    command, environment = setup(tmp_path)
    command = [str(os.getpid()) if p == "@PARENT@" else p for p in command]
    command += ["--colab", f"{sys.executable} {FAKE_COLAB}", "--exec-lock", str(tmp_path / "x.lock")]
    (tmp_path / "home" / "ours" / "session.json").unlink()  # the CLI no longer knows the session
    (tmp_path / "home" / "ours").mkdir(exist_ok=True)
    proc = subprocess.Popen(command, env=environment, stdout=subprocess.DEVNULL)
    try:
        assert proc.wait(timeout=30) == keepalive.EXIT_LOST
    finally:
        if proc.poll() is None:
            proc.kill()
    assert status_of(tmp_path)["state"] == "lost"


def test_a_held_session_lock_skips_the_exec_instead_of_overlapping(tmp_path: Path) -> None:
    import fcntl  # noqa: PLC0415

    lock = tmp_path / "x.lock"
    with lock.open("a") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        result = keepalive.run_exec(
            [sys.executable, str(FAKE_COLAB)], "ours", tmp_path / "cell.py", lock, lock_wait_s=0.3
        )
    assert result[0] == "busy"


# --------------------------------------------------------------------------- slow kernel connects


def env_recording_colab(tmp_path: Path) -> tuple[list[str], Path]:
    """A `colab` stand-in that records the REQUEST_TIMEOUT it was given and prints the marker."""
    seen = tmp_path / "request_timeout.txt"
    script = tmp_path / "colab_env.py"
    script.write_text(
        "import os, pathlib\n"
        f"pathlib.Path({str(seen)!r}).write_text(os.environ.get('REQUEST_TIMEOUT', 'unset'))\n"
        "print('keepalive 1.0')\n"
    )
    return [sys.executable, str(script)], seen


def test_the_exec_waits_for_the_kernel_as_long_as_it_is_told(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("REQUEST_TIMEOUT", raising=False)
    colab, seen = env_recording_colab(tmp_path)
    lock, cell = tmp_path / "x.lock", tmp_path / "cell.py"
    assert keepalive.run_exec(colab, "ours", cell, lock, request_timeout_s=60) == ("ok", "")
    assert seen.read_text() == "60"
    assert keepalive.run_exec(colab, "ours", cell, lock) == ("ok", "")
    assert seen.read_text() == "unset"  # without the flag: the CLI's own default, as before


def test_the_process_passes_its_request_timeout_to_every_exec(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("REQUEST_TIMEOUT", raising=False)
    colab, seen = env_recording_colab(tmp_path)
    command, environment = setup(tmp_path)
    command = [str(os.getpid()) if p == "@PARENT@" else p for p in command]
    command += [
        "--colab", " ".join(colab), "--exec-lock", str(tmp_path / "x.lock"),
        "--request-timeout", "60",
    ]  # fmt: skip
    proc = subprocess.Popen(command, env=environment, stdout=subprocess.DEVNULL)
    try:
        wait_for(lambda: status_of(tmp_path).get("pings", 0) >= 1)
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=15) == keepalive.EXIT_STOPPED
    finally:
        if proc.poll() is None:
            proc.kill()
    assert seen.read_text() == "60"
