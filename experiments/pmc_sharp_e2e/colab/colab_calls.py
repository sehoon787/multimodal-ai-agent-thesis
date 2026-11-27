"""The Colab CLI (google-colab-cli 0.8.0) and acl2027's guarded allocation as the launcher drives
them (colab/launcher.py): one subprocess per call, every call with a timeout, nothing secret on a
command line.

  * `colab upload | download | exec | stop -s <session>` for the VM, from $COLAB (default: the
    0.8.0 toolbundle's binary). The 0.6.0 install under ~/.cache/colab_official_cli_venv is NOT
    used: it keeps no sign-in and would start a fresh OAuth flow.
  * Allocation is acl2027's launch_session.py (--sweep-fast): it arms the local guard, allocates,
    spawns the remote guard inside the runtime and checks both proofs. Helpers that import the
    CLI's own libraries (launch_session.py, list_endpoints.py, keepalive.py) run with the
    toolbundle interpreter, $COLAB_PY. This module must not be called `colab_cli`: that would
    shadow the real package for the helpers' imports.
  * Nothing here ever touches an endpoint this launch does not own: `colab stop` takes our session
    name, the guards find our endpoint by our notebook UUID, and the live endpoints of other
    tools are only ever LISTED, to be named with --coexist-endpoint.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import re
import shlex
import subprocess
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

COLAB_DIR = Path(__file__).resolve().parent
CLI_DIR = Path("/tmp/toolbundle-colab-cli080-20261121/bin")
DEFAULT_COLAB = CLI_DIR / "colab"
DEFAULT_PYTHON = CLI_DIR / "python"
SAFETY_DIR = Path("/Users/sehunkim/Desktop/proj/my-research/acl2027/scripts/colab_safety_20261124")
GUARD_SCRIPTS = ("launch_session.py", "local_guard.py", "remote_guard.py")
GUARD_FLAGS = (
    "--session", "--accelerator", "--minutes", "--sweep-fast", "--coexist-endpoint", "--output"
)  # fmt: skip
REMOTE_DONE = Path("/content/acl_job.done")  # remote_guard: this file means "release now"
LOCAL_DONE = "local.done"  # local_guard: the same, for the guard that runs on the Mac
RACE_MESSAGE = "Foreign runtime or assignment count limit"  # launch_session.py's p.error text
MAX_ASSIGNMENTS = 6  # sweep-fast-v1: every active assignment together, ours included

ALLOCATE_TIMEOUT_S = 300
UPLOAD_TIMEOUT_S = 600
DONE_UPLOAD_TIMEOUT_S = (
    60  # the guard's done file is a few bytes; an unreachable runtime must not hold the release
)
DOWNLOAD_TIMEOUT_S = 180
EXEC_TIMEOUT_S = 180
# jupyter_kernel_client's REQUEST_TIMEOUT (default 10 s), for `colab exec` only: kernel-websocket
# connects of 24-34 s were seen on asia-southeast1 L4 runtimes, and at 10 s the 0.8.0 CLI loses the
# connection in its /content prelude and then hangs until our timeout. Never for launch_session.py
# (its bootstrap helper caps a subprocess at 60 s) or any other call. The keep-alive's exec gets it too.
KERNEL_REQUEST_TIMEOUT_S = 60
TIMED_OUT = 124  # the result code of a call that hit its timeout (as timeout(1) reports it)
NOT_FOUND = "File or directory not found"  # colab_cli.contents: the Contents API answered 404
STOP_TIMEOUT_S = 180
HELPER_TIMEOUT_S = 90
KEEPALIVE_INTERVAL_S = 240.0  # one exec cell per 4 min: the kernel idle limit is ~20 min
KEEPALIVE_ARM_TIMEOUT_S = 300.0  # the first round (a GET and an exec) must be on record this soon
KEEPALIVE_RESTARTS = 2  # a keep-alive that dies without saying why is restarted this often
KEEPALIVE_STOP_S = 15.0
CALL_LOCK_WAIT_S = 300.0  # the keep-alive's cell holds the session lock for a minute at most
LOCK_POLL_S = 0.25

# acl2027's shared allocation lock: only the holder of this directory may allocate (POST
# /tun/m/assign through launch_session.py). $ACL_LAUNCH_LOCK overrides the path (tests).
ALLOC_LOCK = Path.home() / ".cache" / "acl2027-sweep-ops" / "launch.lock"
ALLOC_LOCK_STALE_S = 20 * 60.0
ALLOC_LOCK_POLL_S = 15.0
ALLOC_LOCK_WAIT_S = 30 * 60.0
UNAVAILABLE_EXIT = 3


class LaunchError(RuntimeError):
    """Stop the launch; the message says why."""

    exit_code = 1  # launcher.EXIT_FAILED; the launcher's subclasses set their own


class SessionGone(LaunchError):
    """The CLI no longer knows the session: its runtime vanished (reaped, or the keep-alive
    stopped). launcher.EXIT_LOST."""

    exit_code = 4


class ExecTimeout(LaunchError):
    """`colab exec` hit its timeout: the cell may never have reached the kernel (a connect that
    was lost before it was sent) or may have run; only the VM's files can tell."""


class AllocationUnavailable(LaunchError):
    """The assign endpoint answered HTTP 503 (GPU unavailable). Never retried here: the caller
    decides when to try again. Exit code 3."""

    exit_code = UNAVAILABLE_EXIT


class AllocationRaced(LaunchError):
    """launch_session.py refused before allocating anything: a runtime it was not told about is
    live (another tool allocated between our listing and its own check). Safe to retry."""


def colab_command(env: Mapping[str, str]) -> list[str]:
    """argv prefix of every `colab` call."""
    return shlex.split(env.get("COLAB", "")) or [str(DEFAULT_COLAB)]


def helper_python(env: Mapping[str, str]) -> str:
    return env.get("COLAB_PY") or str(DEFAULT_PYTHON)


def safety_dir(env: Mapping[str, str]) -> Path:
    return Path(env.get("COLAB_SAFETY_DIR") or SAFETY_DIR)


def cli_env(env: Mapping[str, str]) -> dict[str, str]:
    """Environment of every CLI and helper call. No bytecode: the guard scripts live in another
    project's tree and are run, never modified."""
    return {
        **env,
        "COLAB_CLI_AUTO_UPDATE": "0",
        "NO_COLOR": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }


def session_lock_path(session: str) -> Path:
    """The flock file that serialises every `colab` call on OUR session, across processes (the
    launcher's own calls and the keep-alive's exec cell)."""
    return Path(tempfile.gettempdir()) / f"pmc_colab_{session}.lock"


@contextlib.contextmanager
def session_lock(
    path: Path,
    wait_s: float = CALL_LOCK_WAIT_S,
    sleep: Callable[[float], None] = time.sleep,
    monotonic: Callable[[], float] = time.monotonic,
):
    """Exclusive flock on `path`; LaunchError when it stays held for `wait_s`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        end = monotonic() + wait_s
        while True:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if monotonic() >= end:
                    raise LaunchError(f"another colab call held {path} for {wait_s:.0f} s") from None
                sleep(LOCK_POLL_S)
        try:
            yield
        finally:
            with contextlib.suppress(OSError):
                fcntl.flock(handle, fcntl.LOCK_UN)


@contextlib.contextmanager
def allocation_lock(
    env: Mapping[str, str],
    say: Callable[[str], None] = lambda _message: None,
    sleep: Callable[[float], None] = time.sleep,
    now: Callable[[], float] = time.time,
):
    """acl2027's protocol: only the process that creates the lock directory (mkdir is atomic) may
    allocate; it removes the directory (rmdir) as soon as the allocation step ends, whatever its
    outcome. A lock older than 20 minutes is stale and removed; a fresh one is never touched. Polls
    every 15 s for up to 30 min, then gives up."""
    lock = Path(env.get("ACL_LAUNCH_LOCK") or ALLOC_LOCK)
    lock.parent.mkdir(parents=True, exist_ok=True)
    end = now() + ALLOC_LOCK_WAIT_S
    while True:
        try:
            lock.mkdir()
            break
        except FileExistsError:
            pass
        try:
            age = now() - lock.stat().st_mtime
        except OSError:  # released between the mkdir and the stat: try again at once
            continue
        if age > ALLOC_LOCK_STALE_S:
            say(f"allocation lock {lock} is {age / 60:.0f} min old: stale, removed")
            with contextlib.suppress(OSError):
                lock.rmdir()
            continue
        if now() >= end:
            raise LaunchError(
                f"gave up after {ALLOC_LOCK_WAIT_S / 60:.0f} min: another process holds the "
                f"allocation lock {lock}; retry later"
            )
        say(f"allocation lock held by another process; polling in {ALLOC_LOCK_POLL_S:.0f} s")
        sleep(ALLOC_LOCK_POLL_S)
    try:
        yield
    finally:
        with contextlib.suppress(OSError):
            lock.rmdir()


def client_factory_args(env: Mapping[str, str]) -> list[str]:
    """`--client-factory module:function` for the helpers; set by tests only, so that no network
    and no colab_cli is needed. A real launch never sets $COLAB_CLIENT_FACTORY."""
    spec = env.get("COLAB_CLIENT_FACTORY")
    return ["--client-factory", spec] if spec else []


def parse_ack(stdout: str) -> dict[str, Any]:
    """The acknowledgement launch_session.py prints: its last line that is a JSON object."""
    for line in reversed((stdout or "").splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                value = json.loads(line)
            except ValueError:
                continue
            if isinstance(value, dict):
                return value
    raise LaunchError("launch_session.py printed no guard acknowledgement")


def cli_problems(env: Mapping[str, str]) -> list[str]:
    """Why the CLI, its interpreter or the guard scripts cannot be used; [] when they can."""
    problems = []
    colab = colab_command(env)[0]
    if not Path(colab).exists():
        problems.append(f"the 0.8.0 Colab CLI is not at {colab} (set COLAB)")
    python = helper_python(env)
    if not Path(python).exists():
        problems.append(f"the CLI's interpreter is not at {python} (set COLAB_PY)")
    for name in GUARD_SCRIPTS:
        if not (safety_dir(env) / name).is_file():
            problems.append(f"{safety_dir(env) / name} is missing (set COLAB_SAFETY_DIR)")
    return problems


class Colab:
    """The Colab CLI and the guard scripts, one subprocess per call. A failed call returns/raises;
    it never hangs (every call has a timeout and no stdin) and never prints a token (none is ever
    passed on a command line)."""

    def __init__(
        self,
        env: Mapping[str, str],
        session: str,
        run: Callable[..., subprocess.CompletedProcess] = subprocess.run,
        *,
        sleep: Callable[[float], None] = time.sleep,
        now: Callable[[], float] = time.time,
        lock_path: Path | None = None,
        say: Callable[[str], None] = print,
    ) -> None:
        self.session = session
        self._sleep = sleep
        self._now = now
        self._say = say
        self.lock_path = lock_path or session_lock_path(session)
        self.guard_dir: Path | None = None  # the guards' folder of the latest allocation attempt
        self._env = dict(env)
        self._prefix = colab_command(env)
        self._python = helper_python(env)
        self._safety = safety_dir(env)
        self._run = run
        self._gone = re.compile(rf"Session '{re.escape(session)}' not found")

    # ----- subprocesses
    def _exec(
        self,
        command: Sequence[str],
        timeout: float,
        extra_env: Mapping[str, str] | None = None,
    ) -> subprocess.CompletedProcess:
        try:
            return self._run(
                list(command),
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
                stdin=subprocess.DEVNULL,
                env={**cli_env(self._env), **(extra_env or {})},
            )
        except subprocess.TimeoutExpired:
            return subprocess.CompletedProcess(
                command, TIMED_OUT, "", f"timed out after {timeout:.0f} s"
            )
        except OSError as error:  # the binary is missing or not executable
            return subprocess.CompletedProcess(
                command, 127, "", f"cannot run {command[0]}: {error}"
            )

    def _call(
        self, *args: str, timeout: float, extra_env: Mapping[str, str] | None = None
    ) -> subprocess.CompletedProcess:
        """A `colab <verb> -s <session>` call, serialised with the keep-alive's exec cell."""
        with session_lock(self.lock_path):
            return self._exec([*self._prefix, *args], timeout, extra_env)

    def _helper(
        self, script: Path, *args: str, timeout: float, isolated: bool = True
    ) -> subprocess.CompletedProcess:
        """A script run with the CLI's interpreter. `-P` keeps this folder off sys.path, so that
        nothing here can shadow what the CLI imports; the guard scripts import their siblings
        and need their own folder first, so they run without it."""
        flags = ["-P"] if isolated else []
        return self._exec([self._python, *flags, str(script), *args], timeout)

    @staticmethod
    def _tail(done: subprocess.CompletedProcess) -> str:
        text = ((done.stdout or "") + "\n" + (done.stderr or "")).strip()
        return " | ".join(text.splitlines()[-4:])[:600]

    def _check_session(self, done: subprocess.CompletedProcess) -> None:
        if self._gone.search((done.stdout or "") + (done.stderr or "")):
            raise SessionGone(
                f"the Colab CLI no longer knows session {self.session}: its runtime is gone"
            )

    # ----- the account (read-only)
    def live_endpoints(self) -> list[dict[str, Any]]:
        """Every runtime the account holds right now: endpoint, accelerator, and the name of the
        local session bound to it (None for another tool's). One GET, nothing is changed."""
        done = self._helper(
            COLAB_DIR / "list_endpoints.py",
            *client_factory_args(self._env),
            timeout=HELPER_TIMEOUT_S,
        )
        if done.returncode != 0:
            raise LaunchError(
                f"could not list the account's Colab runtimes (is the 0.8.0 CLI signed in?): "
                f"{self._tail(done)}"
            )
        try:
            rows = json.loads((done.stdout or "").strip().splitlines()[-1])
        except (ValueError, IndexError):
            raise LaunchError("list_endpoints.py printed no JSON list") from None
        if not isinstance(rows, list):
            raise LaunchError("list_endpoints.py printed no JSON list")
        return rows

    def guard_problems(self) -> list[str]:
        """Does launch_session.py still take the flags this launcher passes? `--help` exits before
        it imports the CLI or touches the account."""
        done = self._helper(
            self._safety / "launch_session.py", "--help", timeout=HELPER_TIMEOUT_S, isolated=False
        )
        if done.returncode != 0:
            return [f"launch_session.py --help failed: {self._tail(done)}"]
        missing = [flag for flag in GUARD_FLAGS if flag not in (done.stdout or "")]
        return [f"launch_session.py no longer takes {', '.join(missing)}"] if missing else []

    # ----- allocation
    def allocation_argv(
        self, accelerator: str, minutes: float, coexist: Sequence[str], output: Path
    ) -> list[str]:
        """The exact command of a guarded allocation (a dry run prints it)."""
        return [
            self._python, str(self._safety / "launch_session.py"),
            "--session", self.session,
            "--accelerator", accelerator,
            "--minutes", f"{minutes:g}",
            "--sweep-fast",
            *[part for endpoint in coexist for part in ("--coexist-endpoint", endpoint)],
            "--output", str(output),
        ]  # fmt: skip

    def allocate(
        self, accelerator: str, minutes: float, coexist: Sequence[str], output: Path
    ) -> dict[str, Any]:
        """acl2027's guarded allocation. Returns the guard acknowledgement. Raises AllocationRaced
        when it refused because a runtime it was not told about appeared (nothing was allocated),
        LaunchError for everything else."""
        # the guard may be armed even if this call never returns (a timeout, Ctrl-C): the release
        # must be able to signal it
        self.guard_dir = output
        with allocation_lock(self._env, self._say, self._sleep, self._now):
            done = self._exec(
                self.allocation_argv(accelerator, minutes, coexist, output), ALLOCATE_TIMEOUT_S
            )
        text = (done.stdout or "") + (done.stderr or "")
        if done.returncode == 0:
            return parse_ack(done.stdout)
        if done.returncode == 2 and RACE_MESSAGE in text:
            raise AllocationRaced(RACE_MESSAGE)
        hint = ""
        receipt = output / "failure.json"
        if receipt.is_file():
            hint = f" (receipt {receipt}: {receipt.read_text(encoding='utf-8').strip()[:300]})"
        if re.search(r"\b503\b", hint + text):
            raise AllocationUnavailable(
                "GPU assign unavailable (HTTP 503); retry later (no automatic retry here)"
            )
        if "412" in hint or "TooManyAssignments" in text:
            hint += " -- the account's GPU slots are full"
        raise LaunchError(f"guarded allocation failed: {self._tail(done)}{hint}")

    # ----- the VM
    def upload(self, local: Path, remote: Path, timeout_s: float = UPLOAD_TIMEOUT_S) -> None:
        done = self._call("upload", "-s", self.session, str(local), str(remote), timeout=timeout_s)
        self._check_session(done)
        if done.returncode != 0:
            raise LaunchError(f"colab upload of {local.name} failed: {self._tail(done)}")

    def download(self, remote: Path, local: Path, timeout_s: float = DOWNLOAD_TIMEOUT_S) -> bool:
        """True when `local` now holds `remote`. A runtime that vanished raises SessionGone."""
        local.parent.mkdir(parents=True, exist_ok=True)
        done = self._call(
            "download", "-s", self.session, str(remote), str(local), timeout=timeout_s
        )
        self._check_session(done)
        return done.returncode == 0 and local.is_file()

    def absent(self, remote: Path, timeout_s: float = DOWNLOAD_TIMEOUT_S) -> bool:
        """True only when the VM answers that `remote` does not exist (the CLI's 404 message). A
        download that worked, or any other failure, is False: unknown never counts as absent."""
        with tempfile.TemporaryDirectory(prefix="pmc_probe_") as folder:
            local = Path(folder) / remote.name
            done = self._call(
                "download", "-s", self.session, str(remote), str(local), timeout=timeout_s
            )
        self._check_session(done)
        return done.returncode != 0 and NOT_FOUND in (done.stdout or "") + (done.stderr or "")

    def exec_file(self, cell: Path) -> str:
        """stdout of the cell. `colab exec` exits 0 even when the cell raised, so callers look
        for the marker they printed. The CLI logs the full code and output of every cell in
        ~/.config/colab-cli/history/<session>.jsonl: nothing secret may be in a cell. Runs with
        REQUEST_TIMEOUT=KERNEL_REQUEST_TIMEOUT_S; a call that hit its timeout is ExecTimeout."""
        done = self._call(
            "exec",
            "-s",
            self.session,
            "-f",
            str(cell),
            "--timeout",
            str(EXEC_TIMEOUT_S),
            timeout=EXEC_TIMEOUT_S + 60,
            extra_env={"REQUEST_TIMEOUT": str(KERNEL_REQUEST_TIMEOUT_S)},
        )
        self._check_session(done)
        if done.returncode == TIMED_OUT:
            raise ExecTimeout(f"colab exec failed: {self._tail(done)}")
        if done.returncode != 0:
            raise LaunchError(f"colab exec failed: {self._tail(done)}")
        return (done.stdout or "") + (done.stderr or "")

    # ----- release
    def stop(self) -> bool:
        """`colab stop` unassigns the endpoint stored under OUR session name and nothing else; it
        exits 0 for a session it does not know (already gone)."""
        return self._call("stop", "-s", self.session, timeout=STOP_TIMEOUT_S).returncode == 0

    def touch_remote(self, path: str) -> bool:
        """Adopted runtime: create the bridge's remote done file with one short exec (the remote
        guard releases on it). Best effort; False when the runtime did not answer."""
        with tempfile.TemporaryDirectory(prefix="pmc_done_") as folder:
            cell = Path(folder) / "touch_done.py"
            cell.write_text(f"open({path!r}, 'w').close()\nprint('PMC_DONE_TOUCHED')\n", encoding="utf-8")
            done = self._call(
                "exec", "-s", self.session, "-f", str(cell), "--timeout", "30", timeout=90
            )
        return done.returncode == 0 and "PMC_DONE_TOUCHED" in (done.stdout or "")

    def signal_guards(self, remote: bool) -> None:
        """Ask the guards to release now (their done files). The local guard finds our endpoint
        by our notebook UUID and unassigns it; it is signalled on every release, and the remote
        one only when `colab stop` did not work."""
        if self.guard_dir is not None:
            with contextlib.suppress(OSError):  # a failed signal must never break the release
                self.guard_dir.mkdir(parents=True, exist_ok=True)
                (self.guard_dir / LOCAL_DONE).touch()
        if remote:
            with tempfile.TemporaryDirectory(prefix="pmc_done_") as folder:
                marker = Path(folder) / REMOTE_DONE.name
                marker.write_text("done\n", encoding="utf-8")
                try:
                    self.upload(marker, REMOTE_DONE, DONE_UPLOAD_TIMEOUT_S)
                except LaunchError:
                    pass  # the runtime may already be gone; the guards' deadline remains


class KeepAliveProcess:
    """colab/keepalive.py as a child of the launcher: started right after the allocation (the
    runtime vanishes within ~22 minutes without it), stopped by every release. It keeps OUR
    session's endpoint alive and nothing else; it also stops by itself when the launcher dies.
    `check()` is called once per poll."""

    def __init__(
        self,
        env: Mapping[str, str],
        session: str,
        run_dir: Path,
        *,
        interval_s: float = KEEPALIVE_INTERVAL_S,
        popen: Callable[..., Any] = subprocess.Popen,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._env = dict(env)
        self._session = session
        self._interval_s = interval_s
        self._popen = popen
        self._sleep = sleep
        self._monotonic = monotonic
        self.log_path = run_dir / "keepalive.log"
        self.status_path = run_dir / "keepalive.json"
        self._proc: Any = None
        self._restarts = 0

    def _spawn(self) -> None:
        self.status_path.unlink(missing_ok=True)
        command = [
            helper_python(self._env), "-P", str(COLAB_DIR / "keepalive.py"),
            "--session", self._session,
            "--log", str(self.log_path),
            "--status", str(self.status_path),
            "--parent-pid", str(os.getpid()),
            "--interval", f"{self._interval_s:g}",
            "--colab", shlex.join(colab_command(self._env)),
            "--exec-lock", str(session_lock_path(self._session)),
            "--request-timeout", str(KERNEL_REQUEST_TIMEOUT_S),
            *client_factory_args(self._env),
        ]  # fmt: skip
        try:
            self._proc = self._popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                close_fds=True,
                start_new_session=True,
                env=cli_env(self._env),
            )
        except OSError as error:
            raise LaunchError(f"cannot start the keep-alive process: {error}") from error

    def status(self) -> dict[str, Any] | None:
        try:
            value = json.loads(self.status_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return value if isinstance(value, dict) else None

    def start(self) -> None:
        """Spawn it and wait for its first ping to be on record (success or not)."""
        self._spawn()
        end = self._monotonic() + KEEPALIVE_ARM_TIMEOUT_S
        while self._monotonic() < end:
            if self.status() is not None:
                return
            if self._proc.poll() is not None:
                break
            self._sleep(0.5)
        self.stop()
        raise LaunchError(
            f"the keep-alive process did not report a first ping (see {self.log_path})"
        )

    def check(self) -> dict[str, Any] | None:
        """The latest status. Raises SessionGone when the keep-alive says the runtime is lost
        (MAX_FAILURES pings in a row failed) or when the process keeps dying."""
        status = self.status()
        if status is not None and status.get("state") == "lost":
            raise SessionGone(
                f"the keep-alive failed {status.get('consecutive_failures')} times in a row "
                f"(last: {status.get('last_code')}): the runtime is treated as gone"
            )
        stopped = status is not None and status.get("state") == "stopped"
        if self._proc is not None and self._proc.poll() is not None and not stopped:
            if self._restarts >= KEEPALIVE_RESTARTS:
                raise SessionGone("the keep-alive process keeps dying: the runtime cannot be kept")
            self._restarts += 1
            self._spawn()
        return status

    def stop(self) -> None:
        """Idempotent; the process also ends by itself when this launcher does."""
        proc = self._proc
        if proc is None or proc.poll() is not None:
            return
        with contextlib.suppress(OSError):  # it may end between the check and the signal
            proc.terminate()
        try:
            proc.wait(timeout=KEEPALIVE_STOP_S)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(OSError):
                proc.kill()
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=KEEPALIVE_STOP_S)
