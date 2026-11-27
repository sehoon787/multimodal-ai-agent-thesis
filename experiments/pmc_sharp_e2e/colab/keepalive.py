#!/usr/bin/env python3
"""Keep ONE Colab runtime alive: every 240 s a trivial `colab exec` cell, plus the keep-alive GET.

Why: runtimes allocated with CLI 0.8.0 are reclaimed when the kernel has had no execution for
about 20 minutes (verified by acl2027). A short cell every 4 minutes prevents that. The tunnel GET
/tun/m/<endpoint>/keep-alive/ alone does NOT (kept anyway; harmless), and neither does a detached
process on the VM. The cell holds no secret: the CLI logs its full code in
~/.config/colab-cli/history/<session>.jsonl.
Reference: acl2027's tunnel_keepalive.py, which covers every session named sweep-* ; this one
covers the session it is given and nothing else: the endpoint comes from the CLI's store under
that session name, never from a listing, and the exec names that session with -s.

Started and stopped by the launcher (colab/launcher.py), with the CLI's own interpreter and
without this folder on its path:
  <cli python> -P colab/keepalive.py --session S --log L --status J --parent-pid P
      [--interval 240] [--colab "<colab argv>" --exec-lock <file> [--request-timeout 60]]

With --colab the verdict is the exec's: MAX_FAILURES failed execs in a row are state `lost`
(exit code 3), and the launcher then treats the runtime as gone and falls back to --resume-from.
An exec that finds the lock held (--exec-lock: the launcher's own colab calls on this session hold
it, flock) for EXEC_LOCK_WAIT_S is skipped (`busy`), neither a success nor a failure. Without
--colab only the GET counts, as before. It also stops on SIGTERM and as soon as the launcher
(--parent-pid) is gone. Every result is logged.

Self-contained on purpose (-P): it cannot import its neighbours.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import importlib
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

INTERVAL_S = 240.0  # kernel idle limit is ~20 min; one cell per 4 min
MAX_FAILURES = 3
EXEC_TIMEOUT_S = 60  # the cell's own --timeout; the subprocess gets EXEC_GRACE_S more
EXEC_GRACE_S = 60
EXEC_LOCK_WAIT_S = 120.0  # a launcher call (upload, download) may hold the lock this long
LOCK_POLL_S = 0.25
CELL_CODE = 'print("keepalive", __import__("time").time())\n'  # no secret: the CLI logs it
CELL_MARKER = re.compile(r"^keepalive \d+\.\d+", re.MULTILINE)
TICK_S = 1.0  # how often a pause looks at the stop flag and at the launcher
EXIT_STOPPED, EXIT_ERROR, EXIT_LOST = 0, 2, 3
KEEP_ALIVE_PATH = "/tun/m/{endpoint}/keep-alive/"


def load_state(spec: str | None) -> Any:
    """The CLI's State, or `module:function` returning a stand-in (tests; no network)."""
    if spec:
        module, _, function = spec.partition(":")
        return getattr(importlib.import_module(module), function)()
    from colab_cli.common import State  # noqa: PLC0415 - only the CLI's interpreter has it

    return State()


def error_code(error: BaseException) -> str:
    """The HTTP status an error carries (ColabRequestError.response), else its class name."""
    response = getattr(error, "response", None)
    code = getattr(response, "status_code", None)
    return str(code) if code is not None else type(error).__name__


def run_exec(
    colab: Sequence[str],
    session: str,
    cell: Path,
    lock_path: Path,
    *,
    lock_wait_s: float = EXEC_LOCK_WAIT_S,
    request_timeout_s: int | None = None,
) -> tuple[str, str]:
    """One keep-alive cell on `session`: ("ok" | "busy" | "fail", detail). `colab exec` exits 0
    even when the cell raised, so success is the marker the cell prints. The lock is the one the
    launcher's own colab calls on this session take, so that two calls never overlap.
    `request_timeout_s`: REQUEST_TIMEOUT of the exec (the kernel-websocket wait; the launcher
    passes colab_calls.KERNEL_REQUEST_TIMEOUT_S), else the CLI's default."""
    extra = {} if request_timeout_s is None else {"REQUEST_TIMEOUT": str(request_timeout_s)}
    cell.write_text(CELL_CODE, encoding="utf-8")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as handle:
        end = time.monotonic() + lock_wait_s
        while True:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if time.monotonic() >= end:
                    return "busy", "another colab call holds the session lock"
                time.sleep(LOCK_POLL_S)
        try:
            done = subprocess.run(
                [*colab, "exec", "-s", session, "-f", str(cell), "--timeout", str(EXEC_TIMEOUT_S)],
                capture_output=True,
                text=True,
                timeout=EXEC_TIMEOUT_S + EXEC_GRACE_S,
                check=False,
                stdin=subprocess.DEVNULL,
                env={**os.environ, "COLAB_CLI_AUTO_UPDATE": "0", "NO_COLOR": "1", **extra},
            )
        except subprocess.TimeoutExpired:
            return "fail", "timed out"
        except OSError as error:
            return "fail", f"cannot run the CLI: {error}"
        finally:
            with contextlib.suppress(OSError):
                fcntl.flock(handle, fcntl.LOCK_UN)
    text = (done.stdout or "") + (done.stderr or "")
    if done.returncode == 0 and CELL_MARKER.search(done.stdout or ""):
        return "ok", ""
    return "fail", f"exit {done.returncode}: {' | '.join(text.strip().splitlines()[-2:])[:200]}"


class KeepAlive:
    """Pings one session's endpoint until stopped. Every collaborator is injected so that the loop
    is testable without a network, a clock or a CLI."""

    def __init__(
        self,
        state_factory: Callable[[], Any],
        session: str,
        *,
        interval_s: float = INTERVAL_S,
        max_failures: int = MAX_FAILURES,
        log: Callable[[str], None] = print,
        publish: Callable[[dict[str, Any]], None] = lambda _status: None,
        stopped: Callable[[], bool] = lambda: False,
        parent_alive: Callable[[], bool] = lambda: True,
        now: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
        run_cell: Callable[[], tuple[str, str]] | None = None,
    ) -> None:
        self._run_cell = run_cell
        self.state_factory = state_factory
        self.session = session
        self.interval_s = interval_s
        self.max_failures = max_failures
        self._log = log
        self._publish = publish
        self._stopped = stopped
        self._parent_alive = parent_alive
        self._now = now
        self._sleep = sleep
        self.pings = 0
        self.failures = 0
        self.last_code = "-"
        self.last_ok = False

    def status(self, state: str) -> dict[str, Any]:
        return {
            "session": self.session,
            "pid": os.getpid(),
            "state": state,
            "pings": self.pings,
            "last_code": self.last_code,
            "last_ok": self.last_ok,
            "consecutive_failures": self.failures,
            "updated_ts": self._now(),
        }

    def _get(self) -> tuple[bool, str]:
        """The tunnel GET: (succeeded, response code or error class)."""
        codes: list[int] = []

        def remember(response: Any, *_args: Any, **_kwargs: Any) -> Any:
            codes.append(response.status_code)

        try:
            state = self.state_factory()
            stored = state.store.get(self.session)
            if stored is None:
                raise LookupError("session missing from the CLI store")
            client = state.client
            url = urljoin(client.colab_domain, KEEP_ALIVE_PATH.format(endpoint=stored.endpoint))
            try:
                client._issue_request(url, hooks={"response": remember})
            except TypeError:  # a client without **kwargs: the code is then only "ok"
                client._issue_request(url)
            return True, str(codes[-1]) if codes else "ok"
        except Exception as error:  # noqa: BLE001 - every failure is one failed ping
            return False, error_code(error)

    def ping(self) -> bool:
        """One round: the GET and, when a cell runner is set, the exec. With a runner the exec
        is the verdict (the GET is only logged); a `busy` exec changes nothing. True unless the
        round failed."""
        get_ok, code = self._get()
        self.pings += 1
        if self._run_cell is None:
            ok = get_ok
        else:
            result, detail = self._run_cell()
            code = f"exec={result} get={code}" + (f" ({detail})" if detail else "")
            if result == "busy":
                self._log(f"{time.strftime('%H:%M:%S')} {self.session} {code} skipped")
                return True
            ok = result == "ok"
        self.failures = 0 if ok else self.failures + 1
        self.last_ok, self.last_code = ok, code
        verdict = "ok" if ok else f"FAIL {self.failures}/{self.max_failures}"
        self._log(f"{time.strftime('%H:%M:%S')} {self.session} {code} {verdict}")
        return ok

    def pause(self) -> bool:
        """Wait one interval. False when the stop flag is set or the launcher is gone."""
        end = self._now() + self.interval_s
        while self._now() < end:
            if self._stopped() or not self._parent_alive():
                return False
            self._sleep(min(TICK_S, max(0.0, end - self._now())))
        return not (self._stopped() or not self._parent_alive())

    def run(self) -> str:
        """Ping, pause, ping... Returns `stopped` or `lost`."""
        while True:
            self.ping()
            if self.failures >= self.max_failures:
                self._publish(self.status("lost"))
                return "lost"
            self._publish(self.status("running"))
            if not self.pause():
                self._publish(self.status("stopped"))
                return "stopped"


def write_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value) + "\n", encoding="utf-8")
    temporary.replace(path)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--session", required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--status", type=Path, required=True)
    parser.add_argument("--parent-pid", type=int, required=True)
    parser.add_argument("--interval", type=float, default=INTERVAL_S)
    parser.add_argument("--max-failures", type=int, default=MAX_FAILURES)
    parser.add_argument("--colab", default=None, help="the colab CLI argv, shell-quoted: enables the exec")
    parser.add_argument("--exec-lock", type=Path, default=None, help="flock file shared with the launcher")
    parser.add_argument("--client-factory", default=None, help="tests only: module:function")
    parser.add_argument(
        "--request-timeout", type=int, default=None, help="REQUEST_TIMEOUT of the exec, in seconds"
    )
    args = parser.parse_args(argv)
    if bool(args.colab) != bool(args.exec_lock):
        parser.error("--colab and --exec-lock go together")
    os.environ.setdefault("COLAB_CLI_REQUEST_TIMEOUT", "10")
    stop = {"flag": False}

    def request_stop(*_: Any) -> None:
        stop["flag"] = True

    for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(signum, request_stop)
    args.log.parent.mkdir(parents=True, exist_ok=True)
    run_cell = (
        (
            lambda: run_exec(
                shlex.split(args.colab),
                args.session,
                args.log.with_name("keepalive_cell.py"),
                args.exec_lock,
                request_timeout_s=args.request_timeout,
            )
        )
        if args.colab
        else None
    )
    with args.log.open("a", buffering=1, encoding="utf-8") as log:
        keepalive = KeepAlive(
            lambda: load_state(args.client_factory),
            args.session,
            interval_s=args.interval,
            max_failures=args.max_failures,
            log=lambda line: print(line, file=log, flush=True),
            publish=lambda status: write_json(args.status, status),
            stopped=lambda: stop["flag"],
            parent_alive=lambda: os.getppid() == args.parent_pid,
            run_cell=run_cell,
        )
        return EXIT_LOST if keepalive.run() == "lost" else EXIT_STOPPED


if __name__ == "__main__":
    status = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(status)  # the CLI's HTTP client can leave non-daemon threads behind
