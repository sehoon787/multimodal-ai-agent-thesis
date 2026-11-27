#!/usr/bin/env python3
"""A stand-in for the `colab` CLI (google-colab-cli 0.8.0) for tests and local rehearsals.

It has the sub-commands, arguments and behaviour colab/colab_calls.py relies on, taken from the
CLI's source (commands/session.py, files.py, execution.py): unknown options are refused, so a
mistyped flag in the launcher fails here as it would there. There is deliberately no `new`: the
launcher allocates through acl2027's launch_session.py (see tests/common/fake_safety), and a
launcher that called `colab new` would fail here.

A directory is the account (FAKE_COLAB_HOME):

    <session>/session.json        a session this "CLI" knows: name, endpoint, accelerator
    endpoints.json                every live runtime of the account (ours and other tools')
    history/<session>.jsonl       what the real CLI logs: the FULL CODE AND OUTPUT of every `exec`,
                                  the paths (not the contents) of every upload and download
    calls.jsonl                   the argv of every call
    <any path inside the home>    "remote" paths are real paths; a rehearsal passes
                                  --content-root <home>/<session>/content

    COLAB="python tests/common/fake_colab.py" FAKE_COLAB_HOME=<dir> ...

Never touches the network, the real CLI's state or any path outside FAKE_COLAB_HOME.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path


def home() -> Path:
    value = os.environ.get("FAKE_COLAB_HOME")
    if not value:
        sys.exit("fake colab: set FAKE_COLAB_HOME")
    return Path(value).resolve()


def session_file(name: str) -> Path:
    return home() / name / "session.json"


def inside_home(path: str) -> Path:
    resolved = Path(path).resolve()
    if home() not in (resolved, *resolved.parents):
        sys.exit(f"fake colab: {path} is outside FAKE_COLAB_HOME")
    return resolved


def require_session(name: str) -> dict | None:
    path = session_file(name)
    if not path.is_file():
        print(f"[colab] Session '{name}' not found.")
        return None
    return json.loads(path.read_text())


def log_call(argv: list[str]) -> None:
    with (home() / "calls.jsonl").open("a") as handle:
        handle.write(json.dumps(argv) + "\n")


def history(session: str, event_type: str, **data: object) -> None:
    folder = home() / "history"
    folder.mkdir(exist_ok=True)
    with (folder / f"{session}.jsonl").open("a") as handle:
        handle.write(
            json.dumps({"timestamp": time.time(), "event_type": event_type, **data}) + "\n"
        )


def upload(args: argparse.Namespace) -> int:
    if require_session(args.session) is None:
        return 1
    if not os.path.isfile(args.local):
        print(f"[colab] Local file '{args.local}' not found.")
        return 1
    target = inside_home(args.remote)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.local, target)
    history(args.session, "file_operation", op="upload", local=args.local, remote=args.remote)
    print(f"[colab] Uploaded '{args.local}' to '{args.remote}'")
    return 0


def download(args: argparse.Namespace) -> int:
    if require_session(args.session) is None:
        return 1
    source = inside_home(args.remote)
    if not source.is_file():
        print(f"[colab] Download failed: File or directory not found: {args.remote}")
        return 1
    shutil.copyfile(source, args.local)
    history(args.session, "file_operation", op="download", remote=args.remote, local=args.local)
    print(f"[colab] Downloaded '{args.remote}' to '{args.local}'")
    return 0


def exec_command(args: argparse.Namespace) -> int:
    """Run the cell like a kernel would: its stdout is shown, an error is only printed (the real
    `colab exec` exits 0 even when the cell raised), and the code and outputs go to the history."""
    if require_session(args.session) is None:
        return 1
    if not args.file:
        print("[colab] Error: No input provided. Pipe code or provide a file.")
        return 1
    code = Path(args.file).read_text()
    done = subprocess.run(
        [sys.executable, args.file],
        capture_output=True,
        text=True,
        timeout=args.timeout,
        check=False,
    )
    sys.stdout.write(done.stdout)
    sys.stderr.write(done.stderr)
    outputs = [
        {"output_type": "stream", "name": "stdout", "text": done.stdout},
        {"output_type": "stream", "name": "stderr", "text": done.stderr},
    ]
    history(args.session, "execution", code=code, outputs=outputs)
    return 0


def stop(args: argparse.Namespace) -> int:
    state = require_session(args.session)
    if state is None:
        return 0
    for pid_file in (home() / args.session).rglob("driver.pid"):
        try:
            os.killpg(os.getpgid(int(pid_file.read_text())), signal.SIGKILL)
        except (ValueError, ProcessLookupError, PermissionError, OSError):
            pass
    endpoints = home() / "endpoints.json"
    if endpoints.is_file():
        rows = [r for r in json.loads(endpoints.read_text()) if r["endpoint"] != state["endpoint"]]
        endpoints.write_text(json.dumps(rows))
    session_file(args.session).unlink()
    history(args.session, "session_terminated", reason="user_requested")
    print("[colab] Session terminated.")
    return 0


def sessions(_: argparse.Namespace) -> int:
    found = sorted(home().glob("*/session.json"))
    for path in found:
        state = json.loads(path.read_text())
        print(f"[{state['name']}] fake | Hardware: {state['accelerator']}")
    if not found:
        print("[colab] No active sessions found on server.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="colab")
    for flag in ("--auth", "--config", "-c", "--client-oauth-config"):
        parser.add_argument(flag, default=None)
    parser.add_argument("--logtostderr", action="store_true")
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name: str, handler, *, positional: tuple[str, ...] = ()) -> argparse.ArgumentParser:
        sub = commands.add_parser(name)
        sub.add_argument("-s", "--session", required=True)  # the real CLI also guesses a unique one
        for argument in positional:
            sub.add_argument(argument)
        sub.set_defaults(handler=handler)
        return sub

    command("upload", upload, positional=("local", "remote"))
    command("download", download, positional=("remote", "local"))
    sub = command("exec", exec_command)
    sub.add_argument("-f", "--file", default=None)
    sub.add_argument("--timeout", type=float, default=30.0)
    sub.add_argument("--env", action="append", default=None)
    command("stop", stop)
    commands.add_parser("sessions").set_defaults(handler=sessions)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    log_call(sys.argv[1:])
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
