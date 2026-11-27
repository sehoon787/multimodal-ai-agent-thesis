#!/usr/bin/env python3
"""Print the account's live Colab runtimes as one JSON list. Read-only: a single GET, nothing is
allocated, changed or released.

Run with the Colab CLI's own interpreter (it imports colab_cli), without this folder on its path:
  <cli python> -P colab/list_endpoints.py

Each row: {"endpoint", "accelerator", "session"}. `session` is the name of the local session bound
to that endpoint, null for a runtime some other tool owns. No token and no URL: those stay in the
CLI's own store. The launcher passes every row's endpoint to acl2027's launch_session.py as
--coexist-endpoint, so that those runtimes are tolerated and never touched.

Self-contained on purpose (-P): it cannot import its neighbours.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from collections.abc import Mapping, Sequence
from typing import Any


def load_state(spec: str | None) -> Any:
    """The CLI's State, or `module:function` returning a stand-in (tests; no network)."""
    if spec:
        module, _, function = spec.partition(":")
        return getattr(importlib.import_module(module), function)()
    from colab_cli.common import State  # noqa: PLC0415 - only the CLI's interpreter has it

    return State()


def name_of(value: Any) -> str:
    return str(getattr(value, "name", value))


def describe(assignments: Sequence[Any], sessions: Mapping[str, Any]) -> list[dict[str, Any]]:
    bound = {session.endpoint: name for name, session in sessions.items()}
    return [
        {
            "endpoint": item.endpoint,
            "accelerator": name_of(item.accelerator),
            "session": bound.get(item.endpoint),
        }
        for item in assignments
    ]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--client-factory", default=None, help="tests only: module:function")
    args = parser.parse_args(argv)
    os.environ.setdefault("COLAB_CLI_REQUEST_TIMEOUT", "30")
    try:
        state = load_state(args.client_factory)
        rows = describe(state.client.list_assignments(), state.store.list())
    except Exception as error:  # noqa: BLE001 - any failure is "could not list"; no detail leaks
        print(f"list_endpoints: {type(error).__name__}", file=sys.stderr)
        return 1
    print(json.dumps(rows))
    return 0


if __name__ == "__main__":
    status = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(status)  # the CLI's HTTP client can leave non-daemon threads behind
