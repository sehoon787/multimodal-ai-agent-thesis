"""A stand-in for colab_cli.common.State, for colab/list_endpoints.py and colab/keepalive.py
(`--client-factory fake_state:make`, with tests/common on PYTHONPATH). It reads the fake Colab's
directory (FAKE_COLAB_HOME, see fake_colab.py): no network, no CLI, no credentials.

    endpoints.json            the account's live runtimes (list_assignments)
    <session>/session.json    the sessions the store knows
    keepalive_requests.jsonl  every keep-alive URL requested, in order (written here)

FAKE_KEEPALIVE_CODES="200,200,404" scripts the HTTP status of the 1st, 2nd, 3rd... keep-alive
request (the last one repeats); the default is 200. A status of 400 or more raises, as the CLI's
`_issue_request` does (ColabRequestError with .response); a code of `boom` raises a plain error.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace


def home() -> Path:
    return Path(os.environ["FAKE_COLAB_HOME"])


class RequestError(Exception):
    def __init__(self, status_code: int) -> None:
        super().__init__(f"HTTP {status_code}")
        self.response = SimpleNamespace(status_code=status_code)


class Store:
    def get(self, name: str) -> SimpleNamespace | None:
        path = home() / name / "session.json"
        if not path.is_file():
            return None
        return SimpleNamespace(**json.loads(path.read_text()))

    def list(self) -> dict[str, SimpleNamespace]:
        return {
            path.parent.name: SimpleNamespace(**json.loads(path.read_text()))
            for path in sorted(home().glob("*/session.json"))
        }


class Client:
    colab_domain = "https://colab.example.test"

    def list_assignments(self) -> list[SimpleNamespace]:
        path = home() / "endpoints.json"
        rows = json.loads(path.read_text()) if path.is_file() else []
        return [
            SimpleNamespace(
                endpoint=r["endpoint"], accelerator=SimpleNamespace(name=r["accelerator"])
            )
            for r in rows
        ]

    def _issue_request(self, url: str, method: str = "GET", hooks: dict | None = None, **_: object):
        log = home() / "keepalive_requests.jsonl"
        index = len(log.read_text().splitlines()) if log.is_file() else 0
        with log.open("a") as handle:
            handle.write(json.dumps({"url": url, "method": method}) + "\n")
        codes = os.environ.get("FAKE_KEEPALIVE_CODES", "200").split(",")
        code = codes[min(index, len(codes) - 1)]
        if code == "boom":
            raise ConnectionError("the network is down")
        status = int(code)
        callbacks = (hooks or {}).get("response", [])
        for hook in callbacks if isinstance(callbacks, list) else [callbacks]:
            hook(SimpleNamespace(status_code=status))
        if status >= 400:
            raise RequestError(status)


class State:
    def __init__(self) -> None:
        self.client = Client()
        self.store = Store()


def make() -> State:
    return State()
