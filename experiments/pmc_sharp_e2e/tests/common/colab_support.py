"""Shared pieces of the test_colab_* tests: the colab/ modules, and a synthetic bundle whose agent is
a stub (same commands and files as e2e.agent, no model, no torch), so the driver's orchestration
runs in seconds. Nothing here loads either thesis repo's `src` in this process."""

from __future__ import annotations

import importlib.util
import io
import json
import sys
import tarfile
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

EXPERIMENT_ROOT = Path(__file__).resolve().parents[2]
COLAB_DIR = EXPERIMENT_ROOT / "colab"
if str(COLAB_DIR) not in sys.path:
    sys.path.insert(0, str(COLAB_DIR))

import bundle_tools  # noqa: E402

core = bundle_tools.core


def load_driver() -> ModuleType:
    """colab/driver.py by path under a private name (a bare `import driver` is too generic)."""
    spec = importlib.util.spec_from_file_location("pmc_colab_driver", COLAB_DIR / "driver.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve string annotations through sys.modules
    spec.loader.exec_module(module)
    return module


driver = load_driver()

ARM = "fakearm"
MODEL_ID = "org/fake-model"
MAC_NBEST_DIR = "/Users/someone/sharp_slu/.cache/nbest/bfcl/bfcl_irrelevance"
PREFLIGHT_STUB = (
    'print("PREFLIGHT_JSON " + \'{"torch": "0", "torch_cuda": null, "cuda_available": false, '
    '"mps_available": false}\')'
)
WEIGHTS_STUB = 'print("WEIGHTS_PATH /fake")'

STUB_AGENT = '''\
"""Stub of e2e.agent: the commands and files the driver relies on, no model."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

RESULTS, GEN = Path(os.environ["RESULTS_DIR"]), Path(os.environ["GEN_DIR"])


def manifest(set_name):
    lines = (RESULTS / f"manifest_{set_name}.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def read(path):
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_rows(path, phase, uids, label):
    done = {row["uid"] for row in read(path)}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        for uid in uids:
            if uid in done:
                continue
            row = {"uid": uid, "phase": phase, "prompt_hash": "h" + uid, "model_id": "org/fake-model",
                   "output": "[search_images(query='x')]", "n_prompt_tok": 1, "n_gen_tok": 1,
                   "hit_cap": False, "sec": 0.0}
            handle.write(json.dumps(row) + "\\n")
            handle.flush()
            print(f"[fakearm] {phase}: wrote {uid}", flush=True)
            if os.environ.get("FAKE_HANG") == label:
                (RESULTS / "hang.pid").write_text(str(os.getpid()))
                time.sleep(3600)
            time.sleep(float(os.environ.get("FAKE_DELAY", "0")))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command")
    parser.add_argument("--arm", required=True)
    parser.add_argument("--set", dest="set_name")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    label = args.command + (" " + args.set_name if args.set_name else "")
    folder = GEN / args.arm
    print(f"stage {label}; token visible: {bool(os.environ.get('HF_TOKEN'))}; "
          f"device {os.environ['SHARP_SLU_DEVICE']}", flush=True)
    if os.environ.get("FAKE_LEAK"):
        print("leaked token: " + os.environ.get("HF_TOKEN", ""), flush=True)
    if os.environ.get("FAKE_FAIL") == label:
        print("boom: " + label, file=sys.stderr)
        sys.exit(3)
    if args.command == "equivalence":
        ok = os.environ.get("FAKE_EQUIV") != "fail"
        report = {"arm": args.arm, "model_id": "org/fake-model", "device": os.environ["SHARP_SLU_DEVICE"],
                  "n": 10, "n_equal": 10 if ok else 9, "pass": ok,
                  "mismatches": [] if ok else [{"uid": "u"}], "outputs": []}
        (RESULTS / "gate_generation_equivalence.json").write_text(json.dumps(report))
        sys.exit(0 if ok else 1)
    if args.command == "gen-A":
        uids = [item["uid"] for item in manifest(args.set_name)[: args.limit]]
        write_rows(folder / f"A_{args.set_name}.jsonl", f"A_{args.set_name}", uids, label)
    elif args.command == "gen-textoracle":
        uids = [item["uid"] for item in manifest("R")[: args.limit]]
        write_rows(folder / "A_textoracle_R.jsonl", "A_textoracle_R", uids, label)
    elif args.command == "gate":
        a_rows = read(folder / f"A_{args.set_name}.jsonl")
        gates = [{"uid": row["uid"], "parse_A": None, "plain": {"escalate": i % 2 == 0, "reasons": []},
                  "a1": {"escalate": False, "reasons": []}} for i, row in enumerate(a_rows)]
        escalations = [{"uid": g["uid"], "prompt_hash": "e" + g["uid"], "prompt": "p"}
                       for g in gates if g["plain"]["escalate"]]
        for name, rows in ((f"gate_{args.set_name}", gates), (f"esc_prompts_{args.set_name}", escalations)):
            (folder / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\\n" for r in rows))
    elif args.command == "gen-B":
        escalations = read(folder / f"esc_prompts_{args.set_name}.jsonl")
        write_rows(folder / f"B_{args.set_name}.jsonl", f"B_{args.set_name}", [e["uid"] for e in escalations], label)
    else:
        sys.exit(f"unknown command {args.command}")


main()
'''


def jsonl(rows: list[dict[str, Any]]) -> str:
    return "".join(json.dumps(row) + "\n" for row in rows)


def synthetic_files(n_r: int = 3, n_n: int = 3, stub: str = STUB_AGENT) -> dict[str, str]:
    """The text of every file of a synthetic bundle, by bundle path."""
    exp = core.EXP_REL
    r_rows = [
        {"uid": f"r{i}_{i}", "carrier": "Find pictures of", "gold_caption": f"gold {i}"}
        for i in range(n_r)
    ]
    n_rows = [
        {
            "uid": f"irrelevance_{i}",
            "query": f"q {i}",
            "nbest_path": f"{MAC_NBEST_DIR}/irrelevance_{i}.json",
        }
        for i in range(n_n)
    ]
    files = {
        f"{exp}/e2e/__init__.py": "",
        f"{exp}/e2e/config.py": f'BACKBONES = {{"{ARM}": "{MODEL_ID}"}}\n',
        f"{exp}/e2e/agent.py": stub,
        f"{exp}/colab/driver.py": (COLAB_DIR / "driver.py").read_text(encoding="utf-8"),
        f"{exp}/results/manifest_R.jsonl": jsonl(r_rows),
        f"{exp}/results/manifest_N.jsonl": jsonl(n_rows),
        f"{exp}/results/excluded_N.json": "{}",
    }
    for row in r_rows:
        files[f"{core.NBEST_R_REL}/{row['uid']}.json"] = json.dumps({"utt_id": row["uid"]})
    for row in n_rows:
        files[f"{core.NBEST_N_REL}/{row['uid']}.json"] = json.dumps({"utt_id": row["uid"]})
    return files


def make_bundle(tmp_path: Path, files: Mapping[str, str] | None = None) -> Path:
    """Pack `files` (default: synthetic_files()) into tmp_path/bundle.tar.gz with its manifest."""
    chosen = synthetic_files() if files is None else files
    entries = [
        bundle_tools.Entry.of(rel, text.encode("utf-8")) for rel, text in sorted(chosen.items())
    ]
    path = tmp_path / "bundle.tar.gz"
    bundle_tools.write_bundle(entries, bundle_tools.format_manifest(entries), path)
    return path


def tar_bytes(members: Mapping[str, bytes], path: Path) -> Path:
    """A tar.gz at `path` with the given {arcname: bytes}."""
    with tarfile.open(path, "w:gz") as archive:
        for name, data in members.items():
            member = tarfile.TarInfo(name)
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))
    return path


def wait_until(
    condition: Callable[[], bool], timeout_s: float = 60.0, step_s: float = 0.05
) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if condition():
            return
        time.sleep(step_s)
    raise AssertionError("condition not met within the timeout")


@dataclass(frozen=True)
class DriverRun:
    """What one in-process driver.main left behind."""

    code: int
    content: Path
    layout: Any

    def status(self) -> dict[str, Any]:
        return json.loads(self.layout.status_path.read_text(encoding="utf-8"))

    def log(self) -> str:
        return self.layout.log_path.read_text(encoding="utf-8")

    def rows(self, phase: str, name: str) -> list[dict[str, Any]]:
        path = self.layout.gen_dir(phase) / ARM / f"{name}.jsonl"
        if not path.is_file():
            return []
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]

    def every_text_file(self) -> dict[str, bytes]:
        """Every file under the content root (except the unpacked bundle) and every member of the
        sync tarball, by name, for leak scans."""
        found = {}
        for path in sorted(self.content.rglob("*")):
            if (
                path.is_file()
                and core.BUNDLE_DIRNAME not in path.relative_to(self.content).parts[:1]
            ):
                found[str(path.relative_to(self.content))] = path.read_bytes()
        if self.layout.sync_tar.is_file():
            with tarfile.open(self.layout.sync_tar, "r:gz") as archive:
                for member in archive.getmembers():
                    if member.isfile():
                        found["results.tar.gz:" + member.name] = archive.extractfile(member).read()
        return found


class Harness:
    """Runs driver.main in-process with fast heartbeats and stubbed helpers."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.tmp_path, self.monkeypatch = tmp_path, monkeypatch
        self.content = tmp_path / "content"
        self.bundle = make_bundle(tmp_path)
        for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):  # restore whatever the driver sets
            monkeypatch.setenv(name, "")
            monkeypatch.delenv(name)
        monkeypatch.setattr(driver, "HEARTBEAT_S", 0.05)
        monkeypatch.setattr(driver, "DOWNLOAD_RETRY_S", 0)
        monkeypatch.setattr(driver, "PREFLIGHT_CODE", PREFLIGHT_STUB)
        monkeypatch.setattr(driver, "DOWNLOAD_CODE", WEIGHTS_STUB)
        monkeypatch.setattr(driver, "CACHE_CHECK_CODE", WEIGHTS_STUB)

    @property
    def layout(self) -> Any:
        return core.Layout(self.content, ARM, "cpu")

    def argv(
        self, *extra: str, arm: str = ARM, unassign: bool = False, pip: bool = False
    ) -> list[str]:
        flags = [] if unassign else ["--no-unassign"]
        flags += [] if pip else ["--no-pip"]
        return [
            "--arm", arm, "--device", "cpu", "--content-root", str(self.content),
            "--bundle", str(self.bundle), "--hf-home", str(self.tmp_path / "hf"),
            "--run-id", "t-1", "--sync-s", "0.2", *flags, *extra,
        ]  # fmt: skip

    def run(self, *extra: str, env: dict[str, str] | None = None, **kwargs: Any) -> DriverRun:
        for name, value in (env or {}).items():
            self.monkeypatch.setenv(name, value)
        code = driver.main(self.argv(*extra, **kwargs))
        return DriverRun(
            code, self.content, core.Layout(self.content, kwargs.get("arm", ARM), "cpu")
        )
