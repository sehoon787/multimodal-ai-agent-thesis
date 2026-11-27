"""The part of the Colab driver that the launcher, bundle_tools.py and the tests share with it: the
bundle and run contract (names, layout), the files of a run (log, status, rows, manifest, unpack)
and nothing that starts a process. Standard library only.

colab/driver.py imports this module by name, so both files are uploaded to the VM next to each
other (launcher.py does) and both sit in the bundle, each checked against MANIFEST.txt.

The bundle MANIFEST format (written by bundle_tools.py, parsed here): `key: value` header lines, a
`files:` line, then one `<sha256>  <relpath>` line per file, as `sha256sum -c` reads them.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tarfile
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# --------------------------------------------------------------------------- bundle contract
# The bundle mirrors the repo layout under my-research/ because e2e/config.py takes its repo root
# as parents[4] of its own file.

BUNDLE_DIRNAME = "pmc_bundle"
EXP_REL = "my-research/thesis/experiments/pmc_sharp_e2e"
SHARP_REL = "my-research/icassp2027/current/sharp_slu"
NBEST_R_REL = f"{EXP_REL}/data/nbest/R"
NBEST_N_REL = f"{SHARP_REL}/.cache/nbest/bfcl/bfcl_irrelevance"
MANIFEST_NAME = "MANIFEST.txt"
FILES_MARKER = "files:"
DRIVER_REL = f"{EXP_REL}/colab/driver.py"
CORE_REL = f"{EXP_REL}/colab/pmc_driver_core.py"
MANIFEST_LINE = re.compile(r"^([0-9a-f]{64})  (\S.*)$")

# --------------------------------------------------------------------------- run contract
# File names under the content root: what the launcher uploads, and the driver's own log.

BUNDLE_UPLOAD = "bundle.tar.gz"
DRIVER_UPLOAD = "pmc_driver.py"
CORE_UPLOAD = "pmc_driver_core.py"
RESUME_UPLOAD = "pmc_resume.tar.gz"
TOKEN_UPLOAD = "pmc_hf_token"
GO_UPLOAD = "pmc_go"
DRIVER_LOG = "pmc_driver.log"

GEN_FILES = ("A_R", "A_N", "A_textoracle_R", "B_R", "B_N")
PHASES = ("smoke", "full")
SMOKE_LIMIT = 5
RESULT_SYNC_S = 120  # cli_launch.py RESULT_SYNC_S is 300; shorter here because the launcher pulls
STALL_MIN = 20
GO_TIMEOUT_MIN = 15
DEFAULT_MAX_MINUTES = 300
MIN_SCRUBBED_TOKEN = 8  # shorter values would mangle ordinary text

OK_STATUSES = frozenset({"ALL_DONE", "SMOKE_ONLY_DONE"})
ACTIVE_STATES = ("unpack", "pip", "preflight", "weights", "equivalence", "stage")

# --stage cl: turn 2 of the closed-loop experiment (PREREG_CL), phases T2 and T2R of colab/cl_gen.py
# on the uploaded prompts_turn2_<arm>.jsonl; the default stage is the turn-1 generation above.
DEFAULT_STAGE, CL_STAGE = "default", "cl"
STAGES = (DEFAULT_STAGE, CL_STAGE)
CL_DIRNAME = "cl"  # <phase>/gen/cl/<arm>/, as GEN_DIR/cl/<arm>/ that e2e.score_cl reads
CL_FILES = ("T2", "T2R")
CL_GEN_REL = f"{EXP_REL}/colab/cl_gen.py"
CL_PROMPTS_UPLOAD = "pmc_cl_prompts.jsonl.gz"
CL_SMOKE_LIMIT = 20  # prompts


class StepFailure(RuntimeError):
    """A step failed; `status` is the final status line the run ends with."""

    status = "FAILED"


class Stalled(StepFailure):
    status = "STALLED"


class OutOfTime(StepFailure):
    status = "TIMEOUT"


class GoTimeout(StepFailure):
    status = "GO_TIMEOUT"


@dataclass(frozen=True)
class Layout:
    """Every path of one run, derived from the content root and the arm."""

    content: Path
    arm: str
    device: str
    stage: str = DEFAULT_STAGE

    @property
    def bundle_dir(self) -> Path:
        return self.content / BUNDLE_DIRNAME

    @property
    def exp_root(self) -> Path:
        return self.bundle_dir / EXP_REL

    @property
    def sharp_root(self) -> Path:
        return self.bundle_dir / SHARP_REL

    @property
    def bundle_upload(self) -> Path:
        return self.content / BUNDLE_UPLOAD

    @property
    def driver_upload(self) -> Path:
        return self.content / DRIVER_UPLOAD

    @property
    def core_upload(self) -> Path:
        return self.content / CORE_UPLOAD

    @property
    def resume_upload(self) -> Path:
        return self.content / RESUME_UPLOAD

    @property
    def token_file(self) -> Path:
        return self.content / TOKEN_UPLOAD

    @property
    def go_file(self) -> Path:
        return self.content / GO_UPLOAD

    @property
    def driver_log(self) -> Path:
        return self.content / DRIVER_LOG

    @property
    def out(self) -> Path:
        return self.content / "pmc_out" / self.arm

    @property
    def results_dir(self) -> Path:
        return self.out / "results"

    @property
    def status_path(self) -> Path:
        return self.out / "status.json"

    @property
    def log_path(self) -> Path:
        return self.out / "progress.log"

    @property
    def env_record(self) -> Path:
        return self.out / "environment.json"

    @property
    def sync_tar(self) -> Path:
        return self.out / "results.tar.gz"

    @property
    def pid_file(self) -> Path:
        return self.out / "driver.pid"

    @property
    def equivalence_json(self) -> Path:
        if self.stage == CL_STAGE:
            return self.out / f"equivalence_{self.arm}_{CL_STAGE}_{self.device}.json"
        return self.out / f"equivalence_{self.arm}_{self.device}.json"

    def gen_dir(self, phase: str) -> Path:
        return self.out / phase / "gen"

    @property
    def cl_prompts_upload(self) -> Path:
        return self.content / CL_PROMPTS_UPLOAD

    @property
    def cl_prompts(self) -> Path:
        """The verified, uncompressed prompts on the VM: RESULTS_DIR/cl/, as on the Mac."""
        return self.results_dir / CL_DIRNAME / f"prompts_turn2_{self.arm}.jsonl"

    def cl_dir(self, phase: str) -> Path:
        return self.gen_dir(phase) / CL_DIRNAME / self.arm


# --------------------------------------------------------------------------- small helpers


def utc_stamp(seconds: float | None = None) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(seconds))


def write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".tmp")
    partial.write_text(text, encoding="utf-8")
    os.replace(partial, path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def count_lines(path: Path) -> int:
    return path.read_bytes().count(b"\n") if path.is_file() else 0


def count_rows(layout: Layout) -> dict[str, int]:
    """Generation rows written so far, per phase (gate and escalation files are not generations)."""
    if layout.stage == CL_STAGE:
        return {
            phase: sum(count_lines(layout.cl_dir(phase) / f"{name}.jsonl") for name in CL_FILES)
            for phase in PHASES
        }
    return {
        phase: sum(
            count_lines(layout.gen_dir(phase) / layout.arm / f"{name}.jsonl") for name in GEN_FILES
        )
        for phase in PHASES
    }


class Log:
    """UTC-stamped lines to stdout and to progress.log; safe to call from several threads."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, message: str) -> None:
        token = os.environ.get("HF_TOKEN", "")
        if len(token) >= MIN_SCRUBBED_TOKEN:  # a traceback or a child's output must not carry it
            message = message.replace(token, "***")
        line = f"[{utc_stamp()}] {message}"
        with self._lock:
            print(line, flush=True)
            with self._path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")


class Status:
    """status.json: the launcher's only view of the run. Replaced whole on every change."""

    def __init__(self, path: Path, run_id: str, arm: str) -> None:
        now = time.time()
        self._path = path
        self._lock = threading.Lock()
        self._data: dict[str, Any] = {
            "schema": 1,
            "run_id": run_id,
            "arm": arm,
            "state": "starting",
            "stage": None,
            "message": "",
            "rows": {phase: 0 for phase in PHASES},
            "rows_total": 0,
            "started_ts": now,
            "updated_ts": now,
            "progress_ts": now,
            "final": None,
        }
        self.set()

    def set(self, **fields: Any) -> None:
        with self._lock:
            self._data = {**self._data, **fields, "updated_ts": time.time()}
            write_text_atomic(self._path, json.dumps(self._data, indent=2) + "\n")

    def touch_progress(self) -> None:
        self.set(progress_ts=time.time())

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._data)


# --------------------------------------------------------------------------- manifest, unpack


def parse_manifest(text: str) -> tuple[dict[str, str], dict[str, str]]:
    """(header, {relpath: sha256}) of a MANIFEST.txt."""
    header: dict[str, str] = {}
    files: dict[str, str] = {}
    in_files = False
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip() or line.startswith("#"):
            continue
        if in_files:
            match = MANIFEST_LINE.match(line)
            if match is None:
                raise ValueError(f"{MANIFEST_NAME} line {number} is not '<sha256>  <path>'")
            files[match.group(2)] = match.group(1)
        elif line.strip() == FILES_MARKER:
            in_files = True
        else:
            key, _, value = line.partition(":")
            header[key.strip()] = value.strip()
    if not in_files:
        raise ValueError(f"{MANIFEST_NAME} has no '{FILES_MARKER}' section")
    return header, files


def verify_tree(root: Path) -> list[str]:
    """Problems of the tree at `root` against its MANIFEST.txt: missing, changed or extra files."""
    manifest_path = root / MANIFEST_NAME
    if not manifest_path.is_file():
        return [f"{MANIFEST_NAME} is missing"]
    _, files = parse_manifest(manifest_path.read_text(encoding="utf-8"))
    problems = []
    for relpath, expected in sorted(files.items()):
        path = root / relpath
        if not path.is_file():
            problems.append(f"missing: {relpath}")
        elif sha256_file(path) != expected:
            problems.append(f"changed: {relpath}")
    present = {
        str(path.relative_to(root)).replace(os.sep, "/")
        for path in root.rglob("*")
        if path.is_file() and path.name != MANIFEST_NAME
    }
    problems.extend(f"unexpected: {relpath}" for relpath in sorted(present - set(files)))
    return problems


def extract_tar(tar_path: Path, destination: Path, root: str | None = None) -> list[str]:
    """Extract a tar.gz under `destination` (the `data` filter refuses absolute and `..` names).
    With `root`, every member must sit under that top directory, checked before anything is
    written."""
    with tarfile.open(tar_path, "r:gz") as archive:
        names = archive.getnames()
        stray = [name for name in names if root is not None and name.split("/")[0] != root]
        if stray:
            raise StepFailure(f"archive members outside {root}/: {stray[:3]}")
        if hasattr(tarfile, "data_filter"):
            archive.extractall(destination, filter="data")
        else:  # pragma: no cover - only Pythons older than the 2023 security releases
            archive.extractall(destination)
    return names


def unpack_bundle(bundle: Path, layout: Layout, running: Mapping[str, Path]) -> dict[str, str]:
    """rm -rf the old tree, extract the bundle, verify every file against MANIFEST.txt. `running`
    maps a bundle path to the file of the same code that is executing now (the driver and this
    module, which were uploaded beside the bundle); each must equal the bundle's copy. Returns the
    manifest header."""
    if not bundle.is_file():
        raise StepFailure(f"bundle not found: {bundle}")
    shutil.rmtree(layout.bundle_dir, ignore_errors=True)
    layout.content.mkdir(parents=True, exist_ok=True)
    extract_tar(bundle, layout.content, root=BUNDLE_DIRNAME)
    problems = verify_tree(layout.bundle_dir)
    if problems:
        raise StepFailure(f"unpacked tree differs from its manifest: {problems[:5]}")
    header, files = parse_manifest((layout.bundle_dir / MANIFEST_NAME).read_text(encoding="utf-8"))
    for relpath, path in running.items():
        if files.get(relpath) not in (None, sha256_file(path.resolve())):
            raise StepFailure(f"{path.name} differs from the one in the bundle: rebuild the bundle")
    return header


def consume_token_file(path: Path) -> bool:
    """Move the launcher-uploaded HF token into this process's environment and delete the file."""
    if not path.is_file():
        return False
    token = path.read_text(encoding="utf-8").strip()
    path.unlink()
    if token:
        os.environ["HF_TOKEN"] = token
        os.environ["HUGGING_FACE_HUB_TOKEN"] = token
    return bool(token)


def localize_results(layout: Layout) -> int:
    """Put the manifests where RESULTS_DIR points: R and the exclusion list verbatim, N with each
    nbest_path moved to the bundle's copy (the shipped paths are absolute paths of the Mac). Returns
    the number of N items."""
    shipped = layout.exp_root / "results"
    layout.results_dir.mkdir(parents=True, exist_ok=True)
    for name in ("manifest_R.jsonl", "excluded_N.json"):
        shutil.copyfile(shipped / name, layout.results_dir / name)
    nbest_n = layout.bundle_dir / NBEST_N_REL
    lines = (shipped / "manifest_N.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines if line.strip()]
    localized = [{**row, "nbest_path": str(nbest_n / Path(row["nbest_path"]).name)} for row in rows]
    absent = [row["uid"] for row in localized if not Path(row["nbest_path"]).is_file()]
    if absent:
        raise StepFailure(f"{len(absent)} N N-best file(s) missing from the bundle: {absent[:3]}")
    write_text_atomic(
        layout.results_dir / "manifest_N.jsonl",
        "".join(json.dumps(row) + "\n" for row in localized),
    )
    return len(localized)


# --------------------------------------------------------------------------- results snapshot


def sync_members(layout: Layout) -> list[tuple[Path, str]]:
    members = [(layout.log_path, "progress.log"), (layout.env_record, "environment.json")]
    members.append((layout.equivalence_json, layout.equivalence_json.name))
    for phase in PHASES:
        folder = layout.gen_dir(phase) / layout.arm
        members.extend(
            (path, f"{phase}/gen/{layout.arm}/{path.name}")
            for path in sorted(folder.glob("*.jsonl"))
        )
        if layout.stage == CL_STAGE:
            members.extend(
                (path, f"{phase}/gen/{CL_DIRNAME}/{layout.arm}/{path.name}")
                for path in sorted(layout.cl_dir(phase).glob("*.jsonl"))
            )
    return [(path, arcname) for path, arcname in members if path.is_file()]


class Syncer:
    """Keeps results.tar.gz current: one snapshot every `every_s` and one on demand."""

    def __init__(self, layout: Layout, log: Log, every_s: float) -> None:
        self._layout, self._log, self._every_s = layout, log, every_s
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.wait(self._every_s):
            self.now()

    def now(self) -> None:
        with self._lock:
            partial = self._layout.sync_tar.with_name(self._layout.sync_tar.name + ".tmp")
            try:
                with tarfile.open(partial, "w:gz") as archive:
                    for path, arcname in sync_members(self._layout):
                        archive.add(path, arcname=arcname)
                os.replace(partial, self._layout.sync_tar)
            except (OSError, tarfile.TarError) as error:
                self._log(f"[driver] sync failed: {type(error).__name__}: {error}")

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=60)
