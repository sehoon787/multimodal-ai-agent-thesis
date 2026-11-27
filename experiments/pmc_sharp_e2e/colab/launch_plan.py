"""The plan of one launch and the files it makes (colab/launcher.py runs it): constants, exit
codes, errors, the Plan, the driver's command line, the start script and the cell that runs it,
the resume tarball, the HF token, snapshot merging and the validation subprocess; for --stage cl
also the turn-2 prompts file (checked here, uploaded gzip-packed beside the bundle).
"""

from __future__ import annotations

import contextlib
import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

COLAB_DIR = Path(__file__).resolve().parent
EXPERIMENT_ROOT = COLAB_DIR.parent
for _path in (str(EXPERIMENT_ROOT), str(COLAB_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import bundle_tools  # noqa: E402
from colab_calls import LaunchError  # noqa: E402

core = bundle_tools.core

GPUS = ("L4", "A100", "H100", "G4")  # what launch_session.py --sweep-fast allocates
# nvidia-smi names that prove the accelerator in the guards' acknowledgement: acl2027's
# guard_proof.GPU_NAME_PATTERNS (G4 = RTX PRO 6000 Blackwell, 96 GB); any other accelerator must
# appear in the name itself ("NVIDIA L4", "NVIDIA A100-SXM4-40GB")
GPU_NAME_PATTERNS = {"G4": ("G4", "RTX PRO 6000", "Blackwell")}
DEFAULT_GPU = "L4"
DEFAULT_MINUTES = 120.0  # the guards' deadline after the allocation
MIN_MINUTES, MAX_MINUTES = 30.0, 360.0  # sweep-fast-v1: at most 360 minutes per runtime
DRIVER_END_MARGIN_MIN = 10.0  # the driver stops itself this long before the guards' deadline
GATED_ARMS = frozenset({"llama3b"})  # Hugging Face repos that need an accepted licence and a token
POLL_S = 60.0
PULL_S = 60.0  # results.tar.gz is pulled this often; the driver rewrites it as often (--sync-s)
STALL_MIN = 25.0  # no new output or row for this long: stop and release
STALL_MARGIN_S = 120.0  # the driver's own watchdog fires first and writes a clean final status
HEARTBEAT_LOST_S = 600.0
GRACE_S = 300  # the driver waits this long after its final status for the launcher to pull

RESCUE_TIMEOUT_S = 30

EXIT_OK, EXIT_FAILED, EXIT_USAGE, EXIT_STALLED, EXIT_LOST, EXIT_INTERRUPTED = 0, 1, 2, 3, 4, 130
SESSION_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,40}")
STARTED_MARKER = "PMC_DRIVER_STARTED"
START_UPLOAD = "pmc_start.py"
# Uploaded as a FILE, never run as a cell: `colab exec` logs the full code and output of every
# cell in ~/.config/colab-cli/history/<session>.jsonl, and this script carries the HF token
# (substituted at launch, nowhere else). It starts the driver detached (nohup style, as in
# cli_launch.py) and deletes itself.
START_SCRIPT = """\
import contextlib, os, subprocess, sys
CONTENT = __CONTENT__
ARGS = __ARGS__
SELF = __SELF__
os.makedirs(CONTENT, exist_ok=True)
log = open(os.path.join(CONTENT, "__LOG__"), "ab")
TOKEN = __TOKEN__
if TOKEN:
    fd = os.open(os.path.join(CONTENT, "__TOKEN_FILE__"), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as handle:
        handle.write(TOKEN)
proc = subprocess.Popen(
    [sys.executable, os.path.join(CONTENT, "__DRIVER__"), *ARGS],
    stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
    start_new_session=True, cwd=CONTENT,
)
with contextlib.suppress(OSError):
    os.remove(SELF)
print("__MARKER__ pid=%d" % proc.pid)
"""
# The cell `colab exec` runs: fixed text, no secret in it or in anything it prints (a failure
# shows only the last line of the script's stderr, with anything token-shaped masked).
EXEC_CELL = """\
import re, subprocess, sys
done = subprocess.run([sys.executable, __SELF__], capture_output=True, text=True)
tail = (done.stderr.strip().splitlines() or ["no output"])[-1][:300]
tail = re.sub(r"hf_[A-Za-z0-9]{8,}", "***", tail)
print(done.stdout.strip() if "__MARKER__" in done.stdout else "PMC_START_FAILED rc=%d: %s" % (done.returncode, tail))
"""


class PreflightError(LaunchError):
    exit_code = EXIT_USAGE


class RunFailed(LaunchError):
    """The VM run ended badly; its progress.log has the reason."""


class Stalled(RunFailed):
    exit_code = EXIT_STALLED


class RuntimeLost(RunFailed):
    exit_code = EXIT_LOST


class OutOfTime(RunFailed):
    """The guards' deadline is near; they will unassign the runtime whatever happens here."""

    exit_code = EXIT_STALLED


class ValidationFailed(LaunchError):
    """The pulled files are not acceptable."""


class StartNotReported(LaunchError):
    """The start cell's output has no STARTED_MARKER."""


# --------------------------------------------------------------------------- plan


@dataclass(frozen=True)
class Plan:
    arm: str
    gpu: str
    session: str
    run_id: str
    run_dir: Path
    bundle: Path
    driver_path: Path
    run: str = "both"
    device: str = "cuda"
    content_root: Path = Path("/content")
    smoke_limit: int = core.SMOKE_LIMIT
    full_limit: int | None = None
    poll_s: float = POLL_S
    stall_s: float = (STALL_MIN * 60) + STALL_MARGIN_S
    lost_s: float = HEARTBEAT_LOST_S
    minutes: float = DEFAULT_MINUTES
    resume_from: Path | None = None
    driver_extra: tuple[str, ...] = ()
    adopt: Path | None = None  # a browser bridge's output dir: the runtime already exists
    adoption: Mapping[str, Any] | None = None  # read_adoption(): endpoint, ack, remote_done
    stage: str = core.DEFAULT_STAGE
    cl_prompts: Path | None = None  # --stage cl: prompts_turn2_<arm>.jsonl on the Mac
    cl_prompts_sha256: str | None = None  # of that file when the plan was made (None: missing)

    @property
    def layout(self) -> Any:
        return core.Layout(self.content_root, self.arm, self.device, self.stage)

    @property
    def max_minutes(self) -> float:
        """The driver's own hard stop: well before the guards' deadline, so that it can write its
        final status and snapshot first."""
        return self.minutes - DRIVER_END_MARGIN_MIN

    @property
    def start_script(self) -> Path:
        return self.content_root / START_UPLOAD


def gpu_matches(accelerator: str, name: str) -> bool:
    """Does the GPU name the remote guard reported prove `accelerator`? (guard_proof.gpu_matches)"""
    return any(pattern in name for pattern in GPU_NAME_PATTERNS.get(accelerator, (accelerator,)))


ADOPT_GPUS = ("L4", "T4")  # what the bridge may adopt; intent.json says which one (default L4)
ADOPTION_INTENT = "intent.json"
ADOPTION_FILE, ADOPTION_ACK, ADOPTION_LOCAL_DONE = "browser-adoption.json", "ack.json", "local.done"


def read_adoption(folder: Path, now: float) -> dict[str, Any]:
    """The browser bridge's adoption of a runtime (browser-adoption.json + the ack it adopted,
    ack.json beside it), checked: ADOPTED/ARMED, one session name, an L4, both guards, a future
    deadline. Raises PreflightError naming every failed check."""

    def load(name: str) -> dict[str, Any]:
        try:
            data = json.loads((folder / name).read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise PreflightError(f"cannot read {folder / name}: {error}") from None
        if not isinstance(data, dict):
            raise PreflightError(f"{folder / name} is not a JSON object")
        return data

    adoption, ack = load(ADOPTION_FILE), load(ADOPTION_ACK)
    try:
        gpu = json.loads((folder / ADOPTION_INTENT).read_text(encoding="utf-8")).get("accelerator", "L4")
    except (OSError, ValueError, AttributeError):
        gpu = "L4"
    remote_done = ack.get("remote_done")
    deadline = ack.get("deadline_epoch")
    session = adoption.get("session_id")
    remaining = deadline - now if isinstance(deadline, (int, float)) else 0.0
    problems = [
        name
        for name, ok in {
            "adoption status ADOPTED": adoption.get("status") == "ADOPTED",
            "ack status ARMED": ack.get("status") == "ARMED",
            "session name": isinstance(session, str) and ack.get("session_id") == session,
            "nonce": bool(adoption.get("nonce")) and adoption.get("nonce") == ack.get("nonce"),
            "guards": ack.get("remote_guard") is True and ack.get("local_guard") is True,
            f"gpu {gpu}": gpu in ADOPT_GPUS and gpu in str(ack.get("gpu", "")),
            "deadline in the future": remaining > 0,
            "deadline matches": adoption.get("deadline_epoch") == deadline,
            "endpoint": bool(adoption.get("endpoint")),
            "remote_done path": isinstance(remote_done, str) and remote_done.startswith("/content/"),
        }.items()
        if not ok
    ]
    if problems:
        raise PreflightError(f"{folder}: the adoption is not acceptable: {', '.join(problems)}")
    return {
        "session": session, "endpoint": adoption["endpoint"], "ack": ack,
        "remote_done": remote_done, "gpu": gpu, "remaining_s": remaining,
    }  # fmt: skip


def driver_args(plan: Plan, with_resume: bool) -> list[str]:
    """The driver's command line. Nothing secret: the token is in the start script, not here."""
    args = [
        "--arm", plan.arm,
        "--run-id", plan.run_id,
        "--device", plan.device,
        "--content-root", str(plan.content_root),
        "--run", plan.run,
        "--limit", str(plan.smoke_limit),
        "--grace-s", str(GRACE_S),
        "--max-minutes", f"{plan.max_minutes:g}",
        "--stall-min", f"{(plan.stall_s - STALL_MARGIN_S) / 60:g}",
        "--sync-s", f"{PULL_S:g}",
    ]  # fmt: skip
    if plan.full_limit is not None:
        args += ["--full-limit", str(plan.full_limit)]
    if with_resume:
        args += ["--resume", str(plan.layout.resume_upload)]
    if plan.stage == core.CL_STAGE:
        args += [
            "--stage", plan.stage,
            "--cl-prompts", str(plan.layout.cl_prompts_upload),
            "--cl-prompts-sha256", str(plan.cl_prompts_sha256),
        ]  # fmt: skip
    return args + list(plan.driver_extra)


def render_start_script(plan: Plan, with_resume: bool, token: str | None) -> str:
    """The script uploaded as <content root>/pmc_start.py. The token is substituted last, so that
    nothing substituted before it can be altered by it; None leaves `TOKEN = None`."""
    return (
        START_SCRIPT.replace("__CONTENT__", repr(str(plan.content_root)))
        .replace("__ARGS__", repr(driver_args(plan, with_resume)))
        .replace("__SELF__", repr(str(plan.start_script)))
        .replace("__LOG__", core.DRIVER_LOG)
        .replace("__TOKEN_FILE__", core.TOKEN_UPLOAD)
        .replace("__DRIVER__", core.DRIVER_UPLOAD)
        .replace("__MARKER__", STARTED_MARKER)
        .replace("__TOKEN__", repr(token))
    )


def render_exec_cell(plan: Plan) -> str:
    """The only cell this launcher ever executes: fixed text that runs the uploaded script."""
    return EXEC_CELL.replace("__SELF__", repr(str(plan.start_script))).replace(
        "__MARKER__", STARTED_MARKER
    )


def resume_folder(arm: str, stage: str = core.DEFAULT_STAGE) -> str:
    """Where a run directory holds the full-phase rows a later launch resumes from."""
    return f"full/gen/{core.CL_DIRNAME}/{arm}" if stage == core.CL_STAGE else f"full/gen/{arm}"


def build_resume_tar(
    previous: Path, arm: str, destination: Path, stage: str = core.DEFAULT_STAGE
) -> int:
    """tar.gz of an earlier run's full/gen generation files, for the driver's --resume."""
    files = core.CL_FILES if stage == core.CL_STAGE else core.GEN_FILES
    names = [f"{name}.jsonl" for name in files]
    relative = resume_folder(arm, stage)
    folder = previous / relative
    present = [name for name in names if (folder / name).is_file()]
    if not present:
        raise PreflightError(f"{folder} holds no generation files to resume from")
    with tarfile.open(destination, "w:gz") as archive:
        for name in present:
            archive.add(folder / name, arcname=f"{relative}/{name}")
    return len(present)


# --------------------------------------------------------------------------- turn-2 prompts

BUILD_HINT = "(python -m e2e.turn2_prompts build)"


def prompts_report(plan: Plan) -> tuple[list[str], dict[str, int]]:
    """(problems, counts) of the plan's prompts file: it exists, is the file the plan digested,
    keeps the contract (colab/cl_gen.py read_prompts), holds enough prompts for the equivalence
    check and passed PREREG_CL gate 2 (gate_problems)."""
    import cl_gen  # noqa: PLC0415 - only the turn-2 stage needs it

    path = plan.cl_prompts
    if path is None or not path.is_file():
        return [f"turn-2 prompts not found: {path} {BUILD_HINT}"], {}
    digest = core.sha256_file(path)
    if digest != plan.cl_prompts_sha256:
        return [f"{path} changed since the plan was made"], {}
    try:
        counts = cl_gen.summary(path)
    except cl_gen.PromptsError as error:
        return [f"turn-2 prompts break the contract: {error}"], {}
    if counts["unique"] < cl_gen.EQUIVALENCE_N:
        needed = f"the equivalence check needs {cl_gen.EQUIVALENCE_N}"
        return [f"{path}: {counts['unique']} unique prompts; {needed}"], counts
    return gate_problems(plan.arm, path, digest), counts


def gate_problems(arm: str, prompts: Path, digest: str) -> list[str]:
    """PREREG_CL sec. 8 gate 2 for exactly this prompts file: the builder's report beside it,
    gate_prompts_<arm>.json, must be this arm's, say pass true and name the file's sha256. A
    report without prompts_sha256 (written before the builder recorded it) is not a pass."""
    gate = prompts.parent / f"gate_prompts_{arm}.json"
    failed = f"gate 2 not passed for {arm}: {gate}"
    if not gate.is_file():
        return [f"{failed} does not exist {BUILD_HINT}"]
    try:
        report = json.loads(gate.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        return [f"{failed} is not valid JSON ({error}) {BUILD_HINT}"]
    if not isinstance(report, dict):
        return [f"{failed} is not a JSON object {BUILD_HINT}"]
    checks = {
        f"is for arm {report.get('arm')!r}": report.get("arm") == arm,
        f"pass={json.dumps(report.get('pass'))}": report.get("pass") is True,
        f"prompts_sha256={report.get('prompts_sha256')} is not {prompts.name}'s {digest}": (
            report.get("prompts_sha256") == digest
        ),
    }
    return [f"{failed} {what} {BUILD_HINT}" for what, ok in checks.items() if not ok]


def pack_prompts(plan: Plan, destination: Path) -> int:
    """gzip of the plan's prompts file (reproducible: no name, no time), for the upload; refuses
    a file that changed since the plan. Returns the packed size."""
    data = plan.cl_prompts.read_bytes() if plan.cl_prompts is not None else b""
    if hashlib.sha256(data).hexdigest() != plan.cl_prompts_sha256:
        raise PreflightError(f"{plan.cl_prompts} changed since the plan was made")
    with destination.open("wb") as raw:
        with gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as packed:
            packed.write(data)
    return destination.stat().st_size


# --------------------------------------------------------------------------- local helpers


def read_token(env: Mapping[str, str]) -> str | None:
    """The Hugging Face token: $HF_TOKEN, $HUGGING_FACE_HUB_TOKEN or ~/.cache/huggingface/token."""
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        if env.get(name, "").strip():
            return env[name].strip()
    path = Path.home() / ".cache" / "huggingface" / "token"
    return path.read_text(encoding="utf-8").strip() or None if path.is_file() else None


@contextlib.contextmanager
def private_file(name: str, content: str) -> Iterator[Path]:
    """A 0600 file in a fresh 0700 directory, removed when the block ends."""
    directory = Path(tempfile.mkdtemp(prefix="pmc_launch_"))
    path = directory / name
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
        yield path
    finally:
        shutil.rmtree(directory, ignore_errors=True)


def count_lines(path: Path) -> int:
    return path.read_bytes().count(b"\n") if path.is_file() else 0


def merge_snapshot(archive: Path, run_dir: Path, scratch: Path) -> list[str]:
    """Extract a results.tar.gz under run_dir. A generation file replaces the local one only when
    it holds at least as many lines (a pull never loses rows). Returns the files it kept."""
    shutil.rmtree(scratch, ignore_errors=True)
    scratch.mkdir(parents=True)
    core.extract_tar(archive, scratch)
    kept = []
    for path in sorted(scratch.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(scratch)
        target = run_dir / relative
        if path.suffix == ".jsonl" and count_lines(path) < count_lines(target):
            kept.append(str(relative))
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        os.replace(path, target)
    shutil.rmtree(scratch, ignore_errors=True)
    return kept


def validate_in_subprocess(
    arm: str,
    run_dir: Path,
    phase: str,
    limit: int | None,
    device: str,
    stage: str = core.DEFAULT_STAGE,
    prompts: Path | None = None,
) -> dict[str, Any]:
    """colab/validate_gen.py in its own interpreter (it loads SHARP's `src`)."""
    command = [
        sys.executable, str(COLAB_DIR / "validate_gen.py"),
        "--arm", arm, "--run-dir", str(run_dir), "--phase", phase, "--expect-device", device,
    ]  # fmt: skip
    if limit is not None:
        command += ["--limit", str(limit)]
    if stage == core.CL_STAGE:
        command += ["--stage", stage, "--prompts", str(prompts)]
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise ValidationFailed((done.stderr or done.stdout).strip()[-1500:])
    return json.loads(done.stdout.strip().splitlines()[-1])
