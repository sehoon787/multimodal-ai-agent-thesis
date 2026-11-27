#!/usr/bin/env python3
"""Colab-side driver of the agent-generation stage of the PMC x SHARP end-to-end 2x2.

Runs ON the Colab VM, one process per VM session, started detached by colab/launcher.py, which
uploads this file and pmc_driver_core.py (the shared contract, layout, files and manifest code)
side by side. With --local it runs on any machine against a scratch "content root", which is how
the package is validated before a GPU is paid for (colab-gpu.md rule 2).

  unpack the bundle (rm -rf first) -> pinned pip -> import preflight -> weights -> equivalence on the
  device (STOP unless every output is byte-identical) -> smoke stages (--limit items per set) ->
  wait for the launcher's GO file -> full stages -> final status line -> grace -> runtime.unassign()

Every stage is `python -m e2e.agent <command> --arm <arm>` from the unpacked experiment root, so
prompts, parsing, gate and rows are the local runner's; only SHARP_SLU_DEVICE differs.

--stage cl (turn 2 of the closed-loop experiment, PREREG_CL) keeps every step above and swaps the
generation: the uploaded prompts (gzip, checked against the launcher's sha256) are unpacked to
RESULTS_DIR/cl/, the equivalence is `colab/cl_gen.py equivalence` on 10 turn-2 prompts, and each
phase runs `cl_gen.py t2` then `cl_gen.py t2r` into <phase>/gen/cl/<arm>/{T2,T2R}.jsonl
(--limit counts prompts there).

Everything the launcher reads is under OUT = <content root>/pmc_out/<arm>:
  status.json        heartbeat and progress, rewritten atomically every HEARTBEAT_S
  progress.log       driver lines plus every line the stages print, UTC-stamped
  environment.json   versions, GPU, bundle digests (never a token)
  equivalence_<arm>_<device>.json
  smoke/gen/<arm>/*.jsonl, full/gen/<arm>/*.jsonl   generation, gate and escalation files
  results.tar.gz     snapshot of all of the above, replaced atomically every RESULT_SYNC_S

Secrets: the HF token arrives as a file the launcher uploads (<content root>/pmc_hf_token); it is
moved into this process's environment and deleted at once. It is never written to OUT, the log or
the environment record.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
import traceback
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any

import pmc_driver_core as core  # core.__file__: the unpack checks the copy that is running
from pmc_driver_core import (
    BUNDLE_UPLOAD,
    CL_DIRNAME,
    CL_FILES,
    CL_GEN_REL,
    CL_SMOKE_LIMIT,
    CL_STAGE,
    CORE_REL,
    DEFAULT_MAX_MINUTES,
    DEFAULT_STAGE,
    DRIVER_REL,
    GEN_FILES,
    GO_TIMEOUT_MIN,
    NBEST_R_REL,
    OK_STATUSES,
    PHASES,
    RESULT_SYNC_S,
    SMOKE_LIMIT,
    STAGES,
    STALL_MIN,
    GoTimeout,
    Layout,
    Log,
    OutOfTime,
    Stalled,
    Status,
    StepFailure,
    Syncer,
    consume_token_file,
    count_rows,
    extract_tar,
    localize_results,
    sha256_file,
    unpack_bundle,
    utc_stamp,
    write_text_atomic,
)

# --------------------------------------------------------------------------- run constants
# The shared contract (file names, layout, statuses) is in pmc_driver_core.py; these belong to the
# steps below, and tests patch them (a heartbeat of 15 s is too slow for a test).

PINNED_PACKAGES = {"transformers": "5.14.1", "huggingface_hub": "1.26.0"}
ACCELERATE_MIN = (1, 1, 0)  # transformers 5.14.1 metadata: accelerate>=1.1.0 for a device_map
WEIGHT_IGNORE_PATTERNS = ["original/*", "*.pth", "*.gguf", "*.onnx", "*.h5", "*.msgpack"]
DOWNLOAD_ATTEMPTS = 6  # cli_launch.py snapshot_download loop
DOWNLOAD_RETRY_S = 20
GATED_MARKERS = ("GatedRepoError", "401", "403")

HEARTBEAT_S = 15
HEARTBEAT_LOG_S = 60
PIP_TIMEOUT_S = 30 * 60
EQUIVALENCE_TIMEOUT_S = 30 * 60
PREFLIGHT_TIMEOUT_S = 10 * 60
UNASSIGN_TIMEOUT_S = 120
MAX_LOG_LINE = 2000
KILL_GRACE_S = 5


PREFLIGHT_CODE = """
import json
import torch, transformers, yaml
import accelerate
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: F401
facts = {
    "torch": torch.__version__,
    "torch_cuda": torch.version.cuda,
    "cuda_available": torch.cuda.is_available(),
    "mps_available": torch.backends.mps.is_available(),
}
if facts["cuda_available"]:
    props = torch.cuda.get_device_properties(0)
    facts.update(
        gpu_name=props.name,
        gpu_total_gb=round(props.total_memory / 2**30, 2),
        compute_capability=f"{props.major}.{props.minor}",
        cudnn=torch.backends.cudnn.version(),
    )
print("PREFLIGHT_JSON " + json.dumps(facts))
"""
BACKBONES_CODE = (
    "import json; from e2e import config; print('BACKBONES_JSON ' + json.dumps(config.BACKBONES))"
)
DOWNLOAD_CODE = """
import sys
from huggingface_hub import snapshot_download
print("WEIGHTS_PATH " + snapshot_download(sys.argv[1], ignore_patterns=sys.argv[2:]))
"""
# --local: the Mac's cache holds only the files from_pretrained needed, which snapshot_download
# (even offline) judges incomplete, so only the presence of the model's config is checked here.
CACHE_CHECK_CODE = """
import sys
from huggingface_hub import try_to_load_from_cache
path = try_to_load_from_cache(sys.argv[1], "config.json")
if not isinstance(path, str):
    sys.exit("not in the local HF cache: " + sys.argv[1])
print("WEIGHTS_PATH " + path)
"""
# colabtools' runtime.unassign() POSTs to http://$TBE_RUNTIME_ADDR/unassign and then asks the notebook
# frontend to disconnect. The first step is what frees the VM; the second cannot work in a child
# process (no kernel), and its failure is not a failure of the unassign.
UNASSIGN_CODE = """
import httplib2
from google.colab import errors, runtime
try:
    runtime.unassign()
    print("UNASSIGN_REQUESTED")
except errors.RuntimeManagementError as error:
    raise SystemExit("refused: " + str(error))
except (OSError, httplib2.HttpLib2Error) as error:
    raise SystemExit("could not reach the runtime service: " + type(error).__name__)
except Exception as error:
    print("UNASSIGN_REQUESTED (frontend call failed: " + type(error).__name__ + ")")
"""


# --------------------------------------------------------------------------- options, layout


def positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"{text} is not a positive integer")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="driver.py", description=__doc__.split("\n")[0])
    add = parser.add_argument
    add("--arm", required=True, help="a key of e2e.config.BACKBONES (checked after the unpack)")
    add("--run-id", default=None, help="echoed in status.json so the launcher ignores stale files")
    add("--run", choices=("smoke", "both"), default="both", help="stop after the smoke phase?")
    add(
        "--limit",
        type=positive_int,
        default=None,
        help=f"smoke phase: items per set (default {SMOKE_LIMIT}); prompts with --stage cl "
        f"(default {CL_SMOKE_LIMIT})",
    )
    add("--full-limit", type=positive_int, default=None, help="rehearsals only: items per set")
    add("--device", choices=("cuda", "mps", "cpu"), default="cuda")
    add("--content-root", type=Path, default=None, help="default /content; required with --local")
    add("--bundle", type=Path, default=None, help=f"default <content root>/{BUNDLE_UPLOAD}")
    add("--hf-home", type=Path, default=None, help="default <content root>/hf_home")
    add("--resume", type=Path, default=None, help="tar.gz of earlier full/gen files to restore")
    add(
        "--local", action="store_true", help="validation off Colab: --no-pip --no-unassign, offline"
    )
    add("--no-pip", action="store_true")
    add("--no-unassign", action="store_true")
    add("--auto-go", action="store_true", help="do not wait for the GO file after the smoke phase")
    add("--grace-s", type=float, default=0.0, help="wait this long after the final status")
    add("--max-minutes", type=float, default=DEFAULT_MAX_MINUTES)
    add("--stall-min", type=float, default=STALL_MIN)
    add("--go-timeout-min", type=float, default=GO_TIMEOUT_MIN)
    add("--sync-s", type=float, default=RESULT_SYNC_S)
    add("--stage", choices=STAGES, default=DEFAULT_STAGE, help="cl: turn 2 (T2, T2R) instead")
    add("--cl-prompts", type=Path, default=None, help="--stage cl: the uploaded prompts (.gz)")
    add("--cl-prompts-sha256", default=None, help="--stage cl: sha256 of the uncompressed file")
    return parser


@dataclass(frozen=True)
class Options:
    arm: str
    run_id: str
    run: str
    limit: int
    full_limit: int | None
    device: str
    content_root: Path
    bundle: Path
    hf_home: Path
    resume: Path | None
    local: bool
    no_pip: bool
    no_unassign: bool
    auto_go: bool
    grace_s: float
    max_minutes: float
    stall_s: float
    go_timeout_s: float
    sync_s: float
    stage: str = DEFAULT_STAGE
    cl_prompts: Path | None = None
    cl_prompts_sha256: str | None = None


def parse_options(argv: Sequence[str] | None = None) -> Options:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.local and args.content_root is None:
        parser.error("--local needs --content-root (it never touches /content)")
    if not re.fullmatch(r"[a-z0-9_]+", args.arm):
        parser.error(f"--arm {args.arm!r} is not an arm key")
    cl = args.stage == CL_STAGE
    if cl and not (args.cl_prompts and re.fullmatch(r"[0-9a-f]{64}", args.cl_prompts_sha256 or "")):
        parser.error("--stage cl needs --cl-prompts and --cl-prompts-sha256 (64 hex digits)")
    content_root = args.content_root or Path("/content")
    return Options(
        arm=args.arm,
        run_id=args.run_id or uuid.uuid4().hex[:12],
        run=args.run,
        limit=args.limit or (CL_SMOKE_LIMIT if cl else SMOKE_LIMIT),
        full_limit=args.full_limit,
        device=args.device,
        content_root=content_root,
        bundle=args.bundle or content_root / BUNDLE_UPLOAD,
        hf_home=args.hf_home or content_root / "hf_home",
        resume=args.resume,
        local=args.local,
        no_pip=args.no_pip or args.local,
        no_unassign=args.no_unassign or args.local,
        auto_go=args.auto_go,
        grace_s=0.0 if args.local else args.grace_s,
        max_minutes=args.max_minutes,
        stall_s=args.stall_min * 60,
        go_timeout_s=args.go_timeout_min * 60,
        sync_s=args.sync_s,
        stage=args.stage,
        cl_prompts=args.cl_prompts,
        cl_prompts_sha256=args.cl_prompts_sha256,
    )


@dataclass
class Context:
    opts: Options
    layout: Layout
    log: Log
    status: Status
    deadline: float
    last_heartbeat_log: float = 0.0

    def heartbeat(self, label: str) -> None:
        rows = count_rows(self.layout)
        self.status.set(stage=label, rows=rows, rows_total=sum(rows.values()))
        now = time.monotonic()
        if now - self.last_heartbeat_log >= HEARTBEAT_LOG_S:
            self.last_heartbeat_log = now
            self.log(f"[driver] heartbeat {label}: generation rows {rows}")


# --------------------------------------------------------------------------- environment


def installed_version(package: str) -> str | None:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def version_tuple(version: str | None) -> tuple[int, ...]:
    numbers = re.findall(r"\d+", (version or "").split("+")[0])
    return tuple(int(n) for n in numbers[:3])


def stage_env(ctx: Context, phase: str | None) -> dict[str, str]:
    """Environment of every `python -m e2e.agent` and helper subprocess. Paths of e2e.config come
    from here; nothing but the device differs from a local run."""
    layout = ctx.layout
    env = {
        **os.environ,
        "SHARP_SLU_DEVICE": ctx.opts.device,
        "HF_HOME": str(ctx.opts.hf_home),
        "HF_DEACTIVATE_ASYNC_LOAD": "1",
        "HF_HUB_DISABLE_PROGRESS_BARS": "1",
        "TQDM_DISABLE": "1",
        "PYTHONUNBUFFERED": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "SHARP_ROOT": str(layout.sharp_root),
        "RESULTS_DIR": str(layout.results_dir),
        "NBEST_R_DIR": str(layout.bundle_dir / NBEST_R_REL),
        "GEN_DIR": str(layout.gen_dir(phase or PHASES[0])),
    }
    if ctx.opts.local:
        env["HF_HUB_OFFLINE"] = "1"
    return env


def environment_record(ctx: Context, header: Mapping[str, str], facts: Mapping[str, Any]) -> dict:
    """environment.json. Only whitelisted facts; the process environment is never dumped. `env`
    is what the stages run under (stage_env), not this process's own environment."""
    packages = ("torch", "transformers", "huggingface_hub", "tokenizers", "safetensors")
    applied = stage_env(ctx, None)
    record = {
        "arm": ctx.opts.arm,
        "run_id": ctx.opts.run_id,
        "device": ctx.opts.device,
        "started_utc": utc_stamp(ctx.status.snapshot()["started_ts"]),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {
            name: installed_version(name) for name in (*packages, "accelerate", "numpy", "PyYAML")
        },
        "pinned": PINNED_PACKAGES,
        "preflight": dict(facts),
        "bundle_sha256": sha256_file(ctx.opts.bundle) if ctx.opts.bundle.is_file() else None,
        "bundle_manifest": dict(header),
        "driver_sha256": sha256_file(Path(__file__).resolve()),
        "core_sha256": sha256_file(Path(core.__file__).resolve()),
        "hf_token": "set" if os.environ.get("HF_TOKEN") else "unset",
        "tbe_runtime_addr": "set" if os.environ.get("TBE_RUNTIME_ADDR") else "unset",
        "env": {
            key: applied[key] for key in ("SHARP_SLU_DEVICE", "HF_HOME", "HF_DEACTIVATE_ASYNC_LOAD")
        },
    }
    if ctx.opts.stage == CL_STAGE:  # the default stage's record stays exactly as it was
        return {**record, "stage": CL_STAGE, "cl_prompts_sha256": ctx.opts.cl_prompts_sha256}
    return record


# --------------------------------------------------------------------------- subprocesses


def kill_group(proc: subprocess.Popen) -> None:
    """SIGTERM, then SIGKILL, the whole process group of a child started with start_new_session."""
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            return
        try:
            proc.wait(timeout=KILL_GRACE_S)
            return
        except subprocess.TimeoutExpired:
            continue


def run_monitored(
    ctx: Context,
    label: str,
    command: Sequence[str],
    *,
    env: Mapping[str, str],
    cwd: Path,
    progress: Callable[[], int] = lambda: 0,
    timeout_s: float | None = None,
    capture: list[str] | None = None,
) -> int:
    """Run `command`, pump its output into progress.log, heartbeat every HEARTBEAT_S and kill its
    process group on a stall (no output and no change of `progress()` for stall_s), on `timeout_s`
    or on the run's deadline. Returns the exit code."""
    proc = subprocess.Popen(
        list(command),
        cwd=cwd,
        env=dict(env),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    lines_seen = [0]

    def pump() -> None:
        for raw in iter(proc.stdout.readline, b""):
            line = raw.decode("utf-8", "replace").rstrip()
            lines_seen[0] += 1
            if capture is not None:
                capture.append(line)
            ctx.log(f"{label}| {line[:MAX_LOG_LINE]}")

    thread = threading.Thread(target=pump, daemon=True)
    thread.start()
    started = last_change = time.monotonic()
    seen = (progress(), 0)
    try:
        while True:
            try:
                return_code: int | None = proc.wait(timeout=HEARTBEAT_S)
            except subprocess.TimeoutExpired:
                return_code = None
            now = time.monotonic()
            current = (progress(), lines_seen[0])
            if current != seen:
                seen, last_change = current, now
                ctx.status.touch_progress()
            ctx.heartbeat(label)
            if return_code is not None:
                return return_code
            if now - last_change > ctx.opts.stall_s:
                raise Stalled(
                    f"{label}: no output and no new row for {ctx.opts.stall_s / 60:.0f} min"
                )
            if timeout_s is not None and now - started > timeout_s:
                raise StepFailure(f"{label}: exceeded {timeout_s:.0f} s")
            if time.time() > ctx.deadline:
                raise OutOfTime(
                    f"{label}: the run's {ctx.opts.max_minutes:.0f} min budget is spent"
                )
    finally:
        if proc.poll() is None:
            kill_group(proc)
        thread.join(timeout=KILL_GRACE_S)


def tagged_line(lines: Sequence[str], tag: str) -> dict[str, Any]:
    """The JSON after `tag ` on the last output line that carries it."""
    for line in reversed(lines):
        if line.startswith(tag + " "):
            return json.loads(line[len(tag) + 1 :])
    raise StepFailure(f"no {tag} line in the helper's output")


def run_helper(ctx: Context, label: str, code: str, *args: str, timeout_s: float) -> list[str]:
    """`python -c code args` in the experiment root; returns its output lines."""
    lines: list[str] = []
    return_code = run_monitored(
        ctx,
        label,
        [sys.executable, "-c", code, *args],
        env=stage_env(ctx, None),
        cwd=ctx.layout.exp_root,
        timeout_s=timeout_s,
        capture=lines,
    )
    if return_code != 0:
        raise StepFailure(f"{label} failed (exit {return_code}); see progress.log")
    return lines


# --------------------------------------------------------------------------- steps


def ensure_packages(ctx: Context) -> None:
    """pip install exactly the pinned transformers and huggingface_hub (Colab's CUDA torch stays),
    and accelerate only when it is missing or older than transformers' documented minimum."""
    ctx.status.set(state="pip", message="pinned packages")
    pins = [f"{name}=={version}" for name, version in PINNED_PACKAGES.items()]
    if any(installed_version(name) != version for name, version in PINNED_PACKAGES.items()):
        ctx.log(f"[driver] pip install {' '.join(pins)}")
        pip = [sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", *pins]
        _pip(ctx, pip)
    wrong = {
        name: installed_version(name)
        for name, version in PINNED_PACKAGES.items()
        if installed_version(name) != version
    }
    if wrong:
        raise StepFailure(f"pinned packages not installed: {wrong}")
    if version_tuple(installed_version("accelerate")) < ACCELERATE_MIN:
        ctx.log("[driver] pip install accelerate (missing or older than 1.1.0)")
        spec = "accelerate>=" + ".".join(map(str, ACCELERATE_MIN))
        _pip(
            ctx, [sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", spec]
        )


def _pip(ctx: Context, command: Sequence[str]) -> None:
    return_code = run_monitored(
        ctx,
        "pip",
        command,
        env=stage_env(ctx, None),
        cwd=ctx.layout.content,
        timeout_s=PIP_TIMEOUT_S,
    )
    if return_code != 0:
        raise StepFailure(f"pip failed (exit {return_code})")
    importlib.invalidate_caches()  # importlib.metadata must see what pip just installed


def preflight(ctx: Context) -> dict[str, Any]:
    """Import everything the stages import, on this interpreter, before any weight is fetched."""
    ctx.status.set(state="preflight", message="imports and device")
    lines = run_helper(ctx, "preflight", PREFLIGHT_CODE, timeout_s=PREFLIGHT_TIMEOUT_S)
    facts = tagged_line(lines, "PREFLIGHT_JSON")
    ctx.log(f"[driver] preflight {json.dumps(facts)}")
    if ctx.opts.device == "cuda" and not facts["cuda_available"]:
        raise StepFailure("device cuda requested but torch.cuda.is_available() is False")
    if ctx.opts.device == "mps" and not facts["mps_available"]:
        raise StepFailure("device mps requested but torch.backends.mps.is_available() is False")
    return facts


def resolve_model(ctx: Context) -> str:
    lines = run_helper(ctx, "backbones", BACKBONES_CODE, timeout_s=PREFLIGHT_TIMEOUT_S)
    backbones = tagged_line(lines, "BACKBONES_JSON")
    if ctx.opts.arm not in backbones:
        raise StepFailure(
            f"unknown arm {ctx.opts.arm!r}; e2e.config.BACKBONES has {sorted(backbones)}"
        )
    return backbones[ctx.opts.arm]


def hf_bytes(hf_home: Path) -> int:
    if not hf_home.is_dir():
        return 0
    return sum(path.stat().st_size for path in hf_home.rglob("*") if path.is_file())


def download_weights(ctx: Context, model_id: str) -> None:
    """Fetch the weights now (CPU and network only), retrying like cli_launch.py. A gated or
    unauthorised repo fails at once; --local only checks that the cache holds the model."""
    ctx.status.set(state="weights", message=model_id)
    attempts = 1 if ctx.opts.local else DOWNLOAD_ATTEMPTS
    code = CACHE_CHECK_CODE if ctx.opts.local else DOWNLOAD_CODE
    for attempt in range(1, attempts + 1):
        lines: list[str] = []
        return_code = run_monitored(
            ctx,
            "weights",
            [sys.executable, "-c", code, model_id, *WEIGHT_IGNORE_PATTERNS],
            env=stage_env(ctx, None),
            cwd=ctx.layout.exp_root,
            progress=lambda: hf_bytes(ctx.opts.hf_home),
            capture=lines,
        )
        if return_code == 0:
            return
        if any(marker in line for line in lines for marker in GATED_MARKERS):
            raise StepFailure(f"{model_id}: the HF token is missing or has no access (gated repo)")
        ctx.log(f"[driver] weights attempt {attempt}/{attempts} failed (exit {return_code})")
        if attempt < attempts:
            time.sleep(DOWNLOAD_RETRY_S)
    raise StepFailure(f"no weights for {model_id} after {attempts} attempt(s)")


def run_agent(ctx: Context, label: str, args: Sequence[str], phase: str | None) -> int:
    command = [sys.executable, "-m", "e2e.agent", *args, "--arm", ctx.opts.arm]
    return run_monitored(
        ctx,
        label,
        command,
        env=stage_env(ctx, phase),
        cwd=ctx.layout.exp_root,
        progress=lambda: sum(count_rows(ctx.layout).values()),
        timeout_s=EQUIVALENCE_TIMEOUT_S if args[0] == "equivalence" else None,
    )


def equivalence_passed(path: Path, opts: Options) -> bool:
    if not path.is_file():
        return False
    report = json.loads(path.read_text(encoding="utf-8"))
    return bool(report.get("pass")) and (report.get("arm"), report.get("device")) == (
        opts.arm,
        opts.device,
    )


def check_equivalence(ctx: Context) -> None:
    """LocalRunner vs sharp_bridge.generate on this device; STOP unless every output matches."""
    layout = ctx.layout
    if equivalence_passed(layout.equivalence_json, ctx.opts):
        ctx.log(
            f"[driver] equivalence already passed on this runtime: {layout.equivalence_json.name}"
        )
        return
    ctx.status.set(state="equivalence", stage="equivalence", message="local runner vs generate")
    produced = layout.results_dir / "gate_generation_equivalence.json"
    produced.unlink(missing_ok=True)
    return_code = run_agent(ctx, "equivalence", ["equivalence"], None)
    if not produced.is_file():
        raise StepFailure(f"EQUIVALENCE FAIL: no report was written (exit {return_code})")
    shutil.copyfile(produced, layout.equivalence_json)
    report = json.loads(produced.read_text(encoding="utf-8"))
    ctx.log(
        f"[driver] equivalence {report['n_equal']}/{report['n']} byte-identical on {report['device']}"
    )
    if return_code != 0 or not report["pass"] or report["device"] != ctx.opts.device:
        raise StepFailure(
            f"EQUIVALENCE FAIL: {report['n_equal']}/{report['n']} identical on {report['device']} "
            f"(exit {return_code}); first mismatch in {layout.equivalence_json.name}"
        )


def stage_plan(limit: int | None) -> list[tuple[str, list[str]]]:
    """The agent commands of one phase, in dependency order (PREREG: gen-A R and N, the text
    oracle, both gates, then B on the escalation prompts)."""
    cap = ["--limit", str(limit)] if limit else []
    return [
        ("gen-A R", ["gen-A", "--set", "R", *cap]),
        ("gen-A N", ["gen-A", "--set", "N", *cap]),
        ("gen-textoracle", ["gen-textoracle", *cap]),
        ("gate R", ["gate", "--set", "R"]),
        ("gate N", ["gate", "--set", "N"]),
        ("gen-B R", ["gen-B", "--set", "R"]),
        ("gen-B N", ["gen-B", "--set", "N"]),
    ]


def restore_resume(ctx: Context) -> int:
    """Unpack earlier full/gen rows (launcher --resume-from) so the full phase skips them."""
    tar_path = ctx.opts.resume
    if tar_path is None or not tar_path.is_file():
        return 0
    allowed = re.compile(rf"^full/gen/{ctx.opts.arm}/({'|'.join(GEN_FILES)})\.jsonl$")
    if ctx.opts.stage == CL_STAGE:
        allowed = re.compile(
            rf"^full/gen/{CL_DIRNAME}/{ctx.opts.arm}/({'|'.join(CL_FILES)})\.jsonl$"
        )
    with tarfile.open(tar_path, "r:gz") as archive:
        bad = [name for name in archive.getnames() if not allowed.match(name)]
    if bad:
        raise StepFailure(f"resume archive holds files that are not generation rows: {bad[:3]}")
    names = extract_tar(tar_path, ctx.layout.out)
    ctx.log(f"[driver] resumed {len(names)} generation file(s) from {tar_path.name}")
    return len(names)


def run_phase(ctx: Context, phase: str, limit: int | None) -> None:
    ctx.log(f"[driver] phase {phase}: limit={limit or 'all'}")
    for label, args in stage_plan(limit):
        name = f"{phase}/{label}"
        ctx.status.set(state="stage", stage=name, message=f"python -m e2e.agent {args[0]}")
        ctx.status.touch_progress()
        return_code = run_agent(ctx, name, args, phase)
        if return_code != 0:
            raise StepFailure(f"{name} failed (exit {return_code}); see progress.log")
        ctx.log(f"[driver] {name} done; generation rows {count_rows(ctx.layout)}")


# --------------------------------------------------------------------------- turn 2 (--stage cl)


def prepare_cl_prompts(ctx: Context) -> int:
    """Unpack the uploaded prompts to RESULTS_DIR/cl/ after checking them against the launcher's
    sha256, so the stages read exactly the rows the Mac checked. Returns the number of rows."""
    opts, layout = ctx.opts, ctx.layout
    if opts.cl_prompts is None or not opts.cl_prompts.is_file():
        raise StepFailure(f"turn-2 prompts not found: {opts.cl_prompts}")
    data = opts.cl_prompts.read_bytes()
    if opts.cl_prompts.suffix == ".gz":
        data = gzip.decompress(data)
    digest = hashlib.sha256(data).hexdigest()
    if digest != opts.cl_prompts_sha256:
        raise StepFailure(
            f"turn-2 prompts differ from the launcher's: sha256 {digest[:12]}..., expected "
            f"{opts.cl_prompts_sha256[:12]}..."
        )
    layout.cl_prompts.parent.mkdir(parents=True, exist_ok=True)
    partial = layout.cl_prompts.with_name(layout.cl_prompts.name + ".tmp")
    partial.write_bytes(data)  # bytes: the file the stages read has exactly that sha256
    os.replace(partial, layout.cl_prompts)
    rows = data.count(b"\n")
    ctx.log(f"[driver] turn-2 prompts ready: {rows} rows, sha256 {digest[:12]}...")
    return rows


def run_cl_gen(ctx: Context, label: str, args: Sequence[str], phase: str | None) -> int:
    """`python colab/cl_gen.py <args>` from the unpacked bundle: run_agent's turn-2 counterpart."""
    layout = ctx.layout
    command = [
        sys.executable, str(layout.bundle_dir / CL_GEN_REL), *args,
        "--arm", ctx.opts.arm, "--prompts", str(layout.cl_prompts),
    ]  # fmt: skip
    return run_monitored(
        ctx,
        label,
        command,
        env=stage_env(ctx, phase),
        cwd=layout.exp_root,
        progress=lambda: sum(count_rows(layout).values()),
        timeout_s=EQUIVALENCE_TIMEOUT_S if args[0] == "equivalence" else None,
    )


def check_cl_equivalence(ctx: Context) -> None:
    """PREREG_CL gate 3: the local runner vs vab_colab_batch.generate on 10 turn-2 prompts on this
    device; STOP unless every output is byte-identical."""
    layout = ctx.layout
    if equivalence_passed(layout.equivalence_json, ctx.opts):
        ctx.log(f"[driver] turn-2 equivalence already passed: {layout.equivalence_json.name}")
        return
    ctx.status.set(state="equivalence", stage="equivalence", message="turn 2: runner vs generate")
    layout.equivalence_json.unlink(missing_ok=True)
    args = ["equivalence", "--out", str(layout.equivalence_json)]
    return_code = run_cl_gen(ctx, "equivalence", args, None)
    if not layout.equivalence_json.is_file():
        raise StepFailure(f"EQUIVALENCE FAIL: no report was written (exit {return_code})")
    report = json.loads(layout.equivalence_json.read_text(encoding="utf-8"))
    ctx.log(
        f"[driver] turn-2 equivalence {report['n_equal']}/{report['n']} byte-identical on "
        f"{report['device']}"
    )
    if return_code != 0 or not report["pass"] or report["device"] != ctx.opts.device:
        raise StepFailure(
            f"EQUIVALENCE FAIL: {report['n_equal']}/{report['n']} identical on {report['device']} "
            f"(exit {return_code}); first mismatch in {layout.equivalence_json.name}"
        )


def cl_stage_plan(out_dir: Path, limit: int | None) -> list[tuple[str, list[str]]]:
    """The turn-2 commands of one phase: every unique prompt, then the re-queries of the
    eligible prompts whose T2 output is INVALID (PREREG_CL sec. 4)."""
    cap = ["--limit", str(limit)] if limit else []
    return [
        ("T2", ["t2", "--out-dir", str(out_dir), *cap]),
        ("T2R", ["t2r", "--out-dir", str(out_dir), *cap]),
    ]


def run_cl_phase(ctx: Context, phase: str, limit: int | None) -> None:
    ctx.log(f"[driver] phase {phase} (turn 2): limit={limit or 'all'} prompts")
    for label, args in cl_stage_plan(ctx.layout.cl_dir(phase), limit):
        name = f"{phase}/{label}"
        ctx.status.set(state="stage", stage=name, message=f"cl_gen.py {args[0]}")
        ctx.status.touch_progress()
        return_code = run_cl_gen(ctx, name, args, phase)
        if return_code != 0:
            raise StepFailure(f"{name} failed (exit {return_code}); see progress.log")
        ctx.log(f"[driver] {name} done; turn-2 rows {count_rows(ctx.layout)}")


def execute_cl(ctx: Context, syncer: Syncer) -> tuple[str, str]:
    """The turn-2 steps after the weights: equivalence, smoke, GO, resume, full."""
    opts = ctx.opts
    check_cl_equivalence(ctx)
    run_cl_phase(ctx, "smoke", opts.limit)
    if opts.run == "smoke":
        return "SMOKE_ONLY_DONE", f"smoke phase finished ({opts.limit} turn-2 prompts)"
    syncer.now()
    wait_for_go(ctx)
    restore_resume(ctx)
    run_cl_phase(ctx, "full", opts.full_limit)
    return "ALL_DONE", "all stages finished"


# --------------------------------------------------------------------------- sync, finish


def wait_for_go(ctx: Context) -> None:
    """After the smoke phase: wait for the launcher's GO file (it validates the smoke rows on the
    Mac first). No GO within go_timeout_s means nobody is watching: stop."""
    if ctx.opts.auto_go:
        return
    ctx.status.set(state="awaiting_go", stage="smoke done", message="waiting for the GO file")
    ctx.log(
        f"[driver] smoke phase done; waiting for {ctx.layout.go_file.name} "
        f"(at most {ctx.opts.go_timeout_s / 60:.0f} min)"
    )
    give_up = time.monotonic() + ctx.opts.go_timeout_s
    while not ctx.layout.go_file.exists():
        if time.monotonic() > give_up:
            raise GoTimeout("no GO file from the launcher: smoke output was never accepted")
        time.sleep(2)
        ctx.status.set()
    ctx.layout.go_file.unlink(missing_ok=True)
    ctx.log("[driver] GO received")


def unassign_runtime(timeout_s: float = UNASSIGN_TIMEOUT_S) -> str:
    """`from google.colab import runtime; runtime.unassign()` in a child, so that a call that
    blocks without a notebook frontend cannot hang the driver. Never raises."""
    try:
        done = subprocess.run(
            [sys.executable, "-c", UNASSIGN_CODE],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError) as error:
        return f"unassign did not complete: {type(error).__name__}"
    if done.returncode == 0:
        return (
            f"runtime.unassign() called: {(done.stdout.strip().splitlines() or ['no output'])[-1]}"
        )
    tail = (done.stderr.strip().splitlines() or ["no output"])[-1]
    return f"runtime.unassign() failed: {tail[:200]}"


def linger(ctx: Context, seconds: float) -> None:
    """Keep heartbeating while the launcher pulls the final results (it normally stops the VM)."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        time.sleep(min(HEARTBEAT_S, max(0.0, end - time.monotonic())))
        ctx.status.set()


def finish(ctx: Context, syncer: Syncer | None, status: str, reason: str) -> None:
    """Final status line, last snapshot, grace period, unassign."""
    if syncer is not None:
        syncer.stop()
        syncer.now()
    ctx.log(f"FINAL {status} {reason}")
    rows = count_rows(ctx.layout)
    ctx.status.set(
        state="final",
        rows=rows,
        rows_total=sum(rows.values()),
        final={"status": status, "reason": reason, "ts": time.time()},
    )
    (ctx.layout.out / "DRIVER_DONE").write_text(f"{status}\n", encoding="utf-8")
    linger(ctx, 0.0 if status == "ABORTED" else ctx.opts.grace_s)
    if ctx.opts.no_unassign:
        ctx.log("[driver] not unassigning (--local / --no-unassign)")
    else:
        ctx.log(f"[driver] {unassign_runtime()}")


# --------------------------------------------------------------------------- main


def claim_pid_file(path: Path) -> None:
    """One driver per VM: refuse to start while another driver's pid is alive."""
    if path.is_file():
        try:
            other = int(path.read_text().strip())
            os.kill(other, 0)
        except (ValueError, ProcessLookupError, PermissionError):
            pass
        else:
            if other != os.getpid():
                raise StepFailure(f"another driver is running (pid {other})")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{os.getpid()}\n")


def execute(ctx: Context, syncer: Syncer) -> tuple[str, str]:
    """All steps; returns the final (status, reason)."""
    opts, layout = ctx.opts, ctx.layout
    claim_pid_file(layout.pid_file)
    ctx.status.set(state="unpack", message="bundle")
    running = {DRIVER_REL: Path(__file__), CORE_REL: Path(core.__file__)}
    header = unpack_bundle(opts.bundle, layout, running)
    ctx.log(f"[driver] bundle {opts.bundle.name} unpacked; manifest {dict(header)}")
    n_items = localize_results(layout)
    ctx.log(f"[driver] manifests ready under {layout.results_dir} (N items: {n_items})")
    if opts.stage == CL_STAGE:
        prepare_cl_prompts(ctx)
    has_token = False if opts.local else consume_token_file(layout.token_file)
    ctx.log(f"[driver] HF token {'received' if has_token else 'not provided'}")
    model_id = resolve_model(ctx)
    if not opts.no_pip:
        ensure_packages(ctx)
    facts = preflight(ctx)
    write_text_atomic(
        layout.env_record, json.dumps(environment_record(ctx, header, facts), indent=2) + "\n"
    )
    syncer.now()
    download_weights(ctx, model_id)
    if opts.stage == CL_STAGE:
        return execute_cl(ctx, syncer)
    check_equivalence(ctx)
    run_phase(ctx, "smoke", opts.limit)
    if opts.run == "smoke":
        return "SMOKE_ONLY_DONE", f"smoke phase finished ({opts.limit} items per set)"
    syncer.now()
    wait_for_go(ctx)
    restore_resume(ctx)
    run_phase(ctx, "full", opts.full_limit)
    return "ALL_DONE", "all stages finished"


def main(argv: Sequence[str] | None = None) -> int:
    opts = parse_options(argv)
    layout = Layout(opts.content_root, opts.arm, opts.device, opts.stage)
    log = Log(layout.log_path)
    status = Status(layout.status_path, opts.run_id, opts.arm)
    ctx = Context(opts, layout, log, status, time.time() + opts.max_minutes * 60)
    syncer = Syncer(layout, log, opts.sync_s)
    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGTERM, lambda *_: sys.exit("terminated"))
    log(
        f"[driver] start arm={opts.arm} device={opts.device} run={opts.run} run_id={opts.run_id} "
        f"local={opts.local} pid={os.getpid()}"
    )
    final = ("FAILED", "driver crashed")
    try:
        syncer.start()
        final = execute(ctx, syncer)
    except StepFailure as error:
        final = (error.status, str(error))
    except (KeyboardInterrupt, SystemExit) as error:
        final = ("ABORTED", f"{type(error).__name__}: {error}")
    except Exception as error:  # noqa: BLE001 - the final status line must always be written
        log(traceback.format_exc())
        final = ("FAILED", f"{type(error).__name__}: {error}")
    finish(ctx, syncer, *final)
    return 0 if final[0] in OK_STATUSES else 1


if __name__ == "__main__":
    raise SystemExit(main())
