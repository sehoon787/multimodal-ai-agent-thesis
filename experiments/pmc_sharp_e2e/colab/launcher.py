#!/usr/bin/env python3
"""Launch one arm's generation stage on a fresh Colab GPU, watch it, pull and validate the results,
and release the runtime on every exit path. colab/launch.sh runs this with the experiment venv.

  launch.sh --arm llama3b [--gpu L4] [--minutes 120] [--run both|smoke] [--resume-from DIR]
            [--dry-run] [--stage cl [--prompts FILE]]

--stage cl runs turn 2 of the closed-loop experiment instead (colab/cl_gen.py: equivalence on 10
turn-2 prompts, smoke of 20 prompts validated here, then T2 and T2R on every prompt of
results/cl/prompts_turn2_<arm>.jsonl, uploaded gzip-packed beside the bundle); results in
OUT_ROOT/<arm>_cl_<timestamp>/<phase>/gen/cl/<arm>/{T2,T2R}.jsonl. Every step below is the same.

  1. preflight, nothing spent: bundle current, HF token for a gated arm, the 0.8.0 CLI and
     acl2027's guard scripts present
  2. list the account's live runtimes (read-only) and allocate with launch_session.py
     --sweep-fast, naming every live runtime with --coexist-endpoint: the local guard is armed
     before the allocation, the remote guard inside the runtime before anything else runs;
     a refusal because another tool allocated at the same instant is retried
  3. start keepalive.py (the runtime vanishes within ~22 minutes without it)
  4. upload bundle, driver [, resume]; upload the start script (the HF token is substituted into
     it HERE and the local copy deleted after the upload); `colab exec` a fixed token-free cell
     that runs it; the script starts the driver detached and deletes itself
  5. poll status.json and pull results.tar.gz every POLL_S
  6. smoke gate: validate the smoke rows HERE, then upload the GO file
  7. full phase under a stall watchdog fed by the VM's own progress timestamps
  8. final: pull, release the VM FIRST (colab-gpu.md rule 7: colab stop, then both guards'
     done files, then verify the endpoint is gone), then validate, then print the command that
     would install the rows. Nothing is installed automatically.

Results land in a NEW directory OUT_ROOT/<arm>_<timestamp>/. A lost runtime costs at most the last
pull: relaunch with --resume-from <that directory>. The guards' deadline (--minutes) is immutable:
both unassign the runtime then, whatever this launcher does.

The CLI is $COLAB (default: the 0.8.0 toolbundle's `colab`), its interpreter $COLAB_PY, the guard
scripts $COLAB_SAFETY_DIR; see colab/colab_calls.py.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import signal
import sys
import tarfile
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

COLAB_DIR = Path(__file__).resolve().parent
EXPERIMENT_ROOT = COLAB_DIR.parent
for _path in (str(EXPERIMENT_ROOT), str(COLAB_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import bundle_tools  # noqa: E402
from colab_calls import (  # noqa: E402
    MAX_ASSIGNMENTS,
    AllocationRaced,
    Colab,
    ExecTimeout,
    KeepAliveProcess,
    LaunchError,
    SessionGone,
    cli_problems,
)
from launch_plan import (  # noqa: E402
    DEFAULT_GPU,
    DEFAULT_MINUTES,
    EXIT_INTERRUPTED,
    EXIT_OK,
    EXIT_USAGE,
    GATED_ARMS,
    GPUS,
    MAX_MINUTES,
    MIN_MINUTES,
    POLL_S,
    PULL_S,
    SESSION_NAME,
    STALL_MARGIN_S,
    STALL_MIN,
    START_UPLOAD,
    STARTED_MARKER,
    OutOfTime,
    Plan,
    PreflightError,
    RunFailed,
    RuntimeLost,
    Stalled,
    StartNotReported,
    build_resume_tar,
    gpu_matches,
    merge_snapshot,
    pack_prompts,
    private_file,
    prompts_report,
    read_adoption,
    read_token,
    render_exec_cell,
    render_start_script,
    resume_folder,
    validate_in_subprocess,
)

core = bundle_tools.core

DEADLINE_MARGIN_S = 240.0  # the launcher stops watching this long before it
OUT_ROOT = Path("/Volumes/Barracuda/pmc_sharp_e2e/gen_colab")
INSTALL_ROOT = Path("/Volumes/Barracuda/pmc_sharp_e2e/gen")
LOST_AFTER_FAILS = 10  # consecutive status downloads that fail
GO_ATTEMPTS = 3
ALLOCATION_ATTEMPTS = 5  # a refusal because another tool allocated at the same instant is retried
ALLOCATION_WAIT_S = 20.0
RESCUE_TIMEOUT_S = 30


# --------------------------------------------------------------------------- the launcher


class Launcher:
    """One launch. Every collaborator is injected so the control flow is testable without a VM."""

    def __init__(
        self,
        plan: Plan,
        colab: Any,
        keepalive: Any,
        *,
        validate: Callable[..., dict[str, Any]] = validate_in_subprocess,
        read_token_fn: Callable[[], str | None] = lambda: read_token(os.environ),
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
        now: Callable[[], float] = time.time,
        out: Callable[[str], None] = print,
    ) -> None:
        self.plan = plan
        self.colab = colab
        self.keepalive = keepalive
        self._validate = validate
        self._read_token = read_token_fn
        self._sleep = sleep
        self._monotonic = monotonic
        self._now = now
        self._out = out
        self.layout = plan.layout
        self.scratch = plan.run_dir / ".pull"
        self.session_open = False
        self.driver_started = False
        self.endpoint: str | None = None
        self.wall_end = float("inf")  # monotonic time at which the watch must end
        self.last_total = 0
        self.next_pull = 0.0
        self.last_status: dict[str, Any] | None = None

    # ----- output
    def say(self, message: str) -> None:
        line = f"[launch {time.strftime('%H:%M:%S')}] {message}"
        self._out(line)
        if self.plan.run_dir.is_dir():
            with (self.plan.run_dir / "launch.log").open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")

    # ----- VM files
    def fetch_status(self) -> dict[str, Any] | None:
        local = self.scratch / "status.json"
        local.unlink(missing_ok=True)
        if not self.colab.download(self.layout.status_path, local):
            return None
        try:
            status = json.loads(local.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            return None
        return status if status.get("run_id") == self.plan.run_id else None

    def pull_results(self) -> bool:
        archive = self.scratch / "results.tar.gz"
        archive.unlink(missing_ok=True)
        self.next_pull = self._monotonic() + PULL_S
        if not self.colab.download(self.layout.sync_tar, archive):
            return False
        try:
            kept = merge_snapshot(archive, self.plan.run_dir, self.scratch / "extract")
        except (tarfile.TarError, EOFError, OSError) as error:
            self.say(
                f"pulled results.tar.gz is unreadable ({type(error).__name__}); keeping the last good copy"
            )
            return False
        if kept:
            self.say(f"kept the local copy of {kept}: the pulled file had fewer rows")
        return True

    def save_status(self, status: Mapping[str, Any]) -> None:
        (self.plan.run_dir / "status.json").write_text(
            json.dumps(status, indent=2) + "\n", encoding="utf-8"
        )

    # ----- steps
    def require_token(self) -> str | None:
        """The HF token a gated arm needs, found BEFORE any VM exists; None for the other arms."""
        if self.plan.arm not in GATED_ARMS:
            return None
        token = self._read_token()
        if not token:
            raise PreflightError(f"{self.plan.arm} is gated and no Hugging Face token was found")
        return token

    def allocate(self) -> None:
        """acl2027's guarded allocation, naming every live runtime with --coexist-endpoint (they
        are tolerated and never touched). A refusal because another tool allocated between our
        listing and the script's own check is retried with a fresh listing."""
        plan = self.plan
        for attempt in range(1, ALLOCATION_ATTEMPTS + 1):
            live = self.colab.live_endpoints()
            if len(live) >= MAX_ASSIGNMENTS:
                raise PreflightError(
                    f"{len(live)} runtimes are live; the sweep-fast policy allows {MAX_ASSIGNMENTS} "
                    "in total, ours included"
                )
            endpoints = sorted(row["endpoint"] for row in live)
            self.say(f"live runtimes tolerated (--coexist-endpoint, never touched): {endpoints}")
            self.session_open = True  # an allocation that times out may still have taken a runtime
            try:
                ack = self.colab.allocate(
                    plan.gpu, plan.minutes, endpoints, plan.run_dir / "guard" / f"attempt{attempt}"
                )
            except AllocationRaced:
                self.say(
                    f"another tool allocated at the same instant (attempt {attempt}/"
                    f"{ALLOCATION_ATTEMPTS}); listing again in {ALLOCATION_WAIT_S:.0f} s"
                )
                self._sleep(ALLOCATION_WAIT_S)
                continue
            self.accept(ack)
            return
        raise LaunchError(f"no allocation after {ALLOCATION_ATTEMPTS} attempts")

    def adopt(self) -> None:
        """Adopted browser runtime: no allocation, no lock, no launch_session.py. The adoption
        file was read by make_plan; its ack goes through the same acceptance as a fresh one."""
        adoption = self.plan.adoption
        assert adoption is not None
        self.session_open = True
        self.say(f"adopting the browser runtime of session {self.plan.session} ({self.plan.adopt})")
        self.accept(adoption["ack"])
        self.endpoint = self.endpoint or adoption["endpoint"]

    def accept(self, ack: Mapping[str, Any]) -> None:
        """Both guards must be armed for OUR session and hardware, with a deadline that is the
        one we asked for; anything else stops the launch (the release follows)."""
        plan = self.plan
        remaining = ack.get("deadline_epoch", 0) - self._now()
        problems = [
            name
            for name, ok in {
                "status": ack.get("status") == "ARMED",
                "guards": ack.get("remote_guard") is True and ack.get("local_guard") is True,
                "session": ack.get("session_id") == plan.session,
                "gpu": gpu_matches(plan.gpu, str(ack.get("gpu", ""))),
                "deadline": 0 < remaining <= plan.minutes * 60 + 60,
            }.items()
            if not ok
        ]
        if problems:
            raise LaunchError(f"the guard acknowledgement is not acceptable: {', '.join(problems)}")
        self.wall_end = self._monotonic() + remaining - DEADLINE_MARGIN_S
        self.say(
            f"guards armed on {ack['gpu']}: both release the runtime in {remaining / 60:.0f} min "
            "(immutable)"
        )
        try:
            bound = [r for r in self.colab.live_endpoints() if r.get("session") == plan.session]
            self.endpoint = bound[0]["endpoint"] if bound else None
        except LaunchError as error:
            self.say(f"our endpoint is unknown, so the release cannot be verified: {error}")

    def upload_all(self) -> bool:
        """bundle, driver and resume rows. Returns whether a resume tar went up."""
        plan, layout = self.plan, self.layout
        self.colab.upload(plan.bundle, layout.bundle_upload)
        self.colab.upload(plan.driver_path, layout.driver_upload)
        self.colab.upload(plan.driver_path.with_name(core.CORE_UPLOAD), layout.core_upload)
        if plan.stage == core.CL_STAGE:
            self.upload_prompts()
        if plan.resume_from is None:
            return False
        resume = self.scratch / core.RESUME_UPLOAD
        count = build_resume_tar(plan.resume_from, plan.arm, resume, plan.stage)
        self.colab.upload(resume, layout.resume_upload)
        self.say(f"resume: {count} generation file(s) from {plan.resume_from}")
        return True

    def upload_prompts(self) -> None:
        """--stage cl: the turn-2 prompts, gzip-packed, beside the bundle. Exactly the file the
        plan digested (the driver checks the same sha256 before any GPU work)."""
        packed = self.scratch / core.CL_PROMPTS_UPLOAD
        size = pack_prompts(self.plan, packed)
        self.colab.upload(packed, self.layout.cl_prompts_upload)
        self.say(
            f"turn-2 prompts uploaded: {self.plan.cl_prompts} ({size} bytes packed, sha256 "
            f"{self.plan.cl_prompts_sha256})"
        )

    def start_driver(self, with_resume: bool, token: str | None) -> None:
        """Upload the start script (token substituted; the local copy is deleted when the upload
        is done, whatever happens), then run it with a fixed cell that holds no secret. A cell
        that timed out or reported no start is sent ONCE more, and only when the VM says the
        driver log does not exist: the start script opens that log before it starts the driver
        and deletes itself only afterwards, so the cell never ran and the script is still there
        (a kernel connect lost before the cell was sent). Anything else fails as before."""
        script = render_start_script(self.plan, with_resume, token)
        with private_file(START_UPLOAD, script) as path:
            self.colab.upload(path, self.plan.start_script)
        self.say(
            f"start script uploaded (HF token substituted: {token is not None}); local copy deleted"
        )
        cell = self.scratch / "exec_cell.py"
        cell.write_text(render_exec_cell(self.plan), encoding="utf-8")
        self.driver_started = True  # a cell that fails half-way may still have started it
        try:
            output = self.exec_start_cell(cell)
        except (ExecTimeout, StartNotReported):
            if not self.colab.absent(self.layout.driver_log, RESCUE_TIMEOUT_S):
                raise
            self.say("start cell not delivered (driver log absent); re-sending once")
            output = self.exec_start_cell(cell)
        self.say(f"driver started: {output.strip().splitlines()[-1]}")

    def exec_start_cell(self, cell: Path) -> str:
        output = self.colab.exec_file(cell)
        if STARTED_MARKER not in output:
            raise StartNotReported(
                f"the start cell did not report a started driver: {output.strip()[-400:]}"
            )
        return output

    def report(self, status: Mapping[str, Any]) -> None:
        total = status["rows_total"]
        quiet = max(0.0, status["updated_ts"] - status["progress_ts"]) / 60
        self.say(
            f"{status['state']:<11} {status.get('stage') or '-':<24} generation rows {total:>5} "
            f"({total - self.last_total:+d}), no progress for {quiet:4.1f} min"
        )
        self.last_total = total

    def watch(self, goals: Sequence[str]) -> dict[str, Any]:
        """Poll until the driver is in one of `goals` or has written a final status. Raises
        Stalled (VM-reported no progress), OutOfTime (the guards' deadline is near) or
        RuntimeLost (the VM stopped answering or its heartbeat stopped); SessionGone (the CLI says
        the session is gone, or the keep-alive gave up) goes straight to run()'s handler."""
        plan = self.plan
        failures, last_updated, last_change = 0, None, self._monotonic()
        while True:
            self._sleep(plan.poll_s)
            now = self._monotonic()
            if now >= self.wall_end:
                self.pull_results()
                raise OutOfTime(
                    "the guards' deadline is near; they release the runtime then. Pulled the "
                    "last rows; resume with a new launch"
                )
            self.keepalive.check()
            status = self.fetch_status()
            if status is None:
                failures += 1
                self.say(f"no readable status from the VM ({failures}/{LOST_AFTER_FAILS})")
                if failures >= LOST_AFTER_FAILS:
                    raise RuntimeLost(
                        "the VM stopped answering (reaped, or the driver never started)"
                    )
                continue
            failures = 0
            self.last_status = status
            self.report(status)
            if status["updated_ts"] != last_updated:
                last_updated, last_change = status["updated_ts"], now
            elif now - last_change > plan.lost_s:
                raise RuntimeLost(f"the driver's heartbeat stopped {plan.lost_s / 60:.0f} min ago")
            if now >= self.next_pull:
                self.pull_results()
            if status["final"] or status["state"] in goals:
                return status
            quiet = status["updated_ts"] - status["progress_ts"]
            if status["state"] in core.ACTIVE_STATES and quiet > plan.stall_s:
                raise Stalled(
                    f"no progress for {quiet / 60:.0f} min in {status['state']}/{status['stage']}"
                )

    def validate(self, phase: str) -> dict[str, Any]:
        limit = self.plan.smoke_limit if phase == "smoke" else self.plan.full_limit
        if self.plan.stage == core.CL_STAGE:
            return self.validate_cl(phase, limit)
        report = self._validate(self.plan.arm, self.plan.run_dir, phase, limit, self.plan.device)
        self.say(f"{phase} validated: rows {report['rows']}, escalations {report['escalations']}")
        return report

    def validate_cl(self, phase: str, limit: int | None) -> dict[str, Any]:
        plan = self.plan
        report = self._validate(
            plan.arm, plan.run_dir, phase, limit, plan.device,
            stage=plan.stage, prompts=plan.cl_prompts,
        )  # fmt: skip
        empty = {name: len(keys) for name, keys in report["empty_outputs"].items()}
        self.say(
            f"{phase} validated: rows {report['rows']}, T2 actions {report['t2_actions']}, "
            f"re-queries {report['requery']}, empty outputs {empty}"
        )
        return report

    def send_go(self) -> None:
        with private_file(core.GO_UPLOAD, "go\n") as path:
            for attempt in range(1, GO_ATTEMPTS + 1):
                try:
                    self.colab.upload(path, self.layout.go_file)
                    self.say("GO sent")
                    return
                except SessionGone:
                    raise
                except LaunchError as error:
                    self.say(f"GO upload attempt {attempt}/{GO_ATTEMPTS} failed: {error}")
                    self._sleep(5)
        raise RunFailed("the GO file could not be uploaded")

    def release(self) -> None:
        """Release the VM: stop the keep-alive, `colab stop` (our session's endpoint only), then
        the guards' done files, then check the endpoint is gone. Safe to call twice, and a second
        Ctrl-C cannot interrupt it."""
        if not self.session_open:
            return
        previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            self.keepalive.stop()
            if self.plan.adoption is not None:  # the bridge's remote done file, while it is alive
                self.colab.touch_remote(self.plan.adoption["remote_done"])
            released = self.colab.stop()
            # adopted: guard_dir is the bridge's folder, so this touches its local.done; the
            # remote done file was already touched above
            self.colab.signal_guards(remote=not released and self.plan.adoption is None)
        finally:
            signal.signal(signal.SIGINT, previous)
        self.session_open = not released
        if released:
            self.say(f"runtime of session {self.plan.session} released")
            self.verify_released()
        else:
            self.say(
                f"!! `colab stop` FAILED for session {self.plan.session}: both guards were told to "
                f"release it. Run `colab stop -s {self.plan.session}` or check `colab sessions` NOW"
            )

    def verify_released(self) -> None:
        if self.endpoint is None:
            return
        try:
            live = {row["endpoint"] for row in self.colab.live_endpoints()}
        except LaunchError as error:
            self.say(f"release not verified: {error}")
            return
        if self.endpoint in live:
            self.session_open = True  # the final release in run() tries once more
            self.colab.signal_guards(remote=True)
            self.say(
                f"!! endpoint {self.endpoint} is STILL LIVE after `colab stop`; guards signalled"
            )
        else:
            self.say(
                f"verified: endpoint {self.endpoint} is no longer in the account's assignments"
            )

    def finish(self, status: Mapping[str, Any]) -> int:
        """The driver wrote a final status: pull, release the VM, then judge the files."""
        outcome = status["final"]["status"]
        self.pull_results()
        self.save_status(status)
        self.release()
        self.say(f"driver finished: {outcome}: {status['final']['reason']}")
        if outcome not in core.OK_STATUSES:
            self.show_log_tail()
            self.say_resume_hint()
            kind = {"STALLED": Stalled, "TIMEOUT": Stalled}.get(outcome, RunFailed)
            raise kind(f"{outcome}: {status['final']['reason']}")
        phase = "full" if outcome == "ALL_DONE" else "smoke"
        report = self.validate(phase)
        self.say_result(phase, report)
        return EXIT_OK

    def show_log_tail(self, lines: int = 25) -> None:
        log = self.plan.run_dir / "progress.log"
        if log.is_file():
            self.say(f"last lines of {log}:")
            for line in log.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:]:
                self._out("    " + line[:300])

    def say_resume_hint(self) -> None:
        """Rows pulled so far stay; a new launch continues from them."""
        folder = self.plan.run_dir / resume_folder(self.plan.arm, self.plan.stage)
        stage = f" --stage {self.plan.stage}" if self.plan.stage == core.CL_STAGE else ""
        if folder.is_dir() and any(folder.glob("*.jsonl")):
            self.say(
                f"the rows pulled so far are kept; to continue: {COLAB_DIR / 'launch.sh'} "
                f"--arm {self.plan.arm}{stage} --resume-from {self.plan.run_dir}"
            )

    def say_result(self, phase: str, report: Mapping[str, Any]) -> None:
        cl = self.plan.stage == core.CL_STAGE
        part = Path(core.CL_DIRNAME, self.plan.arm) if cl else Path(self.plan.arm)
        gen = self.plan.run_dir / phase / "gen" / part
        self.say(f"RESULTS VALIDATED: {gen}")
        self.say(f"  rows {report['rows']}; hit the token cap {report['hit_cap']}")
        self.say(f"  equivalence {report['equivalence']}; runtime {report['environment']}")
        if phase != "full":
            self.say("smoke phase only: nothing to install")
            return
        target = INSTALL_ROOT / part
        self.say("To install these generations (NOT done automatically; cp -n never overwrites):")
        self.say(
            f"  mkdir -p {shlex.quote(str(target))} && cp -n {shlex.quote(str(gen))}/*.jsonl {shlex.quote(str(target))}/"
        )

    def run(self) -> int:
        plan = self.plan
        self.say(f"arm {plan.arm} on {plan.gpu}, session {plan.session}, results -> {plan.run_dir}")
        self.scratch.mkdir(parents=True)
        cl_only = (
            () if plan.stage == core.CL_STAGE else ("stage", "cl_prompts", "cl_prompts_sha256")
        )
        record = {key: str(value) for key, value in vars(plan).items() if key not in cl_only}
        record["bundle_sha256"] = core.sha256_file(plan.bundle) if plan.bundle.is_file() else None
        record["driver_sha256"] = core.sha256_file(plan.driver_path)
        record["core_sha256"] = core.sha256_file(plan.driver_path.with_name(core.CORE_UPLOAD))
        (plan.run_dir / "plan.json").write_text(
            json.dumps(record, indent=2) + "\n", encoding="utf-8"
        )
        try:
            token = self.require_token()
            if plan.adopt is None:
                self.allocate()
            else:
                self.adopt()
            self.keepalive.start()
            with_resume = self.upload_all()
            self.start_driver(with_resume, token)
            status = self.watch(["awaiting_go"])
            if not status["final"]:
                self.pull_results()
                self.validate("smoke")
                self.send_go()
                status = self.watch([])
            return self.finish(status)
        except KeyboardInterrupt:
            self.say("interrupted: releasing the runtime")
            self.release()
            self.say_resume_hint()
            return EXIT_INTERRUPTED
        except SessionGone as error:  # an upload or the final pull found the runtime gone
            self.release()
            self.say(f"FAILED: {error}")
            self.say_resume_hint()
            return error.exit_code
        except LaunchError as error:
            self.rescue_driver_log()
            self.release()  # colab-gpu.md rule 7: disconnect first, analyse second
            self.say(f"FAILED: {error}")
            self.say_resume_hint()
            return error.exit_code
        finally:
            self.release()
            shutil.rmtree(self.scratch, ignore_errors=True)

    def rescue_driver_log(self) -> None:
        """One short download of the driver's stdout before the VM goes (a driver that never
        started leaves its traceback only there). Not analysis: the release follows at once."""
        if not (self.session_open and self.driver_started):
            return
        target = self.plan.run_dir / core.DRIVER_LOG
        try:
            if self.colab.download(self.layout.driver_log, target, timeout_s=RESCUE_TIMEOUT_S):
                self.say(f"driver stdout saved to {target}")
        except LaunchError:
            pass  # the runtime is gone: nothing to rescue


# --------------------------------------------------------------------------- command line


def build_parser() -> argparse.ArgumentParser:
    from e2e import config  # noqa: PLC0415

    parser = argparse.ArgumentParser(prog="launch.sh", description=__doc__.split("\n")[0])
    add = parser.add_argument
    add("--arm", required=True, choices=sorted(config.BACKBONES))
    add("--gpu", default=DEFAULT_GPU, type=str.upper, choices=GPUS)
    add(
        "--minutes",
        type=float,
        default=DEFAULT_MINUTES,
        help=f"the guards' deadline: both release the runtime this long after the allocation "
        f"({MIN_MINUTES:.0f}-{MAX_MINUTES:.0f})",
    )
    add(
        "--session",
        default=None,
        help="session name, must contain 'sweep' (launch_session.py --sweep-fast); "
        "default pmc-sweep-<arm>-<timestamp>",
    )
    add(
        "--run", choices=("both", "smoke"), default="both", help="smoke = stop after the smoke gate"
    )
    add(
        "--adopt",
        type=Path,
        default=None,
        metavar="BRIDGE_DIR",
        help="browser_bridge.py output dir of an already adopted L4/T4 runtime: no allocation; the "
        "session name and deadline come from the bridge (--minutes is ignored)",
    )
    add("--resume-from", type=Path, default=None, help="an earlier run directory to continue")
    add("--dry-run", action="store_true", help="check everything, allocate nothing")
    add(
        "--stage",
        choices=core.STAGES,
        default=core.DEFAULT_STAGE,
        help="cl: turn 2 of the closed-loop experiment (T2, T2R) instead of the turn-1 generation",
    )
    add(
        "--prompts",
        type=Path,
        default=None,
        help="--stage cl: the turn-2 prompts (default results/cl/prompts_turn2_<arm>.jsonl)",
    )
    add("--poll-s", type=float, default=POLL_S)
    add("--stall-min", type=float, default=STALL_MIN)
    add("--out-root", type=Path, default=OUT_ROOT)
    add("--bundle", type=Path, default=bundle_tools.DEFAULT_OUT)
    # rehearsals on the Mac (a fake $COLAB and a scratch content root); a real launch never needs them
    add("--device", choices=("cuda", "mps", "cpu"), default="cuda")
    add("--content-root", type=Path, default=Path("/content"))
    add(
        "--smoke-limit",
        type=int,
        default=None,
        help=f"default {core.SMOKE_LIMIT} items per set ({core.CL_SMOKE_LIMIT} prompts, --stage cl)",
    )
    add("--full-limit", type=int, default=None)
    add("--driver", type=Path, default=COLAB_DIR / "driver.py")
    add("--driver-arg", action="append", default=[], help="extra argument for the driver")
    return parser


def make_plan(args: argparse.Namespace, now: float | None = None) -> Plan:
    stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(now))
    adoption = None
    if args.adopt is not None:
        adoption = read_adoption(args.adopt, time.time() if now is None else now)
        if args.gpu not in (DEFAULT_GPU, adoption["gpu"]):
            raise PreflightError(f"the adopted runtime is {adoption['gpu']}; got --gpu {args.gpu}")
        args.gpu = adoption["gpu"]
        if args.session not in (None, adoption["session"]):
            raise PreflightError(
                f"--session {args.session!r} does not match the adopted session "
                f"{adoption['session']!r} (taken from {args.adopt})"
            )
        args.session = adoption["session"]
        args.minutes = float(int(adoption["remaining_s"] // 60))
    cl = args.stage == core.CL_STAGE
    if args.prompts is not None and not cl:
        raise PreflightError("--prompts belongs to --stage cl")
    tag = f"{core.CL_STAGE}-" if cl else ""  # pmc-sweep-cl-<arm>-..., <arm>_cl_<stamp>
    session = args.session or f"pmc-sweep-{tag}{args.arm.replace('_', '-')}-{stamp}"
    if not SESSION_NAME.fullmatch(session):
        raise PreflightError(f"session name {session!r} is not [A-Za-z0-9_-]{{1,41}}")
    if adoption is None and "sweep" not in session.lower():
        raise PreflightError(f"session name {session!r} must contain 'sweep' (sweep-fast-v1)")
    if session.startswith("sweep-"):
        raise PreflightError(
            f"session name {session!r} must not start with 'sweep-': acl2027's keep-alive "
            "script pings every such session, and this launcher keeps only its own alive"
        )
    if adoption is not None:  # the bridge's policy sets the length (up to 540 min), not ours
        if args.minutes < MIN_MINUTES:
            raise PreflightError(
                f"the adopted runtime has only {args.minutes:.0f} min left; {MIN_MINUTES:.0f} needed"
            )
    elif not MIN_MINUTES <= args.minutes <= MAX_MINUTES:
        raise PreflightError(f"--minutes must be {MIN_MINUTES:.0f}-{MAX_MINUTES:.0f}")
    run_dir = args.out_root / (
        f"{args.arm}_{core.CL_STAGE}_{stamp}" if cl else f"{args.arm}_{stamp}"
    )
    if run_dir.exists():
        raise PreflightError(f"{run_dir} exists: a launch always writes a new directory")
    resume_rows = resume_folder(args.arm, args.stage)
    if args.resume_from is not None and not (args.resume_from / resume_rows).is_dir():
        raise PreflightError(f"{args.resume_from} has no {resume_rows} to resume from")
    smoke_limit = args.smoke_limit
    if smoke_limit is None:
        smoke_limit = core.CL_SMOKE_LIMIT if cl else core.SMOKE_LIMIT
    prompts = None
    if cl:
        import cl_gen  # noqa: PLC0415 - only the turn-2 stage needs it

        prompts = args.prompts or cl_gen.default_prompts(args.arm)
    digest = core.sha256_file(prompts) if prompts is not None and prompts.is_file() else None
    return Plan(
        arm=args.arm, gpu=args.gpu, session=session, run_id=f"{stamp}-{os.getpid()}", run_dir=run_dir,
        bundle=args.bundle, driver_path=args.driver, run=args.run, device=args.device,
        content_root=args.content_root, smoke_limit=smoke_limit, full_limit=args.full_limit,
        poll_s=args.poll_s, stall_s=args.stall_min * 60 + STALL_MARGIN_S, minutes=args.minutes,
        resume_from=args.resume_from, driver_extra=tuple(args.driver_arg),
        adopt=args.adopt, adoption=adoption,
        stage=args.stage, cl_prompts=prompts, cl_prompts_sha256=digest,
    )  # fmt: skip


def bundle_problems(plan: Plan) -> list[str]:
    if plan.driver_path.resolve() != COLAB_DIR / "driver.py":
        return [] if plan.bundle.is_file() else [f"{plan.bundle} does not exist"]
    try:
        return bundle_tools.check(bundle_tools.Sources.from_config(), plan.bundle)
    except bundle_tools.BundleError as error:
        return [str(error)]


def token_problems(plan: Plan, env: Mapping[str, str]) -> list[str]:
    if plan.arm in GATED_ARMS and not read_token(env):
        return [
            "gated model, no Hugging Face token found ($HF_TOKEN or ~/.cache/huggingface/token)"
        ]
    return []


def preflight(plan: Plan, env: Mapping[str, str], colab: Any) -> None:
    """Everything that can be checked without touching the account; PreflightError stops the
    launch. The account itself is listed by Launcher.allocate, right before the allocation."""
    problems = bundle_problems(plan)
    if problems:
        raise PreflightError(
            "the bundle is not current; run colab/build_bundle.sh:\n  " + "\n  ".join(problems[:8])
        )
    problems = token_problems(plan, env) + cli_problems(env)
    if plan.stage == core.CL_STAGE:
        problems += prompts_report(plan)[0]
    if not problems and plan.adopt is None:
        problems = colab.guard_problems()
    if problems:
        raise PreflightError("\n".join(problems))


def interrupt(signum: int, frame: object) -> None:
    """SIGTERM/SIGHUP end the launch like Ctrl-C does: through the release in Launcher.run."""
    raise KeyboardInterrupt(f"signal {signum}")


def main(argv: Sequence[str] | None = None, env: Mapping[str, str] | None = None) -> int:
    env = os.environ if env is None else env
    args = build_parser().parse_args(argv)
    try:
        plan = make_plan(args)
        colab = Colab(env, plan.session)
        colab.guard_dir = plan.adopt  # signal_guards touches the bridge's local.done
        if args.dry_run:
            return dry_run(plan, env, colab)
        preflight(plan, env, colab)
        plan.run_dir.mkdir(parents=True)
        for signum in (signal.SIGTERM, signal.SIGHUP):
            signal.signal(signum, interrupt)
        keepalive = KeepAliveProcess(env, plan.session, plan.run_dir)
        return Launcher(plan, colab, keepalive).run()
    except LaunchError as error:
        print(f"[launch][FAIL] {error}", file=sys.stderr)
        return error.exit_code


def dry_run(plan: Plan, env: Mapping[str, str], colab: Any) -> int:
    """Print what a launch would do and every check's verdict. Nothing is allocated, uploaded or
    released; the only call that reaches the account is one read-only listing."""
    from e2e import config  # noqa: PLC0415

    print("[launch] DRY RUN: nothing is allocated, uploaded or spent (one read-only listing)")
    print(f"  arm        {plan.arm} -> {config.BACKBONES[plan.arm]}")
    print(f"  gpu        {plan.gpu}, session {plan.session}, device {plan.device}")
    print(f"  guards     deadline {plan.minutes:.0f} min {'left' if plan.adoption else 'after the allocation'}; driver stops itself "
          f"after {plan.max_minutes:.0f}; stall limit {(plan.stall_s - STALL_MARGIN_S) / 60:.0f} min")  # fmt: skip
    print(f"  results    {plan.run_dir}")
    if plan.stage == core.CL_STAGE:
        counts = prompts_report(plan)[1]
        shown = (
            f"{counts['rows']} rows, {counts['unique']} unique prompts, "
            f"{counts['requery_eligible']} re-query eligible"
            if counts else "not usable (see the prompts check)"
        )  # fmt: skip
        print(f"  stage      cl (turn 2: T2, then T2R) on {plan.cl_prompts}: {shown}")
        print(f"  upload     sha256 {plan.cl_prompts_sha256} -> {plan.layout.cl_prompts_upload}")
        print(f"  phases     equivalence on 10 turn-2 prompts ({plan.layout.equivalence_json.name}), "
              f"smoke ({plan.smoke_limit} prompts), then "
              f"{'every prompt' if plan.run == 'both' else 'nothing (--run smoke)'}")  # fmt: skip
    else:
        print(
            f"  phases     smoke ({plan.smoke_limit} items per set), then {'the full run' if plan.run == 'both' else 'nothing (--run smoke)'}"
        )
    live: list[dict[str, Any]] = []

    def account_problems() -> list[str]:
        live.extend(colab.live_endpoints())
        if plan.adoption is not None:
            endpoint = plan.adoption["endpoint"]
            return [] if any(r["endpoint"] == endpoint for r in live) else [
                f"adopted endpoint {endpoint} is not among the account's live runtimes"
            ]
        if len(live) >= MAX_ASSIGNMENTS:
            return [
                f"{len(live)} runtimes are live; sweep-fast-v1 allows {MAX_ASSIGNMENTS} in total"
            ]
        return []

    def guard_problems() -> list[str]:
        if cli_problems(env):
            return ["not checked: the CLI, its interpreter or the guard scripts are missing"]
        return [] if plan.adoption is not None else colab.guard_problems()

    checks = {
        "bundle": lambda: bundle_problems(plan),
        "token": lambda: token_problems(plan, env),
        "colab cli": lambda: cli_problems(env),
        "guards": guard_problems,
        "account": account_problems,
    }
    if plan.stage == core.CL_STAGE:
        checks = {"prompts": lambda: prompts_report(plan)[0], **checks}
    failed = 0
    for name, check in checks.items():
        try:
            problems = check()
        except LaunchError as error:
            problems = [str(error)]
        failed += bool(problems)
        print(f"  {name:<10} {'OK' if not problems else 'NOT READY'}")
        for problem in problems[:5]:
            for line in problem.splitlines():
                print(f"             {line}")
    if plan.adoption is not None:
        print(f"  adopted    {plan.adopt}: endpoint {plan.adoption['endpoint']}, "
              f"{plan.adoption['remaining_s'] / 60:.0f} min left; no allocation, no lock")
        print(f"  release    colab stop -s {plan.session}; touch {plan.adoption['remote_done']} (remote) "
              f"and {plan.adopt / 'local.done'} (local)")  # fmt: skip
        return EXIT_USAGE if failed else EXIT_OK
    for row in live:
        name = row.get("session")
        owner = (
            "another tool's"
            if not name
            else f"our earlier session {name}"
            if name.startswith("pmc-sweep-")
            else f"another tool's session {name}"
        )
        print(f"  live       {row['endpoint']} ({row['accelerator']}, {owner}): --coexist-endpoint")
    argv = colab.allocation_argv(
        plan.gpu,
        plan.minutes,
        sorted(row["endpoint"] for row in live),
        plan.run_dir / "guard" / "attempt1",
    )
    print("  would run  " + shlex.join(argv))
    return EXIT_USAGE if failed else EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
