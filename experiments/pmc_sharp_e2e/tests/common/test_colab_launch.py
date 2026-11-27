"""colab/launcher.py (launch.sh): the control flow of a launch against a fake Colab (a directory is
the VM, a script is its status), the guarded allocation, the keep-alive, the release on every exit
path, and the secrecy of the HF token. One test drives the whole chain through the fake CLI. No
`colab` subcommand and no guard script of acl2027 is ever run."""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from colab_support import ARM, COLAB_DIR, Harness, core, make_bundle, tar_bytes

import colab_calls  # noqa: E402  (colab/ is on sys.path through colab_support)
import launch_plan as lp  # noqa: E402
import launcher  # noqa: E402
from colab_calls import AllocationRaced, ExecTimeout, LaunchError, SessionGone  # noqa: E402

TESTS = Path(__file__).resolve().parent
TOKEN = "hf_" + "Lk9" * 12
RUN_ID = "RUN-1"
LLAMA = "llama3b"
SESSION = "pmc-sweep-test"
EPOCH = 1_800_000_000.0
REPORT = {
    "rows": {"A_R": 1000},
    "hit_cap": {"A_R": 0},
    "escalations": {"R": {"plain": 300}},
    "equivalence": {"n": 10, "n_equal": 10, "device": "cuda"},
    "environment": {"transformers": "5.14.1", "gpu": "NVIDIA L4"},
}


class Clock:
    """A monotonic clock the fake `sleep` advances."""

    def __init__(self) -> None:
        self.now = 1000.0
        self.sleeps: list[float] = []

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        if len(self.sleeps) > 5000:  # a launcher that never ends its watch fails instead of hanging
            raise RuntimeError("the launcher polled forever")
        self.now += seconds

    def monotonic(self) -> float:
        return self.now

    def wall(self) -> float:
        return EPOCH + (self.now - 1000.0)


class VM:
    """Statuses as the driver writes them: updated_ts advances per report unless frozen."""

    def __init__(self) -> None:
        self.ts = 1_000_000.0
        self.frozen: float | None = None

    def status(
        self,
        state: str,
        rows_total: int = 0,
        stage: str | None = None,
        final: dict | None = None,
        stale_s: float = 0.0,
        freeze: bool = False,
        run_id: str = RUN_ID,
    ) -> dict[str, Any]:
        if freeze and self.frozen is None:
            self.frozen = self.ts
        updated = self.frozen if freeze else self.ts
        self.ts += 10
        return {
            "schema": 1, "run_id": run_id, "arm": LLAMA, "state": state, "stage": stage,
            "rows": {"smoke": 0, "full": rows_total}, "rows_total": rows_total,
            "started_ts": 1_000_000.0, "updated_ts": updated, "progress_ts": updated - stale_s,
            "final": final,
        }  # fmt: skip


def done(status: str = "ALL_DONE", reason: str = "all stages finished") -> dict[str, Any]:
    return {"status": status, "reason": reason, "ts": 1.0}


class FakeColab:
    """Stands in for colab_calls.Colab. `pre_go` / `post_go` are kwargs of VM.status: what the VM
    reports before / after the GO file is uploaded (the last entry repeats). `live` is the account:
    other tools' runtimes, and ours once it is allocated."""

    def __init__(
        self,
        events: list[str],
        pre_go: list[dict],
        post_go: list[dict] | None = None,
        snapshot: dict[str, bytes] | None = None,
        now: Callable[[], float] = lambda: EPOCH,
        live: list[dict] | None = None,
        **faults: Any,
    ) -> None:
        self.events, self.pre_go, self.post_go = events, pre_go, post_go or []
        self.snapshot, self.faults, self._now = snapshot, faults, now
        self.live = live if live is not None else []
        self.vm, self.go_sent = VM(), False
        self.polls = {"pre": 0, "post": 0}
        self.uploads: dict[str, bytes] = {}
        self.upload_paths: dict[str, Path] = {}
        self.cell = ""
        self.allocations: list[dict[str, Any]] = []
        self.status_downloads = 0

    def live_endpoints(self) -> list[dict[str, Any]]:
        self.events.append("live")
        if self.faults.get("list_error"):
            raise LaunchError("could not list the account's Colab runtimes")
        return [dict(row) for row in self.live]

    def allocate(self, accelerator: str, minutes: float, coexist: list[str], output: Path) -> dict:
        self.events.append("allocate")
        self.allocations.append(
            {
                "accelerator": accelerator,
                "minutes": minutes,
                "coexist": list(coexist),
                "output": output,
            }
        )
        if self.faults.get("race_times", 0) > 0:
            self.faults["race_times"] -= 1
            self.live.append(
                {
                    "endpoint": f"ep-race-{len(self.allocations)}",
                    "accelerator": "L4",
                    "session": None,
                }
            )
            raise AllocationRaced("Foreign runtime or assignment count limit")
        if self.faults.get("allocate_error"):
            raise LaunchError(self.faults["allocate_error"])
        self.live.append({"endpoint": "ep-ours", "accelerator": accelerator, "session": SESSION})
        ack = {
            "status": "ARMED", "session_id": SESSION, "accelerator": accelerator,
            "gpu": f"NVIDIA {accelerator}", "remote_guard": True, "local_guard": True,
            "deadline_epoch": self._now() + minutes * 60 - 90,
        }  # fmt: skip
        return {**ack, **self.faults.get("ack", {})}

    def upload(self, local: Path, remote: Path) -> None:
        self.events.append(f"upload:{remote.name}")
        self.uploads[remote.name] = Path(local).read_bytes()
        self.upload_paths[remote.name] = Path(local)
        if remote.name == core.GO_UPLOAD:
            self.go_sent = True

    def exec_file(self, cell: Path) -> str:
        self.events.append("exec")
        self.cell = Path(cell).read_text()
        script = self.faults.get("exec_script") or []  # outcomes of the first execs, in order
        if script:
            outcome = script.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome
        return self.faults.get("exec_output", "PMC_DRIVER_STARTED pid=4242")

    def absent(self, remote: Path, timeout_s: float | None = None) -> bool:
        self.events.append(f"absent:{remote.name}")
        return self.faults.get("log_absent", False)  # by default the driver log is there

    def download(self, remote: Path, local: Path, timeout_s: float | None = None) -> bool:
        if remote.name == "status.json":
            self.status_downloads += 1
            limit = self.faults.get("gone_after")
            if limit is not None and self.status_downloads > limit:
                raise SessionGone("the Colab CLI no longer knows session pmc-sweep-test")
        if self.faults.get("download_fails") and remote.name != core.DRIVER_LOG:
            return False
        if remote.name == "status.json":
            phase, script = ("post", self.post_go) if self.go_sent else ("pre", self.pre_go)
            index = self.polls[phase]
            self.polls[phase] += 1
            local.write_text(json.dumps(self.vm.status(**script[min(index, len(script) - 1)])))
            return True
        if remote.name == "results.tar.gz":
            self.events.append("pull")
            if self.snapshot is None:
                return False
            tar_bytes(self.snapshot, local)
            return True
        if remote.name == core.DRIVER_LOG:
            self.events.append("rescue_log")
            local.write_text("Traceback: the driver died")
            return True
        return False

    def stop(self) -> bool:
        self.events.append("stop")
        ok = self.faults.get("stop_ok", True)
        if ok and not self.faults.get("still_live"):
            self.live = [row for row in self.live if row["endpoint"] != "ep-ours"]
        return ok

    def touch_remote(self, path: str) -> bool:
        self.events.append(f"touch_remote:{path}")
        return True

    def signal_guards(self, remote: bool) -> None:
        self.events.append("guards:remote+local" if remote else "guards:local")


class FakeKeepAlive:
    """Stands in for colab_calls.KeepAliveProcess: it gives up after `lost_after` checks."""

    def __init__(self, events: list[str], lost_after: int | None = None) -> None:
        self.events, self.lost_after, self.checks = events, lost_after, 0

    def start(self) -> None:
        self.events.append("keepalive:start")

    def check(self) -> None:
        self.checks += 1
        if self.lost_after is not None and self.checks > self.lost_after:
            raise SessionGone(
                "the keep-alive failed 3 times in a row (last: 404): the runtime is treated as gone"
            )

    def stop(self) -> None:
        self.events.append("keepalive:stop")


class World:
    """A plan, a fake Colab, a fake keep-alive and a launcher wired together under tmp_path."""

    def __init__(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        *,
        arm: str = LLAMA,
        pre_go: list[dict] | None = None,
        post_go: list[dict] | None = None,
        snapshot: dict[str, bytes] | None = None,
        token: str | None = TOKEN,
        validate_error: tuple[str, Exception] | None = None,
        poll_s: float = 30.0,
        live: list[dict] | None = None,
        lost_after: int | None = None,
        **plan_kw: Any,
    ) -> None:
        self.tmp_path = tmp_path
        self.events: list[str] = []
        self.out: list[str] = []
        self.clock = Clock()
        self.install_root = tmp_path / "install"
        monkeypatch.setattr(launcher, "INSTALL_ROOT", self.install_root)
        monkeypatch.setattr(launcher, "PULL_S", 0)  # pull on every poll
        self.token_reads: list[int] = []
        self.plan = lp.Plan(
            arm=arm, gpu="L4", session=SESSION, run_id=RUN_ID, run_dir=tmp_path / "run",
            bundle=make_bundle(tmp_path), driver_path=COLAB_DIR / "driver.py", poll_s=poll_s,
            **plan_kw,
        )  # fmt: skip
        if pre_go is None:
            pre_go = [{"state": "stage", "rows_total": 10}, {"state": "awaiting_go"}]
        if post_go is None:
            post_go = [{"state": "stage", "rows_total": 500}, {"state": "final", "final": done()}]
        self.colab = FakeColab(
            self.events, pre_go, post_go, snapshot, now=self.clock.wall, live=live
        )
        self.keepalive = FakeKeepAlive(self.events, lost_after)

        def validate(arm: str, run_dir: Path, phase: str, limit: int | None, device: str) -> dict:
            self.events.append(f"validate:{phase}")
            if validate_error and validate_error[0] == phase:
                raise validate_error[1]
            return REPORT

        def read_token() -> str | None:
            self.token_reads.append(1)
            return token

        self.launcher = launcher.Launcher(
            self.plan, self.colab, self.keepalive, validate=validate, read_token_fn=read_token,
            sleep=self.clock.sleep, monotonic=self.clock.monotonic, now=self.clock.wall,
            out=self.out.append,
        )  # fmt: skip

    @property
    def output(self) -> str:
        return "\n".join(self.out)


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[..., World]:
    return lambda **kwargs: World(tmp_path, monkeypatch, **kwargs)


# --------------------------------------------------------------------------- the happy path


def test_allocate_keep_alive_smoke_gate_then_full_run_and_release_before_judging(
    world: Callable[..., World],
) -> None:
    w = world(snapshot={"progress.log": b"log\n"})
    assert w.launcher.run() == lp.EXIT_OK
    events = w.events
    # the listing, the guarded allocation, the lookup of OUR endpoint (for the release check),
    # then the keep-alive: all before anything is uploaded
    assert events[:4] == ["live", "allocate", "live", "keepalive:start"]
    uploads = [e for e in events if e.startswith("upload:")]
    assert uploads == [
        "upload:bundle.tar.gz",
        "upload:pmc_driver.py",
        "upload:pmc_driver_core.py",
        "upload:pmc_start.py",  # the HF token is in this one, as a file
        "upload:pmc_go",
    ]
    assert events.index("upload:pmc_start.py") < events.index("exec")
    assert events.index("exec") < events.index("validate:smoke") < events.index("upload:pmc_go")
    # colab-gpu.md rule 7: the VM is released before the full rows are even looked at, in this
    # order: keep-alive, `colab stop`, the guards, a check that the endpoint is gone
    tail = events[events.index("upload:pmc_go") :]
    assert tail.index("keepalive:stop") < tail.index("stop") < tail.index("guards:local")
    assert tail.index("guards:local") < tail.index("live") < tail.index("validate:full")
    assert events.count("stop") == 1 and "guards:remote+local" not in events
    assert "verified: endpoint ep-ours is no longer" in w.output
    assert (w.plan.run_dir / "status.json").is_file() and (w.plan.run_dir / "plan.json").is_file()
    assert not (w.plan.run_dir / ".pull").exists()


def test_the_install_command_is_printed_and_nothing_is_installed(
    world: Callable[..., World],
) -> None:
    w = world(snapshot={"progress.log": b"log\n"})
    assert w.launcher.run() == 0
    gen = w.plan.run_dir / "full" / "gen" / LLAMA
    target = w.install_root / LLAMA
    assert "NOT done automatically" in w.output
    assert f"cp -n {gen}/*.jsonl {target}/" in w.output
    assert not w.install_root.exists()


def test_a_smoke_only_run_validates_the_smoke_rows_and_prints_no_install_command(
    world: Callable[..., World],
) -> None:
    w = world(
        run="smoke",
        pre_go=[
            {"state": "stage", "rows_total": 4},
            {"state": "final", "final": done("SMOKE_ONLY_DONE", "smoke")},
        ],
    )
    assert w.launcher.run() == 0
    assert "validate:smoke" in w.events and "validate:full" not in w.events
    assert "upload:pmc_go" not in w.events and "cp -n" not in w.output


def test_the_launcher_drives_the_status_files_it_is_told_about(world: Callable[..., World]) -> None:
    layout = world().plan.layout
    assert layout.status_path == Path("/content/pmc_out") / LLAMA / "status.json"
    assert layout.sync_tar.name == "results.tar.gz" and layout.go_file == Path("/content/pmc_go")


def test_polls_are_a_minute_apart_and_every_poll_pulls_the_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert lp.POLL_S == 60.0 and lp.PULL_S == 60.0 and lp.STALL_MIN == 25.0
    plan = lp.Plan(
        arm=LLAMA, gpu="L4", session=SESSION, run_id=RUN_ID, run_dir=tmp_path / "run",
        bundle=make_bundle(tmp_path), driver_path=COLAB_DIR / "driver.py",
    )  # fmt: skip
    assert plan.poll_s == 60.0
    events: list[str] = []
    clock = Clock()
    colab = FakeColab(events, [{"state": "stage", "rows_total": 1}] * 3 + [{"state": "awaiting_go"}],
                      [{"state": "final", "final": done()}], {"progress.log": b"x"}, now=clock.wall)  # fmt: skip
    monkeypatch.setattr(launcher, "INSTALL_ROOT", tmp_path / "install")
    la = launcher.Launcher(
        plan, colab, FakeKeepAlive(events), validate=lambda *a: REPORT, read_token_fn=lambda: TOKEN,
        sleep=clock.sleep, monotonic=clock.monotonic, now=clock.wall, out=lambda _: None,
    )  # fmt: skip
    assert la.run() == 0
    assert set(clock.sleeps) == {60.0}
    polls = colab.polls["pre"] + colab.polls["post"]
    assert events.count("pull") >= polls  # one pull per poll (the final pull comes on top)


# --------------------------------------------------------------------------- the allocation


def test_every_live_runtime_is_named_with_coexist_endpoint_and_none_is_touched(
    world: Callable[..., World],
) -> None:
    live = [
        {"endpoint": "ep-b", "accelerator": "A100", "session": None},
        {"endpoint": "ep-a", "accelerator": "L4", "session": None},
    ]
    w = world(live=live, snapshot={"progress.log": b"x"})
    assert w.launcher.run() == 0
    (allocation,) = w.colab.allocations
    assert allocation["coexist"] == ["ep-a", "ep-b"] and allocation["accelerator"] == "L4"
    assert (
        allocation["minutes"] == 120.0
        and allocation["output"] == w.plan.run_dir / "guard" / "attempt1"
    )
    assert [r["endpoint"] for r in w.colab.live] == ["ep-b", "ep-a"]  # theirs are still there
    assert "ep-a" in w.output and "never touched" in w.output


def test_a_race_with_another_tool_is_retried_after_a_short_wait_with_a_fresh_listing(
    world: Callable[..., World],
) -> None:
    w = world(snapshot={"progress.log": b"x"})
    w.colab.faults["race_times"] = 1
    assert w.launcher.run() == 0
    first, second = w.colab.allocations
    assert first["coexist"] == [] and second["coexist"] == ["ep-race-1"]  # re-listed, then named
    assert first["output"].name == "attempt1" and second["output"].name == "attempt2"
    assert w.clock.sleeps.count(launcher.ALLOCATION_WAIT_S) == 1
    assert "another tool allocated at the same instant (attempt 1/5)" in w.output


def test_the_race_is_retried_a_bounded_number_of_times_and_nothing_is_uploaded(
    world: Callable[..., World],
) -> None:
    w = world()
    w.colab.faults["race_times"] = 99
    assert w.launcher.run() == lp.EXIT_FAILED
    assert len(w.colab.allocations) == launcher.ALLOCATION_ATTEMPTS
    assert not [e for e in w.events if e.startswith("upload:")]
    assert "no allocation after 5 attempts" in w.output


def test_six_live_runtimes_leave_no_room_and_nothing_is_allocated(
    world: Callable[..., World],
) -> None:
    live = [{"endpoint": f"ep-{i}", "accelerator": "L4", "session": None} for i in range(6)]
    w = world(live=live)
    assert w.launcher.run() == lp.EXIT_USAGE
    assert w.colab.allocations == [] and "allows 6 in total" in w.output


@pytest.mark.parametrize(
    "ack, problem",
    [
        ({"status": "FAILED"}, "status"),
        ({"remote_guard": False}, "guards"),
        ({"local_guard": None}, "guards"),
        ({"session_id": "someone-else"}, "session"),
        ({"gpu": "NVIDIA T4"}, "gpu"),
        ({"deadline_epoch": EPOCH - 10}, "deadline"),
        ({"deadline_epoch": EPOCH + 10 * 3600}, "deadline"),
    ],
)
def test_an_acknowledgement_that_does_not_match_stops_the_launch_and_releases(
    world: Callable[..., World], ack: dict, problem: str
) -> None:
    w = world()
    w.colab.faults["ack"] = ack
    assert w.launcher.run() == lp.EXIT_FAILED
    assert f"not acceptable: {problem}" in w.output
    assert not [e for e in w.events if e.startswith("upload:")]
    assert "stop" in w.events and "guards:local" in w.events  # the guard is told to release


def test_a_failed_allocation_still_stops_the_session_and_signals_the_guard(
    world: Callable[..., World],
) -> None:
    w = world()
    w.colab.faults["allocate_error"] = (
        "guarded allocation failed: 412 -- the account's GPU slots are full"
    )
    assert w.launcher.run() == lp.EXIT_FAILED
    assert "stop" in w.events and "guards:local" in w.events  # an allocation may have half-happened
    assert "GPU slots are full" in w.output and "keepalive:start" not in w.events
    assert "rescue_log" not in w.events  # there was no driver to rescue a log from


def test_a_listing_that_fails_stops_before_anything_is_allocated(
    world: Callable[..., World],
) -> None:
    w = world()
    w.colab.faults["list_error"] = True
    assert w.launcher.run() == lp.EXIT_FAILED
    assert w.colab.allocations == [] and "stop" not in w.events  # nothing was allocated


def test_the_wall_clock_deadline_comes_from_the_acknowledgement(
    world: Callable[..., World],
) -> None:
    w = world()
    w.launcher.allocate()
    remaining = 120 * 60 - 90  # the fake allocates 90 s "ago"
    assert w.launcher.wall_end == pytest.approx(
        w.clock.now + remaining - launcher.DEADLINE_MARGIN_S
    )
    assert w.launcher.endpoint == "ep-ours" and "immutable" in w.output


# --------------------------------------------------------------------------- the keep-alive


def test_the_keep_alive_is_checked_on_every_poll(world: Callable[..., World]) -> None:
    w = world(snapshot={"progress.log": b"x"})
    assert w.launcher.run() == 0
    polls = w.colab.polls["pre"] + w.colab.polls["post"]
    assert w.keepalive.checks == polls and polls >= 4


def test_a_keep_alive_that_gives_up_means_a_lost_runtime_and_a_resume_hint(
    world: Callable[..., World],
) -> None:
    rows = {f"full/gen/{LLAMA}/A_R.jsonl": b'{"uid": "u"}\n'}
    w = world(snapshot=rows, pre_go=[{"state": "stage", "rows_total": 5}], lost_after=3)
    assert w.launcher.run() == lp.EXIT_LOST
    assert "treated as gone" in w.output
    assert w.events.index("keepalive:stop") < w.events.index("stop")  # released, not abandoned
    resume = f"{COLAB_DIR / 'launch.sh'} --arm {LLAMA} --resume-from {w.plan.run_dir}"
    assert resume in w.output  # the rows pulled so far are the starting point of the next run


def test_a_vanished_session_is_a_lost_runtime_at_once_not_after_ten_failures(
    world: Callable[..., World],
) -> None:
    w = world(pre_go=[{"state": "stage", "rows_total": 5}])
    w.colab.faults["gone_after"] = 2
    assert w.launcher.run() == lp.EXIT_LOST
    assert "no longer knows session" in w.output and "no readable status" not in w.output
    assert w.events.count("stop") == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"pre_go": [{"state": "final", "final": done("FAILED", "x")}]},
        {"validate_error": ("smoke", lp.ValidationFailed("bad rows"))},
        {"pre_go": [{"state": "stage", "stale_s": 40 * 60}]},
    ],
    ids=["driver failed", "bad smoke rows", "stalled"],
)
def test_the_keep_alive_stops_on_every_exit_path(
    world: Callable[..., World], kwargs: dict[str, Any]
) -> None:
    w = world(**kwargs)
    w.launcher.run()
    assert w.events.index("keepalive:stop") < w.events.index("stop")


# --------------------------------------------------------------------------- the deadline


def test_the_driver_stops_itself_well_before_the_guards_deadline(
    world: Callable[..., World],
) -> None:
    w = world(minutes=120.0, snapshot={"progress.log": b"x"})
    assert w.plan.max_minutes == 110.0
    assert w.launcher.run() == 0
    script = w.colab.uploads["pmc_start.py"].decode()
    assert "'--max-minutes', '110'" in script and "'--stall-min', '25'" in script
    assert "'--sync-s', '60'" in script and "'--grace-s', '300'" in script


def test_the_guards_deadline_ends_the_watch_with_a_last_pull_and_a_release(
    world: Callable[..., World],
) -> None:
    w = world(
        minutes=31.0,
        snapshot={f"full/gen/{LLAMA}/A_R.jsonl": b'{"uid": "u"}\n'},
        pre_go=[{"state": "stage", "rows_total": 1}, {"state": "stage", "rows_total": 2}],
    )
    assert w.launcher.run() == lp.EXIT_STALLED
    assert "guards' deadline is near" in w.output
    assert w.events.index("pull") < w.events.index("stop")
    assert "--resume-from" in w.output
    assert w.clock.now < 1000.0 + 31 * 60  # it stopped before the guards would have


# --------------------------------------------------------------------------- gates and failures


def test_smoke_rows_that_fail_validation_never_get_go(world: Callable[..., World]) -> None:
    w = world(validate_error=("smoke", lp.ValidationFailed("A_R: a row has the wrong prompt_hash")))
    assert w.launcher.run() == lp.EXIT_FAILED
    assert "upload:pmc_go" not in w.events and "stop" in w.events
    assert "wrong prompt_hash" in w.output and "validate:full" not in w.events


def test_a_driver_that_ends_failed_is_pulled_released_and_its_log_shown(
    world: Callable[..., World],
) -> None:
    final = done("FAILED", "EQUIVALENCE FAIL: 9/10 identical on cuda")
    w = world(
        pre_go=[{"state": "equivalence"}, {"state": "final", "final": final}],
        snapshot={"progress.log": b"line 1\nline 2: the mismatch\n"},
    )
    assert w.launcher.run() == lp.EXIT_FAILED
    assert w.events.count("stop") == 1
    assert "validate:smoke" not in w.events and "validate:full" not in w.events
    assert "line 2: the mismatch" in w.output and "EQUIVALENCE FAIL" in w.output
    assert (w.plan.run_dir / "progress.log").is_file()


@pytest.mark.parametrize(
    "outcome, code", [("STALLED", 3), ("TIMEOUT", 3), ("GO_TIMEOUT", 1), ("ABORTED", 1)]
)
def test_final_statuses_map_to_exit_codes(
    world: Callable[..., World], outcome: str, code: int
) -> None:
    w = world(pre_go=[{"state": "final", "final": done(outcome, "why")}])
    assert w.launcher.run() == code and "stop" in w.events


def test_a_vm_reported_stall_stops_the_run_after_the_25_minute_limit(
    world: Callable[..., World],
) -> None:
    quiet = world(
        pre_go=[{"state": "stage", "rows_total": 7, "stale_s": 24 * 60}, {"state": "awaiting_go"}]
    )
    assert quiet.launcher.run() == 0  # 24 minutes of silence is not a stall yet
    w = world(
        pre_go=[{"state": "stage", "rows_total": 7, "stale_s": 40 * 60, "stage": "smoke/gen-A R"}]
    )
    assert w.launcher.run() == lp.EXIT_STALLED
    assert "validate:smoke" not in w.events and "upload:pmc_go" not in w.events
    assert "no progress for 40 min" in w.output and "stop" in w.events


def test_waiting_for_go_is_not_a_stall(world: Callable[..., World]) -> None:
    w = world(pre_go=[{"state": "awaiting_go", "stale_s": 3600}])
    assert w.launcher.run() == 0


def test_a_vm_that_stops_answering_is_lost_and_still_released(world: Callable[..., World]) -> None:
    w = world()
    w.colab.faults["download_fails"] = True
    assert w.launcher.run() == lp.EXIT_LOST
    assert w.events.count("stop") == 1 and "rescue_log" in w.events
    assert w.events.index("rescue_log") < w.events.index("stop")
    assert w.output.count("no readable status from the VM") == launcher.LOST_AFTER_FAILS
    assert (w.plan.run_dir / core.DRIVER_LOG).read_text().startswith("Traceback")


def test_a_stopped_heartbeat_is_a_lost_runtime(world: Callable[..., World]) -> None:
    w = world(pre_go=[{"state": "stage", "rows_total": 3, "freeze": True}], lost_s=300.0)
    assert w.launcher.run() == lp.EXIT_LOST
    assert "heartbeat stopped" in w.output and "stop" in w.events


def test_a_status_of_another_run_counts_as_no_status(world: Callable[..., World]) -> None:
    w = world(pre_go=[{"state": "stage", "run_id": "someone-else"}])
    assert w.launcher.run() == lp.EXIT_LOST


# --------------------------------------------------------------------------- every exit path releases


def test_ctrl_c_releases_the_runtime(world: Callable[..., World]) -> None:
    w = world()
    polls = []

    def interrupting_sleep(seconds: float) -> None:
        polls.append(seconds)
        if len(polls) == 2:
            raise KeyboardInterrupt

    w.launcher._sleep = interrupting_sleep
    assert w.launcher.run() == lp.EXIT_INTERRUPTED
    assert w.events.count("stop") == 1 and "guards:local" in w.events


def test_a_bug_in_the_launcher_still_releases_the_runtime(world: Callable[..., World]) -> None:
    w = world(validate_error=("smoke", RuntimeError("bug in validate")))
    with pytest.raises(RuntimeError, match="bug in validate"):
        w.launcher.run()
    assert "stop" in w.events and "keepalive:stop" in w.events


def test_a_start_cell_that_reports_nothing_stops_the_launch(world: Callable[..., World]) -> None:
    w = world()
    w.colab.faults["exec_output"] = "PMC_START_FAILED rc=1: FileNotFoundError: pmc_driver.py"
    assert w.launcher.run() == lp.EXIT_FAILED
    assert "stop" in w.events and "did not report a started driver" in w.output
    assert "FileNotFoundError" in w.output


LOST_CELL = "colab exec failed: timed out after 240 s"


def start_events(w: World) -> list[str]:
    return [e for e in w.events if e == "exec" or e.startswith("absent:")]


def test_a_start_cell_lost_before_it_ran_is_re_sent_once(world: Callable[..., World]) -> None:
    w = world(snapshot={"progress.log": b"x"})
    w.colab.faults.update(exec_script=[ExecTimeout(LOST_CELL)], log_absent=True)
    assert w.launcher.run() == lp.EXIT_OK, w.output
    assert start_events(w) == ["exec", "absent:pmc_driver.log", "exec"]
    assert w.output.count("start cell not delivered (driver log absent); re-sending once") == 1
    assert "driver started: PMC_DRIVER_STARTED pid=4242" in w.output


def test_a_start_cell_without_a_marker_is_re_sent_when_the_driver_log_is_absent(
    world: Callable[..., World],
) -> None:
    w = world(snapshot={"progress.log": b"x"})
    w.colab.faults.update(exec_script=["[colab] Connection was lost.\n"], log_absent=True)
    assert w.launcher.run() == lp.EXIT_OK, w.output
    assert start_events(w) == ["exec", "absent:pmc_driver.log", "exec"]


def test_a_start_cell_whose_driver_log_exists_is_never_re_sent(world: Callable[..., World]) -> None:
    w = world()
    w.colab.faults.update(exec_script=[ExecTimeout(LOST_CELL)], log_absent=False)
    assert w.launcher.run() == lp.EXIT_FAILED
    assert start_events(w) == ["exec", "absent:pmc_driver.log"]
    assert "re-sending" not in w.output and f"FAILED: {LOST_CELL}" in w.output
    # the release path of today: the log rescued, the keep-alive stopped, the runtime released
    assert w.events.index("rescue_log") < w.events.index("keepalive:stop") < w.events.index("stop")
    assert "guards:local" in w.events


def test_a_second_lost_start_cell_fails_the_launch_and_still_releases(
    world: Callable[..., World],
) -> None:
    w = world()
    w.colab.faults.update(
        exec_script=[ExecTimeout(LOST_CELL), ExecTimeout(LOST_CELL)], log_absent=True
    )
    assert w.launcher.run() == lp.EXIT_FAILED
    assert start_events(w) == ["exec", "absent:pmc_driver.log", "exec"]  # one re-send, no more
    assert w.output.count("re-sending once") == 1 and f"FAILED: {LOST_CELL}" in w.output
    assert w.events.index("keepalive:stop") < w.events.index("stop") and "guards:local" in w.events


def test_a_start_cell_that_works_is_sent_once_and_nothing_is_probed(
    world: Callable[..., World],
) -> None:
    w = world(snapshot={"progress.log": b"x"})
    assert w.launcher.run() == lp.EXIT_OK
    assert start_events(w) == ["exec"]


def test_a_release_that_fails_is_loud_tells_both_guards_and_is_retried_once(
    world: Callable[..., World],
) -> None:
    w = world(pre_go=[{"state": "final", "final": done("FAILED", "x")}])
    w.colab.faults["stop_ok"] = False
    w.launcher.run()
    assert w.events.count("stop") >= 2  # tried again on the way out
    assert "guards:remote+local" in w.events  # a failed stop asks the guard INSIDE the runtime too
    assert (
        "FAILED for session pmc-sweep-test" in w.output
        and "colab stop -s pmc-sweep-test" in w.output
    )


def test_an_endpoint_that_is_still_live_after_stop_is_reported_and_signalled(
    world: Callable[..., World],
) -> None:
    w = world(pre_go=[{"state": "final", "final": done("FAILED", "x")}])
    w.colab.faults["still_live"] = True
    w.launcher.run()
    assert "STILL LIVE" in w.output and "guards:remote+local" in w.events
    assert w.events.count("stop") >= 2  # every later release tries again


def test_a_release_that_cannot_be_verified_says_so(world: Callable[..., World]) -> None:
    w = world(pre_go=[{"state": "final", "final": done("FAILED", "x")}])
    w.launcher.allocate()
    w.colab.faults["list_error"] = True
    w.launcher.release()
    assert "release not verified" in w.output


def test_a_gated_arm_without_a_token_fails_before_anything_is_allocated(
    world: Callable[..., World],
) -> None:
    w = world(token=None)
    assert w.launcher.run() == lp.EXIT_USAGE
    assert w.events == []


# --------------------------------------------------------------------------- the token


def test_the_token_is_substituted_into_an_uploaded_script_and_that_local_copy_is_deleted(
    world: Callable[..., World], monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[tuple[int, int, bool]] = []
    real_private_file = launcher.private_file

    @contextlib.contextmanager
    def spying(name: str, content: str) -> Iterator[Path]:
        with real_private_file(name, content) as path:
            seen.append(
                (path.stat().st_mode & 0o777, path.parent.stat().st_mode & 0o777, TOKEN in content)
            )
            yield path

    monkeypatch.setattr(launcher, "private_file", spying)
    before = set(Path(tempfile.gettempdir()).glob("pmc_launch_*"))
    w = world(snapshot={"progress.log": b"log\n"})
    assert w.launcher.run() == 0
    assert TOKEN.encode() in w.colab.uploads["pmc_start.py"]  # delivered, in the file
    assert seen[0] == (0o600, 0o700, True)  # the substituted script: 0600 in a 0700 directory
    assert not w.colab.upload_paths["pmc_start.py"].exists()  # the local copy is gone
    assert set(Path(tempfile.gettempdir()).glob("pmc_launch_*")) == before
    assert "HF token substituted: True" in w.output and "local copy deleted" in w.output


def test_the_executed_cell_is_fixed_text_and_the_token_is_nowhere_else(
    world: Callable[..., World],
) -> None:
    w = world(snapshot={"progress.log": b"log\n"})
    assert w.launcher.run() == 0
    assert w.colab.cell == lp.render_exec_cell(w.plan)  # the only cell it ever runs
    assert TOKEN not in w.colab.cell and TOKEN not in w.output
    for path in w.tmp_path.rglob("*"):
        if path.is_file() and path.name != "bundle.tar.gz":
            assert TOKEN.encode() not in path.read_bytes(), path
    assert all(
        TOKEN.encode() not in data
        for name, data in w.colab.uploads.items()
        if name != "pmc_start.py"
    )
    assert "pmc_hf_token" not in w.events  # no separate token upload exists any more


def test_a_public_arm_substitutes_no_token_and_never_reads_one(world: Callable[..., World]) -> None:
    w = world(arm="qwen35_08b")
    assert w.launcher.run() == 0
    script = w.colab.uploads["pmc_start.py"].decode()
    assert "TOKEN = None" in script and w.token_reads == []
    assert "HF token substituted: False" in w.output


def sandbox(tmp_path: Path, token: str | None) -> tuple[lp.Plan, Path]:
    """A 'VM': a content folder with a driver that records its arguments and then exits."""
    content = tmp_path / "content"
    content.mkdir()
    (content / core.DRIVER_UPLOAD).write_text(
        "import json, sys, os\n"
        "open(os.path.join(os.path.dirname(__file__), 'driver_ran.json'), 'w').write(\n"
        "    json.dumps({'argv': sys.argv[1:], 'sid': os.getsid(0) != os.getppid()}))\n"
    )
    plan = lp.Plan(
        arm=ARM, gpu="L4", session=SESSION, run_id="r1", run_dir=tmp_path / "run",
        bundle=tmp_path / "b", driver_path=tmp_path / "d.py", content_root=content,
    )  # fmt: skip
    script = plan.start_script
    script.write_text(lp.render_start_script(plan, False, token))
    return plan, script


def test_the_start_script_writes_the_token_file_starts_the_driver_detached_and_deletes_itself(
    tmp_path: Path,
) -> None:
    plan, script = sandbox(tmp_path, TOKEN)
    done_ = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True, timeout=60, check=False
    )
    assert done_.returncode == 0 and done_.stdout.startswith("PMC_DRIVER_STARTED pid=")
    token_file = plan.layout.token_file
    assert token_file.read_text() == TOKEN and token_file.stat().st_mode & 0o777 == 0o600
    assert not script.exists()  # the script that held the token is gone
    assert TOKEN not in done_.stdout and TOKEN not in done_.stderr
    deadline = time.monotonic() + 20
    while not (plan.content_root / "driver_ran.json").exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    ran = json.loads((plan.content_root / "driver_ran.json").read_text())
    assert ran["argv"][:2] == ["--arm", ARM] and "--stall-min" in ran["argv"]
    assert TOKEN not in json.dumps(ran)  # not on the driver's command line either


def test_the_start_script_without_a_token_writes_no_token_file(tmp_path: Path) -> None:
    plan, script = sandbox(tmp_path, None)
    done_ = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True, timeout=60, check=False
    )
    assert done_.returncode == 0 and not plan.layout.token_file.exists()


def run_cell(plan: lp.Plan) -> str:
    done_ = subprocess.run(
        [sys.executable, "-c", lp.render_exec_cell(plan)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    return done_.stdout + done_.stderr


def test_the_cell_prints_the_marker_or_one_masked_line_and_never_the_token(tmp_path: Path) -> None:
    plan, script = sandbox(tmp_path, TOKEN)
    assert run_cell(plan).startswith("PMC_DRIVER_STARTED pid=")
    script.write_text(f"raise RuntimeError('boom {TOKEN} boom')\n")  # a start script that fails
    shown = run_cell(plan)
    assert shown.startswith("PMC_START_FAILED rc=1: RuntimeError: boom ***")
    assert TOKEN not in shown
    script.unlink()  # a start script that is missing
    assert "PMC_START_FAILED" in run_cell(plan) and TOKEN not in run_cell(plan)


# --------------------------------------------------------------------------- args, resume, pulls


def test_driver_args_follow_the_plan(tmp_path: Path) -> None:
    plan = lp.Plan(
        arm=LLAMA, gpu="L4", session="s", run_id="r1", run_dir=tmp_path, bundle=tmp_path,
        driver_path=tmp_path, stall_s=30 * 60 + lp.STALL_MARGIN_S, minutes=100,
    )  # fmt: skip
    args = lp.driver_args(plan, with_resume=False)
    assert args[args.index("--stall-min") + 1] == "30"
    assert args[args.index("--max-minutes") + 1] == "90"
    assert args[args.index("--grace-s") + 1] == str(lp.GRACE_S)
    assert args[args.index("--sync-s") + 1] == "60"
    assert "--full-limit" not in args and "--resume" not in args
    more = lp.driver_args(replace(plan, full_limit=3, driver_extra=("--no-pip",)), True)
    assert more[more.index("--full-limit") + 1] == "3" and "--no-pip" in more
    assert more[more.index("--resume") + 1] == "/content/pmc_resume.tar.gz"


def test_resume_uploads_the_earlier_generation_rows_only(
    world: Callable[..., World], tmp_path: Path
) -> None:
    earlier = tmp_path / "earlier" / "full" / "gen" / LLAMA
    earlier.mkdir(parents=True)
    for name in ("A_R", "B_R", "gate_R", "esc_prompts_R"):
        (earlier / f"{name}.jsonl").write_text('{"uid": "u"}\n')
    w = world(resume_from=tmp_path / "earlier")
    assert w.launcher.run() == 0
    assert "upload:pmc_resume.tar.gz" in w.events
    resume = tmp_path / "resume.tar.gz"
    resume.write_bytes(w.colab.uploads["pmc_resume.tar.gz"])
    with tarfile.open(resume, "r:gz") as archive:
        assert sorted(archive.getnames()) == [
            f"full/gen/{LLAMA}/A_R.jsonl",
            f"full/gen/{LLAMA}/B_R.jsonl",
        ]
    assert "'--resume'" in w.colab.uploads["pmc_start.py"].decode()


def test_resume_needs_rows_to_resume_from(tmp_path: Path) -> None:
    with pytest.raises(lp.PreflightError, match="no generation files"):
        lp.build_resume_tar(tmp_path, LLAMA, tmp_path / "x.tar.gz")


def test_a_pull_never_replaces_rows_with_fewer_rows(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    kept_file = run_dir / "full" / "gen" / LLAMA / "A_R.jsonl"
    kept_file.parent.mkdir(parents=True)
    kept_file.write_text("1\n2\n3\n")
    shorter = tar_bytes(
        {
            f"full/gen/{LLAMA}/A_R.jsonl": b"1\n",
            "progress.log": b"newer log\n",
            f"full/gen/{LLAMA}/B_R.jsonl": b"1\n",
        },
        tmp_path / "s.tar.gz",
    )
    kept = lp.merge_snapshot(shorter, run_dir, tmp_path / "scratch")
    assert kept == [f"full/gen/{LLAMA}/A_R.jsonl"]
    assert kept_file.read_text() == "1\n2\n3\n"
    assert (run_dir / "progress.log").read_text() == "newer log\n"
    assert (run_dir / "full" / "gen" / LLAMA / "B_R.jsonl").read_text() == "1\n"
    longer = tar_bytes({f"full/gen/{LLAMA}/A_R.jsonl": b"1\n2\n3\n4\n"}, tmp_path / "l.tar.gz")
    assert lp.merge_snapshot(longer, run_dir, tmp_path / "scratch") == []
    assert kept_file.read_text().count("\n") == 4


def test_an_unreadable_pull_keeps_the_last_good_copy(world: Callable[..., World]) -> None:
    w = world(snapshot={"progress.log": b"x"})
    (w.plan.run_dir / ".pull").mkdir(parents=True)
    (w.plan.run_dir / "progress.log").write_text("last good\n")
    w.colab.snapshot = None
    original = w.colab.download

    def corrupt(remote: Path, local: Path, timeout_s: float | None = None) -> bool:
        if remote.name == "results.tar.gz":
            local.write_bytes(b"not a tarball")
            return True
        return original(remote, local, timeout_s)

    w.colab.download = corrupt  # type: ignore[method-assign]
    assert w.launcher.pull_results() is False
    assert (w.plan.run_dir / "progress.log").read_text() == "last good\n"
    assert "unreadable" in w.output


def test_the_hf_token_comes_from_the_environment_or_the_hub_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    assert lp.read_token({}) is None
    (tmp_path / ".cache" / "huggingface").mkdir(parents=True)
    (tmp_path / ".cache" / "huggingface" / "token").write_text(TOKEN + "\n")
    assert lp.read_token({}) == TOKEN
    assert lp.read_token({"HF_TOKEN": " other "}) == "other"


# --------------------------------------------------------------------------- plan and command line


def args_for(tmp_path: Path, *extra: str) -> Any:
    return launcher.build_parser().parse_args(
        ["--arm", LLAMA, "--out-root", str(tmp_path / "out"), *extra]
    )


def test_make_plan_names_a_new_directory_a_sweep_session_and_the_guard_deadline(
    tmp_path: Path,
) -> None:
    plan = launcher.make_plan(args_for(tmp_path, "--gpu", "a100"), now=0.0)
    assert plan.gpu == "A100" and plan.run_dir.parent == tmp_path / "out"
    assert plan.run_dir.name.startswith("llama3b_")
    assert plan.session.startswith("pmc-sweep-llama3b-")  # sweep-fast-v1 needs 'sweep' in it
    assert not plan.session.startswith("sweep-")  # acl2027's keep-alive pings those: not ours
    assert plan.minutes == 120.0 and plan.max_minutes == 110.0 and plan.poll_s == 60.0
    assert plan.stall_s == 25 * 60 + lp.STALL_MARGIN_S
    plan.run_dir.mkdir(parents=True)
    with pytest.raises(lp.PreflightError, match="always writes a new directory"):
        launcher.make_plan(args_for(tmp_path), now=0.0)


@pytest.mark.parametrize("gpu", ["V100", "tpu", "T4", "B200", ""])
def test_only_the_gpus_sweep_fast_allocates_are_accepted(tmp_path: Path, gpu: str) -> None:
    with pytest.raises(SystemExit):
        args_for(tmp_path, "--gpu", gpu)


def test_g4_is_a_sweep_fast_gpu_proven_by_its_nvidia_smi_name(tmp_path: Path) -> None:
    assert lp.GPUS == ("L4", "A100", "H100", "G4")
    assert launcher.make_plan(args_for(tmp_path, "--gpu", "g4"), now=0.0).gpu == "G4"
    for name in ("NVIDIA G4", "NVIDIA RTX PRO 6000 Blackwell Server Edition", "NVIDIA Blackwell"):
        assert lp.gpu_matches("G4", name), name  # acl2027's guard_proof.GPU_NAME_PATTERNS
    assert not lp.gpu_matches("G4", "NVIDIA L4")
    assert not lp.gpu_matches("A100", "NVIDIA RTX PRO 6000 Blackwell Server Edition")
    assert lp.gpu_matches("A100", "NVIDIA A100-SXM4-40GB") and lp.gpu_matches("L4", "NVIDIA L4")


def test_every_gpu_offered_is_one_the_guard_script_allocates() -> None:
    def choices(script: Path) -> set[str]:
        match = re.search(r"--accelerator['\"],\s*choices=\[([^\]]*)\]", script.read_text())
        return set(re.findall(r"['\"](\w+)['\"]", match[1]))

    assert set(lp.GPUS) <= choices(TESTS / "fake_safety" / "launch_session.py")
    real = colab_calls.SAFETY_DIR / "launch_session.py"
    if not real.is_file():
        pytest.skip("acl2027's launch_session.py is not on this machine")
    assert set(lp.GPUS) <= choices(real)


def test_a_g4_launch_accepts_the_ack_that_names_the_rtx_pro_6000(
    world: Callable[..., World],
) -> None:
    w = world(snapshot={"progress.log": b"x"})
    w.plan = replace(w.plan, gpu="G4")
    w.launcher.plan = w.plan
    w.colab.faults["ack"] = {"gpu": "NVIDIA RTX PRO 6000 Blackwell Server Edition"}
    assert w.launcher.run() == lp.EXIT_OK, w.output
    assert w.colab.allocations[0]["accelerator"] == "G4"
    assert "guards armed on NVIDIA RTX PRO 6000 Blackwell Server Edition" in w.output


def test_an_l4_launch_refuses_an_ack_that_proves_a_g4(world: Callable[..., World]) -> None:
    w = world()
    w.colab.faults["ack"] = {"gpu": "NVIDIA RTX PRO 6000 Blackwell Server Edition"}
    assert w.launcher.run() == lp.EXIT_FAILED and "not acceptable: gpu" in w.output
    assert not [e for e in w.events if e.startswith("upload:")] and "stop" in w.events


@pytest.mark.parametrize("minutes", ["10", "361", "0", "-5"])
def test_the_guard_deadline_stays_within_the_policy(tmp_path: Path, minutes: str) -> None:
    with pytest.raises(lp.PreflightError, match="--minutes must be 30-360"):
        launcher.make_plan(args_for(tmp_path, "--minutes", minutes))


@pytest.mark.parametrize(
    "session, message",
    [
        ("_lead", "session name"),
        ("has space", "session name"),
        ("x" * 60, "session name"),
        ("a/b", "session name"),
        ("pmc-llama3b", "must contain 'sweep'"),
        ("sweep-pmc-llama3b", "must not start with 'sweep-'"),
    ],
)
def test_session_names_are_plain_and_ours(tmp_path: Path, session: str, message: str) -> None:
    with pytest.raises(lp.PreflightError, match=message):
        launcher.make_plan(args_for(tmp_path, "--session", session))


def test_an_unknown_arm_is_refused() -> None:
    with pytest.raises(SystemExit):
        launcher.build_parser().parse_args(["--arm", "gpt5"])


def test_resume_from_must_hold_rows_for_the_arm(tmp_path: Path) -> None:
    with pytest.raises(lp.PreflightError, match="has no full/gen/llama3b"):
        launcher.make_plan(args_for(tmp_path, "--resume-from", str(tmp_path / "nowhere")))


# --------------------------------------------------------------------------- the dry run


@pytest.fixture
def fake_account(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[dict[str, str], Path]:
    """Environment for the real wrapper over the fakes: a CLI that exists, guard scripts with
    the real flags, and an account with two other tools' runtimes."""
    home = tmp_path / "fake_home"
    home.mkdir()
    (home / "endpoints.json").write_text(
        json.dumps(
            [
                {"endpoint": "ep-1", "accelerator": "L4", "session": None},
                {"endpoint": "ep-2", "accelerator": "A100", "session": None},
            ]
        )
    )
    monkeypatch.setenv("FAKE_COLAB_HOME", str(home))
    env = {
        **os.environ, "COLAB": f"{sys.executable} {TESTS / 'fake_colab.py'}", "COLAB_PY": sys.executable,
        "COLAB_SAFETY_DIR": str(TESTS / "fake_safety"), "COLAB_CLIENT_FACTORY": "fake_state:make",
        "PYTHONPATH": str(TESTS), "HOME": str(tmp_path), "HF_TOKEN": TOKEN,
    }  # fmt: skip
    return env, home


def test_the_dry_run_lists_the_account_shows_the_exact_command_and_touches_nothing(
    tmp_path: Path, fake_account: tuple[dict, Path], capsys: pytest.CaptureFixture
) -> None:
    env, home = fake_account
    bundle = tmp_path / "bundle.tar.gz"
    bundle.write_bytes(b"x")
    code = launcher.main(
        ["--arm", LLAMA, "--dry-run", "--out-root", str(tmp_path / "out"), "--bundle", str(bundle),
         "--driver", str(tmp_path / "drv" / "driver.py")], env=env)  # fmt: skip
    shown = capsys.readouterr().out
    assert "DRY RUN: nothing is allocated, uploaded or spent" in shown
    assert "meta-llama/Llama-3.2-3B-Instruct" in shown and "deadline 120 min" in shown
    for check in ("bundle", "token", "colab cli", "guards", "account"):
        assert f"{check:<10} OK" in shown, shown
    assert "live       ep-1 (L4, another tool's): --coexist-endpoint" in shown
    assert "live       ep-2 (A100, another tool's): --coexist-endpoint" in shown
    command = next(line for line in shown.splitlines() if line.startswith("  would run  "))
    assert "launch_session.py --session pmc-sweep-llama3b-" in command
    assert "--accelerator L4 --minutes 120 --sweep-fast" in command
    assert "--coexist-endpoint ep-1 --coexist-endpoint ep-2 --output " in command
    assert code == lp.EXIT_OK
    assert not (tmp_path / "out").exists()  # no run directory
    assert not (home / "calls.jsonl").exists()  # not one CLI verb
    assert not list(home.glob("*/session.json"))  # nothing allocated


def test_the_dry_run_of_a_g4_launch_names_the_g4_accelerator_and_allocates_nothing(
    tmp_path: Path, fake_account: tuple[dict, Path], capsys: pytest.CaptureFixture
) -> None:
    env, home = fake_account
    bundle = tmp_path / "bundle.tar.gz"
    bundle.write_bytes(b"x")
    code = launcher.main(
        ["--arm", "qwen35_9b", "--gpu", "G4", "--dry-run", "--out-root", str(tmp_path / "out"),
         "--bundle", str(bundle), "--driver", str(tmp_path / "drv" / "driver.py")], env=env)  # fmt: skip
    shown = capsys.readouterr().out
    assert code == lp.EXIT_OK, shown
    assert "gpu        G4, session pmc-sweep-qwen35-9b-" in shown
    assert "--accelerator G4 --minutes 120 --sweep-fast" in shown
    assert not (tmp_path / "out").exists() and not (home / "calls.jsonl").exists()


def test_the_dry_run_tells_our_own_leftover_runtime_from_another_tools_session(
    tmp_path: Path, fake_account: tuple[dict, Path], capsys: pytest.CaptureFixture
) -> None:
    env, home = fake_account
    rows = [
        {"endpoint": "ep-mine", "accelerator": "L4", "session": "pmc-sweep-llama3b-old"},
        {"endpoint": "ep-acl", "accelerator": "A100", "session": "sweep-gemma4-e2b"},
        {"endpoint": "ep-browser", "accelerator": "T4", "session": None},
    ]
    (home / "endpoints.json").write_text(json.dumps(rows))
    for row in rows[:2]:  # the CLI's store knows the sessions bound to these two endpoints
        (home / row["session"]).mkdir()
        (home / row["session"] / "session.json").write_text(
            json.dumps({"name": row["session"], "endpoint": row["endpoint"], "accelerator": "L4"})
        )
    bundle = tmp_path / "b.tar.gz"
    bundle.write_bytes(b"x")
    launcher.main(
        ["--arm", "qwen35_08b", "--dry-run", "--out-root", str(tmp_path / "out"),
         "--bundle", str(bundle), "--driver", str(tmp_path / "d.py")], env=env)  # fmt: skip
    shown = capsys.readouterr().out
    assert "ep-mine (L4, our earlier session pmc-sweep-llama3b-old)" in shown
    assert "ep-acl (A100, another tool's session sweep-gemma4-e2b)" in shown
    assert "ep-browser (T4, another tool's)" in shown
    assert (
        "--coexist-endpoint ep-acl --coexist-endpoint ep-browser --coexist-endpoint ep-mine"
        in shown
    )


def test_the_dry_run_refuses_a_full_account(
    tmp_path: Path, fake_account: tuple[dict, Path], capsys: pytest.CaptureFixture
) -> None:
    env, home = fake_account
    rows = [{"endpoint": f"ep-{i}", "accelerator": "L4", "session": None} for i in range(6)]
    (home / "endpoints.json").write_text(json.dumps(rows))
    bundle = tmp_path / "b.tar.gz"
    bundle.write_bytes(b"x")
    code = launcher.main(
        ["--arm", "qwen35_08b", "--dry-run", "--out-root", str(tmp_path / "out"),
         "--bundle", str(bundle), "--driver", str(tmp_path / "d.py")], env=env)  # fmt: skip
    shown = capsys.readouterr().out
    assert code == lp.EXIT_USAGE and "account    NOT READY" in shown
    assert "6 runtimes are live; sweep-fast-v1 allows 6 in total" in shown


def test_the_dry_run_names_what_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    env = {"HOME": str(tmp_path), "COLAB": str(tmp_path / "no-colab"), "COLAB_PY": str(tmp_path / "no-py"),
           "COLAB_SAFETY_DIR": str(tmp_path / "no-safety")}  # fmt: skip
    code = launcher.main(
        ["--arm", LLAMA, "--dry-run", "--out-root", str(tmp_path / "out"),
         "--bundle", str(tmp_path / "missing.tar.gz"), "--driver", str(tmp_path / "d.py")], env=env)  # fmt: skip
    shown = capsys.readouterr().out
    assert code == lp.EXIT_USAGE
    for check in ("bundle", "token", "colab cli"):
        assert f"{check:<10} NOT READY" in shown
    assert "0.8.0 Colab CLI is not at" in shown and "no Hugging Face token" in shown
    assert not (tmp_path / "out").exists()


def test_launch_sh_hands_its_arguments_to_the_launcher() -> None:
    done_ = subprocess.run(
        [str(COLAB_DIR / "launch.sh"), "--help"],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done_.returncode == 0 and "--resume-from" in done_.stdout and "--minutes" in done_.stdout


def test_launch_sh_does_not_block_buffer_its_progress_lines() -> None:
    """Redirected to a pipe or a file, a block-buffered launcher shows nothing for an hour."""
    assert "export PYTHONUNBUFFERED=1" in (COLAB_DIR / "launch.sh").read_text()


# --------------------------------------------------------------------------- real driver files


class DriverBackedColab(FakeColab):
    """A fake whose status.json and results.tar.gz are the files a real driver run left behind."""

    def __init__(self, events: list[str], layout: Any) -> None:
        super().__init__(events, pre_go=[{"state": "stage"}])
        self.layout = layout

    def download(self, remote: Path, local: Path, timeout_s: float | None = None) -> bool:
        source = {
            "status.json": self.layout.status_path,
            "results.tar.gz": self.layout.sync_tar,
        }.get(remote.name)
        if source is None or not source.is_file():
            return False
        shutil.copyfile(source, local)
        return True


def test_the_launcher_reads_what_the_real_driver_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Schema check between the two halves: a real driver run (stub agent) is served to the
    launcher file by file; the status it reads and the tarball it merges are the driver's own."""
    harness = Harness(tmp_path, monkeypatch)
    driven = harness.run("--limit", "2", "--run", "smoke")
    assert driven.code == 0
    plan = lp.Plan(
        arm=ARM, gpu="L4", session=SESSION, run_id="t-1", run_dir=tmp_path / "run",
        bundle=harness.bundle, driver_path=COLAB_DIR / "driver.py", run="smoke", device="cpu",
        poll_s=0.0,
    )  # fmt: skip
    events: list[str] = []
    seen: list[str] = []
    la = launcher.Launcher(
        plan, DriverBackedColab(events, driven.layout), FakeKeepAlive(events),
        sleep=lambda s: None, out=seen.append, validate=lambda *a: (events.append("validate") or REPORT),
        read_token_fn=lambda: None, now=lambda: EPOCH,
    )  # fmt: skip
    assert la.run() == lp.EXIT_OK
    assert [e for e in events if e not in ("live", "pull")] == [  # released first, judged after
        "allocate", "keepalive:start", "upload:bundle.tar.gz", "upload:pmc_driver.py",
        "upload:pmc_driver_core.py", "upload:pmc_start.py", "exec", "keepalive:stop", "stop",
        "guards:local", "validate",
    ]  # fmt: skip
    pulled = plan.run_dir
    mine = pulled / "smoke" / "gen" / ARM / "A_R.jsonl"
    assert mine.read_text() == (driven.layout.gen_dir("smoke") / ARM / "A_R.jsonl").read_text()
    assert (pulled / "progress.log").is_file() and (pulled / "environment.json").is_file()
    assert json.loads((pulled / "status.json").read_text())["final"]["status"] == "SMOKE_ONLY_DONE"
    assert any("SMOKE_ONLY_DONE" in line for line in seen)


# --------------------------------------------------------------------------- the whole chain


def test_the_whole_chain_through_the_fake_cli_leaves_the_token_nowhere_but_the_vm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """launcher -> guarded allocation (fake launch_session) -> real keep-alive process (fake
    client) -> uploads and `colab exec` through the fake CLI -> start script on the 'VM' -> a
    stand-in driver -> status polling -> GO -> final pull -> release. The fake CLI keeps the
    history the real one keeps (full cell code and output; only paths for files): the token must
    not be in it, nor in anything else on the Mac."""
    before = set(Path(tempfile.gettempdir()).glob("pmc_launch_*"))
    home = tmp_path / "fake_home"
    home.mkdir()
    monkeypatch.setenv("FAKE_COLAB_HOME", str(home))
    (home / "endpoints.json").write_text(
        json.dumps([{"endpoint": "ep-theirs", "accelerator": "A100", "session": None}])
    )
    drv = tmp_path / "drv"
    drv.mkdir()
    shutil.copyfile(TESTS / "fake_driver.py", drv / "driver.py")
    shutil.copyfile(COLAB_DIR / core.CORE_UPLOAD, drv / core.CORE_UPLOAD)
    env = {
        **os.environ, "COLAB": f"{sys.executable} {TESTS / 'fake_colab.py'}", "COLAB_PY": sys.executable,
        "COLAB_SAFETY_DIR": str(TESTS / "fake_safety"), "COLAB_CLIENT_FACTORY": "fake_state:make",
        "PYTHONPATH": str(TESTS), "FAKE_COLAB_HOME": str(home), "HOME": str(tmp_path),
    }  # fmt: skip
    from colab_calls import Colab, KeepAliveProcess

    plan = lp.Plan(
        arm=LLAMA, gpu="L4", session=SESSION, run_id="chain-1", run_dir=tmp_path / "run",
        bundle=make_bundle(tmp_path), driver_path=drv / "driver.py", device="cpu",
        content_root=home / SESSION / "content", poll_s=0.3, minutes=120,
    )  # fmt: skip
    plan.run_dir.mkdir()
    monkeypatch.setattr(launcher, "INSTALL_ROOT", tmp_path / "install")
    monkeypatch.setattr(launcher, "PULL_S", 0)
    lines: list[str] = []
    validated: list[str] = []

    def validate(arm: str, run_dir: Path, phase: str, limit: int | None, device: str) -> dict:
        validated.append(phase)
        assert (run_dir / phase / "gen" / arm / "A_R.jsonl").is_file()  # the pulled rows
        return REPORT

    la = launcher.Launcher(
        plan, Colab(env, SESSION), KeepAliveProcess(env, SESSION, plan.run_dir, interval_s=0.2),
        validate=validate, read_token_fn=lambda: TOKEN, out=lines.append,
    )  # fmt: skip
    assert la.run() == lp.EXIT_OK, "\n".join(lines)
    assert validated == ["smoke", "full"]
    verbs = [json.loads(line)[0] for line in (home / "calls.jsonl").read_text().splitlines()]
    own = [v for v in verbs if v != "exec"]  # the keep-alive's cells interleave
    assert own[:4] == ["upload", "upload", "upload", "upload"] and "exec" in verbs
    assert verbs[-1] == "stop" and "new" not in verbs
    assert (plan.run_dir / "guard" / "attempt1" / "ack.json").is_file()
    assert (plan.run_dir / "guard" / "attempt1" / "local.done").is_file()  # the guard was released
    assert json.loads((home / "endpoints.json").read_text()) == [
        {"endpoint": "ep-theirs", "accelerator": "A100", "session": None}  # theirs: untouched
    ]
    pings = {
        json.loads(r)["url"] for r in (home / "keepalive_requests.jsonl").read_text().splitlines()
    }
    assert len(pings) == 1 and "ep-theirs" not in next(iter(pings))  # only our endpoint was pinged
    assert (plan.run_dir / "keepalive.log").read_text().count(" ok") >= 1
    # the token reached the VM through the uploaded script (and nowhere on the Mac afterwards)
    progress = (plan.run_dir / "progress.log").read_text()
    assert "HF token received" in progress and TOKEN not in progress
    history = (home / "history" / f"{SESSION}.jsonl").read_text()
    assert "execution" in history and "file_operation" in history  # it IS the real CLI's shape
    assert TOKEN not in history
    leaked = [
        str(path)
        for path in list(tmp_path.rglob("*")) + list(home.rglob("*"))
        if path.is_file() and TOKEN.encode() in path.read_bytes()
    ]
    assert leaked == [], leaked  # not in a log, a receipt, a cell, a script copy or a download
    assert not (home / SESSION / "content" / "pmc_start.py").exists()  # deleted on the 'VM' too
    assert set(Path(tempfile.gettempdir()).glob("pmc_launch_*")) == before  # no local copy left


# --------------------------------------------------------------------------- adopted browser runtime


def bridge_dir(tmp_path: Path, now: float = EPOCH, **changes: Any) -> Path:
    """What browser_bridge.py leaves after adopting: browser-adoption.json and ack.json."""
    folder = tmp_path / "bridge"
    folder.mkdir(exist_ok=True)
    deadline = now + 3 * 3600
    ack = {
        "status": "ARMED", "session_id": "browser-l4", "nonce": "n-1", "deadline_epoch": deadline,
        "gpu": "NVIDIA L4", "remote_guard": True, "local_guard": True,
        "remote_done": "/content/acl_job.done",
    }  # fmt: skip
    adoption = {
        "status": "ADOPTED", "session_id": "browser-l4", "endpoint": "ep-ours", "nonce": "n-1",
        "deadline_epoch": deadline,
    }  # fmt: skip
    for key, value in changes.items():
        (adoption if key.startswith("a_") else ack)[key.removeprefix("a_")] = value
    (folder / "browser-adoption.json").write_text(json.dumps(adoption))
    (folder / "ack.json").write_text(json.dumps(ack))
    return folder


def adopt_plan(tmp_path: Path, *extra: str, **changes: Any) -> lp.Plan:
    folder = bridge_dir(tmp_path, **changes)
    return launcher.make_plan(args_for(tmp_path, "--adopt", str(folder), *extra), now=EPOCH)


def adopted_world(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **kwargs: Any
) -> World:
    plan = adopt_plan(tmp_path)
    w = World(
        tmp_path, monkeypatch, live=[{"endpoint": "ep-ours", "accelerator": "L4", "session": plan.session}],
        adopt=plan.adopt, adoption=plan.adoption, minutes=plan.minutes, **kwargs,
    )  # fmt: skip
    w.plan = replace(w.plan, session=plan.session)
    w.launcher.plan = w.plan
    return w


def test_a_valid_adoption_gives_a_plan_named_by_the_bridge(tmp_path: Path) -> None:
    plan = adopt_plan(tmp_path)
    assert plan.session == "browser-l4" and plan.gpu == "L4" and plan.minutes == 180.0
    assert plan.adoption["endpoint"] == "ep-ours" and plan.adoption["remote_done"] == "/content/acl_job.done"
    assert plan.max_minutes == 170.0  # the driver stops itself before the bridge's deadline


def test_an_adopted_session_needs_no_sweep_in_its_name_but_not_a_sweep_prefix(
    tmp_path: Path,
) -> None:
    assert adopt_plan(tmp_path).session == "browser-l4"
    with pytest.raises(lp.PreflightError, match="must not start with 'sweep-'"):
        adopt_plan(tmp_path, session_id="sweep-x", a_session_id="sweep-x")


def test_a_session_flag_that_differs_from_the_bridge_is_refused(tmp_path: Path) -> None:
    with pytest.raises(lp.PreflightError, match="does not match the adopted session"):
        adopt_plan(tmp_path, "--session", "other-name")
    assert adopt_plan(tmp_path, "--session", "browser-l4").session == "browser-l4"


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"session_id": "someone-else"}, "session name"),
        ({"deadline_epoch": EPOCH - 5, "a_deadline_epoch": EPOCH - 5}, "deadline in the future"),
        ({"gpu": "NVIDIA A100-SXM4-40GB"}, "gpu L4"),
        ({"status": "RETRYING"}, "ack status ARMED"),
        ({"a_status": "PENDING"}, "adoption status ADOPTED"),
        ({"nonce": "n-2"}, "nonce"),
        ({"remote_guard": False}, "guards"),
        ({"remote_done": "/etc/passwd"}, "remote_done path"),
    ],
)
def test_an_adoption_that_is_not_ours_not_l4_or_expired_is_refused(
    tmp_path: Path, changes: dict, message: str
) -> None:
    with pytest.raises(lp.PreflightError, match=message):
        adopt_plan(tmp_path, **changes)


def test_a_t4_adoption_is_taken_from_intent_json_and_checked_against_the_ack(
    tmp_path: Path,
) -> None:
    folder = bridge_dir(tmp_path, gpu="Tesla T4")
    (folder / "intent.json").write_text(json.dumps({"accelerator": "T4"}))
    plan = launcher.make_plan(args_for(tmp_path, "--adopt", str(folder)), now=EPOCH)
    assert plan.gpu == "T4"
    with pytest.raises(lp.PreflightError, match="the adopted runtime is T4"):
        launcher.make_plan(args_for(tmp_path, "--adopt", str(folder), "--gpu", "A100"), now=EPOCH)
    (folder / "ack.json").write_text(
        json.dumps({**json.loads((folder / "ack.json").read_text()), "gpu": "NVIDIA L4"})
    )
    with pytest.raises(lp.PreflightError, match="gpu T4"):
        launcher.make_plan(args_for(tmp_path, "--adopt", str(folder)), now=EPOCH)


def test_a_missing_adoption_file_is_refused(tmp_path: Path) -> None:
    with pytest.raises(lp.PreflightError, match="cannot read"):
        launcher.make_plan(args_for(tmp_path, "--adopt", str(tmp_path / "none")), now=EPOCH)


def test_an_adopted_launch_never_allocates_and_runs_the_same_flow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = adopted_world(tmp_path, monkeypatch, snapshot={"progress.log": b"log\n"})
    assert w.launcher.run() == lp.EXIT_OK
    assert "allocate" not in w.events and w.colab.allocations == []
    assert w.events[:3] == ["live", "keepalive:start", "upload:bundle.tar.gz"]
    assert w.events.index("validate:smoke") < w.events.index("upload:pmc_go")
    assert "validate:full" in w.events and "adopting the browser runtime" in w.output


def test_adopted_release_touches_the_bridges_done_files_around_colab_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = adopted_world(tmp_path, monkeypatch, snapshot={"progress.log": b"log\n"})
    assert w.launcher.run() == lp.EXIT_OK
    tail = w.events[w.events.index("upload:pmc_go") :]
    assert tail.index("keepalive:stop") < tail.index("touch_remote:/content/acl_job.done")
    assert tail.index("touch_remote:/content/acl_job.done") < tail.index("stop")
    assert tail.index("stop") < tail.index("guards:local")  # local.done of the bridge's folder
    assert w.events.count("stop") == 1 and "guards:remote+local" not in w.events


def test_an_adopted_expired_ack_at_launch_time_stops_and_releases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = adopted_world(tmp_path, monkeypatch)
    w.clock.now += 4 * 3600  # the deadline passed between planning and launch
    assert w.launcher.run() == lp.EXIT_FAILED
    assert "not acceptable: deadline" in w.output
    assert not any(e.startswith("upload:") for e in w.events) and "stop" in w.events


def test_the_real_colab_touch_remote_runs_one_short_exec(tmp_path: Path) -> None:
    from colab_calls import Colab

    calls: list[list[str]] = []

    def run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, "PMC_DONE_TOUCHED\n", "")

    colab = Colab({"COLAB": "colab"}, "browser-l4", run, lock_path=tmp_path / "lock")
    assert colab.touch_remote("/content/acl_job.done")
    assert "exec" in calls[0] and "--timeout" in calls[0]
    assert "browser-l4" in calls[0] and "-f" in calls[0]


def test_the_adopted_dry_run_validates_the_file_and_prints_the_plan_without_a_listing_of_ours(
    tmp_path: Path, fake_account: tuple[dict, Path], capsys: pytest.CaptureFixture
) -> None:
    env, home = fake_account
    folder = bridge_dir(tmp_path, now=time.time(), a_endpoint="ep-1")
    # the fixture's account holds ep-1 as another tool's runtime; the adoption names it
    (folder / "browser-adoption.json").write_text(
        json.dumps({**json.loads((folder / "browser-adoption.json").read_text()), "endpoint": "ep-1"})
    )
    bundle = tmp_path / "bundle.tar.gz"
    bundle.write_bytes(b"x")
    code = launcher.main(
        ["--arm", LLAMA, "--dry-run", "--adopt", str(folder), "--out-root", str(tmp_path / "out"),
         "--bundle", str(bundle), "--driver", str(tmp_path / "drv" / "driver.py")], env=env)  # fmt: skip
    shown = capsys.readouterr().out
    assert code == lp.EXIT_OK, shown
    assert "adopted" in shown and "ep-1" in shown and "colab stop -s browser-l4" in shown
    assert "would run" not in shown and "launch_session" not in shown
    assert not (tmp_path / "out").exists()
    assert not (home / "calls.jsonl").exists()
