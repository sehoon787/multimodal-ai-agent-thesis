"""Stand-in for acl2027's scripts/colab_safety_20261124/launch_session.py, for tests and rehearsals.

Same command line (a mistyped flag fails here as it would there), same checks and error texts for
the parts the launcher depends on, same files in --output (intent.json, local.json, ack.json,
failure.json) and the same acknowledgement line on stdout. The account is FAKE_COLAB_HOME:

    endpoints.json     every live runtime (ours and other tools')
    <session>/session.json   the session the fake `colab` CLI then knows

Switches for tests:
    FAKE_RACE=<endpoint>   the first call finds that foreign runtime live, as if another tool had
                           allocated between the launcher's listing and this script's own check
    FAKE_ALLOC_FAIL=<json> {"message", "code", "failure"}: fail after the checks, like a refused
                           assignment (the failure receipt is written, nothing stays allocated)
    FAKE_GPU_NAME=<text>   the GPU the remote guard reports (default: NVIDIA <accelerator>)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import uuid
from pathlib import Path

SWEEP_RATE_BOUND = {"L4": 3, "A100": 12, "H100": 16, "G4": 16}
SWEEP_MAX_MINUTES = 360
SWEEP_MAX_ASSIGNMENTS = 6


def home() -> Path:
    return Path(os.environ["FAKE_COLAB_HOME"])


def endpoints() -> list[dict]:
    path = home() / "endpoints.json"
    return json.loads(path.read_text()) if path.is_file() else []


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--session", required=True)
    p.add_argument("--accelerator", choices=["L4", "A100", "H100", "G4"], default="L4")
    p.add_argument("--minutes", type=float, default=120)
    p.add_argument("--llama-full", action="store_true", help="Explicit new Llama phase")
    p.add_argument("--gemma-full", action="store_true", help="Explicit new Gemma phase")
    p.add_argument("--a100-full", action="store_true", help="Explicit new single A100 phase")
    p.add_argument("--sweep-fast", action="store_true", help="Explicit sweep-fast-v1 runtime")
    p.add_argument("--coexist-endpoint", action="append", default=[],
                   help="sweep-fast-v1 only: an already active runtime endpoint to tolerate")  # fmt: skip
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--cpu-probe", action="store_true")
    p.add_argument("--allow-session", action="append", default=[])
    args = p.parse_args()
    if not args.sweep_fast:
        p.error("this stand-in only models --sweep-fast")
    if "sweep" not in args.session.lower():
        p.error("Sweep-fast policy requires a new sweep GPU session and no other policy flag")
    if not 0 < args.minutes <= SWEEP_MAX_MINUTES:
        p.error(f"Duration must be positive and at most {SWEEP_MAX_MINUTES} minutes")
    if len(set(args.coexist_endpoint)) >= SWEEP_MAX_ASSIGNMENTS:
        p.error("Too many coexisting runtimes for this policy")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "intent.json").exists():
        p.error("Use a fresh output directory; intent already exists")
    if (home() / args.session / "session.json").exists():
        p.error("Session name already exists")
    race, marker = os.environ.get("FAKE_RACE"), home() / "race_done"
    if race and not marker.exists():
        marker.touch()
        (home() / "endpoints.json").write_text(
            json.dumps([*endpoints(), {"endpoint": race, "accelerator": "L4", "session": None}])
        )
    active = endpoints()
    allowed = set(args.coexist_endpoint)
    if any(a["endpoint"] not in allowed for a in active) or len(active) >= SWEEP_MAX_ASSIGNMENTS:
        p.error("Foreign runtime or assignment count limit")
    notebook, deadline = str(uuid.uuid4()), time.time() + args.minutes * 60
    (out / "intent.json").write_text(json.dumps(dict(
        uuid=notebook, session=args.session, deadline=deadline, accelerator=args.accelerator,
        variant="GPU", duration_policy="sweep-fast-v1", output=str(out),
        per_assignment_rate_bound=SWEEP_RATE_BOUND[args.accelerator],
        maximum_assignments=SWEEP_MAX_ASSIGNMENTS,
        coexist_endpoints=sorted(args.coexist_endpoint),
    )) + "\n")  # fmt: skip
    (out / "local.json").write_text(json.dumps(dict(
        pid=os.getpid(), status="armed", deadline=deadline, notebook_uuid=notebook,
        variant="GPU", accelerator=args.accelerator,
    )) + "\n")  # fmt: skip
    failure = os.environ.get("FAKE_ALLOC_FAIL")
    if failure:
        spec = json.loads(failure)
        (out / "failure.json").write_text(json.dumps(spec.get("failure", {})) + "\n")
        (out / "local.done").touch()
        print(spec.get("message", "Guarded launch failed; inspect sanitized failure receipt"),
              file=sys.stderr)  # fmt: skip
        sys.exit(spec.get("code", 1))
    endpoint = f"gpu-{args.accelerator.lower()}-s-fake-{uuid.uuid4().hex[:12]}"
    (home() / args.session).mkdir(parents=True, exist_ok=True)
    (home() / args.session / "session.json").write_text(
        json.dumps({"name": args.session, "endpoint": endpoint, "accelerator": args.accelerator})
    )
    (home() / "endpoints.json").write_text(
        json.dumps([*active, {"endpoint": endpoint, "accelerator": args.accelerator,
                              "session": args.session}])
    )  # fmt: skip
    ack = dict(
        status="ARMED", session_id=args.session, accelerator=args.accelerator,
        duration_policy="sweep-fast-v1", per_assignment_rate_bound=SWEEP_RATE_BOUND[args.accelerator],
        resource_envelope_cu=SWEEP_RATE_BOUND[args.accelerator] * SWEEP_MAX_MINUTES // 60,
        deadline_epoch=deadline, remote_guard=True, local_guard=True, remote_pid=4242,
        local_pid=os.getpid(), remote_receipt="/content/acl_remote_guard_receipt.json",
        remote_done="/content/acl_job.done",
        gpu=os.environ.get("FAKE_GPU_NAME", f"NVIDIA {args.accelerator}"),
    )  # fmt: skip
    (out / "ack.json").write_text(json.dumps(ack, indent=2) + "\n")
    print(json.dumps(ack), flush=True)


if __name__ == "__main__":
    main()
