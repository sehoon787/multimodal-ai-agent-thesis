"""A stand-in for colab/driver.py for the launcher's whole-chain test: the arguments the launcher
passes, the files it reads (status.json, results.tar.gz, progress.log in <content root>/pmc_out/<arm>),
the HF token file and the GO handshake, and no model. It is uploaded as pmc_driver.py next to the
real pmc_driver_core.py (whose Layout it uses), exactly where the real driver would sit.

A run: states `stage` (smoke rows) -> `awaiting_go` -> (the launcher validates and uploads the GO
file) -> `stage` (full rows) -> final ALL_DONE; with --run smoke it ends SMOKE_ONLY_DONE. The token
file is consumed and deleted like the real driver does; a line says whether it was there, never
its value.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tarfile
import time
from pathlib import Path

import pmc_driver_core as core

GO_WAIT_S = 60


def main() -> int:
    parser = argparse.ArgumentParser()
    for name in ("arm", "run-id", "device", "content-root", "run", "resume"):
        parser.add_argument(f"--{name}")
    for name in ("limit", "full-limit", "grace-s", "max-minutes", "stall-min", "sync-s"):
        parser.add_argument(f"--{name}")
    args, _ = parser.parse_known_args()
    layout = core.Layout(Path(args.content_root), args.arm, args.device)
    out = layout.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "driver.pid").write_text(str(os.getpid()))
    started = time.time()
    token = layout.token_file
    note = "HF token received" if token.is_file() else "HF token not provided"
    if token.is_file():
        token.unlink()
    log = out / "progress.log"
    log.write_text(f"[driver] start arm={args.arm} run_id={args.run_id} args={sys.argv[1:]}\n")
    with log.open("a") as handle:
        handle.write(f"[driver] {note}\n")

    def write_status(state: str, rows: dict, final: dict | None = None) -> None:
        now = time.time()
        status = {
            "schema": 1, "run_id": args.run_id, "arm": args.arm, "state": state, "stage": state,
            "rows": rows, "rows_total": sum(rows.values()), "started_ts": started,
            "updated_ts": now, "progress_ts": now, "final": final,
        }  # fmt: skip
        (out / "status.json.tmp").write_text(json.dumps(status))
        (out / "status.json.tmp").replace(out / "status.json")

    def snapshot(phase: str, rows: int) -> None:
        gen = out / phase / "gen" / args.arm
        gen.mkdir(parents=True, exist_ok=True)
        (gen / "A_R.jsonl").write_text("".join(f'{{"uid": "u{i}"}}\n' for i in range(rows)))
        with tarfile.open(layout.sync_tar, "w:gz") as archive:
            for path in (log, *(out / phase / "gen" / args.arm).glob("*.jsonl")):
                archive.add(path, arcname=str(path.relative_to(out)))

    write_status("stage", {"smoke": 0, "full": 0})
    snapshot("smoke", 2)
    if args.run == "smoke":
        write_status("final", {"smoke": 2, "full": 0}, {"status": "SMOKE_ONLY_DONE", "reason": "smoke", "ts": time.time()})
        return 0
    write_status("awaiting_go", {"smoke": 2, "full": 0})
    end = time.time() + GO_WAIT_S
    while not layout.go_file.is_file() and time.time() < end:
        time.sleep(0.1)
    if not layout.go_file.is_file():
        write_status("final", {"smoke": 2, "full": 0}, {"status": "GO_TIMEOUT", "reason": "no GO", "ts": time.time()})
        return 1
    write_status("stage", {"smoke": 2, "full": 3})
    snapshot("full", 3)
    write_status("final", {"smoke": 2, "full": 3}, {"status": "ALL_DONE", "reason": "all stages finished", "ts": time.time()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
