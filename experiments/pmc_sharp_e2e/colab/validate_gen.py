#!/usr/bin/env python3
"""Validate a pulled Colab run on the Mac before anything is installed or sent on to the GPU.

  python colab/validate_gen.py --arm llama3b --run-dir DIR --phase {smoke,full}
                               [--limit K] [--expect-device cuda]

The generation files of DIR/<phase>/gen/<arm>/ must pass the scorer's own completeness check
(e2e.score_inputs.load_arm): a row for every manifest uid, each generated from the prompt rebuilt
HERE from the local N-bests with e2e.agent's builders (prompt_hash), both gates recomputed from the
A outputs equal the gate files, and exactly the plain-gate escalations have a B row. Besides:
the equivalence report must be 10/10 byte-identical on the expected device, and the environment
record must show the pinned transformers and huggingface_hub.

--limit K validates a smoke phase (the first K manifest items of R and N). Exit 0 and a JSON
report on the last stdout line, or exit 1 and the reason on stderr.

  python colab/validate_gen.py --stage cl --arm A --run-dir DIR --phase P [--limit K] [--prompts F]

validates turn 2 (closed loop) instead: DIR/<phase>/gen/cl/<arm>/{T2,T2R}.jsonl against the prompts
file F (default results/cl/prompts_turn2_<arm>.jsonl; --limit K: its first K unique prompts), with
colab/cl_gen.py check_rows: one T2 row per unique prompt_hash, T2R exactly for the re-query
eligible prompts whose T2 output parses INVALID (turn2.parse_turn2 with vab.parse_tool_call), the
arm's model and consistent token counts on every row; empty outputs are listed. Besides: the
equivalence report equivalence_<arm>_cl_<device>.json is a 10/10 pass, environment.json shows the
pins and the sha256 of F.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
if str(EXPERIMENT_ROOT) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_ROOT))
COLAB_DIR = Path(__file__).resolve().parent

PINNED = {"transformers": "5.14.1", "huggingface_hub": "1.26.0"}
EQUIVALENCE_N = 10
PHASES = ("smoke", "full")
STAGES = ("default", "cl")


class ValidationError(RuntimeError):
    """The pulled run is not acceptable; the message says why."""


@contextlib.contextmanager
def using_gen_dir(gen_dir: Path) -> Iterator[None]:
    """Point e2e.config.GEN_DIR (read by agent.phase_path at call time) at `gen_dir`, then back."""
    from e2e import config  # noqa: PLC0415

    previous = config.GEN_DIR
    config.GEN_DIR = gen_dir
    try:
        yield
    finally:
        config.GEN_DIR = previous


def read_json(path: Path) -> Any:
    if not path.is_file():
        raise ValidationError(f"{path} does not exist")
    return json.loads(path.read_text(encoding="utf-8"))


def check_equivalence(
    run_dir: Path, arm: str, device: str, name: str | None = None
) -> dict[str, Any]:
    from e2e import config  # noqa: PLC0415

    report = read_json(run_dir / (name or f"equivalence_{arm}_{device}.json"))
    expected = {"arm": arm, "model_id": config.BACKBONES[arm], "device": device}
    wrong = {key: report.get(key) for key, value in expected.items() if report.get(key) != value}
    if wrong or not report.get("pass") or report.get("n") != EQUIVALENCE_N:
        raise ValidationError(
            f"equivalence report is not a pass on {device}: {wrong or {'n': report.get('n')}}, "
            f"{report.get('n_equal')}/{report.get('n')} identical"
        )
    if report.get("n_equal") != report["n"] or report.get("mismatches"):
        raise ValidationError("equivalence report passes but lists mismatches")
    return {"n": report["n"], "n_equal": report["n_equal"], "device": report["device"]}


def check_environment(run_dir: Path, arm: str, device: str) -> dict[str, Any]:
    record = read_json(run_dir / "environment.json")
    if record.get("arm") != arm or record.get("device") != device:
        raise ValidationError(f"environment.json is for {record.get('arm')}/{record.get('device')}")
    versions = record.get("packages", {})
    wrong = {name: versions.get(name) for name, pin in PINNED.items() if versions.get(name) != pin}
    if wrong:
        raise ValidationError(f"environment.json: packages differ from the pins {PINNED}: {wrong}")
    facts = record.get("preflight", {})
    if device == "cuda" and not (facts.get("cuda_available") and facts.get("gpu_name")):
        raise ValidationError("environment.json shows no CUDA device")
    return {
        "torch": versions.get("torch"),
        "transformers": versions.get("transformers"),
        "huggingface_hub": versions.get("huggingface_hub"),
        "cuda": facts.get("torch_cuda"),
        "gpu": facts.get("gpu_name"),
        "python": record.get("python"),
    }


def summarize(data: Any, limit: int | None) -> dict[str, Any]:
    """Counts a human wants next to "validated": rows, escalations, token-cap hits."""
    rows = {phase: len(by_uid) for phase, by_uid in data.gen.items()}
    escalations = {
        set_name: {
            "gated": len(gates),
            "plain": sum(row["plain"]["escalate"] for row in gates.values()),
            "a1": sum(row["a1"]["escalate"] for row in gates.values()),
            "A_unparseable": sum(row["parse_A"] is None for row in gates.values()),
        }
        for set_name, gates in data.gate.items()
    }
    hit_cap = {
        phase: sum(row["hit_cap"] for row in by_uid.values()) for phase, by_uid in data.gen.items()
    }
    return {"limit": limit, "rows": rows, "escalations": escalations, "hit_cap": hit_cap}


def validate(
    arm: str, run_dir: Path, phase: str, limit: int | None, expect_device: str
) -> dict[str, Any]:
    from e2e import score_inputs  # noqa: PLC0415 - loads SHARP's src, so import it late

    gen_dir = run_dir / phase / "gen"
    if not (gen_dir / arm).is_dir():
        raise ValidationError(f"{gen_dir / arm} does not exist")
    manifests = score_inputs.load_manifests()
    if limit is not None:
        manifests = score_inputs.Manifests(manifests.r[:limit], manifests.n[:limit])
    try:
        with using_gen_dir(gen_dir):
            data = score_inputs.load_arm(arm, manifests)
    except score_inputs.CompletenessError as error:
        raise ValidationError(f"generation files are not acceptable: {error}") from error
    return {
        "arm": arm,
        "phase": phase,
        "run_dir": str(run_dir),
        "equivalence": check_equivalence(run_dir, arm, expect_device),
        "environment": check_environment(run_dir, arm, expect_device),
        **summarize(data, limit),
    }


def read_rows(path: Path) -> list[dict[str, Any]]:
    """Every row of a pulled turn-2 file: a line that does not parse is a failure here, as it
    is for e2e.score_cl."""
    if not path.is_file():
        raise ValidationError(f"{path} does not exist")
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            raise ValidationError(f"{path.name} line {number} is not JSON") from None
        if not isinstance(row, dict) or not isinstance(row.get("prompt_hash"), str):
            raise ValidationError(f"{path.name} line {number} has no prompt_hash")
        rows.append(row)
    return rows


def import_cl_gen() -> Any:
    if str(COLAB_DIR) not in sys.path:
        sys.path.insert(0, str(COLAB_DIR))
    import cl_gen  # noqa: PLC0415 - colab/cl_gen.py, the rules the rows were generated by

    return cl_gen


def validate_cl(
    arm: str, run_dir: Path, phase: str, limit: int | None, expect_device: str, prompts: Path
) -> dict[str, Any]:
    """Turn 2 of the closed loop (see the module docstring); raises ValidationError."""
    cl_gen = import_cl_gen()
    from e2e import config  # noqa: PLC0415
    from e2e.sharp_bridge import vab  # noqa: PLC0415 - loads SHARP's src

    folder = run_dir / phase / "gen" / "cl" / arm
    if not folder.is_dir():
        raise ValidationError(f"{folder} does not exist")
    try:
        every = cl_gen.load_prompts(prompts)
    except cl_gen.PromptsError as error:
        raise ValidationError(f"turn-2 prompts are not acceptable: {error}") from error
    selected = every[:limit] if limit is not None else every
    t2_rows, t2r_rows = read_rows(folder / cl_gen.T2_FILE), read_rows(folder / cl_gen.T2R_FILE)
    problems, report = cl_gen.check_rows(
        selected, t2_rows, t2r_rows, config.BACKBONES[arm], vab.parse_tool_call
    )
    if problems:
        raise ValidationError("turn-2 rows are not acceptable: " + "; ".join(problems[:8]))
    name = f"equivalence_{arm}_cl_{expect_device}.json"
    if read_json(run_dir / name).get("stage") != "cl":
        raise ValidationError(f"{name} is not a turn-2 (stage cl) equivalence report")
    digest = hashlib.sha256(prompts.read_bytes()).hexdigest()
    recorded = read_json(run_dir / "environment.json").get("cl_prompts_sha256")
    if recorded != digest:
        raise ValidationError(
            f"environment.json: the VM generated from prompts with sha256 {recorded}, "
            f"{prompts.name} here is {digest}"
        )
    return {
        "arm": arm,
        "stage": "cl",
        "phase": phase,
        "run_dir": str(run_dir),
        "prompts_file": str(prompts),
        "prompts_sha256": digest,
        "limit": limit,
        "equivalence": check_equivalence(run_dir, arm, expect_device, name),
        "environment": check_environment(run_dir, arm, expect_device),
        **report,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="validate_gen.py", description=__doc__.split("\n")[0])
    parser.add_argument("--arm", required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--phase", choices=PHASES, required=True)
    parser.add_argument("--limit", type=int, default=None, help="items per set (smoke runs)")
    parser.add_argument("--expect-device", default="cuda")
    parser.add_argument("--stage", choices=STAGES, default=STAGES[0], help="cl: turn-2 rows")
    parser.add_argument("--prompts", type=Path, default=None, help="--stage cl: prompts file")
    args = parser.parse_args(argv)
    try:
        if args.stage == "cl":
            prompts = args.prompts or import_cl_gen().default_prompts(args.arm)
            report = validate_cl(
                args.arm, args.run_dir, args.phase, args.limit, args.expect_device, prompts
            )
        else:
            report = validate(args.arm, args.run_dir, args.phase, args.limit, args.expect_device)
    except ValidationError as error:
        print(f"[validate][FAIL] {error}", file=sys.stderr)
        return 1
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
