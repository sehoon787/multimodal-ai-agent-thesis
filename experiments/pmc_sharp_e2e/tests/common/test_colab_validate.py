"""colab/validate_gen.py against the REAL e2e.agent (prompt builders, gate, escalation prompts) with a
scripted runner instead of a model. One fresh interpreter builds a synthetic run, damages copies of
it in every way a bad Colab run could be damaged, and reports which copies validate_gen accepts;
the interpreter is a subprocess because it loads SHARP's `src`."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap

import pytest
from colab_support import COLAB_DIR, EXPERIMENT_ROOT

SUBPROCESS_TIMEOUT_S = 600

PROBE = r"""
    import json, os, shutil, subprocess, sys
    from pathlib import Path

    work = Path(sys.argv[1])
    colab_dir = sys.argv[2]
    os.environ.update(
        RESULTS_DIR=str(work / "results"), NBEST_R_DIR=str(work / "nbest_R"),
        GEN_DIR=str(work / "unused_gen"), SHARP_ROOT=sys.argv[3],
    )
    sys.path.insert(0, colab_dir)
    from e2e import agent, config
    import validate_gen

    ARM = "qwen35_08b"
    GROUNDED = "[search_images(query='a dog on the beach')]"
    UNGROUNDED = "[search_images(query='a cat on the sofa')]"

    def hypotheses(best):
        return [best] + [best + " " + tail for tail in ("please", "today", "now", "again")]

    def write_nbest(path, uid, texts):
        path.parent.mkdir(parents=True, exist_ok=True)
        cands = [{"text": t, "rank": r} for r, t in enumerate(texts)]
        path.write_text(json.dumps({"utt_id": uid, "candidates": cands}))

    def write_jsonl(path, rows):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))

    n_items = {"irrelevance_0": "calculate the area of a triangle",
               "irrelevance_1": "a dog on the beach", "irrelevance_2": "a dog on the beach"}
    n_rows = []
    for uid, text in n_items.items():
        path = work / "nbest_N" / (uid + ".json")
        write_nbest(path, uid, hypotheses(text))
        n_rows.append({"uid": uid, "query": text, "nbest_path": str(path)})
    write_jsonl(work / "results" / "manifest_N.jsonl", n_rows)
    r_items = {"r1_10": ("Find pictures of", "A dog on the beach."),
               "r2_20": ("Show me photos of", "A dog on the beach."),
               "r3_30": ("Search my photos for", "A dog on the beach.")}
    r_rows = []
    for uid, (carrier, gold) in r_items.items():
        r_rows.append({"uid": uid, "carrier": carrier, "gold_caption": gold, "cocoid": 1})
        write_nbest(work / "nbest_R" / (uid + ".json"), uid, hypotheses(gold.rstrip(".")))
    write_jsonl(work / "results" / "manifest_R.jsonl", r_rows)

    class FakeRunner:
        def __init__(self, arm):
            pass
        def generate(self, prompt):
            output = UNGROUNDED if ("irrelevance_1" in prompt or "photos of a dog" in prompt) else GROUNDED
            if "calculate the area" in prompt:
                output = "[search_images]"
            return agent.Generation(output, 100, 12, False, 0.1)

    agent.LocalRunner = FakeRunner

    run = work / "run"
    for phase, limit in (("smoke", 2), ("full", None)):
        config.GEN_DIR = run / phase / "gen"
        agent.gen_a(ARM, "R", limit); agent.gen_a(ARM, "N", limit); agent.gen_textoracle(ARM, limit)
        agent.gate_set(ARM, "R"); agent.gate_set(ARM, "N")
        agent.gen_b(ARM, "R"); agent.gen_b(ARM, "N")
    (run / f"equivalence_{ARM}_cuda.json").write_text(json.dumps({
        "arm": ARM, "model_id": config.BACKBONES[ARM], "device": "cuda", "n": 10, "n_equal": 10,
        "pass": True, "mismatches": []}))
    (run / "environment.json").write_text(json.dumps({
        "arm": ARM, "device": "cuda", "python": "3.12.0",
        "packages": {"transformers": "5.14.1", "huggingface_hub": "1.26.0", "torch": "2.9.0"},
        "preflight": {"cuda_available": True, "gpu_name": "NVIDIA L4", "torch_cuda": "12.6"}}))

    def variant(name, damage=None):
        target = work / name
        shutil.copytree(run, target)
        if damage:
            damage(target)
        return target

    def edit_lines(path, edit):
        rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
        write_jsonl(path, edit(rows))

    def gen(target, name, phase="full"):
        return target / phase / "gen" / ARM / (name + ".jsonl")

    def stale_hash(t):
        edit_lines(gen(t, "A_R"), lambda rows: [{**rows[0], "prompt_hash": "0" * 64}, *rows[1:]])
    def drop_b(t):
        edit_lines(gen(t, "B_N"), lambda rows: rows[:-1])
    def flip_gate(t):
        def flip(rows):
            rows[0]["plain"]["escalate"] = not rows[0]["plain"]["escalate"]
            return rows
        edit_lines(gen(t, "gate_N"), flip)
    def extra_uid(t):
        edit_lines(gen(t, "A_R"), lambda rows: [*rows, {**rows[0], "uid": "r9_9"}])
    def bad_equivalence(t):
        path = t / f"equivalence_{ARM}_cuda.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), "pass": False, "n_equal": 9}))
    def wrong_pin(t):
        path = t / "environment.json"
        record = json.loads(path.read_text())
        record["packages"]["transformers"] = "4.40.0"
        path.write_text(json.dumps(record))
    def wrong_model(t):
        edit_lines(gen(t, "A_N"), lambda rows: [{**r, "model_id": "someone/else"} for r in rows])
    def cpu_run(t):
        record = json.loads((t / "environment.json").read_text())
        (t / "environment.json").write_text(json.dumps({**record, "device": "cpu"}))

    cases = {
        "full_ok": (variant("c_full"), "full", None, "cuda"),
        "smoke_ok": (variant("c_smoke"), "smoke", 2, "cuda"),
        "smoke_without_limit": (variant("c_smoke_nolimit"), "smoke", None, "cuda"),
        "stale_prompt_hash": (variant("c_hash", stale_hash), "full", None, "cuda"),
        "missing_b_row": (variant("c_b", drop_b), "full", None, "cuda"),
        "gate_file_differs": (variant("c_gate", flip_gate), "full", None, "cuda"),
        "uid_not_in_manifest": (variant("c_uid", extra_uid), "full", None, "cuda"),
        "equivalence_failed": (variant("c_eq", bad_equivalence), "full", None, "cuda"),
        "wrong_pin": (variant("c_pin", wrong_pin), "full", None, "cuda"),
        "wrong_model_id": (variant("c_model", wrong_model), "full", None, "cuda"),
        "expected_cpu_got_cuda_files": (variant("c_dev"), "full", None, "cpu"),
        "no_such_phase_dir": (variant("c_none", lambda t: shutil.rmtree(t / "full")), "full", None, "cuda"),
    }
    results = {}
    for name, (target, phase, limit, device) in cases.items():
        try:
            report = validate_gen.validate(ARM, target, phase, limit, device)
            results[name] = {"ok": True, "report": report}
        except validate_gen.ValidationError as error:
            results[name] = {"ok": False, "message": str(error)}

    def cli(target, phase, *extra):
        done = subprocess.run(
            [sys.executable, colab_dir + "/validate_gen.py", "--arm", ARM, "--run-dir", str(target),
             "--phase", phase, "--expect-device", "cuda", *extra],
            capture_output=True, text=True, env={**os.environ}, check=False)
        return {"code": done.returncode, "stdout": done.stdout.strip().splitlines()[-1:] if done.stdout.strip() else [],
                "stderr": done.stderr.strip()[-300:]}
    results["cli_ok"] = cli(work / "c_full", "full")
    results["cli_bad"] = cli(work / "c_hash", "full")
    print(json.dumps(results))
"""


@pytest.fixture(scope="module")
def outcomes(tmp_path_factory: pytest.TempPathFactory) -> dict:
    work = tmp_path_factory.mktemp("validate")
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"SHARP_ROOT", "RESULTS_DIR", "NBEST_R_DIR", "GEN_DIR", "PYTHONPATH"}
    }
    from e2e import config  # noqa: PLC0415 - config imports neither thesis repo

    done = subprocess.run(  # noqa: S603 - our own interpreter and probe code
        [
            sys.executable,
            "-c",
            textwrap.dedent(PROBE),
            str(work),
            str(COLAB_DIR),
            str(config.SHARP_ROOT),
        ],
        cwd=EXPERIMENT_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=SUBPROCESS_TIMEOUT_S,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout.strip().splitlines()[-1])


def test_a_complete_run_validates_and_reports_what_it_checked(outcomes: dict) -> None:
    report = outcomes["full_ok"]["report"]
    assert outcomes["full_ok"]["ok"] and report["phase"] == "full" and report["limit"] is None
    assert (
        report["rows"]["A_R"] == 3
        and report["rows"]["A_N"] == 3
        and report["rows"]["A_textoracle_R"] == 3
    )
    assert report["escalations"]["N"]["gated"] == 3 and report["escalations"]["N"]["plain"] >= 1
    assert (
        report["rows"]["B_N"] == report["escalations"]["N"]["plain"]
    )  # a B row per plain escalation
    assert report["equivalence"] == {"n": 10, "n_equal": 10, "device": "cuda"}
    assert (
        report["environment"]["transformers"] == "5.14.1"
        and report["environment"]["gpu"] == "NVIDIA L4"
    )


def test_a_smoke_run_validates_against_the_first_items_only(outcomes: dict) -> None:
    smoke = outcomes["smoke_ok"]
    assert smoke["ok"] and smoke["report"]["limit"] == 2 and smoke["report"]["rows"]["A_R"] == 2
    assert not outcomes["smoke_without_limit"]["ok"]  # the same files are incomplete as a full run
    assert "missing" in outcomes["smoke_without_limit"]["message"]


@pytest.mark.parametrize(
    "case, fragment",
    [
        ("stale_prompt_hash", "different prompt"),
        ("missing_b_row", "B_N rows"),
        ("gate_file_differs", "stored decision"),
        ("uid_not_in_manifest", "unexpected"),
        ("wrong_model_id", "model"),
        ("equivalence_failed", "equivalence report is not a pass"),
        ("wrong_pin", "pins"),
        ("expected_cpu_got_cuda_files", "does not exist"),
        ("no_such_phase_dir", "does not exist"),
    ],
)
def test_every_kind_of_damage_is_refused(outcomes: dict, case: str, fragment: str) -> None:
    assert outcomes[case]["ok"] is False
    assert fragment in outcomes[case]["message"], outcomes[case]["message"]


def test_the_command_line_says_it_in_exit_codes(outcomes: dict) -> None:
    ok, bad = outcomes["cli_ok"], outcomes["cli_bad"]
    assert ok["code"] == 0 and json.loads(ok["stdout"][0])["phase"] == "full"
    assert bad["code"] == 1 and bad["stdout"] == [] and "[validate][FAIL]" in bad["stderr"]
