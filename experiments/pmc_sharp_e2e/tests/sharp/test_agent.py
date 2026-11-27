"""Unit tests of e2e.agent's file/wiring logic: no model, no MPS. The local runner is replaced by a
fake that returns scripted outputs, so every generation, gate and resume path runs on CPU in
milliseconds. SHARP is loaded through e2e.sharp_bridge (never e2e.pmc_bridge)."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from e2e import agent, config, policy
from e2e.sharp_bridge import vab, vab_colab_batch

EXPERIMENT_ROOT = Path(__file__).resolve().parents[2]
ARM = "qwen35_08b"
MODEL_ID = "Qwen/Qwen3.5-0.8B"
ROW_KEYS = {
    "uid",
    "phase",
    "prompt_hash",
    "model_id",
    "output",
    "n_prompt_tok",
    "n_gen_tok",
    "hit_cap",
    "sec",
}

IMPORT_PROBE = """
import sys
import e2e.agent
print(sorted(m for m in ("torch", "transformers", "e2e.pmc_bridge") if m in sys.modules))
"""

GROUNDED = "[search_images(query='a dog on the beach')]"
UNGROUNDED = "[search_images(query='a cat on the sofa')]"


def hypotheses(best: str) -> list[str]:
    """A 5-best list: the 1-best, then four variants that all contain it (so a call copied from the
    1-best is grounded in every hypothesis, yet the 1-best differs from the others)."""
    return [best] + [f"{best} {tail}" for tail in ("please", "today", "now", "again")]


# uid -> (5 hypotheses, scripted A output)
N_ITEMS = {
    "irrelevance_0": (hypotheses("calculate the area of a triangle"), "NONE"),
    "irrelevance_1": (hypotheses("solve the quadratic equation"), UNGROUNDED),
    "irrelevance_2": (hypotheses("a dog on the beach"), GROUNDED),
}
R_ITEMS = {
    "r1_10": ("Find pictures of", "A single young giraffe eats from a grassy field.", True),
    "r2_20": ("Show me photos of", "ocean showing a boat sailing on the waters", True),
    "r3_30": ("Search my photos for", "Two dogs play in the snow.", False),  # no N-best yet
}


def write_nbest(path: Path, uid: str, texts: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    candidates = [{"text": text, "rank": rank} for rank, text in enumerate(texts)]
    path.write_text(json.dumps({"utt_id": uid, "candidates": candidates}))


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Manifests, N-bests and an empty GEN_DIR under tmp_path, wired into e2e.config."""
    results, gen, nbest_r = tmp_path / "results", tmp_path / "gen", tmp_path / "nbest_R"
    monkeypatch.setattr(config, "RESULTS_DIR", results)
    monkeypatch.setattr(config, "GEN_DIR", gen)
    monkeypatch.setattr(config, "NBEST_R_DIR", nbest_r)

    n_rows = []
    for uid, (texts, _) in N_ITEMS.items():
        path = tmp_path / "nbest_N" / f"{uid}.json"
        write_nbest(path, uid, texts)
        n_rows.append({"uid": uid, "query": texts[0], "nbest_path": str(path)})
    write_jsonl(results / "manifest_N.jsonl", n_rows)

    r_rows = []
    for uid, (carrier, gold_caption, has_nbest) in R_ITEMS.items():
        r_rows.append({"uid": uid, "carrier": carrier, "gold_caption": gold_caption})
        if has_nbest:
            write_nbest(nbest_r / f"{uid}.json", uid, hypotheses(gold_caption.rstrip(".")))
    write_jsonl(results / "manifest_R.jsonl", r_rows)
    return tmp_path


class FakeRunner:
    """Stands in for LocalRunner: scripted outputs keyed by a substring of the prompt."""

    constructed = 0
    script: dict[str, str] = {}
    default_output = GROUNDED
    capped: set[str] = set()  # prompts containing one of these hit the token cap

    def __init__(self, arm: str) -> None:
        type(self).constructed += 1
        self.arm = arm
        self.prompts: list[str] = []

    def generate(self, prompt: str) -> agent.Generation:
        self.prompts.append(prompt)
        output = next(
            (out for needle, out in type(self).script.items() if needle in prompt),
            type(self).default_output,
        )
        capped = any(needle in prompt for needle in type(self).capped)
        return agent.Generation(output, 100 + len(prompt) % 7, 128 if capped else 12, capped, 0.25)


@pytest.fixture
def fake_runner(monkeypatch: pytest.MonkeyPatch) -> type[FakeRunner]:
    FakeRunner.constructed = 0
    FakeRunner.script = {}
    FakeRunner.default_output = GROUNDED
    FakeRunner.capped = set()
    monkeypatch.setattr(agent, "LocalRunner", FakeRunner)
    return FakeRunner


def script_a_outputs(fake: type[FakeRunner]) -> None:
    """A outputs of N_ITEMS: keyed on each item's transcript, which is in its prompt."""
    fake.script = {
        "User query: calculate the area": N_ITEMS["irrelevance_0"][1],
        "User query: solve the quadratic": N_ITEMS["irrelevance_1"][1],
        "User query: a dog on the beach": N_ITEMS["irrelevance_2"][1],
    }


def rows_of(arm: str, name: str) -> list[dict]:
    return agent.read_jsonl(agent.phase_path(arm, name))


# --------------------------------------------------------------------------- inputs


def test_load_candidates_returns_none_while_the_file_is_missing(tmp_path: Path) -> None:
    assert agent.load_candidates(tmp_path / "absent.json", "u") is None


def test_load_candidates_refuses_a_malformed_nbest(tmp_path: Path) -> None:
    short = tmp_path / "short.json"
    write_nbest(short, "u", ["a", "b", "c", "d"])
    with pytest.raises(ValueError, match="5-best list"):
        agent.load_candidates(short, "u")
    other = tmp_path / "other.json"
    write_nbest(other, "someone_else", ["a"] * 5)
    with pytest.raises(ValueError, match="5-best list"):
        agent.load_candidates(other, "u")


def test_transcripts_carry_the_carrier_only_for_r(workspace: Path) -> None:
    r_item = agent.load_manifest("R")[0]
    r_transcripts = agent.transcripts_for("R", r_item)
    assert len(r_transcripts) == 5
    assert all(t.startswith("Find pictures of a ") for t in r_transcripts)
    assert r_transcripts[0] == "Find pictures of a single young giraffe eats from a grassy field"
    assert r_transcripts[1].endswith("grassy field please")
    n_item = agent.load_manifest("N")[0]
    assert agent.transcripts_for("N", n_item) == hypotheses("calculate the area of a triangle")


def test_transcripts_are_none_until_the_r_nbest_exists(workspace: Path) -> None:
    pending = agent.load_manifest("R")[2]
    assert agent.transcripts_for("R", pending) is None


def test_prompt_a_is_the_official_bfcl_prompt_on_the_goldless_record() -> None:
    prompt = agent.prompt_a("irrelevance_0", "calculate the area")
    assert prompt == vab.build_bfcl_prompt(
        {"id": "irrelevance_0", "functions": config.TOOLS}, "calculate the area"
    )
    assert "search_images" in prompt and "search_audio" in prompt
    assert prompt.endswith("User query: calculate the area\n")


def test_textoracle_prompt_puts_the_gold_caption_behind_the_carrier(workspace: Path) -> None:
    item = agent.load_manifest("R")[0]
    prompt = agent.textoracle_prompt(item)
    assert prompt.endswith(
        "User query: Find pictures of a single young giraffe eats from a grassy field.\n"
    )
    assert "expected_tool_call" not in prompt


# --------------------------------------------------------------------------- generation


def test_gen_a_writes_one_complete_row_per_item(workspace: Path, fake_runner: type) -> None:
    script_a_outputs(fake_runner)
    assert agent.gen_a(ARM, "N", None) == 0
    rows = rows_of(ARM, "A_N")
    assert [row["uid"] for row in rows] == list(N_ITEMS)
    assert [row["output"] for row in rows] == [out for _, out in N_ITEMS.values()]
    for row in rows:
        assert set(row) == ROW_KEYS
        assert row["phase"] == "A_N"
        assert row["model_id"] == MODEL_ID == vab_colab_batch.MODELS[ARM]
        assert row["hit_cap"] is False and row["n_gen_tok"] == 12 and row["sec"] == 0.25
    first_prompt = agent.prompt_a("irrelevance_0", "calculate the area of a triangle")
    assert rows[0]["prompt_hash"] == vab.prompt_hash(first_prompt, MODEL_ID)


def test_a_capped_generation_is_flagged_in_its_row(workspace: Path, fake_runner: type) -> None:
    fake_runner.capped = {"User query: solve the quadratic"}
    agent.gen_a(ARM, "N", None)
    rows = {row["uid"]: row for row in rows_of(ARM, "A_N")}
    assert rows["irrelevance_1"]["hit_cap"] is True and rows["irrelevance_1"]["n_gen_tok"] == 128
    assert rows["irrelevance_0"]["hit_cap"] is False


def test_gen_a_r_uses_the_first_carrier_prefixed_hypothesis(
    workspace: Path, fake_runner: type
) -> None:
    assert agent.gen_a(ARM, "R", None) == agent.EXIT_INCOMPLETE  # r3_30 has no N-best yet
    rows = rows_of(ARM, "A_R")
    assert [row["uid"] for row in rows] == ["r1_10", "r2_20"]
    expected = agent.prompt_a(
        "r1_10", "Find pictures of a single young giraffe eats from a grassy field"
    )
    assert rows[0]["prompt_hash"] == vab.prompt_hash(expected, MODEL_ID)


def test_gen_a_resumes_without_loading_a_model_when_nothing_is_pending(
    workspace: Path, fake_runner: type
) -> None:
    agent.gen_a(ARM, "N", None)
    assert fake_runner.constructed == 1
    before = agent.phase_path(ARM, "A_N").read_text()
    agent.gen_a(ARM, "N", None)
    assert fake_runner.constructed == 1
    assert agent.phase_path(ARM, "A_N").read_text() == before


def test_gen_a_limit_then_resume_completes_the_phase(workspace: Path, fake_runner: type) -> None:
    agent.gen_a(ARM, "N", 1)
    assert [row["uid"] for row in rows_of(ARM, "A_N")] == ["irrelevance_0"]
    agent.gen_a(ARM, "N", None)
    assert [row["uid"] for row in rows_of(ARM, "A_N")] == list(N_ITEMS)


def test_a_row_from_another_prompt_is_an_error_not_a_skip(
    workspace: Path, fake_runner: type
) -> None:
    agent.gen_a(ARM, "N", None)
    write_nbest(
        Path(agent.load_manifest("N")[0]["nbest_path"]),
        "irrelevance_0",
        ["a different first hypothesis"] * 5,
    )
    with pytest.raises(agent.StaleRowError, match="irrelevance_0"):
        agent.gen_a(ARM, "N", None)


def test_a_torn_last_line_is_skipped_and_its_uid_generated_again(
    workspace: Path, fake_runner: type
) -> None:
    agent.gen_a(ARM, "N", 2)
    path = agent.phase_path(ARM, "A_N")
    with path.open("a") as handle:
        handle.write('{"uid": "irrelevance_2", "phase": "A_N", "prom')  # killed mid-write
    agent.gen_a(ARM, "N", None)
    lines = path.read_text().splitlines()
    assert len(lines) == 4  # 2 good, 1 torn, 1 regenerated
    assert [json.loads(line)["uid"] for line in lines if line.endswith("}")] == list(N_ITEMS)


def test_progress_is_printed_every_twenty_rows(
    workspace: Path, fake_runner: type, capsys: pytest.CaptureFixture[str]
) -> None:
    jobs = [agent.Job(f"u{i}", f"prompt {i}") for i in range(45)]
    assert agent.generate_phase(ARM, "A_N", jobs, lambda: FakeRunner(ARM)) == (45, 0)
    out = capsys.readouterr().out
    assert "20/45 written" in out and "40/45 written" in out and "45/45 written" not in out
    assert "done, 45 written, 0 skipped" in out


def test_gen_textoracle_uses_every_r_item_with_a_gold_caption(
    workspace: Path, fake_runner: type
) -> None:
    assert agent.gen_textoracle(ARM, None) == 0
    rows = rows_of(ARM, "A_textoracle_R")
    assert [row["uid"] for row in rows] == list(R_ITEMS)  # needs no ASR
    assert all(row["phase"] == "A_textoracle_R" for row in rows)
    item = agent.load_manifest("R")[1]
    assert rows[1]["prompt_hash"] == vab.prompt_hash(agent.textoracle_prompt(item), MODEL_ID)


# --------------------------------------------------------------------------- gate and B


def test_gate_set_writes_decisions_and_prompts_for_the_plain_gate_set(
    workspace: Path, fake_runner: type
) -> None:
    script_a_outputs(fake_runner)
    agent.gen_a(ARM, "N", None)
    assert agent.gate_set(ARM, "N") == 0

    gates = {row["uid"]: row for row in rows_of(ARM, "gate_N")}
    assert list(gates) == list(N_ITEMS)
    assert gates["irrelevance_0"] == {
        "uid": "irrelevance_0",
        "parse_A": None,
        "plain": {"escalate": True, "reasons": ["schema:unparseable"]},
        "a1": {"escalate": False, "reasons": []},
    }
    assert gates["irrelevance_1"]["parse_A"] == {
        "name": "search_images",
        "args": {"query": "a cat on the sofa"},
    }
    assert gates["irrelevance_1"]["plain"] == gates["irrelevance_1"]["a1"]
    assert gates["irrelevance_1"]["plain"]["reasons"] == ["ungrounded:query"]
    assert gates["irrelevance_2"]["plain"] == {"escalate": False, "reasons": []}

    prompts = {row["uid"]: row for row in rows_of(ARM, "esc_prompts_N")}
    assert list(prompts) == ["irrelevance_0", "irrelevance_1"]  # the plain-gate set
    expected = policy.escalation_prompt(
        policy.record("irrelevance_1"), hypotheses("solve the quadratic equation"), UNGROUNDED
    )
    assert prompts["irrelevance_1"]["prompt"] == expected
    assert prompts["irrelevance_1"]["prompt_hash"] == vab.prompt_hash(expected, MODEL_ID)
    assert "search_audio" in expected and "expected_tool_call" not in expected


def test_gate_set_covers_only_the_items_that_have_an_a_output(
    workspace: Path, fake_runner: type
) -> None:
    agent.gen_a(ARM, "N", 1)
    agent.gate_set(ARM, "N")
    assert [row["uid"] for row in rows_of(ARM, "gate_N")] == ["irrelevance_0"]


def test_gate_set_gates_r_items_on_their_carrier_prefixed_transcripts(
    workspace: Path, fake_runner: type
) -> None:
    fake_runner.default_output = (
        "[search_images(query='a single young giraffe eats from a grassy field')]"
    )
    agent.gen_a(ARM, "R", None)
    agent.gate_set(ARM, "R")
    gates = {row["uid"]: row for row in rows_of(ARM, "gate_R")}
    assert gates["r1_10"]["plain"]["escalate"] is False  # grounded in the 1-best hypothesis
    assert gates["r2_20"]["plain"]["reasons"] == ["ungrounded:query"]  # a giraffe is not a boat


def test_gate_refuses_an_a_row_whose_prompt_no_longer_matches(
    workspace: Path, fake_runner: type
) -> None:
    agent.gen_a(ARM, "N", None)
    path = agent.phase_path(ARM, "A_N")
    rows = agent.read_jsonl(path)
    write_jsonl(path, [{**rows[0], "prompt_hash": "0" * 64}, *rows[1:]])
    with pytest.raises(agent.StaleRowError, match="irrelevance_0"):
        agent.gate_set(ARM, "N")


def test_gen_b_generates_on_the_escalation_prompts_only(workspace: Path, fake_runner: type) -> None:
    script_a_outputs(fake_runner)
    agent.gen_a(ARM, "N", None)
    agent.gate_set(ARM, "N")
    fake_runner.script = {"first-pass tool call": "NONE"}
    assert agent.gen_b(ARM, "N") == 0
    rows = rows_of(ARM, "B_N")
    assert [row["uid"] for row in rows] == ["irrelevance_0", "irrelevance_1"]
    assert all(row["phase"] == "B_N" and row["output"] == "NONE" for row in rows)
    escalation = {row["uid"]: row for row in rows_of(ARM, "esc_prompts_N")}
    assert [row["prompt_hash"] for row in rows] == [
        escalation[uid]["prompt_hash"] for uid in ("irrelevance_0", "irrelevance_1")
    ]
    constructed = fake_runner.constructed
    agent.gen_b(ARM, "N")
    assert fake_runner.constructed == constructed  # resume: nothing pending


def test_gen_b_needs_the_gate_files_and_checks_their_hashes(
    workspace: Path, fake_runner: type
) -> None:
    with pytest.raises(FileNotFoundError):
        agent.gen_b(ARM, "N")
    script_a_outputs(fake_runner)
    agent.gen_a(ARM, "N", None)
    agent.gate_set(ARM, "N")
    path = agent.phase_path(ARM, "esc_prompts_N")
    rows = agent.read_jsonl(path)
    write_jsonl(path, [{**rows[0], "prompt": rows[0]["prompt"] + " tampered"}, *rows[1:]])
    with pytest.raises(agent.StaleRowError, match="irrelevance_0"):
        agent.gen_b(ARM, "N")


# --------------------------------------------------------------------------- equivalence, cli


def test_equivalence_report_counts_byte_differences() -> None:
    jobs = [agent.Job("a", "p"), agent.Job("b", "q"), agent.Job("c", "r")]
    sharp = {"a": "x", "b": "y", "c": "z"}
    same = agent.equivalence_report(ARM, "mps", jobs, sharp, dict(sharp))
    assert (same["n"], same["n_equal"], same["pass"], same["mismatches"]) == (3, 3, True, [])
    differs = agent.equivalence_report(ARM, "mps", jobs, sharp, {**sharp, "b": "y "})
    assert (differs["n_equal"], differs["pass"]) == (2, False)
    assert differs["mismatches"] == [{"uid": "b", "sharp_generate": "y", "local_runner": "y "}]
    assert differs["model_id"] == MODEL_ID and differs["max_new_tokens"] == 128


def test_equivalence_jobs_are_five_n_prompts_then_five_r_text_oracle_prompts(
    workspace: Path,
) -> None:
    extra = {f"irrelevance_{i}": (["q"] * 5, "NONE") for i in range(3, 8)}
    n_rows = agent.load_manifest("N")
    for uid, (texts, _) in extra.items():
        path = workspace / "nbest_N" / f"{uid}.json"
        write_nbest(path, uid, texts)
        n_rows.append({"uid": uid, "query": "q", "nbest_path": str(path)})
    write_jsonl(config.RESULTS_DIR / "manifest_N.jsonl", n_rows)
    r_rows = agent.load_manifest("R")
    r_rows += [
        {"uid": f"r{i}", "carrier": "Find pictures of", "gold_caption": "Cats"} for i in range(5)
    ]
    write_jsonl(config.RESULTS_DIR / "manifest_R.jsonl", r_rows)

    jobs = agent.equivalence_jobs()
    assert [job.uid for job in jobs] == [f"irrelevance_{i}" for i in range(5)] + [
        "r1_10",
        "r2_20",
        "r3_30",
        "r0",
        "r1",
    ]
    assert jobs[0].prompt == agent.prompt_a("irrelevance_0", "calculate the area of a triangle")
    assert jobs[5].prompt == agent.textoracle_prompt(r_rows[0])


def run_cli(*argv: str) -> argparse.Namespace:
    return agent.build_parser().parse_args(list(argv))


def test_cli_parses_each_command() -> None:
    args = run_cli("gen-A", "--arm", "llama3b", "--set", "R", "--limit", "10")
    assert (args.command, args.arm, args.set_name, args.limit) == ("gen-A", "llama3b", "R", 10)
    assert run_cli("gen-A", "--arm", ARM, "--set", "N").limit is None
    assert run_cli("gen-textoracle", "--arm", ARM).command == "gen-textoracle"
    assert run_cli("gate", "--arm", ARM, "--set", "N").set_name == "N"
    assert run_cli("gen-B", "--arm", ARM, "--set", "R").command == "gen-B"
    assert run_cli("equivalence").arm == ARM


@pytest.mark.parametrize(
    "argv",
    [
        ["gen-A", "--arm", ARM],  # --set missing
        ["gen-A", "--arm", "gemma4_12b", "--set", "N"],  # a SHARP model key that is not an arm here (ADDENDUM_9B made qwen35_9b an arm)
        ["gen-A", "--arm", ARM, "--set", "X"],
        ["gen-A", "--arm", ARM, "--set", "N", "--limit", "0"],
        ["gate", "--set", "N"],  # --arm missing
        ["gen-C", "--arm", ARM],
    ],
)
def test_cli_rejects_bad_arguments(argv: list[str]) -> None:
    with pytest.raises(SystemExit):
        agent.build_parser().parse_args(argv)


@pytest.mark.parametrize(
    "argv, expected",
    [
        (["gen-A", "--arm", ARM, "--set", "R", "--limit", "3"], ("gen_a", (ARM, "R", 3))),
        (["gen-textoracle", "--arm", "llama3b"], ("gen_textoracle", ("llama3b", None))),
        (["gate", "--arm", ARM, "--set", "N"], ("gate_set", (ARM, "N"))),
        (["gen-B", "--arm", ARM, "--set", "R"], ("gen_b", (ARM, "R"))),
        (["equivalence"], ("equivalence", (ARM,))),
    ],
)
def test_main_dispatches_each_command_and_returns_its_exit_code(
    argv: list[str], expected: tuple[str, tuple], monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = []
    for name in ("gen_a", "gen_textoracle", "gate_set", "gen_b", "equivalence"):
        monkeypatch.setattr(agent, name, lambda *args, _name=name: seen.append((_name, args)) or 7)
    assert agent.main(argv) == 7
    assert seen == [expected]


def test_main_sets_the_loading_environment_unless_the_caller_did(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(agent, "gate_set", lambda arm, set_name: 0)
    for name in agent.LOAD_ENVIRONMENT:  # setenv first, so teardown restores "unset"
        monkeypatch.setenv(name, "placeholder")
        monkeypatch.delenv(name)
    assert agent.main(["gate", "--arm", ARM, "--set", "N"]) == 0
    assert agent.LOAD_ENVIRONMENT["HF_DEACTIVATE_ASYNC_LOAD"] == "1"
    assert {name: os.environ[name] for name in agent.LOAD_ENVIRONMENT} == agent.LOAD_ENVIRONMENT

    monkeypatch.setenv("HF_DEACTIVATE_ASYNC_LOAD", "0")
    monkeypatch.setenv("HF_HOME", "/somewhere/else")
    agent.main(["gate", "--arm", ARM, "--set", "N"])
    assert os.environ["HF_DEACTIVATE_ASYNC_LOAD"] == "0"
    assert os.environ["HF_HOME"] == "/somewhere/else"


def test_importing_the_agent_does_not_import_torch_or_transformers() -> None:
    completed = subprocess.run(  # noqa: S603 - our own interpreter
        [sys.executable, "-c", IMPORT_PROBE],
        cwd=EXPERIMENT_ROOT,
        env={k: v for k, v in os.environ.items() if k != "PYTHONDONTWRITEBYTECODE"},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "[]"


def test_phase_files_live_under_gen_dir_by_arm(workspace: Path) -> None:
    assert agent.phase_path("llama3b", "B_R") == config.GEN_DIR / "llama3b" / "B_R.jsonl"
