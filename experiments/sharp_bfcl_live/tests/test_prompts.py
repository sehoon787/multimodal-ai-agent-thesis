"""prompts.py on the toy experiment: pass-1 and pass-2 rows, the pmc cl-stage contract (read by
pmc_sharp_e2e's own colab/cl_gen.py and colab/launch_plan.py), gate files bound by sha256, and
SHARP's gate decisions per frozen configuration."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from toys import A_OUTPUTS, MULTIPLE, TIMER, WEATHER, import_pmc_colab, make_experiment, record, sha256, write_nbest, write_run

from bfcl_live import prompt_gate, prompts
from bfcl_live.conditions import ARMS, SharpConfig, frozen_config, nbest_track
from bfcl_live.records import GoldFieldError, gold_free, offered_call_record
from bfcl_live.sharp_bridge import bfcl_stage3, vab, vab_colab_batch

cl_gen, launch_plan = import_pmc_colab("cl_gen", "launch_plan")
ESCALATED_PLAIN = {"live_simple_1-1-0", "live_simple_2-2-0", "live_simple_4-4-0", "live_multiple_1-1-0",
                   "live_multiple_2-2-0", "live_irrelevance_0-0-0", "live_irrelevance_2-2-0"}


@pytest.fixture()
def experiment(tmp_path: Path) -> dict:
    results, nbest_root, items = make_experiment(tmp_path)
    out1 = tmp_path / "prompts" / "pass1"
    reports = prompts.build_pass1(results, nbest_root, out1, ARMS)
    return {"root": tmp_path, "results": results, "nbest": nbest_root, "items": items, "out1": out1,
            "pass1": out1 / prompts.PASS1_FILE, "reports": reports}


def pass1_outputs(experiment: dict, arm: str) -> Path:
    """The toy model's pass-1 run (toys.toy_answer: A outputs from toys.A_OUTPUTS)."""
    out = experiment["root"] / "runs" / arm / "pass1" / "T2.jsonl"
    return write_run(experiment["pass1"], out, vab_colab_batch.MODELS[arm])


def test_frozen_config_is_the_prereg_table() -> None:
    simple_08b = SharpConfig("bfcl_simple", decline_aware=False, decline_option=True, m1_guard=True)
    irrelevance_08b = SharpConfig("bfcl_irrelevance", decline_aware=True, decline_option=False, m1_guard=False)
    expected = {
        "qwen35_08b": (simple_08b, irrelevance_08b),
        "llama3b": (simple_08b, irrelevance_08b),
        "qwen35_9b": (SharpConfig("bfcl_simple"), SharpConfig("bfcl_irrelevance", decline_option=True)),
    }
    for arm, (simple, irrelevance) in expected.items():
        assert frozen_config("simple", arm) == simple
        assert frozen_config("multiple", arm) == simple  # live_multiple applies bfcl_simple's config
        assert frozen_config("irrelevance", arm) == irrelevance


def test_pass1_rows_are_sharp_a_and_oracle_prompts(experiment: dict) -> None:
    rows = prompts.read_rows(experiment["pass1"])
    by_uid: dict[str, list] = {}
    for row in rows:
        by_uid.setdefault(row["uid"], []).append(row)
    order = list(dict.fromkeys(row["uid"] for row in rows))
    assert order == [rec["id"] for _, rec, _ in experiment["items"]]  # category, then manifest order
    for category, rec, texts in experiment["items"]:
        free = gold_free(rec)
        a_prompt = vab.build_bfcl_prompt(free, texts[0])  # SHARP's 1-best: rank 0
        oracle_prompt = vab.build_bfcl_prompt(free, rec["query"])
        cells = {c: row["prompt"] for row in by_uid[rec["id"]] for c in row["cells"]}
        assert cells == {f"SBL|{category}|A": a_prompt, f"SBL|{category}|ORACLE": oracle_prompt}
        assert len(by_uid[rec["id"]]) == (1 if a_prompt == oracle_prompt else 2)
    for row in rows:
        assert list(row) == list(prompts.ROW_KEYS)
        assert row["prompt_hash"] == hashlib.sha256(row["prompt"].encode()).hexdigest()[:16]
        assert row["candidate_ids"] == [str(i) for i in range(10)] and row["requery_eligible"] is False
    merged = [row for row in rows if len(row["cells"]) == 2]
    assert [row["uid"] for row in merged] == ["live_simple_0-0-0", "live_simple_2-2-0", "live_simple_4-4-0"]


def test_pass1_file_keeps_the_cl_contract_and_binds_its_gates(experiment: dict) -> None:
    path = experiment["pass1"]
    assert cl_gen.summary(path) == {"rows": 21, "unique": 21, "requery_eligible": 0}
    digest = sha256(path)
    for arm in ARMS:
        gate = json.loads((experiment["out1"] / f"gate_prompts_{arm}.json").read_text())
        assert gate["pass"] is True and gate["arm"] == arm and gate["prompts_sha256"] == digest
        assert {name: check["violations"] for name, check in gate["checks"].items()} == {
            "function_block": 0, "gold_call": 0, "gold_free_records": 0}
        assert launch_plan.gate_problems(arm, path, digest) == []
        plan = launch_plan.Plan(arm=arm, gpu="L4", session="s", run_id="r", run_dir=experiment["root"],
                                bundle=path, driver_path=path, stage=launch_plan.core.CL_STAGE,
                                cl_prompts=path, cl_prompts_sha256=digest)
        problems, counts = launch_plan.prompts_report(plan)
        assert problems == [] and counts["unique"] == 21
    path.write_bytes(path.read_bytes().replace(b"Boston", b"Bostin"))  # edited after the gate
    problems = launch_plan.gate_problems("llama3b", path, sha256(path))
    assert len(problems) == 1 and "prompts_sha256" in problems[0]


def test_pass1_refuses_missing_nbest(experiment: dict) -> None:
    (experiment["nbest"] / "multiple" / "live_multiple_1-1-0.json").unlink()
    with pytest.raises(prompts.InputError, match="N-best"):
        prompts.build_pass1(experiment["results"], experiment["nbest"], experiment["root"] / "again", ARMS)


@pytest.mark.parametrize("texts", [["b", "a", "c", "d", "e"], ["a", "b", "c", "d"]])
def test_nbest_must_be_the_5_best_in_rank_order(experiment: dict, texts: list[str]) -> None:
    """SHARP's readers take the first candidate as the 1-best: it must be rank 0 (DEVIATIONS_SBL.md)."""
    path = write_nbest(experiment["nbest"], "simple", "live_simple_3-3-0", texts)
    if len(texts) == 5:  # five candidates, but listed with rank 1 first
        body = json.loads(path.read_text())
        body["candidates"][0]["rank"], body["candidates"][1]["rank"] = 1, 0
        path.write_text(json.dumps(body))
    with pytest.raises(prompts.InputError, match="rank order"):
        prompts.build_pass1(experiment["results"], experiment["nbest"], experiment["root"] / "again", ARMS)


def test_prompt_path_refuses_gold_carrying_records(experiment: dict) -> None:
    """PREREG v1.1 gold isolation: a record with expected_tool_call (or the source text) never
    reaches SHARP's prompt builders or gate."""
    track = nbest_track("multiple", experiment["nbest"])
    with_query_only = {k: v for k, v in MULTIPLE.items() if k != "expected_tool_call"}
    for carrying in (MULTIPLE, with_query_only):
        with pytest.raises(GoldFieldError):
            prompts.pass1_rows("multiple", [carrying], {MULTIPLE["id"]: "set a timer"}, track)
        with pytest.raises(GoldFieldError):
            prompts.pass2_rows("multiple", [carrying], {MULTIPLE["id"]: "[set_timer(minutes=3)]"}, track,
                               frozen_config("multiple", "qwen35_08b"))


def test_live_simple_b_prompt_shows_the_bare_signature_and_no_gold_value(tmp_path: Path) -> None:
    rec = record("live_simple_8-8-0", [WEATHER], [{"get_weather": {"city": ["Reykjavik"], "unit": ["kelvin"]}}],
                 "What is the weather in Reykjavik in kelvin?")
    write_nbest(tmp_path, "simple", rec["id"], ["what is the weather in rake a vic"] * 5)
    rows, decisions = prompts.pass2_rows("simple", [gold_free(rec)], {rec["id"]: "[get_weather(city='Dallas')]"},
                                         nbest_track("simple", tmp_path), frozen_config("simple", "qwen35_08b"))
    assert decisions[0]["escalate"] is True
    prompt = rows[0]["prompt"]
    begin, end = prompt_gate.function_block_span(prompt, escalation=True)
    assert json.loads(prompt[begin:end]) == WEATHER  # SHARP's bare signature of the offered function
    assert "Reykjavik" not in prompt and "kelvin" not in prompt  # no gold argument value


def test_live_simple_build_fails_unless_every_item_offers_one_function(tmp_path: Path) -> None:
    """The bare-signature B prompt is leak-free only with one offered function (momus): any
    live_simple item with another count fails the pass-2 build, escalated or not."""
    two = record("live_simple_9-9-0", [WEATHER, TIMER], [{"set_timer": {"minutes": [9]}}], "Nine minutes")
    write_nbest(tmp_path, "simple", two["id"], ["nine minutes"] * 5)
    config = frozen_config("simple", "qwen35_9b")
    for a_raw in ("[set_timer(minutes=9)]", "[set_timer(minutes=1)]"):  # not escalated, escalated
        with pytest.raises(ValueError, match="exactly one"):
            prompts.pass2_rows("simple", [gold_free(two)], {two["id"]: a_raw}, nbest_track("simple", tmp_path), config)
    rows, _ = prompts.pass2_rows("multiple", [gold_free(two)], {two["id"]: "[set_timer(minutes=1)]"},
                                 nbest_track("simple", tmp_path), config)  # other categories keep the full list
    assert len(rows) == 1


def test_b_prompt_of_a_multi_function_record_lists_every_offered_function(tmp_path: Path) -> None:
    write_nbest(tmp_path, "multiple", MULTIPLE["id"], ["set a timer for ten minutes"] * 5)
    rows, decisions = prompts.pass2_rows("multiple", [gold_free(MULTIPLE)], {MULTIPLE["id"]: "[set_timer(minutes=3)]"},
                                         nbest_track("multiple", tmp_path), frozen_config("multiple", "qwen35_9b"))
    assert decisions[0]["escalate"] is True and len(rows) == 1
    prompt = rows[0]["prompt"]
    begin, end = prompt_gate.function_block_span(prompt, escalation=True)
    assert json.loads(prompt[begin:end]) == [WEATHER, TIMER] == MULTIPLE["functions"]
    assert f"\n{json.dumps(TIMER)}\n" not in prompt  # not the gold function's bare signature


@pytest.mark.parametrize("arm", ARMS)
def test_pass2_gate_decisions_and_prompts_are_sharps(experiment: dict, arm: str) -> None:
    out2 = experiment["root"] / "prompts" / "pass2"
    t2 = pass1_outputs(experiment, arm)
    report = prompts.build_pass2(arm, experiment["results"], experiment["nbest"], experiment["pass1"], t2, out2)
    decisions = {d["id"]: d for d in json.loads((out2 / f"decisions_{arm}.json").read_text())["items"]}
    rows = {row["uid"]: row for row in prompts.read_rows(out2 / f"prompts_{arm}.jsonl")}
    for category, rec, texts in experiment["items"]:
        config, track, free = frozen_config(category, arm), nbest_track(category, experiment["nbest"]), gold_free(rec)
        a_raw = A_OUTPUTS[rec["id"]]
        sharp = bfcl_stage3._escalates(track, rec["id"], free, a_raw, decline_aware=config.decline_aware)
        assert decisions[rec["id"]]["escalate"] is sharp
        assert sharp is (rec["id"] in ESCALATED_PLAIN and not (config.decline_aware and a_raw.startswith("I ")))
        if not sharp:
            assert rec["id"] not in rows and decisions[rec["id"]]["b_prompt_hash"] is None
            continue
        shown = offered_call_record(free) if category == "simple" else free
        a_call = bfcl_stage3._call_str_any(track, a_raw)
        expected = vab.build_escalation_prompt(shown, texts, a_call, decline_option=config.decline_option)
        assert rows[rec["id"]]["prompt"] == expected and rows[rec["id"]]["cells"] == [f"SBL|{category}|B"]
        if category == "simple":  # SHARP's own BFCL simple format: what its builder makes of the full record
            assert expected == vab.build_escalation_prompt(rec, texts, a_call, decline_option=config.decline_option)
        assert decisions[rec["id"]]["b_prompt_hash"] == rows[rec["id"]]["prompt_hash"]
        assert ("output exactly NONE" in expected) is config.decline_option
    assert decisions["live_simple_2-2-0"]["reasons"] == ["ungrounded:unit"]
    assert report["pass"] is True  # simple 2's B prompt holds A's right call: not a gold leak
    path = out2 / f"prompts_{arm}.jsonl"
    assert cl_gen.summary(path)["requery_eligible"] == 0
    assert launch_plan.gate_problems(arm, path, sha256(path)) == []


def test_pass2_refuses_wrong_or_incomplete_outputs(experiment: dict) -> None:
    out2 = experiment["root"] / "prompts" / "pass2"
    t2 = pass1_outputs(experiment, "llama3b")
    with pytest.raises(prompts.InputError, match="not from"):
        prompts.build_pass2("qwen35_9b", experiment["results"], experiment["nbest"], experiment["pass1"], t2, out2)
    lines = t2.read_text().splitlines()
    t2.write_text("\n".join(lines[1:]) + "\n")
    with pytest.raises(prompts.InputError, match="no A output"):
        prompts.build_pass2("llama3b", experiment["results"], experiment["nbest"], experiment["pass1"], t2, out2)


def test_cli_exit_codes(experiment: dict) -> None:
    common = ["--results-dir", str(experiment["results"]), "--nbest-root", str(experiment["nbest"])]
    out1 = experiment["root"] / "cli1"
    assert prompts.main(["pass1", *common, "--out-dir", str(out1)]) == 0
    t2 = pass1_outputs(experiment, "qwen35_08b")
    argv = ["pass2", "--arm", "qwen35_08b", "--pass1-out", str(t2), "--pass1-prompts", str(out1 / prompts.PASS1_FILE),
            "--out-dir", str(experiment["root"] / "cli2"), *common]
    assert prompts.main(argv) == 0
    assert prompts.main([*argv[:4], str(experiment["root"] / "missing.jsonl"), *argv[5:]]) != 0
