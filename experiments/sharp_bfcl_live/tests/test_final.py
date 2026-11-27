"""final.py: SHARP's final call is bfcl_stage3._effective_b (toy cases), and the per-arm final file
on the toy experiment follows the frozen configuration (M1 guard on/off, decline_aware)."""

from __future__ import annotations

from pathlib import Path

import pytest
from toys import A_OUTPUTS, B_OUTPUTS, IRRELEVANT, SIMPLE, make_experiment, oracle_output, write_nbest, write_run

from bfcl_live import common as C
from bfcl_live import final, prompts
from bfcl_live.conditions import ARMS, NbestTrack, SharpConfig
from bfcl_live.records import GoldFieldError, gold_free
from bfcl_live.sharp_bridge import bfcl_stage3, vab_colab_batch

WEATHER_TEXTS = ["what is the weather in boston"] * 3 + ["what's the weather in boston", "weather in boston"]
GROUNDED, UNGROUNDED = "[get_weather(city='Boston')]", "[get_weather(city='Dallas')]"
B_OK, B_SCHEMA, B_NONE = "[get_weather(city='Austin')]", "[get_weather(city=5)]", "NONE"
CASES = [  # (A, B or None for a missing B, M1 guard, expected final): bfcl_stage3._effective_b's rule
    (GROUNDED, B_OK, True, GROUNDED),  # the gate does not escalate: A, whatever B says
    (GROUNDED, B_OK, False, GROUNDED),
    (UNGROUNDED, B_OK, True, B_OK),  # escalated and B passes vab.m1_accept: B
    (UNGROUNDED, B_OK, False, B_OK),
    (UNGROUNDED, B_SCHEMA, True, UNGROUNDED),  # escalated, B breaks the schema, guard on: A
    (UNGROUNDED, B_SCHEMA, False, B_SCHEMA),  # guard off: B
    (UNGROUNDED, B_NONE, True, UNGROUNDED),  # a decline does not parse: the guard keeps A
    (UNGROUNDED, B_NONE, False, B_NONE),
    (UNGROUNDED, None, True, UNGROUNDED),  # escalated but no B output: A
    (UNGROUNDED, None, False, UNGROUNDED),
]


@pytest.mark.parametrize(("a_raw", "b_raw", "m1_guard", "expected"), CASES)
def test_final_call_is_effective_b(tmp_path: Path, a_raw: str, b_raw: str | None, m1_guard: bool,
                                   expected: str) -> None:
    write_nbest(tmp_path, "simple", SIMPLE["id"], WEATHER_TEXTS)
    track = NbestTrack(tmp_path / "simple")
    config = SharpConfig("bfcl_simple", decline_option=True, m1_guard=m1_guard)
    ours = final.final_call(track, gold_free(SIMPLE), a_raw, b_raw, config)
    b_out = {} if b_raw is None else {SIMPLE["id"]: b_raw}
    sharp = bfcl_stage3._effective_b(track, SIMPLE["id"], SIMPLE, {SIMPLE["id"]: a_raw}, b_out, m1_guard=m1_guard)
    assert ours == sharp == expected  # SHARP's own call, on the gold-carrying record, agrees


def test_final_path_refuses_gold_carrying_records(tmp_path: Path) -> None:
    """The gate and the M1 guard run before scoring, so they get gold-free records only."""
    write_nbest(tmp_path, "simple", SIMPLE["id"], WEATHER_TEXTS)
    track, config = NbestTrack(tmp_path / "simple"), SharpConfig("bfcl_simple", m1_guard=True)
    with pytest.raises(GoldFieldError):
        final.final_call(track, SIMPLE, UNGROUNDED, B_OK, config)
    with pytest.raises(GoldFieldError):
        final.item_finals("simple", SIMPLE, {"A": UNGROUNDED, "ORACLE": GROUNDED, "B": B_OK},
                          {"A": "a", "ORACLE": "o", "B": "b"}, track, config)


@pytest.mark.parametrize(("decline_aware", "expected"), [(True, "I cannot help with that."), (False, "NONE")])
def test_decline_aware_gate_lets_a_decline_stand(tmp_path: Path, decline_aware: bool, expected: str) -> None:
    write_nbest(tmp_path, "irrelevance", IRRELEVANT["id"], ["tell me a joke about cats"] * 5)
    track = NbestTrack(tmp_path / "irrelevance")
    config = SharpConfig("bfcl_irrelevance", decline_aware=decline_aware)
    assert final.final_call(track, gold_free(IRRELEVANT), "I cannot help with that.", "NONE", config) == expected


def toy_runs(tmp_path: Path, arm: str) -> dict:
    """Both passes of the toy model for one arm, through the real prompt builders."""
    results, nbest_root, _ = make_experiment(tmp_path)
    model_id = vab_colab_batch.MODELS[arm]
    prompts.build_pass1(results, nbest_root, tmp_path / "p1", [arm])
    pass1_out = write_run(tmp_path / "p1" / prompts.PASS1_FILE, tmp_path / "run1" / "T2.jsonl", model_id)
    prompts.build_pass2(arm, results, nbest_root, tmp_path / "p1" / prompts.PASS1_FILE, pass1_out, tmp_path / "p2")
    pass2_prompts = tmp_path / "p2" / f"prompts_{arm}.jsonl"
    pass2_out = write_run(pass2_prompts, tmp_path / "run2" / "T2.jsonl", model_id)
    return {"arm": arm, "results": results, "nbest_root": nbest_root,
            "pass1_prompts": tmp_path / "p1" / prompts.PASS1_FILE, "pass1_out": pass1_out,
            "pass2_prompts": pass2_prompts, "pass2_out": pass2_out}


#: SHARP's final output per arm on the toy items (A unless listed). qwen35_08b/llama3b: M1 guard on
#: simple/multiple (simple 2's schema-breaking B and simple 4's NONE are rejected), decline_aware on
#: irrelevance (irrelevance 0's decline is not escalated). qwen35_9b: no guard, plain gate.
TAKES_B = {
    "qwen35_08b": {"live_simple_1-1-0", "live_multiple_1-1-0", "live_multiple_2-2-0", "live_irrelevance_2-2-0"},
    "qwen35_9b": {"live_simple_1-1-0", "live_simple_2-2-0", "live_simple_4-4-0", "live_multiple_1-1-0",
                  "live_multiple_2-2-0", "live_irrelevance_0-0-0", "live_irrelevance_2-2-0"},
}
TAKES_B["llama3b"] = TAKES_B["qwen35_08b"]


@pytest.mark.parametrize("arm", ARMS)
def test_final_file_follows_the_frozen_configuration(tmp_path: Path, arm: str) -> None:
    runs = toy_runs(tmp_path, arm)
    out = tmp_path / "final.jsonl"
    argv = ["--arm", arm, "--results-dir", str(runs["results"]), "--nbest-root", str(runs["nbest_root"]),
            "--pass1-prompts", str(runs["pass1_prompts"]), "--pass1-out", str(runs["pass1_out"]),
            "--pass2-prompts", str(runs["pass2_prompts"]), "--pass2-out", str(runs["pass2_out"]), "--out", str(out)]
    assert final.main(argv) == 0
    rows = C.read_jsonl(out)
    assert len(rows) == 3 * len(A_OUTPUTS)
    by_key = {(r["id"], r["condition"]): r for r in rows}
    hashes1 = prompts.cell_hashes(prompts.read_rows(runs["pass1_prompts"]))
    hashes2 = prompts.cell_hashes(prompts.read_rows(runs["pass2_prompts"]))
    for uid, a_raw in A_OUTPUTS.items():
        sharp = by_key[(uid, "SHARP")]
        shared = hashes1[(uid, "A")] == hashes1[(uid, "ORACLE")]  # 1-best == source: one generation serves both
        assert by_key[(uid, "A")]["output"] == a_raw
        assert by_key[(uid, "ORACLE")]["output"] == (a_raw if shared else oracle_output(uid))
        assert sharp["output"] == (B_OUTPUTS[uid] if uid in TAKES_B[arm] else a_raw)
        assert sharp["prompt_hashes"] == [hashes1[(uid, "A")]] + ([hashes2[(uid, "B")]] if sharp["b_present"] else [])
    guarded = {uid: by_key[(uid, "SHARP")]["guard_accepts"] for uid in B_OUTPUTS}
    if arm == "qwen35_9b":
        assert set(guarded.values()) == {None}
    else:
        assert guarded == {"live_simple_1-1-0": True, "live_simple_2-2-0": False, "live_simple_4-4-0": False,
                           "live_multiple_1-1-0": True, "live_multiple_2-2-0": True,
                           "live_irrelevance_0-0-0": None, "live_irrelevance_2-2-0": None}


def test_incomplete_or_stale_pass2_is_an_error(tmp_path: Path) -> None:
    runs = toy_runs(tmp_path, "qwen35_08b")
    args = [runs["arm"], runs["results"], runs["nbest_root"], runs["pass1_prompts"], runs["pass1_out"],
            runs["pass2_prompts"]]
    lines = runs["pass2_out"].read_text().splitlines()
    runs["pass2_out"].write_text("\n".join(lines[1:]) + "\n")  # one escalated item lost its B output
    with pytest.raises(prompts.InputError, match="has no output"):
        final.build_final(*args, runs["pass2_out"])
    llama = toy_runs(tmp_path / "llama", "llama3b")
    nine = toy_runs(tmp_path / "nine", "qwen35_9b")  # 9b escalates irrelevance 0; llama3b's gate does not
    stale_out = write_run(nine["pass2_prompts"], tmp_path / "re" / "T2.jsonl", vab_colab_batch.MODELS["llama3b"])
    with pytest.raises(prompts.InputError, match="escalates=False"):
        final.build_final("llama3b", llama["results"], llama["nbest_root"], llama["pass1_prompts"],
                          llama["pass1_out"], nine["pass2_prompts"], stale_out)
