"""Unit tests of the scorer's metric definitions on toy inputs: call resolution, E2E@K / strict /
conditional recall, query WER, ANN fidelity, the N-set indicators, gate / cost blocks and the Holm
labelling. No files, no model; SHARP is loaded through e2e.sharp_bridge (never e2e.pmc_bridge)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from test_score_fixtures import INDEX_KEYS, P_N, V_N, V_R, make_ranking_row

from e2e import config, policy, score, score_inputs
from e2e.score_inputs import ArmData, Call, CompletenessError, Manifests, Rankings

GOLD_QUERY = "a dog runs on the beach"
NEAR_QUERY = "two cats sleep on red sofa"  # the gold caption minus "a": one deletion in 7 words


def ranking(text: str) -> dict:
    return make_ranking_row(text, 100001, {key: 1 for key in INDEX_KEYS})


def rankings_of(*rows: dict) -> Rankings:
    return Rankings({row["text_sha256"]: row for row in rows})


# --------------------------------------------------------------------------- call resolution


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("[search_images(query='a dog')]", Call("search_images", "a dog")),
        ("[search_images('a dog')]", Call("search_images", "a dog")),  # positional
        ("[search_audio('rain')]", Call("search_audio", "rain")),
        ("[search_images('a dog', 'extra')]", Call("search_images", "a dog")),  # one parameter
        ("[search_images('a', query='b')]", Call("search_images", "b")),  # keyword wins
        ("[func_name1('a dog')]", Call("func_name1", None)),  # no signature: positional dropped
        ("[func_name1(query='a dog')]", Call("func_name1", "a dog")),
        ("[search_images(query=5)]", Call("search_images", 5)),
        ("[search_images(query=some_variable)]", Call("search_images", None)),
        ("[search_images(top_k=3)]", Call("search_images", None)),
        (
            "[search_images(query='a dog'), search_audio(query='rain')]",
            Call("search_images", "a dog"),
        ),
        ("[search_images]", Call(None, None)),  # no parentheses
        ("NONE", Call(None, None)),
        ("", Call(None, None)),
    ],
)
def test_resolve_call(raw: str, expected: Call) -> None:
    assert score_inputs.resolve_call(raw) == expected


@pytest.mark.parametrize(
    "call, executed",
    [
        (Call("search_images", "a dog"), True),
        (Call("search_images", " "), True),  # non-empty, as rank_texts' `if text`
        (Call("search_images", ""), False),
        (Call("search_images", None), False),
        (Call("search_images", 5), False),
        (Call("search_images", ["a dog"]), False),
        (Call("search_audio", "a dog"), False),
        (Call(None, None), False),
    ],
)
def test_executed_needs_search_images_and_a_non_empty_string(call: Call, executed: bool) -> None:
    assert call.executed is executed


def test_arg_em_is_exact_after_norm_and_needs_a_string() -> None:
    gold = "A dog runs, on the beach."
    assert score.is_arg_em(Call("search_images", "a DOG runs on the beach!"), gold)
    assert not score.is_arg_em(Call("search_images", "dog runs on the beach"), gold)
    assert not score.is_arg_em(Call("search_audio", "a dog runs on the beach"), gold)
    assert not score.is_arg_em(Call(None, None), gold)
    # str(["a dog"]) normalises to "a dog": a non-string argument must still not count
    assert not score.is_arg_em(Call("search_images", ["a dog"]), "A dog.")
    assert not score.is_arg_em(Call("search_images", ""), gold)


# --------------------------------------------------------------------------- E2E@K, strict, recall

ITEMS = [
    {"uid": "i0", "cocoid": 100001, "gold_caption": "A dog runs on the beach."},
    {"uid": "i1", "cocoid": 100002, "gold_caption": "Two cats sleep on a red sofa."},
    {"uid": "i2", "cocoid": 100003, "gold_caption": "A man rides a wave."},
    {"uid": "i3", "cocoid": 100004, "gold_caption": "Green bus."},
    {"uid": "i4", "cocoid": 100005, "gold_caption": "Two dogs."},
    {"uid": "i5", "cocoid": 100006, "gold_caption": "A dog."},
]
CALLS = [
    Call("search_images", GOLD_QUERY),  # exact
    Call("search_images", NEAR_QUERY),  # executed, not exact
    Call("search_audio", "a man rides a wave"),  # wrong tool
    Call("search_images", ""),  # right tool, empty query: not executed
    Call(None, None),  # no call
    Call("search_images", ["a dog"]),  # right tool, non-string query
]
ROWS = [
    make_ranking_row(GOLD_QUERY, 100001, {**dict.fromkeys(INDEX_KEYS, 3), V_R: 1}),
    make_ranking_row(NEAR_QUERY, 100002, {**dict.fromkeys(INDEX_KEYS, 50), V_N: 11, V_R: 100, P_N: None}),
]  # fmt: skip


@pytest.fixture(scope="module")
def outcome() -> score.Outcome:
    return score.build_outcome(ITEMS, CALLS, rankings_of(*ROWS))


def test_outcome_flags(outcome: score.Outcome) -> None:
    assert outcome.tool_correct.tolist() == [1, 1, 0, 1, 0, 1]
    assert outcome.executed.tolist() == [1, 1, 0, 0, 0, 0]
    assert outcome.arg_em.tolist() == [1, 0, 0, 0, 0, 0]


def test_gold_ranks_are_blank_where_nothing_was_executed_or_absent(outcome: score.Outcome) -> None:
    absent = score.RANK_ABSENT
    assert outcome.ranks[V_N].tolist() == [3, 11, absent, absent, absent, absent]
    assert outcome.ranks[V_R].tolist() == [1, 100, absent, absent, absent, absent]
    assert outcome.ranks[P_N].tolist() == [3, absent, absent, absent, absent, absent]
    assert absent == config.TOPK_EVAL + 1


def test_e2e_strict_and_conditional_recall_on_the_toy_case(outcome: score.Outcome) -> None:
    metrics = score.r_metrics(outcome)
    assert (metrics["n"], metrics["n_executed"]) == (6, 2)
    assert metrics["tool_call_acc"] == pytest.approx(4 / 6)
    assert metrics["arg_em"] == pytest.approx(1 / 6)

    vanilla = metrics["by_index"][V_N]  # gold ranks 3 (exact query) and 11
    assert vanilla["e2e_at_k"] == {"1": 0.0, "5": 1 / 6, "10": 1 / 6, "100": 2 / 6}
    assert vanilla["e2e_strict_at_k"] == {"1": 0.0, "5": 1 / 6, "10": 1 / 6, "100": 1 / 6}
    assert vanilla["recall_at_k"] == {"1": 0.0, "5": 0.5, "10": 0.5, "100": 1.0}

    rerank = metrics["by_index"][V_R]  # gold ranks 1 and 100: rank 100 is inside K = 100
    assert rerank["e2e_at_k"] == {"1": 1 / 6, "5": 1 / 6, "10": 1 / 6, "100": 2 / 6}
    assert rerank["recall_at_k"] == {"1": 0.5, "5": 0.5, "10": 0.5, "100": 1.0}

    pmc = metrics["by_index"][P_N]  # the second query's gold image is not in the top 100
    assert pmc["e2e_at_k"]["100"] == pytest.approx(1 / 6)
    assert pmc["recall_at_k"]["100"] == 0.5


def test_strict_is_never_above_either_of_its_parts(outcome: score.Outcome) -> None:
    metrics = score.r_metrics(outcome)
    for key in INDEX_KEYS:
        by_index = metrics["by_index"][key]
        for k in map(str, config.K_LIST):
            assert by_index["e2e_strict_at_k"][k] <= by_index["e2e_at_k"][k]
            assert by_index["e2e_strict_at_k"][k] <= metrics["arg_em"]


def test_ann_fidelity_is_the_mean_overlap_with_the_exact_top_100(outcome: score.Outcome) -> None:
    metrics = score.r_metrics(outcome)
    assert metrics["by_index"][V_N]["ann_fidelity"] == pytest.approx((0.99 + 0.99) / 2)
    # the second query's list holds no gold image, so it is the exact list itself
    assert metrics["by_index"][P_N]["ann_fidelity"] == pytest.approx((0.99 + 1.0) / 2)
    assert score.ann_fidelity([1, 2, 3, 4], [1, 2, 5, 6]) == pytest.approx(2 / config.TOPK_EVAL)


def test_query_wer_is_over_the_executed_queries_only(outcome: score.Outcome) -> None:
    wer = score.r_metrics(outcome)["query_wer"]
    assert (wer["edits"], wer["ref_words"]) == (1, 6 + 7)
    assert wer["corpus_wer"] == pytest.approx(1 / 13)
    assert wer["mean_utt_wer"] == pytest.approx((0 + 1 / 7) / 2)


def test_nothing_executed_gives_undefined_not_zero() -> None:
    calls = [Call(None, None), Call("search_audio", "x")]
    out = score.build_outcome(ITEMS[:2], calls, rankings_of())
    metrics = score.r_metrics(out)
    assert metrics["n_executed"] == 0 and metrics["query_wer"] is None
    by_index = metrics["by_index"][V_N]
    assert by_index["recall_at_k"] == dict.fromkeys(("1", "5", "10", "100"), None)
    assert by_index["ann_fidelity"] is None
    assert by_index["e2e_at_k"] == dict.fromkeys(("1", "5", "10", "100"), 0.0)


def test_an_executed_query_without_a_rankings_row_raises() -> None:
    with pytest.raises(CompletenessError, match="without a rankings row"):
        score.build_outcome(ITEMS, CALLS, rankings_of(ROWS[0]))


def test_missing_rankings_are_counted_and_named() -> None:
    calls = [Call("search_images", "q one"), Call("search_images", "q two"), Call(None, None)]
    with pytest.raises(
        CompletenessError, match=r"2 executed queries without a rankings row .*q one"
    ):
        score.build_outcome(ITEMS[:3], calls, rankings_of())


def test_gold_rank_is_one_based_and_absent_beyond_the_list() -> None:
    assert score.gold_rank([7, 8, 9], 7) == 1
    assert score.gold_rank([7, 8, 9], 9) == 3
    assert score.gold_rank([7, 8, 9], 10) == score.RANK_ABSENT


def test_direct_query_oracle_executes_every_item() -> None:
    items = ITEMS[:2]
    rows = [
        make_ranking_row(items[0]["gold_caption"], 100001, dict.fromkeys(INDEX_KEYS, 1)),
        make_ranking_row(items[1]["gold_caption"], 100002, dict.fromkeys(INDEX_KEYS, 40)),
    ]
    result = score.direct_oracle(Manifests(tuple(items), ()), rankings_of(*rows))
    assert result["n"] == 2
    by_index = result["by_index"][V_N]
    assert by_index["e2e_at_k"] == {"1": 0.5, "5": 0.5, "10": 0.5, "100": 1.0}
    assert by_index["recall_at_k"] == by_index["e2e_at_k"]  # every item executes


# --------------------------------------------------------------------------- N set


@pytest.mark.parametrize(
    "raw, false_call, any_call",
    [
        ("[search_images(query='x')]", True, True),
        ("[search_audio(query='x')]", True, True),
        ("[search_images('x')]", True, True),
        ("[func_name1(query='x')]", False, True),  # a call, but not to a declared tool
        ("[search_images(query='x'), search_audio(query='y')]", True, True),
        ("[func_name1(query='x'), search_images(query='y')]", False, True),  # first call decides
        ("NONE", False, False),
        ("[search_images]", False, False),
        ("", False, False),
    ],
)
def test_false_call_is_the_thesis_definition_and_any_call_is_looser(
    raw: str, false_call: bool, any_call: bool
) -> None:
    out = score.n_outcome([raw])
    assert (bool(out.false_call[0]), bool(out.any_call[0])) == (false_call, any_call)
    assert policy.is_false_call(raw, config.TOOLS) is false_call


def test_n_metrics_are_rates_over_the_set() -> None:
    raws = ["[search_images(query='x')]", "NONE", "[func_name1(query='x')]", "NONE"]
    metrics = score.n_metrics(score.n_outcome(raws))
    assert metrics == {
        "n": 4,
        "n_false_call": 1,
        "false_call_rate": 0.25,
        "n_any_call": 2,
        "any_call_rate": 0.5,
    }
    assert score.n_outcome(raws).names == ("search_images", None, "func_name1", None)


# --------------------------------------------------------------------------- gate, cost, Holm


def test_reason_combination_names_the_signals_in_a_fixed_order() -> None:
    assert score.reason_combination(["schema:unparseable"]) == "schema"
    assert score.reason_combination(["contested:query", "schema:x"]) == "schema+contested"
    assert score.reason_combination(["ungrounded:q", "contested:q"]) == "ungrounded+contested"
    assert (
        score.reason_combination(["contested:q", "ungrounded:q", "schema:x"])
        == "schema+ungrounded+contested"
    )
    assert len(score.REASON_COMBINATIONS) == 7
    assert len(set(score.REASON_COMBINATIONS)) == 7


@pytest.mark.parametrize("reasons", [[], ["mystery:x"], ["schema:x", "mystery:y"]])
def test_an_escalation_without_a_known_reason_is_an_error(reasons: list[str]) -> None:
    with pytest.raises(CompletenessError, match="no known reason"):
        score.reason_combination(reasons)


@pytest.mark.parametrize(
    "b_raw, expected",
    [
        ("[search_images(query='x')]", "parsed"),
        ("NONE", "none"),
        ("  NONE\n", "none"),
        ("None", "unparseable_other"),  # PREREG: exactly NONE
        ("[search_images]", "unparseable_other"),
        ("I cannot help.", "unparseable_other"),
        ("", "unparseable_other"),
    ],
)
def test_b_outcome(b_raw: str, expected: str) -> None:
    assert score.b_outcome(b_raw) == expected


def gen_row(uid: str, phase: str, output: str, hit_cap: bool = False, **fields: Any) -> dict:
    row = {
        "uid": uid,
        "phase": phase,
        "prompt_hash": "h",
        "model_id": "m",
        "output": output,
        "n_prompt_tok": 100,
        "n_gen_tok": 10,
        "hit_cap": hit_cap,
        "sec": 0.25,
    }
    return {**row, **fields}


def decision(*reasons: str) -> dict:
    return {"escalate": bool(reasons), "reasons": list(reasons)}


COMBO_REASONS = {
    "schema": ["schema:unparseable"],
    "ungrounded": ["ungrounded:query"],
    "contested": ["contested:query"],
    "schema+ungrounded": ["schema:x", "ungrounded:query"],
    "schema+contested": ["schema:x", "contested:query"],
    "ungrounded+contested": ["ungrounded:query", "contested:query"],
    "schema+ungrounded+contested": ["schema:x", "ungrounded:query", "contested:query"],
}


def gate_data() -> tuple[ArmData, list[str]]:
    """Seven plain-gate escalations (one per reason combination, B outputs cycling through the
    three outcomes), the first two also escalated by the A1 gate, plus one clean item."""
    uids = [f"u{i}" for i in range(7)] + ["clean"]
    plain = {uid: decision(*reasons) for uid, reasons in zip(uids, COMBO_REASONS.values())}
    a1 = {
        uid: decision(*COMBO_REASONS["schema"]) if uid in ("u0", "u1") else decision()
        for uid in uids
    }
    plain["clean"] = decision()
    b_outputs = ["[search_images(query='x')]", "NONE", "gibberish"] * 3
    b_rows = {uid: gen_row(uid, "B_R", b_outputs[i], n_prompt_tok=200, n_gen_tok=20, sec=0.5)
              for i, uid in enumerate(uids[:7])}  # fmt: skip
    a_rows = {uid: gen_row(uid, "A_R", "x") for uid in uids}
    gen = {phase: {} for phase in score.GEN_PHASES} | {"A_R": a_rows, "B_R": b_rows}
    gate = {"R": {uid: {"uid": uid, "plain": plain[uid], "a1": a1[uid]} for uid in uids}}
    return ArmData("qwen35_08b", gen, gate), uids


def test_gate_block_counts_every_reason_combination_and_b_outcome() -> None:
    data, uids = gate_data()
    block = score.gate_block(data, "R", uids)
    assert block["n"] == 8
    plain = block["plain"]
    assert (plain["n_escalated"], plain["rate"]) == (7, 7 / 8)
    assert plain["reasons"] == dict.fromkeys(COMBO_REASONS, 1)  # all seven keys, one each
    assert plain["b_outcomes"] == {"parsed": 3, "none": 2, "unparseable_other": 2}
    a1 = block["a1"]
    assert (a1["n_escalated"], a1["rate"]) == (2, 2 / 8)
    assert a1["reasons"]["schema"] == 2 and sum(a1["reasons"].values()) == 2
    assert a1["b_outcomes"] == {"parsed": 1, "none": 1, "unparseable_other": 0}


def test_cost_counts_the_b_call_whenever_the_configs_gate_escalated() -> None:
    data, uids = gate_data()
    cost = score.cost_block(data, "R", uids)
    assert cost["A"]["llm_calls_per_utt"] == 1.0
    assert cost["A"]["prompt_tokens_per_utt"] == 100.0
    assert cost["S1"]["llm_calls_per_utt"] == pytest.approx(1 + 7 / 8)  # plain gate: 7 escalations
    assert cost["S1"]["prompt_tokens_per_utt"] == pytest.approx(100 + 7 * 200 / 8)
    assert cost["S1"]["completion_tokens_per_utt"] == pytest.approx(10 + 7 * 20 / 8)
    assert cost["S1"]["llm_sec_per_utt"] == pytest.approx(0.25 + 7 * 0.5 / 8)
    for name in ("PRIMARY", "S2"):  # A1 gate: 2 escalations; S2's call is made even if discarded
        assert cost[name]["llm_calls_per_utt"] == pytest.approx(1 + 2 / 8)
        assert cost[name]["prompt_tokens_per_utt"] == pytest.approx(100 + 2 * 200 / 8)
    assert list(cost) == list(policy.CONFIG_NAMES)


def test_hit_cap_is_counted_per_phase() -> None:
    data, _ = gate_data()
    gen = {**data.gen, "A_R": {"u": gen_row("u", "A_R", "x", True), "v": gen_row("v", "A_R", "x")}}
    block = score.hit_cap_block(ArmData("qwen35_08b", gen, data.gate))
    assert block["A_R"] == {"n_rows": 2, "n_hit_cap": 1}
    assert block["B_R"] == {"n_rows": 7, "n_hit_cap": 0}
    assert block["B_N"] == {"n_rows": 0, "n_hit_cap": 0}
    assert list(block) == list(score.GEN_PHASES)


@pytest.mark.parametrize("arm", sorted(config.PRIMARY_BY_ARM))
@pytest.mark.parametrize("plain, a1", [(False, False), (True, False), (True, True), (False, True)])
def test_the_cost_mapping_agrees_with_which_gate_policy_final_raw_reads(
    arm: str, plain: bool, a1: bool
) -> None:
    """gate_of_config decides whose B call is charged; policy.final_raw decides whose B is used."""
    rec = policy.record("u")
    b_raw = "[search_images(query='x')]"  # parses and violates no schema: S2 accepts it
    mapping = policy.gate_of_config(arm)
    for name, gate_key in mapping.items():
        final = policy.final_raw(
            name,
            "A output",
            b_raw,
            {"escalate": plain},
            {"escalate": a1},
            rec,
            config.PRIMARY_BY_ARM[arm],
        )
        assert (final == b_raw) is {"plain": plain, "a1": a1, None: False}[gate_key], name
    assert set(mapping) == set(policy.CONFIG_NAMES)


def test_primary_by_arm_keeps_the_preregistered_arms_and_flips_only_the_9b() -> None:
    assert config.PRIMARY_BY_ARM == {"qwen35_08b": "a1", "llama3b": "a1", "qwen35_9b": "plain"}
    assert set(config.PRIMARY_BY_ARM) == set(config.BACKBONES)
    assert policy.gate_of_config("llama3b") == {"A": None, "PRIMARY": "a1", "S1": "plain", "S2": "a1"}
    assert policy.gate_of_config("qwen35_9b") == {
        "A": None,
        "PRIMARY": "plain",
        "S1": "a1",
        "S2": "plain",
    }


def test_9b_primary_uses_the_plain_gate_and_s2_adds_the_m1_guard() -> None:
    rec = policy.record("u")
    b_ok, b_none = "[search_images(query='x')]", "NONE"
    plain_only, a1_only = {"escalate": True}, {"escalate": False}
    for config_name, b_raw, expected in (
        ("PRIMARY", b_ok, b_ok),  # plain gate escalates, A1 does not: PRIMARY takes B
        ("S1", b_ok, "A"),  # S1 = A1 gate: no escalation
        ("S2", b_ok, b_ok),
        ("PRIMARY", b_none, b_none),
        ("S2", b_none, "A"),  # the M1 guard rejects NONE
    ):
        got = policy.final_raw(config_name, "A", b_raw, plain_only, a1_only, rec, "plain")
        assert got == expected, (config_name, b_raw)
    with pytest.raises(ValueError):
        policy.final_raw("PRIMARY", "A", b_ok, True, True, rec, "nope")


def test_rankings_union_reads_the_extra_file_and_names_a_missing_text(tmp_path: Path) -> None:
    main_row, cl_row = ranking("one text"), ranking("another text")
    main, extra = tmp_path / "rankings.jsonl", tmp_path / "rankings_cl.jsonl"
    main.write_text(json.dumps(main_row) + "\n")
    absent = tmp_path / "none.jsonl"
    only_main = score_inputs.load_rankings(main, absent)  # an absent extra file is skipped
    with pytest.raises(CompletenessError, match="another text"):
        only_main.lookup(["one text", "another text"])
    extra.write_text(json.dumps(cl_row) + "\n" + json.dumps(main_row) + "\n")
    union = score_inputs.load_rankings(main, extra)
    assert union.lookup(["one text", "another text", None]) == [main_row, cl_row, None]
    with pytest.raises(CompletenessError, match="does not exist"):
        score_inputs.load_rankings(absent, extra)  # the main file stays required


def test_rankings_union_rejects_a_text_ranked_differently_in_the_two_files(tmp_path: Path) -> None:
    row = ranking("same text")
    other = {**row, "exact": list(reversed(row["exact"]))}
    main, extra = tmp_path / "rankings.jsonl", tmp_path / "rankings_cl.jsonl"
    main.write_text(json.dumps(row) + "\n")
    extra.write_text(json.dumps(other) + "\n")
    with pytest.raises(CompletenessError, match="differently"):
        score_inputs.load_rankings(main, extra)


def test_holm_labels_only_the_family_members() -> None:
    def comparison(p: float | None) -> dict:
        return {"p_mcnemar": p, "holm_p": None, "significant": None}

    block = {
        "comparisons": {
            "H1_A": comparison(0.01),
            "H1_B": comparison(0.0001),
            "H2_Van": comparison(0.04),
            "H2_PMC": comparison(0.0001),
            "H3": comparison(None),
            "H4": comparison(0.03),
            "combined": comparison(0.0001),
        }
    }
    out = score.with_holm(block)["comparisons"]
    assert out["H1_A"]["holm_p"] == pytest.approx(0.03) and out["H1_A"]["significant"] is True
    assert out["H4"]["holm_p"] == pytest.approx(0.06) and out["H4"]["significant"] is False
    assert out["H2_Van"]["holm_p"] == pytest.approx(0.06) and out["H2_Van"]["significant"] is False
    for name in ("H1_B", "H2_PMC", "H3", "combined"):  # outside the family
        assert out[name]["holm_p"] is None and out[name]["significant"] is None
    assert block["comparisons"]["H1_A"]["holm_p"] is None  # the input is not modified
    assert score.with_holm(block)["holm"]["family"] == ["H1_A", "H2_Van", "H4"]


def test_holm_significance_boundary_is_alpha_inclusive() -> None:
    block = {
        "comparisons": {
            "H1_A": {"p_mcnemar": 0.05},
            "H2_Van": {"p_mcnemar": 1.0},
            "H4": {"p_mcnemar": 1.0},
        }
    }
    assert score.with_holm(block)["comparisons"]["H1_A"]["holm_p"] == pytest.approx(0.15)
    block["comparisons"]["H1_A"]["p_mcnemar"] = 0.05 / 3
    assert score.with_holm(block)["comparisons"]["H1_A"]["significant"] is True
