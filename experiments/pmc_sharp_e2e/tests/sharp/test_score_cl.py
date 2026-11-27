"""Closed-loop scorer and report on a tiny synthetic fixture (hand-computed expectations).

Five R items, gold = cocoid u1..u5 -> 1..5; u5 has no prompt row (no executed turn-1 call).
Van A:  u1 gold@1 SELECT gold | u2 gold@2 SELECT other | u3 gold absent NONE |
        u4 gold@1 "image_id=4" (integer literal) INVALID
PMC A:  u1 SELECT gold | u2 gold@1 SELECT gold | u3 gold@1 NONE | u4 gold absent, SELECT "99" INVALID
Van B:  shares the Van A rows; u4's gate fires and the T2R output selects the gold
PMC B:  own rows: u1 SELECT gold | u2 INVALID, not requery-eligible | u3 NONE | u4 NONE
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

from e2e import report_cl, score_cl

NO_EXCL = {"all": [], "C4": []}
FILLER = [str(100 + i) for i in range(10)]
GOLD = {"u1": 1, "u2": 2, "u3": 3, "u4": 4, "u5": 5}
MANIFEST = [{"uid": u, "cocoid": c} for u, c in GOLD.items()]


def ids(*head: str) -> list[str]:
    return [*head, *FILLER][:10]


def sel(i: str) -> str:
    return f"[select_image(image_id='{i}')]"


def row(h, uid, cells, cands, eligible=False):
    return {"prompt_hash": h, "prompt": "p", "uid": uid, "cells": cells,
            "candidate_ids": cands, "requery_eligible": eligible}  # fmt: skip


VAN = ["R|Van|A", "R|Van|B"]
ROWS = [
    row("v1", "u1", VAN, ids("1")),
    row("v2", "u2", VAN, ids("20", "2")),
    row("v3", "u3", VAN, ids()),
    row("v4", "u4", VAN, ids("4"), True),
    row("p1", "u1", ["R|PMC|A"], ids("1")),
    row("p2", "u2", ["R|PMC|A"], ids("2")),
    row("p3", "u3", ["R|PMC|A"], ids("3")),
    row("p4", "u4", ["R|PMC|A"], ids()),
    row("q1", "u1", ["R|PMC|B"], ids("1")),
    row("q2", "u2", ["R|PMC|B"], ids("2"), False),
    row("q3", "u3", ["R|PMC|B"], ids("3")),
    row("q4", "u4", ["R|PMC|B"], ids()),
    row("c1v", "u1", ["R|Van|A|C1"], ids("7", "1")),
    row("c1p", "u1", ["R|PMC|A|C1"], ids("7", "1")),
    row("c2v", "u1", ["R|Van|A|C2"], ids("1")),
    row("c2p", "u1", ["R|PMC|A|C2"], ids("1")),
    row("n1", "n1", ["N|Van|A"], ids()),
    row("n2", "n2", ["N|Van|A"], ids()),
]
OUT = {
    "v1": sel("1"), "v2": sel("20"), "v3": "NONE", "v4": "[select_image(image_id=4)]",
    "p1": sel("1"), "p2": sel("2"), "p3": "None.", "p4": sel("99"),
    "q1": sel("1"), "q2": "garbage", "q3": "NONE", "q4": "none of these",
    "c1v": sel("1"), "c1p": sel("7"), "c2v": sel("1"), "c2p": sel("1"),
    "n1": "NONE", "n2": "[foo()]",
}  # fmt: skip


@pytest.fixture()
def files(tmp_path: Path):
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text("\n".join(json.dumps(r) for r in ROWS) + "\n")
    run = tmp_path / "run"
    run.mkdir()
    t2 = [{"prompt_hash": h, "output": o, "n_prompt_tok": 10, "n_gen_tok": 5, "sec": 2.0, "hit_cap": False}
          for h, o in OUT.items()]
    (run / "T2.jsonl").write_text("\n".join(json.dumps(r) for r in t2) + "\n")
    t2r = [{"prompt_hash": "v4", "requery_prompt_hash": "rv4", "output": sel("4"),
            "n_prompt_tok": 12, "n_gen_tok": 6, "sec": 2.0, "hit_cap": False}]  # fmt: skip
    (run / "T2R.jsonl").write_text(json.dumps(t2r[0]) + "\n")
    return prompts, run


@pytest.fixture()
def arm(files):
    return score_cl.score_arm(MANIFEST, *files, NO_EXCL, c3_input(), "NVIDIA T4")


def test_van_a_metrics(arm):
    c = arm["cells"]["R|Van|A"]
    assert (c["n"], c["n_turn2"]) == (5, 4)
    assert c["select_at_10"]["successes"] == 1 and c["select_at_10"]["rate"] == 0.2
    assert c["pool_term"]["successes"] == 3
    assert c["conditional_selection"] == {"n": 3, "count": 1, "rate": 1 / 3}
    assert c["correct_decline"] == {"n": 1, "count": 1, "rate": 1.0}  # u5 has no turn 2
    assert c["false_decline"]["count"] == 0 and c["false_decline"]["n"] == 3
    assert c["invalid"] == {"n": 4, "count": 1, "rate": 0.25}
    assert c["e2e_at_1"]["successes"] == 2
    assert c["llm_gain"]["diff"] == pytest.approx(-0.2)
    assert c["position_1_share"] == {"n": 2, "count": 2, "rate": 1.0}
    assert "requery" not in c


def test_pmc_a_metrics(arm):
    c = arm["cells"]["R|PMC|A"]
    assert c["select_at_10"]["successes"] == 2
    assert c["conditional_selection"]["rate"] == pytest.approx(2 / 3)
    assert c["false_decline"] == {"n": 3, "count": 1, "rate": 1 / 3}
    assert c["correct_decline"]["count"] == 0 and c["correct_decline"]["n"] == 1
    assert c["invalid"]["count"] == 1


def test_select_identity_every_cell(arm):
    for name, c in arm["cells"].items():
        if name.startswith("R|"):
            assert c["select_identity"]["holds"], name
            product = c["select_identity"]["pool_x_conditional"]
            assert product == pytest.approx(c["select_at_10"]["rate"])


def test_b_final_action_rule(arm):
    van_b = arm["cells"]["R|Van|B"]
    assert van_b["select_at_10"]["successes"] == 2  # u4 repaired by the T2R output
    assert van_b["invalid"]["count"] == 0
    assert van_b["requery"]["rate"] == {"n": 4, "count": 1, "rate": 0.25}
    assert van_b["requery"]["outcomes"] == {"SELECT_gold": 1, "SELECT_other": 0, "NONE": 0, "INVALID": 0}
    assert arm["cost"]["R|Van|B"] == {
        "calls": 5, "calls_per_item": 1.0, "prompt_tokens": 52, "completion_tokens": 26,
    }  # fmt: skip
    assert arm["cost"]["R|Van|A"]["calls"] == 4  # same rows, condition A ignores T2R
    pmc_b = arm["cells"]["R|PMC|B"]
    assert pmc_b["select_at_10"]["successes"] == 1
    assert pmc_b["invalid"]["count"] == 1  # not requery-eligible: the T2 output stays final
    assert pmc_b["requery"]["rate"]["count"] == 0


def test_hypotheses_values(arm):
    comps = arm["hypotheses"]["comparisons"]
    assert (comps["H1_A"]["diff"], comps["H1_A"]["b"], comps["H1_A"]["c"]) == (pytest.approx(0.2), 1, 0)
    assert comps["H2_Van"]["diff"] == pytest.approx(0.2)
    assert comps["H4"]["n"] == 2 and comps["H4"]["diff"] == pytest.approx(0.5)
    assert comps["H4"]["stratum"] == "gold in top-10 under both indexes"
    assert comps["H3"]["diff"] == pytest.approx(-0.4)
    assert comps["combined"]["diff"] == 0 and comps["combined"]["p_mcnemar"] == 1.0
    assert comps["H1_B"]["n"] == 5


def test_holm_family_membership(arm):
    hyp = arm["hypotheses"]
    assert hyp["holm_family"] == ["H1_A", "H2_Van", "H4"]
    comps = hyp["comparisons"]
    for key in hyp["holm_family"]:
        assert "p_holm" in comps[key]
    for key in ("H1_B", "H2_PMC", "H3", "combined", "llm_gain_diff"):
        assert "p_holm" not in comps[key]
    assert comps["H3"]["p_mcnemar"] is None


def test_integer_literal_diagnostic(arm):
    lit = arm["diagnostics"]["a_invalid_integer_literal"]
    assert lit["R|Van|A"] == {"n": 1, "count": 1, "rate": 1.0}
    assert lit["R|PMC|A"] == {"n": 1, "count": 0, "rate": 0.0}  # string id outside the list
    assert lit["pooled"]["rate"] == 0.5


@pytest.mark.parametrize(
    "raw,expected",
    [("[select_image(image_id=4)]", True), ("[select_image(4)]", True),
     ("[select_image('4')]", True), ("[select_image('77')]", False),
     ("[select_image(image_id=77)]", False), ("[select_image(image_id='4')]", False),
     ("[other(image_id=4)]", False), ("NONE", False)],
)  # fmt: skip
def test_integer_literal_unit(raw, expected):
    item = score_cl.Item("INVALID", None, ("4", "5"), False, None, raw, 1, 0, 0)
    assert score_cl.integer_literal(item) is expected


def test_n_diagnostic(arm):
    block = arm["diagnostics"]["n_set_none_share"]["N|Van|A"]
    assert block == {"n": 2, "count": 1, "rate": 0.5}


def test_controls(arm):
    c1 = arm["controls"]["C1"]["cells"]
    assert c1["R|Van|A|C1"]["position_1_share"] == {"n": 1, "count": 0, "rate": 0.0}
    assert c1["R|PMC|A|C1"]["position_1_share"]["count"] == 1
    assert c1["R|Van|A|C1"]["select_at_10"]["successes"] == 1
    assert "e2e_at_1" not in c1["R|Van|A|C1"]
    c2 = arm["controls"]["C2"]
    assert c2["pmc_minus_van"]["n"] == 5 and c2["pmc_minus_van"]["diff"] == 0


def test_determinism_and_provenance(files):
    first = score_cl.score_arm(MANIFEST, *files, NO_EXCL)
    second = score_cl.score_arm(MANIFEST, *files, NO_EXCL)
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)
    prov = score_cl.provenance([files[0], files[1] / "T2.jsonl"])
    assert len(next(iter(prov["inputs_sha256"].values()))) == 64
    assert "score_cl.py" in prov["code_sha256"]


def test_missing_t2r_raises(files):
    prompts, run = files
    (run / "T2R.jsonl").write_text("")
    with pytest.raises(score_cl.CompletenessError, match="T2R"):
        score_cl.score_arm(MANIFEST, prompts, run, NO_EXCL)


def full_results(arm):
    return {
        "schema_version": 1, "generated_at": "t",
        "data": {"arms": ["a"], "primary_metric": "Select@10", "n_R": 5},
        "arms": {"a": arm},
        "provenance": {"gate2_exclusions": {"all": ["u9"], "C4": ["u8"], "sha256": "2" * 64},
                       "inputs_sha256": {"x": "0" * 64}, "code_sha256": {"score_cl.py": "1" * 64}},
    }  # fmt: skip


def test_report_wording(arm):
    results = full_results(arm)
    md = report_cl.render(results)
    assert md == report_cl.render(copy.deepcopy(results))
    assert "reasoning" not in md.lower()
    assert "both-retrieved stratum" in md
    h3 = results["arms"]["a"]["hypotheses"]["comparisons"]["H3"]
    flagged = copy.deepcopy(results)
    flagged["arms"]["a"]["hypotheses"]["comparisons"]["H3"].update(ci_excludes_zero=False, ci=[-1.0, 0.1])
    assert "no interaction detected" in report_cl.render(flagged)
    flagged["arms"]["a"]["hypotheses"]["comparisons"]["H3"].update(ci_excludes_zero=True, ci=[0.1, 0.5])
    assert "no interaction detected" not in report_cl.render(flagged)
    assert h3["diff"] == pytest.approx(-0.4)


def test_report_reads_only_json(arm):
    results = full_results(arm)
    del results["arms"]["a"]["hypotheses"]["comparisons"]["H1_B"]
    with pytest.raises(KeyError):
        report_cl.render(results)


def test_exclusion_all_removes_item_everywhere(files):
    prompts, run = files
    arm = score_cl.score_arm(MANIFEST, prompts, run, {"all": ["u1"], "C4": []})
    assert arm["n_items"] == {"primary_C1_C2": 4, "C4": 4}
    van_a = arm["cells"]["R|Van|A"]
    assert van_a["n"] == 4 and van_a["n_turn2"] == 3  # u1 absent, not scored 0
    assert van_a["select_at_10"]["successes"] == 0
    assert van_a["pool_term"]["n"] == 4 and van_a["pool_term"]["successes"] == 2  # u2, u4
    assert van_a["e2e_at_1"]["successes"] == 1  # u4 only
    assert arm["cost"]["R|Van|A"]["calls"] == 3
    assert arm["excluded_rows_ignored"]["R|Van|A"] == 1
    assert arm["hypotheses"]["comparisons"]["H1_A"]["n"] == 4
    assert arm["cells"]["R|Van|A|C2"]["n"] == 4  # C1/C2 use the same set


def test_exclusion_c4_only_leaves_primary_untouched(files):
    prompts, run = files
    rows = ROWS + [
        row("c4v", "u1", ["R|Van|A|C4"], ids("1")),
        row("c4p", "u1", ["R|PMC|A|C4"], ids("1")),
        row("c4v2", "u2", ["R|Van|A|C4"], ids("2")),
        row("c4p2", "u2", ["R|PMC|A|C4"], ids("2")),
    ]
    prompts.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    with (run / "T2.jsonl").open("a") as handle:
        for h in ("c4v", "c4p", "c4v2", "c4p2"):
            handle.write(json.dumps({"prompt_hash": h, "output": sel("1" if h[-1] != "2" else "2"),
                                     "n_prompt_tok": 1, "n_gen_tok": 1, "sec": 1.0}) + "\n")  # fmt: skip
    base = score_cl.score_arm(MANIFEST, prompts, run, NO_EXCL)
    cut = score_cl.score_arm(MANIFEST, prompts, run, {"all": [], "C4": ["u1"]})
    assert base["hypotheses"] == cut["hypotheses"] and base["cells"]["R|Van|A"] == cut["cells"]["R|Van|A"]
    assert base["n_items"] == {"primary_C1_C2": 5, "C4": 5}
    assert cut["n_items"] == {"primary_C1_C2": 5, "C4": 4}
    assert cut["cells"]["R|Van|A|C4"]["n"] == 4
    assert cut["controls"]["C4"]["pmc_minus_van"]["n"] == 4
    assert cut["excluded_rows_ignored"]["R|Van|A|C4"] == 1


def test_unexecuted_non_excluded_item_scores_zero(files):
    prompts, run = files
    arm = score_cl.score_arm(MANIFEST, prompts, run, {"all": ["u1"], "C4": []})
    assert arm["cells"]["R|PMC|A"]["n"] == 4 and arm["cells"]["R|PMC|A"]["n_turn2"] == 3
    assert arm["cells"]["R|PMC|A"]["pool_term"]["n"] == 4  # u5 has no row but stays in n


def test_missing_exclusion_file_exits_2(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(score_cl, "results_path", lambda name: tmp_path / name)
    monkeypatch.setattr(score_cl, "load_manifests", lambda: type("M", (), {"r": MANIFEST})())
    assert score_cl.main(["score", "--arms", "llama3b", "--run-dir", str(tmp_path / "{arm}")]) == 2
    assert "gate2_exclusions.json" in capsys.readouterr().err


def test_load_exclusions_roundtrip(tmp_path):
    path = tmp_path / "e.json"
    path.write_text(json.dumps({"schema": 1, "all": ["a"], "C4": ["b"], "scan": {}}))
    assert score_cl.load_exclusions(path) == {"all": ["a"], "C4": ["b"]}
    path.write_text(json.dumps({"all": "a", "C4": []}))
    with pytest.raises(score_cl.CompletenessError):
        score_cl.load_exclusions(path)


def test_report_states_item_sets_and_deviations(arm):
    md = report_cl.render(full_results(arm))
    assert "DEVIATIONS_CL.md CL-D1, CL-D2" in md and "C4 n = 5" in md and "u9" in md and "u8" in md


def rank_row(text, **lists):
    return {"text_sha256": hashlib.sha256(text.encode()).hexdigest(), "text": text, **lists}


QUERIES = {"u1": "q1", "u2": "q2", "u3": "q3", "u4": "q4", "u5": None}
EXACT = {"q1": [1, 2, 3, 9], "q2": [1, 2, 3, 9], "q3": [1, 2, 3, 9], "q4": [1, 2, 3, 9]}
RAND = {"q1": [1, 2, 3], "q2": [9, 2], "q3": [7], "q4": [4, 5]}
VANR = {"q1": [1], "q2": [2], "q3": [3], "q4": [4]}


def c3_input(drop=None):
    c3_rows = {}
    base = {}
    for q in EXACT:
        r = rank_row(q, exact=EXACT[q], **{"randdir@norerank": RAND[q]})
        if q != drop:
            c3_rows[r["text_sha256"]] = r
        b = rank_row(q, exact=EXACT[q], **{"vanilla@norerank": VANR[q], "pmc_primary@norerank": RAND[q]})
        base[b["text_sha256"]] = b
    return score_cl.C3Input(QUERIES, c3_rows, base)


def test_c3_toy_ranking(files):
    arm = score_cl.score_arm(MANIFEST, *files, NO_EXCL, c3_input(), "NVIDIA T4")
    c3 = arm["controls"]["C3"]
    assert (c3["n_items"], c3["n_executed"]) == (5, 4)
    rd, van = c3["indexes"]["randdir@norerank"], c3["indexes"]["vanilla@norerank"]
    assert rd["e2e_at_1"]["successes"] == 2 and rd["e2e_at_1"]["n"] == 5  # u1, u4; u5 scores 0
    assert rd["e2e_at_10"]["successes"] == 3  # u1, u2, u4
    assert rd["ann_fidelity"] == pytest.approx((3 + 2 + 0 + 0) / 4 / 100)  # u5 skipped
    assert van["e2e_at_1"]["successes"] == 4 and van["ann_fidelity"] == pytest.approx(3 / 4 / 100)
    assert c3["indexes"]["pmc_primary@norerank"]["e2e_at_10"]["successes"] == 3


def test_c3_missing_ranking_raises(files):
    with pytest.raises(score_cl.CompletenessError, match="C3"):
        score_cl.score_arm(MANIFEST, *files, NO_EXCL, c3_input(drop="q2"))


def test_c3_missing_file_exits_2(tmp_path, monkeypatch, capsys):
    (tmp_path / "cl").mkdir()
    (tmp_path / "cl" / "gate2_exclusions.json").write_text(json.dumps({"all": [], "C4": []}))
    monkeypatch.setattr(score_cl, "results_path", lambda name: tmp_path / name)
    monkeypatch.setattr(score_cl, "load_manifests", lambda: type("M", (), {"r": MANIFEST})())
    assert score_cl.main(["score", "--arms", "llama3b", "--run-dir", str(tmp_path / "{arm}")]) == 2
    assert "rankings_c3.jsonl does not exist" in capsys.readouterr().err


def test_c3_and_run_cost_add_only_new_keys(files):
    prompts, run = files
    (run / "T2.jsonl").write_text(
        "\n".join(
            json.dumps({"prompt_hash": h, "output": o, "n_prompt_tok": 10, "n_gen_tok": 5,
                        "sec": 2.0, "hit_cap": h == "p1"})
            for h, o in OUT.items()
        )
        + "\n"
    )  # fmt: skip
    base = score_cl.score_arm(MANIFEST, prompts, run, NO_EXCL)
    withc3 = score_cl.score_arm(MANIFEST, prompts, run, NO_EXCL, c3_input(), "NVIDIA T4")
    stripped = copy.deepcopy(withc3)
    del stripped["controls"]["C3"]
    stripped["cost_run"]["device"] = None
    assert json.dumps(stripped, sort_keys=True) == json.dumps(base, sort_keys=True)
    cost = withc3["cost_run"]
    assert cost["device"] == "NVIDIA T4" and cost["hit_cap"] == {"T2": 1, "T2R": 0}
    assert cost["wall_clock_sec_per_call"]["mean"] == 2.0


def test_report_c3_and_cost(files):
    arm = score_cl.score_arm(MANIFEST, *files, NO_EXCL, c3_input(), "NVIDIA T4")
    md = report_cl.render(full_results(arm))
    assert "tests whether any database shift helps (PREREG_CL sec. 7)" in md
    assert "randdir@norerank" in md and "NVIDIA T4" in md and "cap hits" in md


def test_c3_caveat_line_from_json_counts(arm):
    # toy: randdir E2E@10 = 3, E2E@1 = 2; vanilla 4 and 4; pmc_primary = randdir lists (3, 2)
    md = report_cl.render(full_results(arm))
    assert ("randdir changes E2E@10 by -1 and E2E@1 by -2 items (of 5), against -1 and -2 "
            "for pmc_primary") in md  # fmt: skip
    assert "gives n/a of PMC's E2E@10 gain and n/a of its E2E@1 gain." in md
    assert report_cl.C3_SENTENCE in md
    assert (report_cl.c3_share(2, 4), report_cl.c3_share(0, 4), report_cl.c3_share(3, 0)) == (
        "50.0%", "none", "n/a")  # fmt: skip
