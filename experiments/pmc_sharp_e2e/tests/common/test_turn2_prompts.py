"""Unit tests of the pure core of e2e.turn2_prompts: synthetic fixtures, no SHARP, no I/O."""

from __future__ import annotations

import json
import re

from e2e import turn2, turn2_prompts as tp

SYSTEM = "SYS\n{functions}\n"
GOLD = 5
TOP = {
    ("qa", "Van"): [str(i) for i in range(10)],
    ("qa", "PMC"): [str(i) for i in range(5, 15)],  # gold (5) present in both
    ("qb", "Van"): [str(i) for i in range(20, 30)],  # gold absent
    ("qb", "PMC"): [str(i) for i in range(5, 15)],
}
DESC = {str(i): f"desc {i}" for i in range(40)}


def top10(query, index):
    return TOP[(query, index)]


def norm(text):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", text.lower())).strip()


def item(**kw):
    base = {
        "uid": "u1", "set": "R", "request": "show me a dog",
        "queries": {"A": "qa", "B": "qb"},
        "gold": {"cocoid": GOLD, "sentid": 99, "caption": "A dog runs."}, "position": 0,
    }
    return {**base, **kw}


def human(cocoid, exclude):
    return f"human {cocoid} excl {exclude}"


def build(it, **kw):
    perm = [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]
    entries = tp.cell_entries(it, top10, DESC.__getitem__, perm=perm, oracle_position=3,
                              human=kw.get("human"))
    return tp.item_rows(it, entries, SYSTEM), perm


def cells_of(rows):
    return {c: r for r in rows for c in r["cells"]}


def test_cells_and_merge():
    rows, _ = build(item())
    by_cell = cells_of(rows)
    assert set(by_cell) == {f"R|{i}|{c}{v}" for i in ("Van", "PMC") for c in "AB" for v in ([""] if c == "B" else ["", "|C1", "|C2"])}
    # C2 with gold present reuses the primary prompt -> merged into the same row
    assert by_cell["R|Van|A"] is by_cell["R|Van|A|C2"]
    assert by_cell["R|Van|A"]["requery_eligible"] is False
    assert by_cell["R|Van|B"]["requery_eligible"] is True
    # B with gold absent: oracle only exists for A, so no B variants
    assert not any(c.startswith("R|Van|B|") for c in by_cell)
    assert by_cell["R|Van|A"]["prompt_hash"] == tp.prompt_hash(by_cell["R|Van|A"]["prompt"])
    assert len(by_cell["R|Van|A"]["prompt_hash"]) == 16


def test_same_prompt_across_conditions_merges_and_marks_requery():
    rows, _ = build(item(queries={"A": "qa", "B": "qa"}))
    row = cells_of(rows)["R|Van|A"]
    assert {"R|Van|A", "R|Van|B"} <= set(row["cells"]) and row["requery_eligible"] is True


def test_c2_replaces_at_position_when_gold_absent_and_c4_excludes_spoken():
    it = item(queries={"A": "qb", "B": None})
    rows, _ = build(it, human=human)
    by_cell = cells_of(rows)
    c2 = by_cell["R|Van|A|C2"]["candidate_ids"]
    assert c2[3] == str(GOLD) and c2[:3] == TOP[("qb", "Van")][:3]
    assert by_cell["R|PMC|A|C2"] is by_cell["R|PMC|A"]  # gold present under PMC
    c4 = tp.tool_output(by_cell["R|PMC|A|C4"]["prompt"])
    assert [c["description"] for c in c4 if c["image_id"] == "5"] == ["human 5 excl 99"]
    assert [c["description"] for c in c4 if c["image_id"] == "6"] == ["human 6 excl None"]
    assert not any(c.startswith("R|Van|B") for c in by_cell)


def test_no_executed_call_gives_no_rows_and_counts():
    items = [item(), item(uid="u2", queries={"A": None, "B": "qb"}),
             item(uid="u3", queries={"A": None, "B": None}),
             item(uid="n1", set="N", queries={"A": "qa", "B": None}, gold=None, position=-1)]
    rows = []
    for it in items:
        r, _ = build(it)
        rows += r
    counts = tp.count_prompts(rows, items)
    assert counts["R_items"] == 3 and counts["N_items_with_turn2"] == 1
    assert counts["R_items_no_executed_call"] == {"A": 2, "B": 1}
    assert counts["cells"]["N|Van|A"] == {"items": 1, "unique_prompts": 1}
    assert counts["cells"]["R|Van|A"]["items"] == 1
    assert "N|Van|B" not in counts["cells"] and not any(c.startswith("N|") and "|C" in c for c in counts["cells"])


def gate(rows, items, perm):
    return tp.check_gates(rows, {i["uid"]: i for i in items}, top10, norm,
                          {i["uid"]: perm for i in items}, {i["uid"]: 3 for i in items})


def test_gates_pass_then_detect_list_and_leak_violations():
    it = item()
    rows, perm = build(it, human=human)
    result = gate(rows, [it], perm)
    assert result["pass"] and result["a_candidate_lists"]["violations"] == 0
    # leak: a description equal to / containing the spoken caption
    leaky = {**DESC, "7": "Photo: a dog runs"}
    entries = tp.cell_entries(it, top10, leaky.__getitem__, perm=perm, oracle_position=3, human=None)
    leak = gate(tp.item_rows(it, entries, SYSTEM), [it], perm)
    assert not leak["pass"] and leak["b_description_leak"]["violations"] > 0
    # wrong list: swap two ids in a stored row
    bad = [dict(r) for r in rows]
    bad[0]["prompt"] = bad[0]["prompt"].replace('"image_id": "0"', '"image_id": "X"')
    assert not gate(bad, [it], perm)["pass"]


def test_n_item_has_no_gold_check_and_rows_dump_keys():
    it = item(uid="n1", set="N", queries={"A": "qa", "B": None}, gold=None, position=-1)
    rows, perm = build(it)
    assert {c for r in rows for c in r["cells"]} == {"N|Van|A", "N|PMC|A"}
    assert gate(rows, [it], perm)["pass"]
    line = json.loads(tp.dump_rows(rows).splitlines()[0])
    assert list(line) == list(tp.ROW_KEYS)


def test_merge_counts_keeps_other_arms(tmp_path):
    path = tmp_path / "pc.json"
    tp.merge_counts(path, "a", {"rows": 1})
    merged = tp.merge_counts(path, "b", {"rows": 2})
    assert merged == {"a": {"rows": 1}, "b": {"rows": 2}} == json.loads(path.read_text())


def test_permutation_is_shared_by_both_indexes():
    rows, perm = build(item())
    by_cell = cells_of(rows)
    for index in ("Van", "PMC"):
        assert by_cell[f"R|{index}|A|C1"]["candidate_ids"] == [TOP[("qa", index)][i] for i in perm]
    assert turn2.K == 10


# --------------------------------------------------------------------------- gate-2 exclusions


def r_item(uid, cocoid, sentid, caption):
    return {"uid": uid, "gold": {"cocoid": cocoid, "sentid": sentid, "caption": caption}}


SENTS = {
    "1": [{"sentid": 10, "raw": "A dog runs."}, {"sentid": 11, "raw": "Dog sprinting."}],
    "2": [{"sentid": 20, "raw": "A dog runs!"}, {"sentid": 21, "raw": "Cat."}],  # duplicate caption
    "3": [{"sentid": 30, "raw": "Nothing alike."}, {"sentid": 31, "raw": "Other."}],
}
DESCS = {"1": "there is a dog runs", "2": "a cat", "3": "a tree"}


def human_s(cocoid, exclude):
    return turn2.human_caption_description(SENTS[cocoid], exclude)


def test_scan_rules_equal_contains_neither_and_duplicate_caption():
    items = [
        r_item("contains", 1, 10, "A dog runs."),      # gold desc contains it; image 2's C4 equals it
        r_item("neither", 3, 30, "Zebra grazing"),
    ]
    out = tp.scan_exclusions(items, DESCS, human_s, norm)
    assert out["all"] == ["contains"]
    assert out["C4"] == ["contains"]
    assert out["scan"]["gold_description_hits"] == [{"uid": "contains", "image_id": "1"}]
    assert out["scan"]["nongold_description_hits"] == []
    # gold image 1: sentid 10 excluded -> "Dog sprinting." no match; image 2 (not gold) matches
    assert out["scan"]["c4_pairs"] == [{"uid": "contains", "image_id": "2", "gold": False}]
    assert out["scan"]["n_items"] == 2 and out["scan"]["n_images"] == 3
    equal = tp.scan_exclusions([r_item("eq", 3, 30, "A tree")], DESCS, human_s, norm)
    assert equal["all"] == ["eq"] and equal["C4"] == []


def test_exclusions_file_is_write_once_and_verified(tmp_path):
    path = tmp_path / "gate2_exclusions.json"
    computed = tp.scan_exclusions([r_item("x", 3, 30, "A tree")], DESCS, human_s, norm)
    first = tp.ensure_exclusions(path, computed)
    assert first["schema"] == 1 and first["decided"].endswith("+09:00")
    text = path.read_text()
    assert tp.ensure_exclusions(path, computed)["all"] == ["x"] and path.read_text() == text
    changed = {**computed, "all": []}
    try:
        tp.ensure_exclusions(path, changed)
    except tp.ExclusionMismatchError as error:
        assert "write-once" in str(error)
    else:
        raise AssertionError("mismatch not detected")
    assert path.read_text() == text


def test_apply_exclusions_after_draws_and_gate_still_passes():
    keep = item(uid="keep")
    gone = item(uid="gone")
    c4only = item(uid="c4only")
    rows = []
    perm = None
    for it in (keep, gone, c4only):
        r, perm = build(it, human=human)
        rows += r
    n_cells = sum(len(r["cells"]) for r in rows)
    kept, rows_dropped, cells_dropped = tp.apply_exclusions(rows, ["gone"], ["c4only"])
    assert {r["uid"] for r in kept} == {"keep", "c4only"}
    assert not any(c.endswith("|C4") for r in kept if r["uid"] == "c4only" for c in r["cells"])
    assert any(c.endswith("|C4") for r in kept if r["uid"] == "keep" for c in r["cells"])
    assert all(r["cells"] for r in kept)
    assert cells_dropped == n_cells - sum(len(r["cells"]) for r in kept)
    assert rows_dropped == len(rows) - len(kept) > 0
    # surviving rows are untouched apart from the dropped cells
    first = next(r for r in rows if r["uid"] == "keep")
    assert next(r for r in kept if r["uid"] == "keep") == first
    items = [keep, c4only]
    assert gate(kept, items, perm)["pass"]


def test_b_config_9b_is_primary():
    assert tp.B_CONFIG == {"qwen35_08b": "PRIMARY", "llama3b": "PRIMARY", "qwen35_9b": "PRIMARY"}
