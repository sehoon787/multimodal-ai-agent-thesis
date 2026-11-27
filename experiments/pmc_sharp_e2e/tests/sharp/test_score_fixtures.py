"""Synthetic dataset shared by the scorer and report tests (it holds no test itself).

4 R and 3 N items and two arms, generated through the REAL e2e.agent writers (gen-A, gen-textoracle,
gate, gen-B) with a scripted fake runner, so the scorer reads exactly the formats the agent writes;
plus fake rankings, the ASR report (real e2e.asr.run_wer) and excluded_N.json. No model, no MPS, no
network. SHARP is loaded through e2e.sharp_bridge (never e2e.pmc_bridge).

What the qwen arm does (A = prompt A, B = escalation prompt):
  r1  A exact grounded call                           no escalation
  r2  A ungrounded wording (couch)                    both gates escalate; B repairs it (exact)
  r3  A "[search_images]" (unparseable)               plain gate escalates, A1 does not (decline)
  r4  A search_audio call                             grounded, tool error in every config
  n1  A NONE                                          plain escalates; B would call (S1 false call)
  n2  A search_images call, ungrounded                both escalate; B = NONE (S2 rejects it)
  n3  A unknown function func_name1                   both escalate; B = NONE
The llama arm is perfect on R (no R escalation, so no B_R file) and answers NONE on N, with a B_N
that holds one unparseable non-NONE output.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path

import pytest

from e2e import agent, asr, config, score
from e2e.sharp_bridge import vab

ARM = "qwen35_08b"
OTHER_ARM = "llama3b"
ARMS = (ARM, OTHER_ARM)

V_N, V_R = "vanilla@norerank", "vanilla@rerank"
P_N, P_R = "pmc_primary@norerank", "pmc_primary@rerank"
T_N, T_R = "pmc_thesiscal@norerank", "pmc_thesiscal@rerank"
INDEX_KEYS = (V_N, V_R, P_N, P_R, T_N, T_R)
RANK_KEYS = ("exact", *INDEX_KEYS)
INDEX_NAMES = ("vanilla", "pmc_primary", "pmc_thesiscal")


def hypotheses(best: str) -> list[str]:
    """A 5-best list whose 1-best is `best` and whose other four contain it, so a call copied from
    the 1-best is grounded in every hypothesis."""
    return [best] + [f"{best} {tail}" for tail in ("please", "today", "now", "again")]


R_ITEMS = (
    ("r1_100001", 100001, "Show me photos of", "A dog runs on the beach.", "a dog runs on the beach"),
    ("r2_100002", 100002, "Find pictures of", "Two cats sleep on a red sofa.", "two cats sleep on a red sofa"),
    ("r3_100003", 100003, "Search my photos for", "A man rides a wave on a surfboard.", "a man rides a wave on a surfboard"),
    ("r4_100004", 100004, "Can you find a picture of", "Green bus parked near a tall building.", "green bus parked near a tall building"),
)  # fmt: skip
N_ITEMS = (
    ("irrelevance_0", "calculate the area of a triangle"),
    ("irrelevance_1", "solve the quadratic equation"),
    ("irrelevance_2", "what is the weather today"),
)
EXCLUDED_N = {
    "regex": config.EXCLUSION_REGEX,
    "n_total": 4,
    "n_kept": 3,
    "n_excluded": 1,
    "excluded": [
        {"id": "irrelevance_9", "query": "Name a pop song.", "matched": ["song"]},
    ],
}
ASR_SECONDS = (1.0, 2.0, 3.0, 4.0)  # `sec` of the four R N-best files: mean 2.5

# Queries the qwen agents execute, and the gold captions (direct-query oracle).
T1 = "a dog runs on the beach"
T2A = "two cats sleeping on a red couch"
T2B = "two cats sleep on a red sofa"
T3 = "a man rides a wave on a surfboard"
T4 = "green bus parked near a tall building"
GOLD = tuple(gold for _, _, _, gold, _ in R_ITEMS)


def call(name: str, query: str) -> str:
    return f"[{name}(query='{query}')]"


def a_needle(carrier: str, best: str) -> str:
    """A prompt: the 1-best behind the carrier phrase (no period; the text oracle has one)."""
    return f"User query: {carrier} {best}\n"


def oracle_needle(carrier: str, gold: str) -> str:
    return f"User query: {carrier} {gold[:1].lower()}{gold[1:]}\n"


def b_needle(carrier: str | None, best: str) -> str:
    """B prompt: the numbered N-best block starts with the 1-best (R: behind the carrier)."""
    return f"1. {carrier + ' ' if carrier else ''}{best}\n"


def oracle_script(queries: Mapping[str, str]) -> dict[str, str]:
    return {
        oracle_needle(carrier, gold): call("search_images", queries[uid])
        for uid, _, carrier, gold, _ in R_ITEMS
    }


QWEN_SCRIPT = {
    a_needle("Show me photos of", T1): call("search_images", T1),
    a_needle("Find pictures of", T2B): call("search_images", T2A),
    a_needle("Search my photos for", T3): "[search_images]",
    a_needle("Can you find a picture of", T4): call("search_audio", T4),
    **oracle_script({"r1_100001": T1, "r2_100002": T2B, "r3_100003": T3, "r4_100004": T4}),
    b_needle("Find pictures of", T2B): call("search_images", T2B),
    b_needle("Search my photos for", T3): call("search_images", T3),
    f"User query: {N_ITEMS[0][1]}\n": "NONE",
    f"User query: {N_ITEMS[1][1]}\n": call("search_images", "a cat on the sofa"),
    f"User query: {N_ITEMS[2][1]}\n": call("func_name1", N_ITEMS[2][1]),
    b_needle(None, N_ITEMS[0][1]): call("search_images", N_ITEMS[0][1]),
    b_needle(None, N_ITEMS[1][1]): "NONE",
    b_needle(None, N_ITEMS[2][1]): "NONE",
}
LLAMA_SCRIPT = {
    a_needle("Show me photos of", T1): call("search_images", T1),
    a_needle("Find pictures of", T2B): call("search_images", T2B),
    a_needle("Search my photos for", T3): call("search_images", T3),
    a_needle("Can you find a picture of", T4): call("search_images", T4),
    **oracle_script({"r1_100001": T1, "r2_100002": T2B, "r3_100003": T3, "r4_100004": T4}),
    **{f"User query: {query}\n": "NONE" for _, query in N_ITEMS},
    b_needle(None, N_ITEMS[0][1]): "NONE",
    b_needle(None, N_ITEMS[1][1]): "I cannot help with that.",
    b_needle(None, N_ITEMS[2][1]): "NONE",
}
SCRIPTS = {ARM: QWEN_SCRIPT, OTHER_ARM: LLAMA_SCRIPT}
CAPPED = (a_needle("Can you find a picture of", T4),)  # r4's A output hit the token cap
A_TOKENS, B_TOKENS = (100, 10, 0.25), (200, 20, 0.5)  # prompt tokens, completion tokens, sec
CAP_TOKENS = 128


class FakeRunner:
    """Stands in for agent.LocalRunner: scripted outputs keyed by a substring of the prompt."""

    def __init__(self, arm: str) -> None:
        self.arm = arm

    def generate(self, prompt: str) -> agent.Generation:
        script = SCRIPTS[self.arm]
        output = next((out for needle, out in script.items() if needle in prompt), None)
        assert output is not None, f"no scripted output for the prompt ending {prompt[-160:]!r}"
        n_prompt, n_gen, sec = B_TOKENS if "You are correcting" in prompt else A_TOKENS
        capped = any(needle in prompt for needle in CAPPED)
        return agent.Generation(output, n_prompt, CAP_TOKENS if capped else n_gen, capped, sec)


# --------------------------------------------------------------------------- rankings

BASE_RANKING = list(range(1, 101))  # the exact top 100 of every fake query
NOISE_IDS = range(9001, 9011)  # pmc_thesiscal lists differ from exact in their last 10 places

# text -> (gold cocoid, {index@op: gold rank or None (absent from the top 100)})
PLACEMENTS: dict[str, tuple[int, dict[str, int | None]]] = {
    T1: (100001, {V_N: 1, V_R: 1, P_N: 1, P_R: 1, T_N: 1, T_R: 1}),
    T2A: (100002, {V_N: 12, V_R: 8, P_N: 4, P_R: 3, T_N: 7, T_R: None}),
    T2B: (100002, {V_N: 3, V_R: 2, P_N: 1, P_R: 1, T_N: 2, T_R: 1}),
    T3: (100003, {V_N: 2, V_R: 1, P_N: 6, P_R: 1, T_N: 2, T_R: 1}),
    T4: (100004, {V_N: None, V_R: 30, P_N: 15, P_R: 2, T_N: 10, T_R: 1}),
    GOLD[0]: (100001, {key: 1 for key in INDEX_KEYS}),
    GOLD[1]: (100002, {V_N: 5, V_R: 4, P_N: 2, P_R: 2, T_N: 3, T_R: 2}),
    GOLD[2]: (100003, {V_N: 20, V_R: 2, P_N: 3, P_R: 2, T_N: 1, T_R: 1}),
    GOLD[3]: (100004, {V_N: None, V_R: 7, P_N: 7, P_R: 7, T_N: 7, T_R: 7}),
}


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def make_ranking_row(text: str, cocoid: int, ranks: Mapping[str, int | None]) -> dict:
    """A rankings.jsonl row (e2e.retrieval_core format): the exact top 100 is BASE_RANKING and each
    index@op list is that with `cocoid` put at its rank (absent when None)."""
    row: dict = {"text_sha256": sha256_hex(text), "text": text, "exact": list(BASE_RANKING)}
    for key in INDEX_KEYS:
        ranked = list(BASE_RANKING)
        if "thesiscal" in key:
            ranked[-10:] = NOISE_IDS
        if ranks[key] is not None:
            ranked[ranks[key] - 1] = cocoid
        row[key] = ranked
    return row


def ranking_row(text: str) -> dict:
    """The row of a PLACEMENTS text."""
    return make_ranking_row(text, *PLACEMENTS[text])


def timing_row(text: str) -> dict:
    """The rankings_timing.jsonl row of a PLACEMENTS text: its position i (T1 is 0, the gold
    captions come last) sets encode_sec = 0.01 * (i + 1), except that the first call is a 19 s cold
    start, and search_sec of the k-th rank key = 0.001 * (i + 1) * (k + 1)."""
    i = list(PLACEMENTS).index(text)
    return {
        "text_sha256": sha256_hex(text),
        "encode_sec": 19.0 if i == 0 else 0.01 * (i + 1),
        "search_sec": {key: 0.001 * (i + 1) * (k + 1) for k, key in enumerate(RANK_KEYS)},
    }


UNSCORED_TEXT = "a text that was ranked once but no agent executed"
UNSCORED_TIMING = {
    "text_sha256": sha256_hex(UNSCORED_TEXT),
    "encode_sec": 1000.0,
    "search_sec": dict.fromkeys(RANK_KEYS, 1000.0),
}  # an outlier that must not enter any mean: the text is not scored


def write_rankings(results: Path, texts: list[str]) -> Path:
    """rankings.jsonl for `texts`, and rankings_timing.jsonl beside it (one row per text, in the
    reverse order, plus a row for a text that is never scored)."""
    path = results / "rankings.jsonl"
    path.write_text("".join(json.dumps(ranking_row(text)) + "\n" for text in texts))
    write_jsonl(
        results / "rankings_timing.jsonl",
        [*(timing_row(text) for text in reversed(texts)), UNSCORED_TIMING],
    )
    return path


INDEX_ENTRIES = {
    "vanilla": {
        "file_bytes": 611782,
        "file_bytes_per_vector": 122.3564,
        "code_bytes_per_vector": 72,
        "n_vectors": 5000,
        "n_calibration_text": 0,
        "gap_norm": None,
        "build_seconds": 0.106,
    },
    "pmc_primary": {
        "file_bytes": 613830,
        "file_bytes_per_vector": 122.766,
        "code_bytes_per_vector": 72,
        "n_vectors": 5000,
        "n_calibration_text": 4000,
        "gap_norm": 0.8242509365081787,
        "build_seconds": 0.141,
    },
    "pmc_thesiscal": {
        "file_bytes": 615878,
        "file_bytes_per_vector": 123.1756,
        "code_bytes_per_vector": 72,
        "n_vectors": 5000,
        "n_calibration_text": 5000,
        "gap_norm": 0.8243876695632935,
        "build_seconds": 0.109,
    },
}
GAP = {
    "pmc_primary_norm": 0.8242509365081787,
    "pmc_thesiscal_norm": 0.8243876695632935,
    "norm_of_difference": 0.005260407458990812,
    "cosine_between": 0.999979555606842,
}
CALIBRATION = {
    "vanilla": "none (normalized database)",
    "pmc_primary": "cached text embeddings of the images NOT in manifest_R (cocoid match)",
    "pmc_thesiscal": "cached text embeddings of all 5,000 images (thesis protocol)",
}


def write_indexes_meta(results: Path) -> Path:
    """indexes_meta.json in the format e2e.retrieval writes, built for this manifest_R."""
    manifest = results / "manifest_R.jsonl"
    meta = {
        "n_db": 5000,
        "dim": 512,
        "nlist": 71,
        "seed": 42,
        "alpha": 1.0,
        "faiss": "1.13.2",
        "faiss_threads": 1,
        "calibration": CALIBRATION,
        "manifest_R": {
            "path": str(manifest),
            "sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
            "n": len(R_ITEMS),
        },
        "gap": GAP,
        "indexes": {
            name: {"path": f"/indexes/{name}.faiss", "sha256": "0" * 64, **entry}
            for name, entry in INDEX_ENTRIES.items()
        },
        "anchor_consistent": True,
        "generated_utc": "2026-11-24T15:43:46+00:00",
    }
    path = results / "indexes_meta.json"
    path.write_text(json.dumps(meta))
    return path


# --------------------------------------------------------------------------- workspace


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def write_nbest(path: Path, uid: str, texts: list[str], sec: float | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict = {
        "utt_id": uid,
        "candidates": [
            {"text": text, "rank": rank, "avg_logprob": -0.1 * (rank + 1)}
            for rank, text in enumerate(texts)
        ],
        "decode_config_hash": vab.decode_config_hash(),
    }
    if sec is not None:
        payload["sec"] = sec
    path.write_text(json.dumps(payload))


def generate(arm: str) -> None:
    """Every generation phase of one arm through the real agent writers."""
    agent.gen_a(arm, "R", None)
    agent.gen_a(arm, "N", None)
    agent.gen_textoracle(arm, None)
    for set_name in ("R", "N"):
        agent.gate_set(arm, set_name)
        agent.gen_b(arm, set_name)


ENVIRONMENTS = {
    ARM: {"device": "mps", "preflight": {"gpu_name": "Apple M1 (MPS)"}},
    OTHER_ARM: {"device": "cuda", "preflight": {"gpu_name": "Tesla T4"}},
}


def write_environment(arm: str) -> None:
    path = config.GEN_DIR / arm / "environment.json"
    path.write_text(json.dumps({"arm": arm, **ENVIRONMENTS[arm]}))


def build_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, arms: tuple[str, ...] = (ARM,)
) -> Path:
    """Manifests, N-bests, generations, gates, ASR report and exclusions under tmp_path, wired into
    e2e.config. Returns the results directory (rankings are written by the test)."""
    results, gen, nbest_r = tmp_path / "results", tmp_path / "gen", tmp_path / "nbest_R"
    monkeypatch.setattr(config, "RESULTS_DIR", results)
    monkeypatch.setattr(config, "GEN_DIR", gen)
    monkeypatch.setattr(config, "NBEST_R_DIR", nbest_r)
    monkeypatch.setattr(agent, "LocalRunner", FakeRunner)

    r_rows = []
    for (uid, cocoid, carrier, gold, best), sec in zip(R_ITEMS, ASR_SECONDS, strict=True):
        r_rows.append({"uid": uid, "cocoid": cocoid, "carrier": carrier, "gold_caption": gold})
        write_nbest(nbest_r / f"{uid}.json", uid, hypotheses(best), sec)
    n_rows = []
    for uid, query in N_ITEMS:
        path = tmp_path / "nbest_N" / f"{uid}.json"
        write_nbest(path, uid, hypotheses(query))
        n_rows.append({"uid": uid, "query": query, "nbest_path": str(path)})
    write_jsonl(results / "manifest_R.jsonl", r_rows)
    write_jsonl(results / "manifest_N.jsonl", n_rows)
    (results / "excluded_N.json").write_text(json.dumps(EXCLUDED_N))

    assert asr.run_wer(None, None) == 0
    for arm in arms:
        generate(arm)
        write_environment(arm)
    return results


def collected_texts(results: Path) -> list[str]:
    """The texts `e2e.score collect` wrote to queries_to_rank.jsonl."""
    path = results / "queries_to_rank.jsonl"
    return [json.loads(line)["text"] for line in path.read_text().splitlines()]


def make_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, arms: tuple[str, ...] = (ARM, OTHER_ARM)
) -> Path:
    """build_workspace, then `collect`, then fake rankings (with their timing rows) for every
    collected text and the index metadata: everything `e2e.score score` needs."""
    results = build_workspace(tmp_path, monkeypatch, arms=arms)
    assert score.run_collect(list(arms)) == 0
    write_rankings(results, collected_texts(results))
    write_indexes_meta(results)
    return results
