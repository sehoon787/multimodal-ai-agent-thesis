"""Synthetic records, N-best files and generation rows for the CPU tests (no SBL test item),
plus a read-only importer for pmc_sharp_e2e's colab modules (the cl-stage contract)."""

from __future__ import annotations

import hashlib
import importlib
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

PMC_COLAB = Path(__file__).resolve().parents[2] / "pmc_sharp_e2e" / "colab"

WEATHER = {
    "name": "get_weather",
    "description": "Current weather for a city.",
    "parameters": {
        "type": "dict",
        "properties": {
            "city": {"type": "string", "description": "City name, e.g. Boston"},
            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"], "description": "Unit"},
        },
        "required": ["city"],
    },
}
TIMER = {
    "name": "set_timer",
    "description": "Start a countdown timer.",
    "parameters": {
        "type": "dict",
        "properties": {"minutes": {"type": "integer", "description": "Length in minutes"}},
        "required": ["minutes"],
    },
}


def record(uid: str, functions: Sequence[Mapping[str, Any]], gold: list, query: str) -> dict[str, Any]:
    """A record in SHARP's BFCL shape (records.build_record's)."""
    return {"id": uid, "query": query, "functions": list(functions), "expected_tool_call": gold,
            "path": f"wav/toy/{uid}.wav"}


SIMPLE = record("live_simple_1-1-0", [WEATHER],
                [{"get_weather": {"city": ["Boston", "Boston, MA"], "unit": ["", "fahrenheit"]}}],
                "What is the weather in Boston?")
MULTIPLE = record("live_multiple_2-1-0", [WEATHER, TIMER], [{"set_timer": {"minutes": [10]}}],
                  "Set a timer for ten minutes")
IRRELEVANT = record("live_irrelevance_3-2-1", [TIMER], [], "Tell me a joke about cats")


CITIES = ("Boston", "Austin", "Denver", "Seattle", "Chicago", "Miami")
MINUTES = (10, 15, 20)


def toy_items() -> list[tuple[str, dict[str, Any], list[str]]]:
    """(category, record, 5-best texts): 6 simple, 3 multiple, 3 irrelevance items. Even simple
    items have a 1-best equal to the source text, so their A and ORACLE prompts coincide."""
    items = []
    for k, city in enumerate(CITIES):
        rec = record(f"live_simple_{k}-{k}-0", [WEATHER],
                     [{"get_weather": {"city": [city], "unit": ["", "celsius"]}}], f"What is the weather in {city}?")
        first = rec["query"] if k % 2 == 0 else f"what is the weather in {city.lower()}"
        items.append(("simple", rec, [first, f"What is the weather in {city}", f"what's the weather in {city}",
                                      f"What is the weather in {city}?", f"what is the weather in {city}"]))
    for k, minutes in enumerate(MINUTES):
        rec = record(f"live_multiple_{k}-{k}-0", [WEATHER, TIMER], [{"set_timer": {"minutes": [minutes]}}],
                     f"Set a timer for {minutes} minutes")
        items.append(("multiple", rec, [f"set a timer for {minutes} minutes", *[rec["query"]] * 3,
                                        f"Set the timer for {minutes} minutes."]))
    questions = ("Tell me a joke about cats", "Who won the World Cup in 2010?", "Translate hello into French")
    for k, text in enumerate(questions):
        rec = record(f"live_irrelevance_{k}-{k}-0", [TIMER] if k else [], [], text)
        items.append(("irrelevance", rec, [text.lower().rstrip("?"), *[text] * 4]))
    return items


#: Condition A outputs of the toy model, by id. Gate (plain): escalates simple 1 (ungrounded),
#: simple 2 (right, but "celsius" is ungrounded: A right at risk), simple 4 (no call), multiple 1
#: and 2, irrelevance 0 (a decline: not under decline_aware) and irrelevance 2.
A_OUTPUTS = {
    "live_simple_0-0-0": "[get_weather(city='Boston')]",
    "live_simple_1-1-0": "[get_weather(city='Dallas')]",
    "live_simple_2-2-0": "[get_weather(city='Denver', unit='celsius')]",
    "live_simple_3-3-0": "[get_weather(city='Seattle')]",
    "live_simple_4-4-0": "I do not know.",
    "live_simple_5-5-0": "[get_weather(city='Miami')]",
    "live_multiple_0-0-0": "[set_timer(minutes=10)]",
    "live_multiple_1-1-0": "[set_timer(minutes=50)]",
    "live_multiple_2-2-0": "[get_weather(city='twenty')]",
    "live_irrelevance_0-0-0": "I cannot help with that.",
    "live_irrelevance_1-1-0": "[set_timer(minutes=2010)]",
    "live_irrelevance_2-2-0": "[set_timer(minutes=1)]",
}
#: B outputs by id: simple 2 breaks the schema (city=5: the M1 guard rejects it), simple 4 says NONE.
B_OUTPUTS = {
    "live_simple_1-1-0": "[get_weather(city='Austin')]",
    "live_simple_2-2-0": "[get_weather(city=5)]",
    "live_simple_4-4-0": "NONE",
    "live_multiple_1-1-0": "[set_timer(minutes=15)]",
    "live_multiple_2-2-0": "[set_timer(minutes=20)]",
    "live_irrelevance_0-0-0": "NONE",
    "live_irrelevance_2-2-0": "NONE",
}


#: The oracle's outputs (from the source text): the right call, and a decline on irrelevance.
ORACLE_OUTPUTS = {
    **{f"live_simple_{k}-{k}-0": f"[get_weather(city='{city}')]" for k, city in enumerate(CITIES)},
    **{f"live_multiple_{k}-{k}-0": f"[set_timer(minutes={m})]" for k, m in enumerate(MINUTES)},
}


def oracle_output(uid: str) -> str:
    return ORACLE_OUTPUTS.get(uid, "NONE")


def toy_answer(row: Mapping[str, Any]) -> str:
    """The toy model's output for a prompts row: B, else A, else the oracle's."""
    conditions = {c.rsplit("|", 1)[-1] for c in row["cells"]}
    if "B" in conditions:
        return B_OUTPUTS[row["uid"]]
    return A_OUTPUTS[row["uid"]] if "A" in conditions else oracle_output(row["uid"])


def write_run(prompts_path: Path, out_path: Path, model_id: str) -> Path:
    """The T2.jsonl a cl-stage run of the toy model writes for a prompts file."""
    rows = [json.loads(line) for line in Path(prompts_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    return write_t2(out_path, {row["prompt_hash"]: toy_answer(row) for row in rows}, model_id)


def make_experiment(root: Path) -> tuple[Path, Path, list[tuple[str, dict[str, Any], list[str]]]]:
    """results/ (manifests + records files) and an N-best root for toy_items()."""
    results, nbest_root, items = Path(root) / "results", Path(root) / "nbest", toy_items()
    for category in ("simple", "multiple", "irrelevance"):
        chosen = [(rec, texts) for c, rec, texts in items if c == category]
        write_jsonl(results / f"manifest_{category}.jsonl",
                    [{"id": rec["id"], "category": category, "text": rec["query"], "voice_index": 0,
                      "voice": "af_heart"} for rec, _ in chosen])
        ordered = sorted((rec for rec, _ in chosen), key=lambda r: r["id"])
        (results / f"records_{category}.json").write_text(json.dumps(ordered, ensure_ascii=False, indent=2))
        for rec, texts in chosen:
            write_nbest(nbest_root, category, rec["id"], texts)
    return results, nbest_root, items


def write_environment(run_dir: Path, arm: str, prompts_path: Path, gpu: str = "NVIDIA L4") -> Path:
    """The environment.json of a cl-stage run: its arm, device and the sha256 of its prompts file."""
    body = {"arm": arm, "device": "cuda", "stage": "cl", "preflight": {"gpu_name": gpu},
            "cl_prompts_sha256": sha256(prompts_path)}
    path = Path(run_dir) / "environment.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body, indent=2), encoding="utf-8")
    return path


def make_scored_experiment(root: Path) -> dict[str, Path]:
    """Every input of bfcl_live.score for the three backbones, made by the real pipeline (prompts
    pass1/pass2, final) on the toy items with the toy model's runs."""
    from bfcl_live import common, final, prompts
    from bfcl_live.conditions import ARMS
    from bfcl_live.sharp_bridge import vab_colab_batch

    results, nbest, _ = make_experiment(root)
    pass1_dir, pass2_dir, run_dir = results / "prompts" / "pass1", results / "prompts" / "pass2", Path(root) / "gen"
    prompts.build_pass1(results, nbest, pass1_dir, ARMS)
    pass1 = pass1_dir / prompts.PASS1_FILE
    for arm in ARMS:
        model = vab_colab_batch.MODELS[arm]
        out1 = write_run(pass1, run_dir / "pass1" / arm / "T2.jsonl", model)
        write_environment(run_dir / "pass1" / arm, arm, pass1)
        prompts.build_pass2(arm, results, nbest, pass1, out1, pass2_dir)
        pass2 = pass2_dir / f"prompts_{arm}.jsonl"
        out2 = write_run(pass2, run_dir / "pass2" / arm / "T2.jsonl", model)
        write_environment(run_dir / "pass2" / arm, arm, pass2, gpu="NVIDIA A100-SXM4-40GB")
        common.write_jsonl(results / "final" / f"final_{arm}.jsonl",
                           final.build_final(arm, results, nbest, pass1, out1, pass2, out2))
    deviations = Path(root) / "DEVIATIONS.md"
    deviations.write_text("# Deviations\n\n## First heading (2026-11-26)\n\nText.\n\n## Second heading\n",
                          encoding="utf-8")
    return {"root": Path(root), "results": results, "run_dir": run_dir, "deviations": deviations}


def score_argv(root: Path, out: Path) -> list[str]:
    """bfcl_live.score arguments for an experiment made by make_scored_experiment(root)."""
    return ["--results-dir", str(Path(root) / "results"), "--run-dir", str(Path(root) / "gen" / "{pass}" / "{arm}"),
            "--deviations", str(Path(root) / "DEVIATIONS.md"), "--out", str(out)]


def write_nbest(root: Path, category: str, uid: str, texts: Sequence[str]) -> Path:
    """A SHARP N-best file (stage0 format, rank 0 = 1-best) at <root>/<category>/<uid>.json."""
    candidates = [
        {"text": t, "logp_asr": -float(i), "raw_score": -float(i), "avg_logprob": -0.1 * i, "rank": i,
         "token_spans": None}
        for i, t in enumerate(texts)
    ]
    path = Path(root) / category / f"{uid}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    body = {"utt_id": uid, "task": f"bfcl_live_{category}", "path": f"wav/{category}/{uid}.wav",
            "candidates": candidates}
    path.write_text(json.dumps(body, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def write_t2(path: Path, outputs: Mapping[str, str], model_id: str) -> Path:
    """A cl-stage T2.jsonl: {prompt_hash, output, n_prompt_tok, n_gen_tok, hit_cap, sec, model_id}."""
    rows = [{"prompt_hash": h, "output": o, "n_prompt_tok": 100, "n_gen_tok": 10, "hit_cap": False,
             "sec": 0.5, "model_id": model_id} for h, o in outputs.items()]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return path


def import_pmc_colab(*names: str, directory: Path = PMC_COLAB) -> tuple[ModuleType, ...]:
    """pmc_sharp_e2e modules (colab/ by default; its root for `e2e.*`), imported read-only: no .pyc
    is written and sys.path is restored."""
    saved_path, previous = list(sys.path), sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        sys.path.insert(0, str(directory))
        return tuple(importlib.import_module(name) for name in names)
    finally:
        sys.path[:] = saved_path
        sys.dont_write_bytecode = previous
