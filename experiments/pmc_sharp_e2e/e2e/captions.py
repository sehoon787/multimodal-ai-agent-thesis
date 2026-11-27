"""Frozen image captioner of PREREG_CL.md sec. 3.1 and its two gates (preprocessing; no LLM).

    python -m e2e.captions run          caption the 5,000 Karpathy-test images -> results/cl/descriptions.jsonl
    python -m e2e.captions determinism  re-caption 20 seeded images, compare byte for byte
    python -m e2e.captions leakage      spoken caption vs. description of gold and non-gold candidates

Captioner (fixed): Salesforce/blip-image-captioning-large, unconditional, num_beams=1,
do_sample=False, max_new_tokens=30, processor defaults, batch size 1, PIL RGB. `run` and
`determinism` share `caption_image`. `run` is resume-safe: cocoids already in descriptions.jsonl are
skipped. The pure helpers (ordering, resume, comparison, Jaccard) import no model; `leakage` loads
the SHARP bridge (vab.norm) and so must not run in a process that holds the PMC `src`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from e2e import config

MODEL_ID = "Salesforce/blip-image-captioning-large"
DECODE = {"num_beams": 1, "do_sample": False, "max_new_tokens": 30}
BATCH_SIZE = 1
LOG_EVERY = 250
DETERMINISM_SEED = 20261126
DETERMINISM_N = 20
LEAKAGE_SEED = 20261126
RANDOM_CANDIDATES = 9
TOP_K_SHOWN = 10
CANDIDATE_INDEX = "vanilla@norerank"
ARMS = ("qwen35_08b", "llama3b")
CLASS_N = 5000

IMAGE_IDS_JSON = config.PMC_IMAGE_IDS_JSON
IMAGE_DIR = config.PMC_ROOT / "data" / "raw" / "mscoco_karpathy" / "val2014"
CL_DIR = config.RESULTS_DIR / "cl"
DESCRIPTIONS = CL_DIR / "descriptions.jsonl"
META = CL_DIR / "descriptions_meta.json"
GATE_DETERMINISM = CL_DIR / "gate_caption_determinism.json"
GATE_LEAKAGE = CL_DIR / "gate_leakage.json"


# --------------------------------------------------------------------------- pure helpers


def image_path(cocoid: int) -> Path:
    return IMAGE_DIR / f"COCO_val2014_{cocoid:012d}.jpg"


def load_ordered_cocoids(path: Path = IMAGE_IDS_JSON) -> list[int]:
    ids = json.loads(path.read_text(encoding="utf-8"))
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path} repeats a cocoid")
    return [int(i) for i in ids]


def read_descriptions(path: Path) -> dict[int, str]:
    """cocoid -> description of a descriptions.jsonl; a torn last line (killed writer) is ignored."""
    done: dict[int, str] = {}
    if not path.is_file():
        return done
    lines = path.read_bytes().decode("utf-8").split("\n")
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if number >= len(lines) - 1:  # last non-empty line only
                break
            raise
        done[int(row["cocoid"])] = row["description"]
    return done


def pending_cocoids(order: Sequence[int], done: Mapping[int, str]) -> list[int]:
    return [cocoid for cocoid in order if cocoid not in done]


def ordered_rows(order: Sequence[int], done: Mapping[int, str]) -> list[dict]:
    """Rows in `order`; raises unless `done` covers exactly `order`."""
    if set(done) != set(order):
        raise ValueError(f"{len(set(order) - set(done))} missing, {len(set(done) - set(order))} extra")
    return [{"cocoid": cocoid, "description": done[cocoid]} for cocoid in order]


def serialize_rows(rows: Sequence[Mapping]) -> bytes:
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")


def determinism_positions(n: int, count: int = DETERMINISM_N, seed: int = DETERMINISM_SEED) -> list[int]:
    return [int(p) for p in np.random.default_rng(seed).choice(n, count, replace=False)]


def compare_descriptions(
    cocoids: Sequence[int], first: Sequence[str], second: Sequence[str]
) -> list[dict]:
    """One record per image; `identical` is byte equality of the UTF-8 encodings."""
    return [
        {
            "cocoid": int(cocoid),
            "original": a,
            "recaptioned": b,
            "identical": a.encode("utf-8") == b.encode("utf-8"),
        }
        for cocoid, a, b in zip(cocoids, first, second, strict=True)
    ]


def token_jaccard(a_tokens: Sequence[str], b_tokens: Sequence[str]) -> float:
    a, b = set(a_tokens), set(b_tokens)
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def leakage_items(
    items: Sequence[Mapping],
    descriptions: Mapping[int, str],
    candidates: Mapping[str, Sequence[int]],
    norm,
) -> dict:
    """items: {uid, cocoid, gold_caption}; candidates: uid -> non-gold cocoids (missing = none).

    The Jaccard means are over items (one gold value per item; the non-gold value of an item is the
    mean over that item's candidates, items without candidates are left out of the non-gold mean).
    """
    equal, gold_j, nongold_j, per_item = [], [], [], []
    for item in items:
        spoken = norm(item["gold_caption"])
        spoken_tokens = spoken.split()
        gold_desc = norm(descriptions[int(item["cocoid"])])
        if gold_desc == spoken:
            equal.append(item["uid"])
        gold_value = token_jaccard(spoken_tokens, gold_desc.split())
        gold_j.append(gold_value)
        others = [
            token_jaccard(spoken_tokens, norm(descriptions[c]).split())
            for c in candidates.get(item["uid"], ())
        ]
        if others:
            nongold_j.append(sum(others) / len(others))
        per_item.append({"uid": item["uid"], "gold": gold_value, "nongold_mean": mean(others), "n_nongold": len(others)})
    return {
        "n_items": len(items),
        "n_equal_after_norm": len(equal),
        "equal_uids": equal,
        "mean_jaccard_gold": mean(gold_j),
        "mean_jaccard_nongold": mean(nongold_j),
        "n_items_with_nongold": len(nongold_j),
        "mean_nongold_candidates_per_item": mean([p["n_nongold"] for p in per_item]),
    }


def random_nongold(order: Sequence[int], gold: int, rng: np.random.Generator, k: int = RANDOM_CANDIDATES) -> list[int]:
    pool = [c for c in order if c != gold]
    return [int(pool[i]) for i in rng.choice(len(pool), k, replace=False)]


# --------------------------------------------------------------------------- model


def hf_revision() -> str | None:
    refs = Path(config.HF_HOME) / "hub" / ("models--" + MODEL_ID.replace("/", "--")) / "refs" / "main"
    return refs.read_text().strip() if refs.is_file() else None


def load_model(device: str):
    os.environ["HF_HOME"] = str(config.HF_HOME)
    import torch  # noqa: PLC0415
    from transformers import BlipForConditionalGeneration, BlipProcessor  # noqa: PLC0415

    processor = BlipProcessor.from_pretrained(MODEL_ID)
    model = BlipForConditionalGeneration.from_pretrained(MODEL_ID, torch_dtype=torch.float32)
    model.to(device).eval()
    return processor, model


def caption_image(processor, model, cocoid: int, device: str) -> str:
    """The one code path of `run` and `determinism`."""
    import torch  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    with Image.open(image_path(cocoid)) as handle:
        image = handle.convert("RGB")
    inputs = processor(images=image, return_tensors="pt").to(device)
    with torch.no_grad():
        output = model.generate(**inputs, **DECODE)
    return processor.decode(output[0], skip_special_tokens=True).strip()


def write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".tmp")
    partial.write_bytes(data)
    os.replace(partial, path)


def write_json(path: Path, report: Mapping) -> None:
    write_atomic(path, (json.dumps(report, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))


def versions() -> dict:
    import torch  # noqa: PLC0415
    import transformers  # noqa: PLC0415

    return {"transformers": transformers.__version__, "torch": torch.__version__}


# --------------------------------------------------------------------------- commands


def cmd_run(args: argparse.Namespace) -> int:
    order = load_ordered_cocoids()
    if len(order) != CLASS_N:
        raise SystemExit(f"expected {CLASS_N} cocoids, found {len(order)}")
    done = read_descriptions(DESCRIPTIONS)
    # rewrite without a torn tail so appends start on a clean line
    if DESCRIPTIONS.is_file():
        write_atomic(DESCRIPTIONS, serialize_rows([{"cocoid": c, "description": d} for c, d in done.items()]))
    todo = pending_cocoids(order, done)
    previous = json.loads(META.read_text()) if META.is_file() else {}
    start_time = previous.get("start_time") if previous.get("device") == args.device else None
    start_time = start_time or time.strftime("%Y-%m-%dT%H:%M:%S%z")
    print(f"[captions] {len(done)} done, {len(todo)} to do, device={args.device}", flush=True)
    t0 = time.time()
    if todo:
        processor, model = load_model(args.device)
        CL_DIR.mkdir(parents=True, exist_ok=True)
        with DESCRIPTIONS.open("ab") as out:
            for i, cocoid in enumerate(todo, 1):
                description = caption_image(processor, model, cocoid, args.device)
                out.write(serialize_rows([{"cocoid": cocoid, "description": description}]))
                out.flush()
                done[cocoid] = description
                if i % LOG_EVERY == 0:
                    print(f"[captions] {i}/{len(todo)} elapsed {time.time() - t0:.0f}s", flush=True)
    write_atomic(DESCRIPTIONS, serialize_rows(ordered_rows(order, done)))
    write_json(
        META,
        {
            "model_id": MODEL_ID,
            "revision": hf_revision(),
            **versions(),
            "device": args.device,
            "dtype": "float32",
            "decode": {**DECODE, "batch_size": BATCH_SIZE, "skip_special_tokens": True, "strip": True,
                       "prompt": None, "processor": "defaults"},
            "image_dir": str(IMAGE_DIR),
            "n": len(order),
            "descriptions_sha256": hashlib.sha256(DESCRIPTIONS.read_bytes()).hexdigest(),
            "start_time": start_time,
            "end_time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        },
    )
    print(f"[captions] ALL DONE n={len(order)} elapsed {time.time() - t0:.0f}s", flush=True)
    return 0


def cmd_determinism(args: argparse.Namespace) -> int:
    order = load_ordered_cocoids()
    done = read_descriptions(DESCRIPTIONS)
    meta = json.loads(META.read_text())
    device = args.device or meta["device"]
    positions = determinism_positions(len(order))
    cocoids = [order[p] for p in positions]
    processor, model = load_model(device)
    second = [caption_image(processor, model, c, device) for c in cocoids]
    records = compare_descriptions(cocoids, [done[c] for c in cocoids], second)
    for record, position in zip(records, positions, strict=True):
        record["position"] = position
    passed = all(r["identical"] for r in records)
    write_json(
        GATE_DETERMINISM,
        {
            "rng": f"numpy.random.default_rng({DETERMINISM_SEED}).choice({len(order)}, {DETERMINISM_N}, replace=False)",
            "device": device,
            "n": len(records),
            "n_identical": sum(r["identical"] for r in records),
            "pass": passed,
            "items": records,
        },
    )
    print(f"[determinism] device={device} identical {sum(r['identical'] for r in records)}/{len(records)} pass={passed}")
    return 0 if passed else 1


def arm_candidates(order: Sequence[int], items: Sequence[Mapping]) -> tuple[dict[str, dict[str, list[int]]], dict]:
    """uid -> non-gold top-10 cocoids of the prompt-A query of vanilla@norerank, per arm.

    The query is the first call of the arm's A_R output (the A config of e2e.policy). Items whose A
    call is not an executed search_images call, or whose query has no rankings row, get no entry.
    """
    from e2e import score_inputs as si  # noqa: PLC0415  (loads the SHARP bridge)

    rankings = si.load_rankings(config.RESULTS_DIR / "rankings.jsonl")
    per_arm: dict[str, dict[str, list[int]]] = {}
    stats: dict[str, dict] = {}
    for arm in ARMS:
        rows = si.read_phase(arm, "A_R")
        found: dict[str, list[int]] = {}
        not_executed = no_ranking = 0
        for item in items:
            call = si.resolve_call(rows[item["uid"]]["output"])
            if not call.executed:
                not_executed += 1
                continue
            row = rankings.rows.get(si.sha256_hex(call.query))
            if row is None:
                no_ranking += 1
                continue
            top = row[CANDIDATE_INDEX][:TOP_K_SHOWN]
            found[item["uid"]] = [c for c in top if c != int(item["cocoid"])]
        per_arm[arm] = found
        stats[arm] = {"items_with_candidates": len(found), "a_call_not_executed": not_executed,
                      "executed_without_ranking_row": no_ranking}
    return per_arm, stats


def cmd_leakage(args: argparse.Namespace) -> int:
    from e2e.sharp_bridge import vab  # noqa: PLC0415

    order = load_ordered_cocoids()
    descriptions = read_descriptions(DESCRIPTIONS)
    ordered_rows(order, descriptions)
    items = config_items()
    report: dict = {"candidate_index": CANDIDATE_INDEX, "top_k": TOP_K_SHOWN}
    try:
        per_arm, stats = arm_candidates(order, items)
        report["candidate_source"] = (
            f"non-gold entries of the top-{TOP_K_SHOWN} of the prompt-A query ({CANDIDATE_INDEX}), per arm"
        )
        report["arms"] = {arm: {**leakage_items(items, descriptions, per_arm[arm], vab.norm), **stats[arm]}
                          for arm in ARMS}
    except Exception as error:  # noqa: BLE001  fall back, and say why
        rng = np.random.default_rng(LEAKAGE_SEED)
        fallback = {item["uid"]: random_nongold(order, int(item["cocoid"]), rng) for item in items}
        report["candidate_source"] = f"{RANDOM_CANDIDATES} seeded-random non-gold images per item (fallback)"
        report["fallback_reason"] = f"{type(error).__name__}: {error}"
        report["arms"] = {"random": leakage_items(items, descriptions, fallback, vab.norm)}
    report["n_equal_after_norm_gold"] = {k: v["n_equal_after_norm"] for k, v in report["arms"].items()}
    report["pass"] = all(v["n_equal_after_norm"] == 0 for v in report["arms"].values())
    write_json(GATE_LEAKAGE, report)
    print(json.dumps({k: v for k, v in report.items() if k != "arms"}, indent=1))
    for arm, v in report["arms"].items():
        print(arm, {k: v[k] for k in ("n_equal_after_norm", "mean_jaccard_gold", "mean_jaccard_nongold")})
    return 0 if report["pass"] else 1


def config_items() -> list[dict]:
    return [json.loads(line) for line in (config.RESULTS_DIR / "manifest_R.jsonl").read_text().splitlines() if line.strip()]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--device", default="mps", choices=("mps", "cpu"))
    run.set_defaults(func=cmd_run)
    det = sub.add_parser("determinism")
    det.add_argument("--device", default=None, choices=("mps", "cpu"))
    det.set_defaults(func=cmd_determinism)
    leak = sub.add_parser("leakage")
    leak.set_defaults(func=cmd_leakage)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
