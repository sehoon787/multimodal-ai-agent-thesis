#!/usr/bin/env python3
"""thesis 17개 수치 표 재유도기 — 스냅숏 데이터에서 기대값과 대조.

스냅숏(results/snapshot)만 읽는 자립형 스크립트다. 외부 저장소가 필요 없다.
분류:
  A군(13표) — 원본 CSV/JSON 단순 조회 → tex 기대값과 대조
  B군(4표)  — 계산 필요 (pmc-main 시드 평균, pmc-r10 열 추출,
               pmc-calib 5시드 평균, sharp-board 20셀+Holm+호출)
  C군(2표)  — 기계 검증 불가, 스크립트에서 제외
    - tab:sharp-envelope: 행 #2·#3은 마크다운 산문(a2t_FINDINGS.md)이 출처
    - tab:app-attribution: 마크다운 산문(harm_fix_analysis.md)이 출처

불일치 시 "# REPRODUCE-MISMATCH" 를 stdout에 출력하고 exit 1.

사용법:
  .venv/bin/python3 scripts/reproduce_tables.py
"""
from __future__ import annotations

import csv
import json
import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SNAP = REPO / "results" / "snapshot"

_pass = 0
_fail = 0
_skip = 0


def rhu(x: float, dp: int) -> float:
    """round-half-up at dp decimal places."""
    q = Decimal(10) ** -dp
    return float(Decimal(repr(float(x))).quantize(q, rounding=ROUND_HALF_UP))


def check(table: str, desc: str, got: float, expect: float, dp: int) -> bool:
    """Compare got vs expect at dp decimal places. Returns True on match."""
    global _pass, _fail
    g = rhu(got, dp)
    e = rhu(expect, dp)
    ok = abs(g - e) < 10 ** -(dp + 2)
    if ok:
        _pass += 1
    else:
        _fail += 1
        print(f"  MISMATCH [{table}] {desc}: got={g} expect={e} (raw={got})")
    return ok


def load_csv(name: str) -> list[dict]:
    p = SNAP / name
    rows = []
    with p.open(newline="", encoding="utf-8") as f:
        for line in f:
            if line.startswith("#"):
                continue
            rows.append(line)
    reader = csv.DictReader(rows)
    return list(reader)


def load_json(name: str):
    return json.loads((SNAP / name).read_text(encoding="utf-8"))


# ================================================================
# A군 표 13개 — 단순 조회
# ================================================================

def verify_pmc_signbit():
    """tab:pmc-signbit: 4 methods × 2 datasets × 2 dirs, Van/PMC pairs."""
    TABLE = "pmc-signbit"
    rows = load_csv("cikm/signbit_original_gt.csv")

    # tex expected: method, dataset, direction -> (vanilla, pmc)
    expect = {
        # MSCOCO t->i
        ("BinaryFlat", "mscoco", "text2image"): (.51, .57),
        ("BinaryIVF", "mscoco", "text2image"): (.51, .57),
        ("RotatedBinary", "mscoco", "text2image"): (.29, .58),
        ("RaBitQ", "mscoco", "text2image"): (.58, .64),
        # MSCOCO i->t
        ("BinaryFlat", "mscoco", "image2text"): (.46, .57),
        ("BinaryIVF", "mscoco", "image2text"): (.47, .57),
        ("RotatedBinary", "mscoco", "image2text"): (.21, .57),
        ("RaBitQ", "mscoco", "image2text"): (.52, .61),
        # AudioCaps t->a
        ("BinaryFlat", "audiocaps", "text2audio"): (.63, .66),
        ("BinaryIVF", "audiocaps", "text2audio"): (.59, .61),
        ("RotatedBinary", "audiocaps", "text2audio"): (.65, .70),
        ("RaBitQ", "audiocaps", "text2audio"): (.75, .75),
        # AudioCaps a->t
        ("BinaryFlat", "audiocaps", "audio2text"): (.51, .64),
        ("BinaryIVF", "audiocaps", "audio2text"): (.50, .63),
        ("RotatedBinary", "audiocaps", "audio2text"): (.63, .69),
        ("RaBitQ", "audiocaps", "audio2text"): (.67, .75),
    }

    for (method, ds, dirn), (ev, ep) in expect.items():
        van_rows = [r for r in rows if r["method"] == method
                    and r["dataset"] == ds and r["direction"] == dirn
                    and r["variant"] == "vanilla"]
        pmc_rows = [r for r in rows if r["method"] == method
                    and r["dataset"] == ds and r["direction"] == dirn
                    and r["variant"] == "pmc_a1"]
        if not van_rows or not pmc_rows:
            global _fail
            _fail += 1
            print(f"  MISMATCH [{TABLE}] missing row: {method}/{ds}/{dirn}")
            continue
        check(TABLE, f"{method}/{ds}/{dirn} Van", float(van_rows[0]["r100"]), ev, 2)
        check(TABLE, f"{method}/{ds}/{dirn} PMC", float(pmc_rows[0]["r100"]), ep, 2)


def verify_pmc_mechanism():
    """tab:pmc-mechanism: 4 directions × 4 columns."""
    TABLE = "pmc-mechanism"
    rows = load_csv("cikm/signbit_analysis_verified.csv")

    expect = {
        "MSCOCO t->i": {"flip_pct": 16.14, "j100": .585, "bin_van": .507, "bin_pmc": .570, "n25_cos": .986},
        "MSCOCO i->t": {"flip_pct": 15.99, "j100": .542, "bin_van": .458, "bin_pmc": .568, "n25_cos": .986},
        "AudioCaps t->a": {"flip_pct": 14.34, "j100": .801, "bin_van": .630, "bin_pmc": .660, "n25_cos": .971},
        "AudioCaps a->t": {"flip_pct": 17.84, "j100": .799, "bin_van": .514, "bin_pmc": .644, "n25_cos": .955},
    }

    for row in rows:
        label = row["label"]
        if label not in expect:
            continue
        ex = expect[label]
        check(TABLE, f"{label} Flip%", float(row["flip_pct"]), ex["flip_pct"], 2)
        check(TABLE, f"{label} J@100", float(row["j100"]), ex["j100"], 3)
        check(TABLE, f"{label} BinVan", float(row["bin_van"]), ex["bin_van"], 3)
        check(TABLE, f"{label} BinPMC", float(row["bin_pmc"]), ex["bin_pmc"], 3)
        check(TABLE, f"{label} cos@25", float(row["n25_cos"]), ex["n25_cos"], 3)


def verify_pmc_mech_extra():
    """tab:pmc-mech-extra: component ablation + negative controls."""
    TABLE = "pmc-mech-extra"
    rows = load_csv("cikm/mechanism_additional_controls.csv")

    def get(idx_type: str, mode: str, dirn: str, col: str = "r100") -> float:
        for r in rows:
            if r["index_type"] == idx_type and r["mode"] == mode and r["direction"] == dirn:
                if r.get("seed", "") == "" or r["seed"] == "":
                    return float(r[col])
        # For multi-seed (Rand/Shuf), compute mean
        vals = [float(r[col]) for r in rows
                if r["index_type"] == idx_type and r["mode"] == mode and r["direction"] == dirn]
        if vals:
            return sum(vals) / len(vals)
        return float("nan")

    def get_std(idx_type: str, mode: str, dirn: str, col: str = "r100") -> float:
        vals = [float(r[col]) for r in rows
                if r["index_type"] == idx_type and r["mode"] == mode and r["direction"] == dirn]
        if len(vals) > 1:
            mean = sum(vals) / len(vals)
            # sample std (ddof=1)
            return (sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5
        return 0.0

    # (a) Component ablation — R@100
    # BinaryFlat t->i
    check(TABLE, "BF t2i Van", get("binary_flat", "vanilla", "text2image"), .507, 3)
    check(TABLE, "BF t2i Q-only", get("binary_flat", "query_only", "text2image"), .569, 3)
    check(TABLE, "BF t2i DB-only", get("binary_flat", "db_only", "text2image"), .570, 3)
    check(TABLE, "BF t2i Both", get("binary_flat", "both", "text2image"), .570, 3)
    # BinaryFlat i->t
    check(TABLE, "BF i2t Van", get("binary_flat", "vanilla", "image2text"), .458, 3)
    check(TABLE, "BF i2t Q-only", get("binary_flat", "query_only", "image2text"), .571, 3)
    check(TABLE, "BF i2t DB-only", get("binary_flat", "db_only", "image2text"), .568, 3)
    check(TABLE, "BF i2t Both", get("binary_flat", "both", "image2text"), .569, 3)
    # IVF-RaBitQ t->i
    check(TABLE, "IVF t2i Van", get("ivf_rabitq", "vanilla", "text2image"), .578, 3)
    check(TABLE, "IVF t2i Q-only", get("ivf_rabitq", "query_only", "text2image"), .541, 3)
    check(TABLE, "IVF t2i DB-only", get("ivf_rabitq", "db_only", "text2image"), .637, 3)
    check(TABLE, "IVF t2i Both", get("ivf_rabitq", "both", "text2image"), .599, 3)
    # IVF-RaBitQ i->t
    check(TABLE, "IVF i2t Van", get("ivf_rabitq", "vanilla", "image2text"), .515, 3)
    check(TABLE, "IVF i2t Q-only", get("ivf_rabitq", "query_only", "image2text"), .495, 3)
    check(TABLE, "IVF i2t DB-only", get("ivf_rabitq", "db_only", "image2text"), .608, 3)
    check(TABLE, "IVF i2t Both", get("ivf_rabitq", "both", "image2text"), .554, 3)

    # (b) Negative controls — IVF-RaBitQ R@100
    check(TABLE, "NC t2i Van", get("ivf_rabitq", "vanilla", "text2image"), .578, 3)
    check(TABLE, "NC t2i DB-PMC", get("ivf_rabitq", "db_only", "text2image"), .637, 3)
    # Rand mean ± std
    rand_mean_t2i = get("ivf_rabitq", "random_direction_same_norm", "text2image")
    rand_std_t2i = get_std("ivf_rabitq", "random_direction_same_norm", "text2image")
    check(TABLE, "NC t2i Rand mean", rand_mean_t2i, .562, 3)
    check(TABLE, "NC t2i Rand std", rand_std_t2i, .009, 3)
    # Shuf
    shuf_mean_t2i = get("ivf_rabitq", "shuffled_gap", "text2image")
    shuf_std_t2i = get_std("ivf_rabitq", "shuffled_gap", "text2image")
    check(TABLE, "NC t2i Shuf mean", shuf_mean_t2i, .552, 3)
    check(TABLE, "NC t2i Shuf std", shuf_std_t2i, .006, 3)
    # S-Flip, NoNorm
    check(TABLE, "NC t2i S-Flip", get("ivf_rabitq", "sign_flipped_gap", "text2image"), .514, 3)
    check(TABLE, "NC t2i NoNorm", get("ivf_rabitq", "db_only_no_norm", "text2image"), .555, 3)

    # i->t negative controls
    check(TABLE, "NC i2t Van", get("ivf_rabitq", "vanilla", "image2text"), .515, 3)
    check(TABLE, "NC i2t DB-PMC", get("ivf_rabitq", "db_only", "image2text"), .608, 3)
    rand_mean_i2t = get("ivf_rabitq", "random_direction_same_norm", "image2text")
    rand_std_i2t = get_std("ivf_rabitq", "random_direction_same_norm", "image2text")
    check(TABLE, "NC i2t Rand mean", rand_mean_i2t, .564, 3)
    check(TABLE, "NC i2t Rand std", rand_std_i2t, .009, 3)
    shuf_mean_i2t = get("ivf_rabitq", "shuffled_gap", "image2text")
    shuf_std_i2t = get_std("ivf_rabitq", "shuffled_gap", "image2text")
    check(TABLE, "NC i2t Shuf mean", shuf_mean_i2t, .559, 3)
    check(TABLE, "NC i2t Shuf std", shuf_std_i2t, .009, 3)
    check(TABLE, "NC i2t S-Flip", get("ivf_rabitq", "sign_flipped_gap", "image2text"), .491, 3)
    check(TABLE, "NC i2t NoNorm", get("ivf_rabitq", "db_only_no_norm", "image2text"), .520, 3)


def verify_pmc_gapcal():
    """tab:pmc-gapcal: 6 strategies × 4 values."""
    TABLE = "pmc-gapcal"
    rows = load_csv("cikm/gapcal_comparison.csv")

    expect = {
        "Vanilla":       (.3953, .5701, .2826, .4940),
        "MeanShift-Q":   (.3732, .5344, .2974, .4908),
        "Center-DB":     (.2982, .4716, .3601, .5827),
        "Center-Both":   (.4270, .5803, .4763, .6402),
        "PMC alpha=1":   (.4551, .6232, .3843, .6032),
        "Sanity(==PMC)": (.4551, .6232, .3843, .6032),
    }

    for row in rows:
        v = row["variant"]
        if v not in expect:
            continue
        e = expect[v]
        check(TABLE, f"{v} ti_r10", float(row["ti_r10"]), e[0], 4)
        check(TABLE, f"{v} ti_r100", float(row["ti_r100"]), e[1], 4)
        check(TABLE, f"{v} it_r10", float(row["it_r10"]), e[2], 4)
        check(TABLE, f"{v} it_r100", float(row["it_r100"]), e[3], 4)


def verify_pmc_multibit():
    """tab:pmc-multibit: 4 dataset-encoder rows × IVFPQ/OPQ R@100 Van/PMC."""
    TABLE = "pmc-multibit"
    ivfpq_rows = load_csv("cikm/rerank_multibit_seed42.csv")
    opq_rows = load_csv("cikm/pmc_opq_multiseed_clip_mscoco.csv")

    # Expected from tex: Van / PMC for each, direction-averaged R@100
    # IVFPQ: nprobe=16, rerank_k=0 (no reranking) — get r100 for both dirs, average
    def ivfpq_r100(backbone: str, dataset: str, method_van: str, method_pmc: str):
        vals_v, vals_p = [], []
        for r in ivfpq_rows:
            if (r["backbone"] == backbone and r["dataset"] == dataset
                    and r["rerank_k"] == "0" and r["nprobe"] == "16"):
                if r["method"] == method_van:
                    vals_v.append(float(r["r100"]))
                elif r["method"] == method_pmc:
                    vals_p.append(float(r["r100"]))
        if len(vals_v) == 2 and len(vals_p) == 2:
            return sum(vals_v) / 2, sum(vals_p) / 2
        return float("nan"), float("nan")

    # MSCOCO CLIP IVFPQ
    v, p = ivfpq_r100("clip", "mscoco", "ivfpq_vanilla", "ivfpq_pmc_1.00")
    check(TABLE, "MSCOCO/CLIP IVFPQ Van", v, .52, 2)
    check(TABLE, "MSCOCO/CLIP IVFPQ PMC", p, .64, 2)

    # MSCOCO CLIP-L IVFPQ
    v, p = ivfpq_r100("clip-l", "mscoco", "ivfpq_vanilla", "ivfpq_pmc_1.00")
    check(TABLE, "MSCOCO/CL-L IVFPQ Van", v, .39, 2)
    check(TABLE, "MSCOCO/CL-L IVFPQ PMC", p, .61, 2)

    # MSCOCO IB IVFPQ
    v, p = ivfpq_r100("imagebind", "mscoco", "ivfpq_vanilla", "ivfpq_pmc_1.00")
    check(TABLE, "MSCOCO/IB IVFPQ Van", v, .59, 2)
    check(TABLE, "MSCOCO/IB IVFPQ PMC", p, .69, 2)

    # Flickr30K CLIP-L IVFPQ
    v, p = ivfpq_r100("clip-l", "flickr30k", "ivfpq_vanilla", "ivfpq_pmc_1.00")
    check(TABLE, "Flickr/CL-L IVFPQ Van", v, .47, 2)
    check(TABLE, "Flickr/CL-L IVFPQ PMC", p, .50, 2)

    # OPQ: from pmc_opq_multiseed_clip_mscoco.csv
    # nprobe=16, seed-averaged, both directions, method=opq vs opq_pmc
    def opq_r100(method_prefix: str):
        vals = [float(r["r100"]) for r in opq_rows
                if r["method"] == method_prefix and r["nprobe"] == "16"]
        if vals:
            return sum(vals) / len(vals)
        return float("nan")

    v_opq = opq_r100("opq")
    p_opq = opq_r100("opq_pmc")
    check(TABLE, "MSCOCO/CLIP OPQ Van", v_opq, .64, 2)
    check(TABLE, "MSCOCO/CLIP OPQ PMC", p_opq, .67, 2)

    # For the other OPQ entries (CL-L, IB, Flickr), get from rerank CSV
    # OPQ rows use method names opq_vanilla / opq_pmc_1.00
    def opq_from_rerank(backbone: str, dataset: str):
        vv, pp = [], []
        for r in ivfpq_rows:
            if (r["backbone"] == backbone and r["dataset"] == dataset
                    and r["rerank_k"] == "0" and r["nprobe"] == "16"):
                if r["method"] == "opq_vanilla":
                    vv.append(float(r["r100"]))
                elif r["method"] == "opq_pmc_1.00":
                    pp.append(float(r["r100"]))
        if len(vv) == 2 and len(pp) == 2:
            return sum(vv) / 2, sum(pp) / 2
        return float("nan"), float("nan")

    v, p = opq_from_rerank("clip-l", "mscoco")
    check(TABLE, "MSCOCO/CL-L OPQ Van", v, .57, 2)
    check(TABLE, "MSCOCO/CL-L OPQ PMC", p, .67, 2)

    v, p = opq_from_rerank("imagebind", "mscoco")
    check(TABLE, "MSCOCO/IB OPQ Van", v, .70, 2)
    check(TABLE, "MSCOCO/IB OPQ PMC", p, .77, 2)

    v, p = opq_from_rerank("clip-l", "flickr30k")
    check(TABLE, "Flickr/CL-L OPQ Van", v, .51, 2)
    check(TABLE, "Flickr/CL-L OPQ PMC", p, .52, 2)


def verify_app_mapndcg():
    """tab:app-mapndcg: 12 rows × 4 metric columns."""
    TABLE = "app-mapndcg"
    rows = load_csv("cikm/map_ndcg_seed42.csv")

    # CSV dataset names differ from tex: Flickr30K-full, Clotho-all, AudioCaps.
    # Audio datasets use text->audio / audio->text directions.
    expect = [
        # (ds, bb, dir, method, map10, map100, ndcg10, ndcg100)
        ("MSCOCO", "CLIP-B/32", "text->image", "vanilla_rabitq", .881, .474, .925, .642),
        ("MSCOCO", "CLIP-B/32", "text->image", "pmc_1.00", .938, .544, .962, .693),
        ("MSCOCO", "CLIP-B/32", "image->text", "vanilla_rabitq", .756, .374, .842, .563),
        ("MSCOCO", "CLIP-B/32", "image->text", "pmc_1.00", .917, .508, .949, .668),
        ("MSCOCO", "CLIP-L/14", "text->image", "vanilla_rabitq", .810, .434, .875, .609),
        ("MSCOCO", "CLIP-L/14", "text->image", "pmc_1.00", .962, .578, .977, .716),
        ("MSCOCO", "CLIP-L/14", "image->text", "vanilla_rabitq", .674, .327, .782, .525),
        ("MSCOCO", "CLIP-L/14", "image->text", "pmc_1.00", .938, .547, .962, .696),
        ("MSCOCO", "ImageBind", "text->image", "vanilla_rabitq", .975, .603, .985, .733),
        ("MSCOCO", "ImageBind", "text->image", "pmc_1.00", .991, .703, .995, .802),
        ("MSCOCO", "ImageBind", "image->text", "vanilla_rabitq", .953, .639, .972, .763),
        ("MSCOCO", "ImageBind", "image->text", "pmc_1.00", .989, .704, .994, .803),
        ("Flickr30K-full", "CLIP-L/14", "text->image", "vanilla_rabitq", .684, .275, .791, .475),
        ("Flickr30K-full", "CLIP-L/14", "text->image", "pmc_1.00", .819, .364, .886, .555),
        ("Flickr30K-full", "CLIP-L/14", "image->text", "vanilla_rabitq", .454, .178, .611, .381),
        ("Flickr30K-full", "CLIP-L/14", "image->text", "pmc_1.00", .807, .358, .879, .551),
        ("Clotho-all", "ImageBind", "text->audio", "vanilla_rabitq", .971, .660, .983, .777),
        ("Clotho-all", "ImageBind", "text->audio", "pmc_1.00", .978, .675, .987, .786),
        ("Clotho-all", "ImageBind", "audio->text", "vanilla_rabitq", .922, .537, .952, .688),
        ("Clotho-all", "ImageBind", "audio->text", "pmc_1.00", .965, .615, .979, .746),
        ("AudioCaps", "ImageBind", "text->audio", "vanilla_rabitq", .982, .640, .990, .762),
        ("AudioCaps", "ImageBind", "text->audio", "pmc_1.00", .991, .662, .995, .771),
        ("AudioCaps", "ImageBind", "audio->text", "vanilla_rabitq", .925, .574, .953, .710),
        ("AudioCaps", "ImageBind", "audio->text", "pmc_1.00", .965, .654, .978, .770),
    ]

    for ds, bb, dirn, method, em10, em100, en10, en100 in expect:
        match = [r for r in rows if r["dataset"] == ds and r["backbone"] == bb
                 and r["direction"] == dirn and r["method"] == method]
        if not match:
            global _fail
            _fail += 1
            print(f"  MISMATCH [{TABLE}] missing: {ds}/{bb}/{dirn}/{method}")
            continue
        r = match[0]
        tag = f"{ds}/{bb}/{dirn}/{method}"
        check(TABLE, f"{tag} mAP@10", float(r["map@10"]), em10, 3)
        check(TABLE, f"{tag} mAP@100", float(r["map@100"]), em100, 3)
        check(TABLE, f"{tag} nDCG@10", float(r["ndcg@10"]), en10, 3)
        check(TABLE, f"{tag} nDCG@100", float(r["ndcg@100"]), en100, 3)


def verify_app_poolcov():
    """tab:app-poolcov: 14 rows × 7 columns."""
    TABLE = "app-poolcov"
    rows = load_csv("cikm/pool_coverage_diagnostic_seed42.csv")

    expect = [
        # (ds, enc, dir, probe_budget, cov_van, cov_pmc, cov_gap, verdict)
        ("MSCOCO", "CLIP", "forward", .2535, .8746, .8756, +.0011, "PMC"),
        ("MSCOCO", "CL-L", "forward", .2535, .8450, .8882, +.0433, "PMC"),
        ("MSCOCO", "IB", "forward", .2535, .9109, .9406, +.0297, "PMC"),
        ("Flickr30K", "CL-L", "forward", .2486, .6972, .7784, +.0813, "PMC"),
        ("Clotho", "IB", "forward", .2468, .9533, .9490, -.0043, "PMC"),
        ("AudioCaps", "IB", "forward", .2537, .9474, .9454, -.0020, "PMC"),
        ("MSCOCO", "CLIP", "reverse", .2535, .8053, .8742, +.0690, "PMC"),
        ("MSCOCO", "CL-L", "reverse", .2535, .7773, .8990, +.1217, "PMC"),
        ("MSCOCO", "IB", "reverse", .2535, .8948, .9228, +.0281, "PMC"),
        ("Flickr30K", "CL-L", "reverse", .2486, .5937, .7594, +.1657, "PMC"),
        ("Clotho", "IB", "reverse", .2468, .8842, .9188, +.0347, "PMC"),
        ("AudioCaps", "IB", "reverse", .2537, .8681, .9174, +.0493, "PMC"),
        ("LAION-400M", "CLIP", "forward", .0032, .1978, .2773, +.0795, "PMC"),
        ("LAION-400M", "CLIP", "reverse", .0032, .1581, .1399, -.0182, "Vanilla"),
    ]

    for ds, enc, dirn, e_pb, e_cv, e_cp, e_cg, e_verdict in expect:
        match = [r for r in rows if r["Dataset"] == ds and r["Enc"] == enc and r["Dir"] == dirn]
        if not match:
            global _fail
            _fail += 1
            print(f"  MISMATCH [{TABLE}] missing: {ds}/{enc}/{dirn}")
            continue
        r = match[0]
        tag = f"{ds}/{enc}/{dirn}"
        check(TABLE, f"{tag} probe", float(r["probe_budget"]), e_pb, 4)
        check(TABLE, f"{tag} cov_van", float(r["cov_van"]), e_cv, 4)
        check(TABLE, f"{tag} cov_pmc", float(r["cov_pmc"]), e_cp, 4)
        check(TABLE, f"{tag} cov_gap", float(r["cov_gap"]), e_cg, 4)
        # verdict
        rv = r["rerank_verdict"].strip()
        expected_v = "PMC wins" if e_verdict == "PMC" else "Vanilla wins"
        if expected_v not in rv:
            _fail += 1
            print(f"  MISMATCH [{TABLE}] {tag} verdict: got='{rv}' expect contains '{expected_v}'")
        else:
            global _pass
            _pass += 1


def verify_app_coverage():
    """tab:app-coverage: 4 tiers × 4 columns (WER, coverage × 2 corpora).

    Sources: stop_nbest_value_coverage.json and slurp_nbest_value_coverage.json.
    Both have tiers as a dict keyed by tier name, each value has 'coverage' and 'wer'.
    WER is also cross-checked from asr_axis_wer.csv (label column = 'stop:<tier>' or
    'slurp-a2:<tier>').
    """
    TABLE = "app-coverage"
    stop = load_json("sharp/other/stop_nbest_value_coverage.json")
    slurp = load_json("sharp/other/slurp_nbest_value_coverage.json")
    wer_rows = load_csv("sharp/other/asr_axis_wer.csv")

    expect = [
        # (tier, stop_wer, stop_cov, slurp_wer, slurp_cov)
        ("base.en",   .0727, .9129, .2718, .6853),
        ("small.en",  .0538, .9316, .2092, .7370),
        ("medium.en", .0457, .9383, .1698, .7691),
        ("large-v3",  .0444, .9415, .1486, .7863),
    ]

    stop_tiers = stop["tiers"]   # dict keyed by tier name
    slurp_tiers = slurp["tiers"]

    for tier, e_sw, e_sc, e_lw, e_lc in expect:
        tag = tier
        # STOP coverage + WER from JSON
        if tier in stop_tiers:
            check(TABLE, f"{tag} STOP cov", stop_tiers[tier]["coverage"], e_sc, 4)
            check(TABLE, f"{tag} STOP WER(json)", stop_tiers[tier]["wer"], e_sw, 4)

        # SLURP coverage + WER from JSON
        if tier in slurp_tiers:
            check(TABLE, f"{tag} SLURP cov", slurp_tiers[tier]["coverage"], e_lc, 4)
            check(TABLE, f"{tag} SLURP WER(json)", slurp_tiers[tier]["wer"], e_lw, 4)

        # Cross-check WER from asr_axis_wer.csv
        for wr in wer_rows:
            label = wr.get("label", "")
            if label == f"stop:{tier}":
                check(TABLE, f"{tag} STOP WER(csv)", float(wr["wer"]), e_sw, 4)
            elif label == f"slurp-a2:{tier}":
                check(TABLE, f"{tag} SLURP WER(csv)", float(wr["wer"]), e_lw, 4)


def verify_sharp_gatepolicy():
    """tab:sharp-gatepolicy: 7 policy rows × 5 columns."""
    TABLE = "sharp-gatepolicy"
    d = load_json("sharp/other/gate_policy_baselines.json")

    # Expected: policy, esc, em, delta, note
    # A (무개입)
    a_em = d["policies"]["A_1best"]["A_whole_strict"]
    check(TABLE, "A em", a_em, .6775, 4)

    # Random
    check(TABLE, "random mean_delta", d["random_gate"]["mean_delta"], .0244, 4)
    check(TABLE, "random pctl5", d["random_gate"]["pctl5_delta"], .0175, 4)
    check(TABLE, "random pctl95", d["random_gate"]["pctl95_delta"], .0325, 4)

    # SHARP typed gate
    sharp = d["ablations"]["full_schema+grounding+consensus"]
    check(TABLE, "SHARP em", sharp["B_whole_strict"], .7125, 4)
    check(TABLE, "SHARP delta", sharp["delta_whole_strict"], .0350, 4)
    bs = sharp["bootstrap_whole_strict"]
    check(TABLE, "SHARP CI lo", bs["lo"], .0175, 4)
    check(TABLE, "SHARP CI hi", bs["hi"], .0550, 4)

    # Scalar ASR confidence
    conf = d["confidence_gate"]
    check(TABLE, "conf em", conf["B_whole_strict"], .7175, 4)
    check(TABLE, "conf delta", conf["delta_whole_strict"], .0400, 4)
    check(TABLE, "conf CI lo", conf["bootstrap_whole_strict"]["lo"], .0200, 4)
    check(TABLE, "conf CI hi", conf["bootstrap_whole_strict"]["hi"], .0600, 4)

    # Escalate-all
    check(TABLE, "esc-all em", d["policies"]["always_adjudicate"].get("B_whole_strict",
          d["ablations"]["full_schema+grounding+consensus"]["B_whole_strict"]), .7225, 4)

    # Oracle
    check(TABLE, "oracle em", d["oracle_gate"]["B_whole_strict"], .7250, 4)
    check(TABLE, "oracle delta", d["oracle_gate"]["delta_whole_strict"], .0475, 4)
    check(TABLE, "oracle n_esc", d["oracle_gate"]["n_escalated"], 129, 0)

    # Gate-only no correction sanity
    sanity = d["ablations"]["gate_only_no_correction_sanity"]
    check(TABLE, "gate-only delta", sanity["delta_whole_strict"], .0000, 4)


def verify_app_gateablation():
    """tab:app-gateablation: 7 gate subsets x 3 axes (esc, delta, CI)."""
    TABLE = "app-gateablation"

    # (subset key, esc, delta, ci_lo, ci_hi) per axis, in printed row order.
    vab = [
        ("schema_only", 6, .0025, .0000, .0075),
        ("grounding_only", 156, .0125, .0025, .0250),
        ("consensus_only", 83, .0275, .0100, .0450),
        ("schema+grounding", 161, .0150, .0050, .0275),
        ("schema+consensus", 88, .0300, .0125, .0475),
        ("grounding+consensus", 215, .0325, .0150, .0500),
        ("full_schema+grounding+consensus", 219, .0350, .0175, .0550),
    ]
    simple = [
        ("schema_only", 31, .0200, .0075, .0350),
        ("grounding_only", 178, .0150, .0000, .0325),
        ("consensus_only", 84, .0100, .0000, .0225),
        ("schema+grounding", 201, .0350, .0150, .0550),
        ("schema+consensus", 109, .0275, .0100, .0450),
        ("grounding+consensus", 225, .0225, .0050, .0400),
        ("full_schema+grounding+consensus", 245, .0400, .0200, .0625),
    ]
    restraint = [
        ("schema_only", 125, -.0042, -.0208, .0125),
        ("grounding_only", 104, .2542, .2000, .3125),
        ("consensus_only", 21, .0417, .0208, .0667),
        ("schema+grounding", 216, .2500, .1958, .3083),
        ("schema+consensus", 143, .0375, .0083, .0708),
        ("grounding+consensus", 113, .2750, .2208, .3333),
        ("full_schema+grounding+consensus", 225, .2708, .2167, .3333),
    ]

    axes = [
        ("VAB", "sharp/other/gate_policy_baselines.json", vab,
         "delta_whole_strict", "bootstrap_whole_strict"),
        ("simple", "sharp/other/gate_ablation_bfcl_simple.json", simple,
         "delta_whole_call", "bootstrap_delta_B_minus_A"),
        ("irrel", "sharp/other/gate_ablation_restraint.json", restraint,
         None, "restraint_delta_A_minus_B"),
    ]

    for axis, path, rows, dkey, bkey in axes:
        d = load_json(path)["ablations"]
        for key, esc, delta, lo, hi in rows:
            cell = d[key]
            check(TABLE, f"{axis}/{key} esc", cell["n_escalated"], esc, 0)
            bs = cell[bkey]
            # the restraint axis carries its point estimate inside the bootstrap block
            got_delta = cell[dkey] if dkey else bs["point"]
            check(TABLE, f"{axis}/{key} delta", got_delta, delta, 4)
            check(TABLE, f"{axis}/{key} CI lo", bs["lo"], lo, 4)
            check(TABLE, f"{axis}/{key} CI hi", bs["hi"], hi, 4)
            # the star column must agree with the interval the same file reports
            star = bs["excludes_0"]
            expect_star = not (lo <= 0.0 <= hi)
            check(TABLE, f"{axis}/{key} star", float(star), float(expect_star), 0)

    # baselines the caption states
    check(TABLE, "VAB A", load_json("sharp/other/gate_policy_baselines.json")
          ["ablations"]["schema_only"]["A_whole_strict"], .6775, 4)
    check(TABLE, "simple A", load_json("sharp/other/gate_ablation_bfcl_simple.json")
          ["ablations"]["schema_only"]["whole_call_acc_A"], .8100, 4)
    check(TABLE, "irrel A", load_json("sharp/other/gate_ablation_restraint.json")
          ["ablations"]["schema_only"]["false_call_rate_A"], .4875, 4)


def verify_sharp_multicall():
    """tab:sharp-multicall: 15 cells (3 categories x 5 arms), frozen test halves.
    18차(2026-09-03): 64->256 token regeneration (t256). multiple unchanged (control)."""
    TABLE = "sharp-multicall"
    d = load_json("sharp/other/devlane_score_report_t256.json")["E07"]["table"]
    expect = {
        ("multiple", "qwen35_9b"): (.83, .87), ("multiple", "llama3b"): (.85, .86),
        ("multiple", "gemma4_12b"): (.82, .90), ("multiple", "gemma4_e4b"): (.84, .91),
        ("multiple", "qwen35_08b"): (.60, .62),
        ("parallel", "qwen35_9b"): (.65, .67), ("parallel", "llama3b"): (.66, .55),
        ("parallel", "gemma4_12b"): (.59, .63), ("parallel", "gemma4_e4b"): (.63, .68),
        ("parallel", "qwen35_08b"): (.30, .31),
        ("parallel_multiple", "qwen35_9b"): (.47, .48),
        ("parallel_multiple", "llama3b"): (.51, .49),
        ("parallel_multiple", "gemma4_12b"): (.50, .53),
        ("parallel_multiple", "gemma4_e4b"): (.45, .44),
        ("parallel_multiple", "qwen35_08b"): (.19, .19),
    }
    starred = {("multiple", "gemma4_12b"), ("multiple", "gemma4_e4b"),
               ("parallel", "gemma4_12b"), ("parallel", "gemma4_e4b"),
               ("parallel", "llama3b")}
    seen = set()
    for row in d:
        k = (row["category"], row["arm"])
        th = row["test_half"]
        ea, eb = expect[k]
        check(TABLE, f"{k[0]}/{k[1]} A", th["A"], ea, 2)
        check(TABLE, f"{k[0]}/{k[1]} B", th["B"], eb, 2)
        check(TABLE, f"{k[0]}/{k[1]} n", th["n"], 100, 0)
        star = bool(th.get("delta", {}).get("excludes_0"))
        check(TABLE, f"{k[0]}/{k[1]} star", float(star), float(k in starred), 0)
        seen.add(k)
    check(TABLE, "cells", len(seen), 15, 0)

    # taxonomy shares the prose cites (t256)
    t = load_json("sharp/other/e07_t256_error_taxonomy.json")["categories"]
    for cat, share in (("multiple", .59), ("parallel", .38), ("parallel_multiple", .25)):
        arms = t[cat]["arms"].values()
        tot = sum(a["a_errors"] for a in arms)
        args = sum(a["args"] for a in arms)
        check(TABLE, f"{cat} arg-share", args / tot, share, 2)
    pm = t["parallel_multiple"]["arms"].values()
    tot = sum(a["a_errors"] for a in pm)
    check(TABLE, "par.-mult. structural share", (tot - sum(a["args"] for a in pm)) / tot, .75, 2)


def verify_app_riskcov():
    """tab:app-riskcov: 9 comparison points."""
    TABLE = "app-riskcov"
    d = load_json("sharp/other/vab_risk_coverage_curve.json")

    expect = [
        # (budget, typed_delta, scalar_delta)
        (0, .0000, .0000),
        (6, .0025, .0025),
        (83, .0275, .0175),
        (88, .0300, .0175),
        (156, .0125, .0325),
        (161, .0150, .0325),
        (215, .0325, .0400),
        (219, .0350, .0400),
        (400, .0450, .0450),
    ]

    pw = d.get("pointwise_comparison", [])
    for budget, e_td, e_sd in expect:
        match = [p for p in pw if p.get("typed_budget") == budget]
        if not match:
            match = [p for p in pw if p.get("budget") == budget]
        if not match:
            global _fail
            _fail += 1
            print(f"  MISMATCH [{TABLE}] missing budget={budget}")
            continue
        p = match[0]
        td = p.get("typed_delta", 0)
        sd = p.get("confidence_delta", 0)
        check(TABLE, f"budget={budget} typed", td, e_td, 4)
        check(TABLE, f"budget={budget} scalar", sd, e_sd, 4)


# ================================================================
# B군 표 4개 — 계산 필요
# ================================================================

def verify_pmc_main():
    """tab:pmc-main: 14 rows × 6 value columns (no-reranking half).

    B군으로 분류되었으나, 정본 CSV인 tab2_main_reproduced.csv가 이미 표시용
    반올림 값을 담고 있으므로 사실상 A군 조회로 처리.
    tex 주석(51차 정정): 재순위화 없음의 정본은 results/sources/nprobe_sweep_pivot.csv
    (+ LAION nlist80k 두 파일)이며, tab2_main_reproduced.csv는
    reproduce_tab2_main.py가 이 파일들에서 만든 요약표이다.
    검증 범위: no-reranking R@100 (Van/MS/PMC × q→db, db→q) = 6열 × 7행 = 42셀.
    """
    TABLE = "pmc-main"
    rows = load_csv("cikm/tab2_main_reproduced.csv")

    # tex expected: (Dataset, Enc, q→db(v,ms,pmc), db→q(v,ms,pmc))
    expect = [
        ("MSCOCO", "CLIP",   (.58, .54, .63), (.50, .49, .60)),
        ("MSCOCO", "CL-L",   (.55, .53, .65), (.47, .51, .63)),
        ("MSCOCO", "IB",     (.67, .62, .75), (.71, .66, .75)),
        ("Flickr30K", "CL-L", (.41, .34, .48), (.33, .37, .48)),
        ("Clotho", "IB",     (.72, .60, .73), (.62, .51, .69)),
        ("AudioCaps", "IB",  (.75, .78, .78), (.83, .83, .83)),
        ("LAION-400M", "CLIP", (.108, .074, .143), (.069, .043, .073)),
    ]

    for ds, enc, (qv, qm, qp), (dv, dm, dp_val) in expect:
        match = [r for r in rows if r["Dataset"] == ds and r["Enc"] == enc]
        if not match:
            global _fail
            _fail += 1
            print(f"  MISMATCH [{TABLE}] missing: {ds}/{enc}")
            continue
        r = match[0]
        tag = f"{ds}/{enc}"
        dp = 2 if ds != "LAION-400M" else 3
        check(TABLE, f"{tag} q Van", float(r["q_r100_van"]), qv, dp)
        check(TABLE, f"{tag} q MS", float(r["q_r100_ms"]), qm, dp)
        check(TABLE, f"{tag} q PMC", float(r["q_r100_pmc"]), qp, dp)
        check(TABLE, f"{tag} db Van", float(r["db_r100_van"]), dv, dp)
        check(TABLE, f"{tag} db MS", float(r["db_r100_ms"]), dm, dp)
        check(TABLE, f"{tag} db PMC", float(r["db_r100_pmc"]), dp_val, dp)


def verify_pmc_r10():
    """tab:pmc-r10: 7 rows × 2 columns, each cell = Van/MS/PMC triplet.
    B군: tab2_main_reproduced.csv에서 열 추출.
    """
    TABLE = "pmc-r10"
    rows = load_csv("cikm/tab2_main_reproduced.csv")

    expect = [
        # (ds, enc, q_r10(v,ms,pmc), db_r10(v,ms,pmc))
        ("MSCOCO", "CLIP", (.40, .38, .46), (.29, .30, .39)),
        ("MSCOCO", "CL-L", (.36, .37, .48), (.26, .35, .44)),
        ("MSCOCO", "IB", (.55, .51, .63), (.57, .54, .64)),
        ("Flickr30K", "CL-L", (.31, .26, .38), (.22, .29, .38)),
        ("Clotho", "IB", (.59, .45, .60), (.48, .35, .54)),
        ("AudioCaps", "IB", (.39, .43, .44), (.44, .46, .48)),
        ("LAION-400M", "CLIP", (.075, .038, .086), (.035, .028, .048)),
    ]

    for ds, enc, (qv, qm, qp), (dv, dm, dp) in expect:
        match = [r for r in rows if r["Dataset"] == ds and r["Enc"] == enc]
        if not match:
            global _fail
            _fail += 1
            print(f"  MISMATCH [{TABLE}] missing: {ds}/{enc}")
            continue
        r = match[0]
        tag = f"{ds}/{enc}"
        dp_places = 2 if ds != "LAION-400M" else 3
        check(TABLE, f"{tag} q_van", float(r["q_r10_van"]), qv, dp_places)
        check(TABLE, f"{tag} q_ms", float(r["q_r10_ms"]), qm, dp_places)
        check(TABLE, f"{tag} q_pmc", float(r["q_r10_pmc"]), qp, dp_places)
        check(TABLE, f"{tag} db_van", float(r["db_r10_van"]), dv, dp_places)
        check(TABLE, f"{tag} db_ms", float(r["db_r10_ms"]), dm, dp_places)
        check(TABLE, f"{tag} db_pmc", float(r["db_r10_pmc"]), dp, dp_places)


def verify_pmc_calib():
    """tab:pmc-calib: 3 n_calib × 4 columns (cos, R@100 × 2 directions, mean±std).
    B군: mech_extra_calibration.csv에서 5시드 평균·표준편차(ddof=0) 산출.
    """
    TABLE = "pmc-calib"
    rows = load_csv("cikm/mech_extra_calibration.csv")

    expect = {
        # (direction, n_calib) -> (cos_mean, cos_std, r100_mean, r100_std)
        ("text2image", 25): (.9860, .0033, .7291, .0039),
        ("text2image", 100): (.9965, .0006, .7292, .0020),
        ("text2image", 400): (.9992, .0001, .7293, .0005),
        ("image2text", 25): (.9862, .0010, .6937, .0035),
        ("image2text", 100): (.9964, .0004, .6948, .0023),
        ("image2text", 400): (.9992, .0001, .6945, .0007),
    }

    for (dirn, ncal), (ec, ecs, er, ers) in expect.items():
        vals = [(float(r["cos"]), float(r["r100"])) for r in rows
                if r["direction"] == dirn and int(r["n_calib"]) == ncal]
        if len(vals) != 5:
            global _fail
            _fail += 1
            print(f"  MISMATCH [{TABLE}] {dirn}/n={ncal}: expected 5 seeds, got {len(vals)}")
            continue

        cos_vals = [v[0] for v in vals]
        r100_vals = [v[1] for v in vals]
        cos_mean = sum(cos_vals) / 5
        r100_mean = sum(r100_vals) / 5
        # population std (ddof=0)
        cos_std = (sum((c - cos_mean) ** 2 for c in cos_vals) / 5) ** 0.5
        r100_std = (sum((r - r100_mean) ** 2 for r in r100_vals) / 5) ** 0.5

        tag = f"{dirn}/n={ncal}"
        check(TABLE, f"{tag} cos_mean", cos_mean, ec, 4)
        check(TABLE, f"{tag} cos_std", cos_std, ecs, 4)
        check(TABLE, f"{tag} r100_mean", r100_mean, er, 4)
        check(TABLE, f"{tag} r100_std", r100_std, ers, 4)


def verify_sharp_board():
    """tab:sharp-board: 5 models × 6 columns.
    B군: 20개 셀을 각 채택 구성의 result JSON에서 추출 + Holm + 호출.
    """
    TABLE = "sharp-board"

    # VAB: metrics.strict.a/b.whole_call_acc_all
    vab_models = {
        "qwen35_9b": (.678, .713),
        "llama3b": (.688, .703),
        "gemma4_12b": (.653, .688),
        "gemma4_e4b": (.630, .693),
        "qwen35_08b": (.083, .110),
    }
    for model, (ea, eb) in vab_models.items():
        d = load_json(f"sharp/vab/single_tool_english_stage3_{model}_results.json")
        a = d["metrics"]["strict"]["a"]["whole_call_acc_all"]
        b = d["metrics"]["strict"]["b"]["whole_call_acc_all"]
        check(TABLE, f"VAB/{model} A", a, ea, 3)
        check(TABLE, f"VAB/{model} B", b, eb, 3)

    # BFCL-simple: whole_call_acc_A / _B
    bfcl_s_models = {
        # (filename_suffix, expect_A, expect_B)
        "results.json": (.810, .850),  # 9B unsuffixed
        "llama3b_m1_results.json": (.870, .873),
        "gemma4_12b_m1_results.json": (.790, .835),
        "gemma4_e4b_m1_results.json": (.813, .883),
        "qwen35_08b_m1_results.json": (.585, .603),
    }
    for fname, (ea, eb) in bfcl_s_models.items():
        d = load_json(f"sharp/bfcl/bfcl_simple_stage3_{fname}")
        a = d["whole_call_acc_A"]
        b = d["whole_call_acc_B"]
        check(TABLE, f"BFCL-s/{fname} A", a, ea, 3)
        check(TABLE, f"BFCL-s/{fname} B", b, eb, 3)

    # BFCL-irrelevance: false_call_rate_A / _B
    bfcl_i_models = {
        "qwen35_9b_results.json": (.488, .217),  # A2 config
        "llama3b_a1_results.json": (.229, .225),
        "gemma4_12b_a1_results.json": (.138, .129),
        "gemma4_e4b_results.json": (.371, .258),
        "qwen35_08b_a1_results.json": (.583, .579),
    }
    for fname, (ea, eb) in bfcl_i_models.items():
        d = load_json(f"sharp/bfcl/bfcl_irrelevance_stage3_{fname}")
        a = d["false_call_rate_A"]
        b = d["false_call_rate_B"]
        check(TABLE, f"BFCL-i/{fname} A", a, ea, 3)
        check(TABLE, f"BFCL-i/{fname} B", b, eb, 3)

    # A2T: exact_match A/B and slot_f1
    a2t_models = {
        "results.json": (.278, .328, .41, .50),  # 9B unsuffixed
        "llama3b_results.json": (.295, .358, .41, .48),
        "gemma4_12b_results.json": (.308, .365, .44, .52),
        "gemma4_e4b_results.json": (.298, .375, .42, .51),
        "qwen35_08b_results.json": (.013, .168, .03, .39),
    }
    for fname, (ea, eb, ef1a, ef1b) in a2t_models.items():
        d = load_json(f"sharp/a2t/a2t_tier2_parametric_stage3_b1prime_{fname}")
        a_em = d["A"]["exact_match"]
        b_em = d["B"]["exact_match"]
        a_f1 = d["A"]["slot_f1"]
        b_f1 = d["B"]["slot_f1"]
        check(TABLE, f"A2T/{fname} EM_A", a_em, ea, 3)
        check(TABLE, f"A2T/{fname} EM_B", b_em, eb, 3)
        check(TABLE, f"A2T/{fname} F1_A", a_f1, ef1a, 2)
        check(TABLE, f"A2T/{fname} F1_B", b_f1, ef1b, 2)

    # Calls column from harness_call_cost_table.json
    cost = load_json("sharp/other/harness_call_cost_table.json")
    calls_range = cost["headline"]["calls_vs_baseline_range"]
    check(TABLE, "calls_min", calls_range[0], 1.10, 2)
    check(TABLE, "calls_max", calls_range[1], 1.99, 2)

    # Holm: 15/15 surviving
    holm = load_json("sharp/other/holm_correction_table1.json")
    check(TABLE, "holm_surviving", holm["headline"]["n_starred_surviving_holm"], 15, 0)


def verify_app_callcost():
    """tab:app-callcost: 20 rows × 7 columns — uses harness_call_cost_table.json."""
    TABLE = "app-callcost"
    cost = load_json("sharp/other/harness_call_cost_table.json")

    # tex expected: (model, json_benchmark, n, A_4dp, B_4dp, calls_2dp)
    expect = [
        ("Qwen3.5-9B", "VAB", 400, .6775, .7125, 1.55),
        ("Llama-3.2-3B", "VAB", 400, .6875, .7025, 1.57),
        ("Gemma-4-12B", "VAB", 400, .6525, .6875, 1.53),
        ("Gemma-4-E4B", "VAB", 400, .6300, .6925, 1.52),
        ("Qwen3.5-0.8B", "VAB", 400, .0825, .1100, 1.97),
        ("Qwen3.5-9B", "BFCL-simple", 400, .8100, .8500, 1.61),
        ("Llama-3.2-3B", "BFCL-simple", 400, .8700, .8725, 1.59),
        ("Gemma-4-12B", "BFCL-simple", 400, .7900, .8350, 1.56),
        ("Gemma-4-E4B", "BFCL-simple", 400, .8125, .8825, 1.55),
        ("Qwen3.5-0.8B", "BFCL-simple", 400, .5850, .6025, 1.74),
        ("Qwen3.5-9B", "BFCL-irrelevance", 240, .4875, .2167, 1.94),
        ("Llama-3.2-3B", "BFCL-irrelevance", 240, .2292, .2250, 1.17),
        ("Gemma-4-12B", "BFCL-irrelevance", 240, .1375, .1292, 1.10),
        ("Gemma-4-E4B", "BFCL-irrelevance", 240, .3708, .2583, 1.90),
        ("Qwen3.5-0.8B", "BFCL-irrelevance", 240, .5833, .5792, 1.66),
        ("Qwen3.5-9B", "A2T", 400, .2775, .3275, 1.60),
        ("Llama-3.2-3B", "A2T", 400, .2950, .3575, 1.71),
        ("Gemma-4-12B", "A2T", 400, .3075, .3650, 1.58),
        ("Gemma-4-E4B", "A2T", 400, .2975, .3750, 1.55),
        ("Qwen3.5-0.8B", "A2T", 400, .0125, .1675, 1.99),
    ]

    # Build lookup by (model, benchmark) for exact matching
    expect_map = {(e[0], e[1]): e for e in expect}

    for r in cost["rows"]:
        key = (r["model"], r["benchmark"])
        if key not in expect_map:
            continue
        e = expect_map[key]
        tag = f"{key[0]}/{key[1]}"
        check(TABLE, f"{tag} n", r["n_utterances"], e[2], 0)
        check(TABLE, f"{tag} A", r["headline_A"], e[3], 4)
        check(TABLE, f"{tag} B", r["headline_B"], e[4], 4)
        check(TABLE, f"{tag} calls", r["calls_vs_baseline"], e[5], 2)


# ================================================================
# Main
# ================================================================

def main():
    global _pass, _fail, _skip

    print("=" * 60)
    print("thesis 수치 표 재유도기 (reproduce_tables.py)")
    print(f"스냅숏: {SNAP}")
    print("=" * 60)

    # A군 (13표)
    print("\n--- A군: 단순 조회 ---")
    for name, fn in [
        ("tab:pmc-signbit", verify_pmc_signbit),
        ("tab:pmc-mechanism", verify_pmc_mechanism),
        ("tab:pmc-mech-extra", verify_pmc_mech_extra),
        ("tab:pmc-gapcal", verify_pmc_gapcal),
        ("tab:pmc-multibit", verify_pmc_multibit),
        ("tab:app-mapndcg", verify_app_mapndcg),
        ("tab:app-poolcov", verify_app_poolcov),
        ("tab:app-coverage", verify_app_coverage),
        ("tab:sharp-gatepolicy", verify_sharp_gatepolicy),
        ("tab:app-gateablation", verify_app_gateablation),
        ("tab:sharp-multicall", verify_sharp_multicall),
        ("tab:app-riskcov", verify_app_riskcov),
        ("tab:app-callcost", verify_app_callcost),
    ]:
        before = _fail
        fn()
        status = "PASS" if _fail == before else "FAIL"
        print(f"  {name}: {status}")

    # B군 (4표)
    print("\n--- B군: 계산 필요 ---")
    for name, fn in [
        ("tab:pmc-main", verify_pmc_main),
        ("tab:pmc-r10", verify_pmc_r10),
        ("tab:pmc-calib", verify_pmc_calib),
        ("tab:sharp-board", verify_sharp_board),
    ]:
        before = _fail
        fn()
        status = "PASS" if _fail == before else "FAIL"
        print(f"  {name}: {status}")

    # C군 (2표) — 제외
    _skip = 2
    print("\n--- C군: 기계 검증 불가 (제외) ---")
    print("  tab:sharp-envelope: 행 #2·#3 출처 = a2t_FINDINGS.md 산문")
    print("  tab:app-attribution: 출처 = harm_fix_analysis.md 산문")

    # 집계
    print("\n" + "=" * 60)
    print(f"PASS={_pass}  MISMATCH={_fail}  SKIP(C군)={_skip}")
    print("=" * 60)

    if _fail > 0:
        print("\n# REPRODUCE-MISMATCH")
        sys.exit(1)
    else:
        print("\n모든 표 재유도 성공.")
        sys.exit(0)


if __name__ == "__main__":
    main()
