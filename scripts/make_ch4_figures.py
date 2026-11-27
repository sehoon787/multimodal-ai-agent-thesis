#!/usr/bin/env python3
"""4장(SHARP)·부록 B 신규 그림 생성기.

입력은 모두 공개 SHARP 저장소(SHARP_ROOT)의 results/ 커밋 JSON/CSV이며, 출력은
figures/ 에 PDF로 떨어진다. 원본 저장소는 읽기만 한다.

생성물
  fig4_3_asr_sweep.pdf      그림 4.3  ASR 열화 스윕 (STOP 좌 / SLURP 우)
  figB_1_risk_coverage.pdf  그림 B.1  risk-coverage 곡선 (typed vs scalar confidence)

실행:  .venv/bin/python3 scripts/make_ch4_figures.py
"""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
def _require_env(name: str) -> Path:
    value = os.environ.get(name)
    if not value or not Path(value).is_dir():
        sys.exit(f"{name} 가 설정되지 않았거나 디렉터리가 아니다. 공개 저장소를 clone 한 뒤 "
                 f"{name}=<clone 경로> 로 지정하라 (README 참조).")
    return Path(value)


RESULTS = _require_env("SHARP_ROOT") / "results"
OUT = Path(os.environ.get("THESIS_FIGURES_OUT", REPO / "figures"))
OUT.mkdir(parents=True, exist_ok=True)

# 재현 검증이 바이트 비교로 성립하려면 PDF에 실행 시각이 박히면 안 된다.
# matplotlib은 기본으로 /CreationDate 를 심으므로 명시적으로 비운다.
PDF_METADATA = {"CreationDate": None}

# 3장 그림과 스타일을 통일한다(make_ch3_figures.py와 동일 rcParams).
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 9,
        "legend.fontsize": 6.5,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linewidth": 0.4,
        "lines.linewidth": 1.2,
        "lines.markersize": 3.5,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    }
)

TIERS = ["base.en", "small.en", "medium.en", "large-v3"]


def read_wer() -> dict[str, dict[str, float]]:
    """asr_axis_wer.csv 의 tier별 WER (주석 행은 '#'로 시작하므로 건너뛴다)."""
    wer: dict[str, dict[str, float]] = {"stop": {}, "slurp": {}}
    lines = [
        ln
        for ln in (RESULTS / "tables/asr_axis_wer.csv").read_text().splitlines()
        if ln and not ln.startswith("#")
    ]
    for row in csv.DictReader(lines):
        if row["n_subset"] != "2000":
            continue
        label = row["label"]  # e.g. "stop:base.en"
        task, tier = label.split(":")
        key = "stop" if task == "stop" else "slurp"
        wer[key][tier] = float(row["wer"])
    return wer


def fig_asr_sweep() -> None:
    wer = read_wer()
    stop = json.loads((RESULTS / "tables/asr_sweep_emtree_cis.json").read_text())["points"]
    slurp = json.loads((RESULTS / "tables/asr_sweep_sluf1_cis_slurp.json").read_text())["points"]

    fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.5))

    # 라벨 위치: 기본은 신뢰구간 위쪽 캡 바로 위(중앙). STOP의 large-v3는 medium.en과
    # WER이 붙어 있어 위쪽에 두면 이웃 오차막대와 겹치므로 점 왼쪽으로 뺀다.
    # small.en 라벨은 medium.en 라벨과 가로로 맞닿으므로 한 단 더 올려 어긋나게 둔다.
    LABEL_PLACEMENT = {
        "stop": {"large-v3": ("left", (-5, 0)), "small.en": ("cap", (0, 13)),
                 "medium.en": ("cap", (0, 4)), "base.en": ("cap", (0, 4))},
        "slurp": {"large-v3": ("cap", (0, 4)), "small.en": ("cap", (0, 13)),
                  "medium.en": ("cap", (0, 4)), "base.en": ("cap", (0, 4))},
    }

    panels = [
        (axes[0], stop, wer["stop"], "STOP (EM-Tree)", "#1f77b4", "o", "-", "stop"),
        (axes[1], slurp, wer["slurp"], "SLURP (SLU-F1)", "#d62728", "s", "--", "slurp"),
    ]
    for ax, points, wers, title, color, marker, ls, key in panels:
        xs = [wers[t] for t in TIERS]
        ys = [points[t]["delta"] for t in TIERS]
        lo = [points[t]["delta"] - points[t]["ci"][0] for t in TIERS]
        hi = [points[t]["ci"][1] - points[t]["delta"] for t in TIERS]
        ax.errorbar(
            xs, ys, yerr=[lo, hi], color=color, marker=marker, linestyle=ls,
            capsize=2.0, elinewidth=0.8,
        )
        ax.axhline(0.0, color="0.35", linewidth=0.7, linestyle=(0, (4, 3)))
        # 라벨이 자기/이웃 오차막대와 겹치지 않도록 캡 위 또는 점 왼쪽에 붙인다.
        for (x, y, t, top) in zip(xs, ys, TIERS, hi):
            where, off = LABEL_PLACEMENT[key][t]
            anchor = (x, y + top) if where == "cap" else (x, y)
            ax.annotate(
                t, anchor, textcoords="offset points", xytext=off,
                ha="center" if where == "cap" else "right",
                va="bottom" if where == "cap" else "center",
                fontsize=6,
            )
        ax.set_title(title)
        ax.set_xlabel("Whisper tier WER")
        ax.set_ylabel("harness gain $\\Delta$")
        ax.margins(x=0.26, y=0.30)
        # 캡 위 라벨이 잘리지 않도록 위쪽 여백을 조금 더 준다.
        y0, y1 = ax.get_ylim()
        ax.set_ylim(y0, y1 + 0.10 * (y1 - y0))

    axes[0].text(
        0.03, 0.06, "N-best value coverage 0.913--0.942",
        transform=axes[0].transAxes, fontsize=6, color="0.25",
    )
    axes[1].text(
        0.03, 0.06, "N-best value coverage 0.685--0.786",
        transform=axes[1].transAxes, fontsize=6, color="0.25",
    )

    fig.tight_layout()
    fig.savefig(OUT / "fig4_3_asr_sweep.pdf", metadata=PDF_METADATA)
    plt.close(fig)
    print("wrote", OUT / "fig4_3_asr_sweep.pdf")


def fig_risk_coverage() -> None:
    d = json.loads((RESULTS / "diagnostics/vab_risk_coverage_curve.json").read_text())
    conf = d["confidence_curve"]
    pts = d["pointwise_comparison"]
    n = d["n"]

    fig, ax = plt.subplots(figsize=(4.4, 2.9))

    # 스칼라 신뢰도 게이트: 28점 연속 스윕.
    cx = [p["budget"] / n for p in conf]
    cy = [p["delta_whole_strict"] for p in conf]
    ax.plot(cx, cy, color="#7f7f7f", marker="", linestyle="-",
            label="scalar ASR-confidence gate (sweep)")

    # 유형화 게이트: 메커니즘이 만들어 내는 9개 점만 존재한다.
    tx = [p["typed_budget"] / n for p in pts]
    ty = [p["typed_delta"] for p in pts]
    deg = [p["degenerate"] for p in pts]
    ax.plot(
        [x for x, g in zip(tx, deg) if not g],
        [y for y, g in zip(ty, deg) if not g],
        color="#1f77b4", marker="o", linestyle="none", label="typed gate (contested)",
    )
    ax.plot(
        [x for x, g in zip(tx, deg) if g],
        [y for y, g in zip(ty, deg) if g],
        color="#1f77b4", marker="o", markerfacecolor="white", linestyle="none",
        label="typed gate (degenerate / granularity tie)",
    )
    # 'full'은 아래의 운영점 수직선이 이미 가리키므로 라벨을 중복해 붙이지 않는다.
    # grounding+consensus 는 운영점 수직선·'full' 점과 겹치므로 왼쪽 아래로 뺀다.
    offsets = {"grounding+consensus": ((-6, -9), "right")}
    contested = [p for p in pts if not p["degenerate"] and p["typed_variant"] != "full"]
    for i, p in enumerate(contested):
        off, ha = offsets.get(p["typed_variant"], ((0, 7) if i % 2 == 0 else (0, -13), "center"))
        ax.annotate(
            p["typed_variant"].replace("_", " "),
            (p["typed_budget"] / n, p["typed_delta"]),
            textcoords="offset points", xytext=off, ha=ha, fontsize=5.5,
        )

    ax.margins(y=0.16)
    ax.set_xlabel("escalation budget (fraction of $n{=}400$ utterances)")
    ax.set_ylabel("whole-call EM gain $\\Delta$ vs. A")

    # 범례를 위쪽 빈 띠에 두기 위해 위 여백을 넓히고, 운영점 수직선은 그 띠 아래에서 끊는다.
    y0, y1 = ax.get_ylim()
    band = 0.30 * (y1 - y0)
    ax.set_ylim(y0, y1 + band)
    ax.plot([219 / n, 219 / n], [y0, y1 + 0.15 * band],
            color="0.25", linewidth=0.7, linestyle=(0, (4, 3)), zorder=1)
    # 세로 주석은 선 오른쪽에 두 줄로 세워 곡선·범례와 겹치지 않게 한다.
    ax.annotate(
        "reported operating point\n(54.75%)", (219 / n, y0),
        textcoords="offset points", xytext=(3, 3), ha="left", va="bottom",
        fontsize=5.5, color="0.25", rotation=90,
    )
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "figB_1_risk_coverage.pdf", metadata=PDF_METADATA)
    plt.close(fig)
    print("wrote", OUT / "figB_1_risk_coverage.pdf")


if __name__ == "__main__":
    fig_asr_sweep()
    fig_risk_coverage()
