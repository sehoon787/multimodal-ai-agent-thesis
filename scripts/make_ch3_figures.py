#!/usr/bin/env python3
"""3장(PMC) 신규 그림 생성기.

입력은 모두 공개 PMC 저장소(PMC_ROOT)의 results/ 커밋 CSV이며, 출력은
figures/ 에 PDF로 떨어진다.

생성물
  fig3_1_gap_energy.pdf    그림 3.1  갭 에너지 집중도
  fig3_3_analysis.pdf      그림 3.3  alpha 스윕 / 선택적 PMC / QPS Pareto (세로 3패널)
  fig3_4_probe_budget.pdf  그림 3.4  probe-budget 스윕

실행:  .venv/bin/python3 scripts/make_ch3_figures.py
"""

from __future__ import annotations

import csv
import os
import sys
from collections import defaultdict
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


RESULTS = _require_env("PMC_ROOT") / "results"
OUT = Path(os.environ.get("THESIS_FIGURES_OUT", REPO / "figures"))
OUT.mkdir(parents=True, exist_ok=True)

# 재현 검증이 바이트 비교로 성립하려면 PDF에 실행 시각이 박히면 안 된다.
# matplotlib은 기본으로 /CreationDate 를 심으므로 명시적으로 비운다.
PDF_METADATA = {"CreationDate": None}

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

# 흑백 인쇄 가독성: 색 + 마커 + 선 스타일을 함께 변주한다.
STYLES = [
    ("#1f77b4", "o", "-"),
    ("#d62728", "s", "--"),
    ("#2ca02c", "^", "-."),
    ("#9467bd", "D", ":"),
    ("#ff7f0e", "v", "-"),
    ("#8c564b", "P", "--"),
    # 그림 3.1은 계열이 8개이므로, 6개에서 색·마커가 되풀이되지 않도록 두 개를 더 둔다.
    ("#17becf", "X", "-."),
    ("#e377c2", "*", ":"),
]


def clear_legend_band(fig, ax, leg, data_min: float, pad_frac: float = 0.05) -> None:
    """범례가 곡선을 가리지 않도록 아래쪽 여백을 정확히 넓힌다.

    범례 높이는 포인트 단위로 고정이므로 축 높이 대비 비율 h로 환산한 뒤,
    새 하한 y0가 y0 + h(y1-y0) == data_min 을 만족하도록 정한다.
    """
    fig.canvas.draw()
    h = leg.get_window_extent().height / ax.get_window_extent().height + pad_frac
    _, y1 = ax.get_ylim()
    ax.set_ylim((data_min - h * y1) / (1.0 - h), y1)


def read(name: str) -> list[dict[str, str]]:
    with (RESULTS / name).open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


# ---------------------------------------------------------------- 그림 3.1
def fig_gap_energy() -> None:
    rows = read("sources/gap_energy_all_datasets.csv")
    cols = [("top1pct", 1), ("top2pct", 2), ("top5pct", 5),
            ("top10pct", 10), ("top20pct", 20), ("top50pct", 50)]

    fig, ax = plt.subplots(figsize=(4.4, 2.9))
    for i, r in enumerate(rows):
        colour, marker, ls = STYLES[i % len(STYLES)]
        xs = [p for _, p in cols]
        ys = [float(r[c]) for c, _ in cols]
        label = f"{r['dataset']} / {r['backbone']}"
        ax.plot(xs, ys, color=colour, marker=marker, linestyle=ls, label=label)

    for p in (5, 10):
        ax.axvline(p, color="0.4", linewidth=0.6, linestyle=(0, (1, 3)))
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 5, 10, 20, 50])
    ax.set_xticklabels(["1", "2", "5", "10", "20", "50"])
    ax.set_xlabel(r"top-$P$% of dimensions ranked by $|g_i|$")
    ax.set_ylabel(r"cumulative gap energy $\mathcal{E}(P)$")
    ax.set_ylim(0.35, 1.02)
    ax.legend(loc="lower right", frameon=False, ncol=1)
    fig.savefig(OUT / "fig3_1_gap_energy.pdf", metadata=PDF_METADATA)
    plt.close(fig)


# ---------------------------------------------------------------- 그림 3.3
def fig_analysis() -> None:
    # 높이 조정(P4): 0.82\linewidth 로 실려 캡션과 합쳐 "Float too large by 99.8pt"
    # 경고가 났으므로, 조판을 건드리지 않고 그림 자체의 세로 비율을 줄인다.
    fig, axes = plt.subplots(3, 1, figsize=(4.4, 6.1))

    # (a) alpha sweep
    ax = axes[0]
    rows = read("figures/fig_alpha_sweep_rabitq.csv")
    series: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)
    for r in rows:
        series[(r["dataset"], r["direction"])].append(
            (float(r["alpha"]), float(r["r100"]))
        )
    a_min = 1.0
    for i, key in enumerate(sorted(series)):
        colour, marker, ls = STYLES[i % len(STYLES)]
        pts = sorted(series[key])
        a_min = min(a_min, *(p[1] for p in pts))
        ax.plot([p[0] for p in pts], [p[1] for p in pts],
                color=colour, marker=marker, linestyle=ls,
                label=f"{key[0]} {key[1]}")
    ax.axvline(1.0, color="0.4", linewidth=0.6, linestyle=(0, (1, 3)))
    ax.set_xlabel(r"shift strength $\alpha$  ($\alpha{=}0$: MeanShift, $\alpha{=}1$: PMC)")
    ax.set_ylabel("R@100")
    ax.set_title("(a) BQ R@100 vs. shift strength")
    # 범례가 곡선 위에 겹치지 않도록 아래쪽 여백을 확보한 뒤 그 빈칸에 놓는다.
    # (실제 여백 계산은 tight_layout 으로 축 크기가 확정된 뒤에 한다.)
    a_legend = ax.legend(loc="lower center", frameon=False, ncol=2)

    # (b) selective PMC
    ax = axes[1]
    rows = read("figures/selective_pmc_rabitq.csv")
    series = defaultdict(list)
    for r in rows:
        key = (r["dataset"], r["backbone"], r["direction"])
        series[key].append((float(r["top_p_percent"]), float(r["r100"])))
    keep = [k for k in sorted(series) if k[0] in ("mscoco", "audiocaps")]
    for i, key in enumerate(keep):
        colour, marker, ls = STYLES[i % len(STYLES)]
        pts = sorted(series[key])
        ax.plot([p[0] for p in pts], [p[1] for p in pts],
                color=colour, marker=marker, linestyle=ls,
                label=f"{key[0]}/{key[1]} {key[2]}")
    ax.axvline(5, color="0.4", linewidth=0.6, linestyle=(0, (1, 3)))
    ax.set_xlabel(r"corrected dimensions: top-$P$%  ($P{=}0$: Vanilla)")
    ax.set_ylabel("R@100")
    ax.set_title("(b) Selective PMC")
    ax.legend(loc="lower right", frameon=False)

    # (c) QPS Pareto
    ax = axes[2]
    rows = read("figures/pmc_qps_pareto_clip_mscoco_seed42.csv")
    want = {
        "vanilla_rabitq": "Vanilla RaBitQ",
        "vanilla_rabitq_meanshift": "MeanShift",
        "pmc_1.00": "PMC ($\\alpha{=}1$)",
    }
    series = defaultdict(list)
    for r in rows:
        if r["method"] in want and r["direction"] == "text->image":
            series[r["method"]].append((float(r["qps"]), float(r["r100"])))
    for i, method in enumerate(["vanilla_rabitq", "vanilla_rabitq_meanshift", "pmc_1.00"]):
        colour, marker, ls = STYLES[i % len(STYLES)]
        pts = sorted(series[method])
        ax.plot([p[0] for p in pts], [p[1] for p in pts],
                color=colour, marker=marker, linestyle=ls, label=want[method])
    ax.set_xscale("log")
    ax.set_xlabel("QPS (single thread, log scale)")
    ax.set_ylabel("R@100")
    ax.set_title(r"(c) R@100--QPS Pareto (MSCOCO/CLIP, t$\to$i)")
    ax.legend(loc="lower left", frameon=False)

    fig.tight_layout()
    clear_legend_band(fig, axes[0], a_legend, a_min)
    fig.savefig(OUT / "fig3_3_analysis.pdf", metadata=PDF_METADATA)
    plt.close(fig)


# ---------------------------------------------------------------- 그림 3.4
def fig_probe_budget() -> None:
    rows = read("diagnostics/probe_budget_sweep_mscoco_seed42.csv")
    series: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for r in rows:
        series[r["Dir"]].append((float(r["probe_budget"]), float(r["cov_gap"])))

    fig, ax = plt.subplots(figsize=(4.4, 2.9))
    names = {"forward": r"forward (t$\to$i)", "reverse": r"reverse (i$\to$t)"}
    for i, key in enumerate(["forward", "reverse"]):
        colour, marker, ls = STYLES[i % len(STYLES)]
        pts = sorted(series[key])
        ax.plot([p[0] for p in pts], [p[1] for p in pts],
                color=colour, marker=marker, linestyle=ls, label=names[key])
    ax.axhline(0.0, color="0.2", linewidth=0.8)
    ax.axvline(0.0032, color="0.4", linewidth=0.8, linestyle=(0, (4, 2)))
    ax.annotate("LAION operating point\n(probe budget $\\approx$ 0.0032)",
                xy=(0.0032, 0.045), xytext=(0.0045, 0.045),
                fontsize=6.2, va="center", color="0.25")
    ax.set_xscale("log")
    ax.set_xlabel("probe budget  $n_\\mathrm{probe}/n_\\mathrm{list}$ (log scale)")
    ax.set_ylabel("pool-coverage gap  (PMC $-$ Vanilla)")
    # 두 곡선 모두 x<0.1 구간에서 음수이므로, 0선 위 빈 영역(LAION 주석 아래)에 범례를 둔다.
    ax.legend(loc="upper left", bbox_to_anchor=(0.04, 0.80), frameon=False)
    fig.savefig(OUT / "fig3_4_probe_budget.pdf", metadata=PDF_METADATA)
    plt.close(fig)


if __name__ == "__main__":
    fig_gap_energy()
    fig_analysis()
    fig_probe_budget()
    print("wrote:", *(p.name for p in sorted(OUT.glob("fig3_*.pdf"))))
