#!/usr/bin/env python3
"""2장(배경) 신규 그림 생성기 — 그림 2.1 통합 개관도.

고정된 파운데이션 모델의 출력이 사용되는 두 경로와 본 논문의 두 보정 기법이 적용되는 위치를 한 장에 담는다.
데이터 입력이 없는 순수 도식이므로 좌표는 이 파일 안에서 결정된다.

생성물
  fig2_1_pipeline.pdf   그림 2.1  출력을 이용하는 두 경로와 두 보정 기법의 적용 위치

rcParams는 make_ch3_figures.py / make_ch4_figures.py 와 동일한 톤을 쓴다
(DejaVu Sans, 8pt 기준, 흑백 인쇄 가독성 확보 — 색이 아니라 선 굵기·해칭·음영으로 구분).

실행:  .venv/bin/python3 scripts/make_ch2_figure.py
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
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
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    }
)

FROZEN_FACE = "#dcdcdc"   # 동결 모듈: 회색 음영
PLAIN_FACE = "#ffffff"    # 그 밖의 단계
MARK_FACE = "#ffffff"     # 개입 표식

LANE_A_Y, LANE_B_Y = 71.0, 29.0   # 두 경로의 세로 중심
BOX_H = 16.0
HEADING_X = 0.0                   # 경로 제목 시작 x (첫 상자의 왼쪽 끝에 맞춘다)
MARK_A_X, MARK_B_X = 66.5, 76.5   # 개입 표식(마름모)의 x — 상자 사이 빈칸 한가운데
MARK_HALF = 1.6                   # 마름모 반높이(데이터 단위) — 지시선 시작점 계산용
MARK_CLEAR = 2.3                  # 마름모 좌우로 비워 둘 폭 — 연결선이 표식에 가리지 않게 한다
BOX_FS = 6.8                      # 상자 글자 크기 (상자 폭은 이 크기의 실측 글자 폭 기준)
MODALITY_FS = 6.5                 # 모달리티가 달라지는 지점을 적는 글자 크기


def box(ax, x0, x1, ycenter, text, *, frozen=False, lw=0.9, fontsize=BOX_FS):
    """모서리가 둥근 상자 하나."""
    patch = FancyBboxPatch(
        (x0, ycenter - BOX_H / 2),
        x1 - x0,
        BOX_H,
        boxstyle="round,pad=0,rounding_size=1.6",
        linewidth=lw,
        edgecolor="black",
        facecolor=FROZEN_FACE if frozen else PLAIN_FACE,
        zorder=2,
    )
    ax.add_patch(patch)
    ax.text(
        (x0 + x1) / 2,
        ycenter,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        zorder=3,
        linespacing=1.35,
    )


def arrow(ax, x0, x1, y, lw=0.9):
    ax.add_patch(
        FancyArrowPatch(
            (x0, y),
            (x1, y),
            arrowstyle="-|>",
            mutation_scale=8,
            linewidth=lw,
            color="black",
            zorder=2,
        )
    )


def marker(ax, x, y, label):
    """개입 지점 표식: 굵은 테두리의 마름모 + 번호."""
    ax.plot(
        [x],
        [y],
        marker="D",
        markersize=9.5,
        markerfacecolor=MARK_FACE,
        markeredgecolor="black",
        markeredgewidth=1.8,
        zorder=4,
    )
    ax.text(x, y, label, ha="center", va="center", fontsize=6.5, zorder=5)


def marker_link(ax, x_prev_end, x_next_start, y, mx, label):
    """상자 사이 빈칸에 개입 표식을 놓고, 연결선을 표식 좌우로 나눠 그린다.

    표식 위에 화살표를 겹쳐 그리면 화살촉이 마름모에 가려 흐름이 끊겨 보이므로,
    왼쪽은 실선, 오른쪽은 화살표로 나눈다.
    """
    ax.plot(
        [x_prev_end + 0.6, mx - MARK_CLEAR],
        [y, y],
        color="black",
        linewidth=0.9,
        zorder=2,
    )
    arrow(ax, mx + MARK_CLEAR, x_next_start - 0.6, y)
    marker(ax, mx, y, label)


def note(ax, x0, x1, ycenter, height, text):
    """개입 지점 설명 상자 (굵은 테두리, 해칭 없이 굵기로만 구분)."""
    ax.add_patch(
        FancyBboxPatch(
            (x0, ycenter - height / 2),
            x1 - x0,
            height,
            boxstyle="round,pad=0,rounding_size=1.6",
            linewidth=1.8,
            edgecolor="black",
            facecolor="white",
            zorder=2,
        )
    )
    ax.text(
        (x0 + x1) / 2,
        ycenter,
        text,
        ha="center",
        va="center",
        fontsize=6.1,
        zorder=3,
        linespacing=1.5,
    )


def main() -> None:
    fig, ax = plt.subplots(figsize=(6.3, 3.75))
    ax.set_xlim(0, 100)
    ax.set_ylim(-13, 113)
    ax.axis("off")

    # ---------------- 서빙 경로 (빌드 시점) ----------------
    # 제목은 표식 1의 지시선(x=MARK_A_X)에 닿지 않는 길이여야 한다.
    ax.text(
        HEADING_X,
        LANE_A_Y + BOX_H / 2 + 3.0,
        "Path 1: outputs stored, queried later — build time",
        fontsize=7.5,
        fontweight="bold",
        va="bottom",
    )
    # 상자 폭은 가장 긴 줄의 실제 글자 폭(측정값)에 여백 3.2를 더한 값 이상으로 잡는다.
    a_boxes = [
        (0, 16.5, "image / text /\naudio corpus", False),
        (20.5, 41.5, "frozen encoder $\\phi$\n(never fine-tuned)", True),
        (45.5, 61, "embeddings", False),
        (72, 86, "index build\n(IVF $+$ BQ)", False),
        (90, 100, "query\nsearch", False),
    ]
    for x0, x1, text, frozen in a_boxes:
        box(ax, x0, x1, LANE_A_Y, text, frozen=frozen)
    for i, ((_, x1, _, _), (x0, _, _, _)) in enumerate(zip(a_boxes, a_boxes[1:])):
        if i == 2:  # embeddings -> index build 구간에 개입 표식 1이 놓인다
            marker_link(ax, x1, x0, LANE_A_Y, MARK_A_X, "1")
        else:
            arrow(ax, x1 + 0.6, x0 - 0.6, LANE_A_Y)

    # ---------------- 추론 경로 (추론 시점) ----------------
    ax.text(
        HEADING_X,
        LANE_B_Y + BOX_H / 2 + 3.0,
        "Path 2: outputs passed to the next module — inference time",
        fontsize=7.5,
        fontweight="bold",
        va="bottom",
    )
    b_boxes = [
        (0, 17, "speech", False),
        (21, 45, "frozen ASR\n$\\to$ N-best $X$", True),
        (49, 71, "frozen LLM\n$\\to$ parsed call $A$", True),
        (82, 100, "tool\nexecution", False),
    ]
    for x0, x1, text, frozen in b_boxes:
        box(ax, x0, x1, LANE_B_Y, text, frozen=frozen)
    for i, ((_, x1, _, _), (x0, _, _, _)) in enumerate(zip(b_boxes, b_boxes[1:])):
        if i == 2:  # frozen LLM -> tool execution 구간에 개입 표식 2가 놓인다
            marker_link(ax, x1, x0, LANE_B_Y, MARK_B_X, "2")
        else:
            arrow(ax, x1 + 0.6, x0 - 0.6, LANE_B_Y)

    # ---------------- 개입 지점 설명 ----------------
    note(
        ax,
        33,
        100,
        98.0,
        18.0,
        "correction 1  —  Chapter 3 (PMC)\n"
        "$T$: shift database vectors by $\\alpha\\mathbf{g}$ before the index is built\n"
        "internal information  $s=\\boldsymbol{\\mu}_q-\\boldsymbol{\\mu}_x$",
    )
    ax.plot(
        [MARK_A_X, MARK_A_X],
        [LANE_A_Y + MARK_HALF + 0.4, 98.0 - 18.0 / 2],
        linestyle=(0, (2, 2)),
        linewidth=0.9,
        color="black",
        zorder=1,
    )

    note(
        ax,
        33,
        100,
        2.0,
        18.0,
        "correction 2  —  Chapter 4 (SHARP)\n"
        "$T$: three typed gates $\\to$ one adjudication call $\\to$ acceptance guard\n"
        "internal information  $s=R$ (typed reason set)",
    )
    ax.plot(
        [MARK_B_X, MARK_B_X],
        [LANE_B_Y - MARK_HALF - 0.4, 2.0 + 18.0 / 2],
        linestyle=(0, (2, 2)),
        linewidth=0.9,
        color="black",
        zorder=1,
    )

    # ---------------- 모달리티가 달라지는 지점 ----------------
    # 두 경로는 하나의 파이프라인으로 결합된 적이 없으므로 서로 잇지 않는다.
    # 각 경로 아래에, 후속 처리 단계의 단일 모달리티 전제가 성립하지 않는 지점을 적는다.
    ax.text(
        0,
        LANE_A_Y - BOX_H / 2 - 3.2,
        "modality change: the query and the database come from different modalities",
        fontsize=MODALITY_FS,
        style="italic",
        va="top",
        ha="left",
    )
    ax.text(
        0,
        LANE_B_Y - BOX_H / 2 - 3.2,
        "modality change:\nspeech $\\to$ text",
        fontsize=MODALITY_FS,
        style="italic",
        va="top",
        ha="left",
        linespacing=1.4,
    )

    out = OUT / "fig2_1_pipeline.pdf"
    fig.savefig(out, metadata=PDF_METADATA)
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
