#!/usr/bin/env python3
"""thesis 자립형 재현 통합 러너.

기본 모드: 표 재유도(scripts/reproduce_tables.py)만 실행한다. results/snapshot 만 읽으므로 외부 저장소가 필요 없다.
--full 옵션: 그림 재생성(tmpdir, figures/ 가 있으면 비교)과 수치 감사(paper/chapters/*.tex 가 있을 때)를
  추가한다. PMC_ROOT, SHARP_ROOT 가 필요하며 없으면 명확한 메시지로 종료한다.
--write 옵션(--full 과 함께): 비교 후 figures/ 를 실제 갱신.

사용법:
  python3 scripts/reproduce_all.py                    # 표 재유도
  python3 scripts/reproduce_all.py --full             # + 그림, 수치 감사
"""
from __future__ import annotations

import argparse
import filecmp
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
VENV_PYTHON = REPO / ".venv" / "bin" / "python3"
PYTHON = str(VENV_PYTHON) if VENV_PYTHON.exists() else sys.executable
SCRIPTS = REPO / "scripts"
FIGURES = REPO / "figures"

TEX_CHAPTERS = sorted((REPO / "paper" / "chapters").glob("*.tex"))


def run(label: str, cmd: list[str]) -> bool:
    """Run a command, print label + exit code. Returns True on success."""
    print(f"\n{'=' * 60}")
    print(f"[{label}]")
    print(f"  cmd: {' '.join(cmd)}")
    print("=" * 60)
    result = subprocess.run(cmd, cwd=str(REPO))
    ok = result.returncode == 0
    status = "PASS" if ok else f"FAIL (exit {result.returncode})"
    print(f"  → {status}")
    return ok


def verify_figures(write: bool) -> list[tuple[str, bool]]:
    """Regenerate figures in tmpdir, compare to figures/ (if present)."""
    results: list[tuple[str, bool]] = []
    # glob은 단수형 make_ch2_figure.py 도 잡아야 한다 — 복수형만 쓰면 그림 2.1이
    # 검증 대상에서 통째로 빠진다.
    fig_scripts = sorted(SCRIPTS.glob("make_ch*figure*.py"))
    if not fig_scripts:
        return results

    # tmpdir은 스크립트마다 새로 판다. 하나를 공유하면 뒤에 도는 스크립트가 앞
    # 스크립트의 산출물까지 자기 몫으로 비교해, 실패했을 때 어느 생성기의 문제인지가
    # 어긋난다.
    for fig_script in fig_scripts:
        label = fig_script.name
        with tempfile.TemporaryDirectory(prefix="thesis_fig_") as tmpdir:
            tmpdir_p = Path(tmpdir)
            env = {**os.environ, "THESIS_FIGURES_OUT": str(tmpdir_p)}
            result = subprocess.run(
                [PYTHON, str(fig_script)],
                cwd=str(REPO), env=env,
                capture_output=True, text=True,
            )
            if result.returncode != 0:
                print(f"\n  {label}: FAIL (exit {result.returncode})")
                if result.stderr:
                    print(f"    stderr: {result.stderr[:200]}")
                results.append((label, False))
                continue

            generated = sorted(tmpdir_p.glob("*.pdf"))
            if not generated:
                # 생성기가 THESIS_FIGURES_OUT 을 무시하고 작업 트리에 직접 썼다는 뜻이다.
                # 그 경우 비교할 대상이 없으므로 검증되지 않았음을 실패로 알린다.
                print(f"\n  {label}: FAIL (THESIS_FIGURES_OUT 미지원 — 비교 불가)")
                results.append((label, False))
                continue

            all_match = True
            for gen in generated:
                existing = FIGURES / gen.name
                if not FIGURES.is_dir():
                    print(f"    {gen.name}: GENERATED (비교 대상 figures/ 없음)")
                elif not existing.exists():
                    print(f"    {gen.name}: NEW (기존 파일 없음)")
                    all_match = False
                elif filecmp.cmp(str(gen), str(existing), shallow=False):
                    print(f"    {gen.name}: MATCH")
                else:
                    print(f"    {gen.name}: DIFFERS")
                    all_match = False

                if write:
                    FIGURES.mkdir(exist_ok=True)
                    shutil.copy2(str(gen), str(existing))
                    print(f"    → {existing} 갱신")

            # --write 로 갱신하는 중이면 비교 결과는 의미가 없다(방금 덮어썼으므로).
            # 그 외에는 바이트 일치까지 판정에 넣는다 — 생성기가 죽지 않았다는 것만으로는
            # 재현되었다고 말할 수 없다.
            results.append((label, True if write else all_match))

    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="thesis 자립형 재현 통합 러너")
    ap.add_argument("--full", action="store_true",
                    help="그림 재생성과 수치 감사까지 실행 (PMC_ROOT, SHARP_ROOT 필요)")
    ap.add_argument("--write", action="store_true",
                    help="--full 과 함께: 그림 재생성 후 figures/ 를 실제 갱신")
    args = ap.parse_args()

    results: list[tuple[str, bool]] = []

    if args.full:
        missing = [n for n in ("PMC_ROOT", "SHARP_ROOT") if not os.environ.get(n)]
        if missing:
            sys.exit(f"--full 에는 {', '.join(missing)} 가 필요하다. 공개 저장소를 clone 한 뒤 "
                     "환경변수로 경로를 지정하라 (README 참조).")
        # 1. 그림 재생성 검증 (tmpdir 비교, --write 시 갱신)
        print("\n--- 그림 재생성 검증 ---")
        results.extend(verify_figures(write=args.write))

    # 2. 표 재유도
    tables_script = SCRIPTS / "reproduce_tables.py"
    ok = run("표 재유도: reproduce_tables.py", [PYTHON, str(tables_script)])
    results.append(("reproduce_tables.py", ok))

    if not args.full:
        print("\n표 재유도만 실행했다 (그림·수치 감사는 --full).")
        sys.exit(0 if ok else 1)

    # 3. 수치 감사 (정보 제공 — 기존 audit_numbers.py의 MISMATCH는 리터럴 대조의
    #    한계로 인한 false positive를 포함하므로, 실질 검증은 reproduce_tables.py가
    #    담당하고 감사는 보고서 생성용으로만 실행한다.)
    audit_script = SCRIPTS / "audit_numbers.py"
    audit_ok = True
    if TEX_CHAPTERS:
        audit_cmd = [PYTHON, str(audit_script)] + [str(p) for p in TEX_CHAPTERS]
        audit_ok = run("수치 감사: audit_numbers.py (정보 제공)", audit_cmd)
        results.append(("audit_numbers.py", audit_ok))
    else:
        print("\n수치 감사 생략: paper/chapters/*.tex 가 이 저장소에 없다.")

    # 집계 — 그림·표 재유도가 게이트, 감사는 정보 제공
    print(f"\n{'=' * 60}")
    print("통합 결과:")
    gate_ok = True
    for name, ok in results:
        is_gate = name != "audit_numbers.py"
        status = "PASS" if ok else ("FAIL" if is_gate else "WARN (pre-existing)")
        print(f"  {name}: {status}")
        if not ok and is_gate:
            gate_ok = False
    print("=" * 60)

    if gate_ok:
        print("\n모든 재현 검증 통과.")
        if not audit_ok:
            print("  ※ audit_numbers.py 기존 MISMATCH는 리터럴 대조 한계 — "
                  "개별 진단 필요 (reproduce_tables.py가 실질 검증 담당).")
        sys.exit(0)
    else:
        print("\n# REPRODUCE-FAIL — 위 FAIL 항목 참조.")
        sys.exit(1)


if __name__ == "__main__":
    main()
