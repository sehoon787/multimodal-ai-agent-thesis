#!/usr/bin/env python3
"""thesis 본문 수치 전수 감사기 (read-only).

.tex 안의 `% src:` 주석이 가리키는 원본(csv/json/tex/md/py)에서 값을 읽어,
그 주석이 달린 tex 블록의 모든 수치를 대조한다.

분류
  MATCHED     : 표기 자릿수 기준 반올림 후 원본에 같은 값이 존재
  MISMATCH    : 원본 파일은 찾았으나 그 안에 해당 값이 없음
  UNRESOLVED  : 주석이 가리키는 원본 파일을 못 찾음 / 경로 토큰 파싱 불가
  UNANNOTATED : `% src:` 주석이 붙지 않은 위치에 등장하는 수치

사용법
  .venv/bin/python3 scripts/audit_numbers.py \
      paper/chapters/ch3_pmc.tex \
      paper/chapters/ch4_sharp.tex \
      paper/chapters/appendix_b_tables.tex \
      -o AUDIT_REPORT.md

  # 나중에 ch1/ch2/ch5/ch6 이 안정되면 인자에 추가해서 재실행하면 된다.

이 스크립트는 어떤 파일도 수정하지 않는다(-o 로 지정한 보고서만 쓴다).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from dataclasses import dataclass, field
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]  # 이 저장소의 루트

# ---------------------------------------------------------------- 원본 루트
def _require_env(name: str) -> Path:
    value = os.environ.get(name)
    if not value or not Path(value).is_dir():
        sys.exit(f"{name} 가 설정되지 않았거나 디렉터리가 아니다. 공개 저장소를 clone 한 뒤 "
                 f"{name}=<clone 경로> 로 지정하라 (README 참조).")
    return Path(value)


CIKM = _require_env("PMC_ROOT")
SHARP = _require_env("SHARP_ROOT")
GRAF = SHARP / "graf"

ALL_ROOTS = [CIKM, CIKM / "paper", SHARP, SHARP / "paper", GRAF, GRAF / "results",
             REPO]

# 장별 우선 탐색 루트(모호한 `results/...` 를 올바른 프로젝트로 보내기 위함)
CHAPTER_ROOTS = {
    "ch3_pmc.tex": [CIKM, CIKM / "paper", REPO],
    "ch4_sharp.tex": [SHARP, SHARP / "paper", GRAF, GRAF / "results", REPO],
    "appendix_b_tables.tex": [SHARP, SHARP / "paper", GRAF, REPO],
    "appendix_a_repro.tex": [SHARP, CIKM, REPO],
}

FLOAT_ENVS = ("table", "table*", "figure", "figure*", "equation", "align", "algorithm",
              "tabular", "tabular*", "itemize", "enumerate")

SRC_EXT = ("csv", "json", "tex", "md", "py", "log", "txt", "tsv", "jsonl", "bib")

# ---------------------------------------------------------------- 유틸


def rhu(x: float, dp: int) -> float:
    """round-half-up (논문 표기 관례)."""
    q = Decimal(10) ** -dp
    return float(Decimal(repr(float(x))).quantize(q, rounding=ROUND_HALF_UP))


# tex 본문용: 뒤에 문자가 붙은 토큰(407M, 3B)은 이름일 확률이 높아 제외한다.
NUM_RE = re.compile(r"(?<![\w.])([-+]?)(\d{1,3}(?:,\d{3})+|\d*\.\d+|\d+)(?![\w])")
# 원본 파일용: 값 풀을 넓게 잡는다(407M vectors 의 407 도 잡히도록).
SRC_NUM_RE = re.compile(r"(?<![\d.])([-+]?)(\d{1,3}(?:,\d{3})+|\d*\.\d+|\d+)")
# 주석 시작 `%` (LaTeX 이스케이프 `\%` 는 본문 문자이므로 제외)
COMMENT_RE = re.compile(r"(?<!\\)%")

# `% src:` 가 원본 경로 대신 "새 수치를 도입하지 않는다" / "같은 문서"로 의도적으로
# 후방 참조만 남기는 경우 — 이런 블록은 경로 미해결이 아니라 설계된 회수 인용이므로
# UNRESOLVED 로 잡지 않고 건너뛴다.
SKIP_COMMENT_RE = re.compile(r"새\s*수치\s*(?:를\s*도입하지\s*않는다|없음)|같은\s*문서")


def parse_num(sign: str, body: str):
    body = body.replace(",", "")
    try:
        v = float(body)
    except ValueError:
        return None, 0
    if sign == "-":
        v = -v
    dp = len(body.split(".")[1]) if "." in body else 0
    return v, dp


# ---------------------------------------------------------------- tex 정제
def strip_tex_noise(line: str) -> str:
    """수치가 '데이터'가 아닌 위치(참조/라벨/치수/절번호/연도)를 지운다."""
    s = line
    s = s.replace("{,}", ",")            # 2{,}000 -> 2,000
    s = re.sub(r"\\includegraphics\[[^\]]*\]\{[^}]*\}", " ", s)
    s = re.sub(r"\\(label|ref|eqref|cref|autoref|cite[a-z]*|input|include|url|"
               r"bibliography|floatname|newcommand|renewcommand)\s*\{[^}]*\}", " ", s)
    s = re.sub(r"\\begin\{[^}]*\}|\\end\{[^}]*\}", " ", s)
    s = re.sub(r"@\{[^}]*\}", " ", s)                       # 열 스펙
    s = re.sub(r"\\(cmidrule|cline)\s*(\([^)]*\))?\s*\{[^}]*\}", " ", s)
    s = re.sub(r"\\(multicolumn|multirow)\s*\{[^}]*\}\s*\{[^}]*\}", " ", s)
    s = re.sub(r"@\s*\{?\d+\}?", " ", s)                    # R@10, mAP@100, J@100 (지표 이름)
    s = re.sub(r"\btop-?\s*\$?k?\$?-?\s*\d+", " ", s, flags=re.I)   # top-100
    s = re.sub(r"-{2,}", " ", s)                            # LaTeX en/em dash = 범위 구분자
    s = re.sub(r"\\\\\s*\[[^\]]*\]", " ", s)                # \\[2pt]
    s = re.sub(r"\[[hHtTbBpP!]+\]", " ", s)                 # [htbp]
    s = re.sub(r"width\s*=\s*[\d.]+\s*\\?\w*", " ", s)
    s = re.sub(r"[\d.]+\s*\\(linewidth|textwidth|columnwidth|baselineskip)", " ", s)
    s = re.sub(r"[-+]?[\d.]+\s*(pt|em|ex|cm|mm|in|bp|sp)\b", " ", s)
    # 한국어 절·장·표·그림 번호
    s = re.sub(r"\d+(?:\.\d+)*\s*(절|장|항)\b", " ", s)
    s = re.sub(r"(제)?\s*\d+(?:\.\d+)*\s*(절|장)", " ", s)
    s = re.sub(r"(표|그림|식|알고리즘|부록)\s*~?\s*\d+(\.\d+)*", " ", s)
    # 절 번호가 절/장/항 없이 등장하는 표 셀(예: "3.6.3 일반화 대상", "5.4 향후 연구") —
    # 2~3단계 절 번호 뒤에 (선택적 한 단어) + 참조성 한국어 명사가 오면 절 번호로 간주한다.
    s = re.sub(r"\b\d+(?:\.\d+){1,2}\s*(?:[가-힣]+\s+)?(?:대상|후속|참조|이하|연구)\b", " ", s)
    s = re.sub(r"\b(19|20)\d{2}\s*년", " ", s)              # 연도
    s = re.sub(r"\b(19|20)\d{2}-\d{2}(?:-\d{2})?\b", " ", s)  # 날짜 토큰(YYYY-MM[-DD])
    s = re.sub(r"\b\d{1,3}\\%\s*CI\b", " ", s)              # 신뢰수준 리터럴(예: "95\% CI"의 95)
    s = drop_identifier_tokens(s)
    return s


_TOKEN_SPLIT = re.compile(r"([\s&${}()\[\],;:~\\|]+)")
_LETTER_DIGIT = re.compile(r"[A-Za-z][-/]?\d|\d[-/]?[A-Za-z]")


def drop_identifier_tokens(s: str) -> str:
    """`Llama-3.2-3B`, `Qwen3.5-0.8B`, `ViT-B/32`, `LAION-400M` 처럼 영문자와 숫자가
    붙어 있는 식별자 토큰은 데이터가 아니라 이름이므로 통째로 제거한다."""
    parts = _TOKEN_SPLIT.split(s)
    out = []
    for i, tok in enumerate(parts):
        if i % 2 == 0 and tok and _LETTER_DIGIT.search(tok):
            out.append(" " * len(tok))
        else:
            out.append(tok)
    return "".join(out)


# 연도로 보이는 정수(1900~2100)는 기본 제외
def is_yearish(v: float, dp: int) -> bool:
    return dp == 0 and 1900 <= v <= 2100 and float(v).is_integer()


def extract_tex_numbers(lines, start_idx):
    """(value, dp, is_pct, lineno, snippet) 목록."""
    out = []
    for off, raw in enumerate(lines):
        lineno = start_idx + off + 1
        if raw.lstrip().startswith("%"):
            continue
        m0 = COMMENT_RE.search(raw)
        code = raw[:m0.start()] if m0 else raw
        if not code.strip():
            continue
        s = strip_tex_noise(code)
        for m in NUM_RE.finditer(s):
            v, dp = parse_num(m.group(1), m.group(2))
            if v is None or is_yearish(v, dp):
                continue
            tail = s[m.end():m.end() + 3]
            is_pct = tail.lstrip().startswith("\\%") or tail.lstrip().startswith("%")
            snip = code.strip()
            out.append((v, dp, is_pct, lineno, snip[:110]))
    return out


# ---------------------------------------------------------------- 원본 로더
def load_source_values(path: Path):
    """(value, context) 목록."""
    vals = []
    suf = path.suffix.lower()
    try:
        if suf == ".csv" or suf == ".tsv":
            delim = "\t" if suf == ".tsv" else ","
            with path.open(newline="", encoding="utf-8", errors="replace") as f:
                rows = list(csv.reader(f, delimiter=delim))
            header = rows[0] if rows else []
            for h in header:  # top10pct, map@100 처럼 '정의값'이 열 이름에 든 경우
                for tok in re.findall(r"\d+(?:\.\d+)?", h):
                    vals.append((float(tok), f"열이름 '{h}'"))
            for ri, row in enumerate(rows[1:], start=2):
                for ci, cell in enumerate(row):
                    c = cell.strip().rstrip("%").replace(",", "")
                    try:
                        v = float(c)
                    except ValueError:
                        continue
                    col = header[ci] if ci < len(header) else f"col{ci}"
                    vals.append((v, f"row{ri}:{col}"))
        elif suf in (".json", ".jsonl"):
            texts = [path.read_text(encoding="utf-8", errors="replace")]
            if suf == ".jsonl":
                texts = texts[0].splitlines()[:2000]
            for ti, t in enumerate(texts):
                t = t.strip()
                if not t:
                    continue
                try:
                    obj = json.loads(t)
                except json.JSONDecodeError:
                    continue
                _walk_json(obj, "" if suf == ".json" else f"[{ti}]", vals)
        else:  # 텍스트류: tex / md / py / log / txt / bib
            for i, ln in enumerate(path.read_text(encoding="utf-8", errors="replace")
                                   .splitlines(), start=1):
                s = ln.replace("{,}", ",")
                for m in SRC_NUM_RE.finditer(s):
                    v, _dp = parse_num(m.group(1), m.group(2))
                    if v is None:
                        continue
                    vals.append((v, f"L{i}"))
    except Exception as e:  # noqa: BLE001 - 감사기는 어떤 파일에도 죽지 않는다
        return [], f"읽기 실패: {e}"
    return vals, ""


def _walk_json(obj, prefix, out, depth=0):
    if depth > 12 or len(out) > 400000:
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            _walk_json(v, f"{prefix}.{k}" if prefix else str(k), out, depth + 1)
    elif isinstance(obj, list):
        for i, v in enumerate(obj[:2000]):
            _walk_json(v, f"{prefix}[{i}]", out, depth + 1)
    elif isinstance(obj, bool):
        return
    elif isinstance(obj, (int, float)):
        out.append((float(obj), prefix or "<root>"))
    elif isinstance(obj, str):
        for m in NUM_RE.finditer(obj):
            v, _dp = parse_num(m.group(1), m.group(2))
            if v is not None:
                out.append((v, prefix or "<root>"))


# ---------------------------------------------------------------- 경로 해석
PATH_TOKEN_RE = re.compile(
    r"(?:[\w{}*.\-]+/)*[\w{}*.\-]+\.(?:" + "|".join(SRC_EXT) + r")\b")


def resolve_paths(comment_text: str, roots):
    """주석 문자열에서 원본 경로 후보를 뽑아 실재 파일 목록으로 만든다."""
    found, unresolved = [], []
    for tok in dict.fromkeys(PATH_TOKEN_RE.findall(comment_text)):
        if "{" in tok and "," in tok:      # sections/{a,b}.tex 형태 -> 헤더 주석, 건너뜀
            unresolved.append(tok)
            continue
        glob_tok = re.sub(r"\*{2,}", "*", re.sub(r"\{[^}]*\}", "*", tok))
        hits = []
        for root in list(roots) + [r for r in ALL_ROOTS if r not in roots]:
            if "*" in glob_tok:
                hits = sorted(root.glob(glob_tok))
            else:
                p = root / glob_tok
                hits = [p] if p.is_file() else []
            if hits:
                break
        if hits:
            found.extend(hits[:64])
        else:
            unresolved.append(tok)
    return found, unresolved


# ---------------------------------------------------------------- 블록 추출
@dataclass
class Group:
    comment_lines: list          # (lineno, text)
    block_lines: list            # (lineno, text)
    kind: str = "prev"


def find_matching_begin(lines, end_idx, env):
    depth = 0
    for i in range(end_idx, -1, -1):
        if re.search(rf"\\end\{{{re.escape(env)}\}}", lines[i]):
            depth += 1
        if re.search(rf"\\begin\{{{re.escape(env)}\}}", lines[i]):
            depth -= 1
            if depth == 0:
                return i
    return max(0, end_idx - 40)


def parse_groups(lines):
    groups = []
    covered = set()
    i = 0
    n = len(lines)
    while i < n:
        st = lines[i].lstrip()
        if st.startswith("% src:"):
            c_start = i
            j = i
            while j < n:
                s = lines[j].lstrip()
                if j == i or s.startswith("% src:"):
                    j += 1
                    continue
                # 들여쓴 continuation 주석(%   ...) 은 같은 그룹
                if s.startswith("%") and re.match(r"%\s{2,}\S", lines[j].strip()):
                    j += 1
                    continue
                break
            c_end = j - 1
            # 블록: 위쪽으로 스캔
            k = c_start - 1
            block = []
            while k >= 0:
                cur = lines[k]
                if not cur.strip():
                    break
                if cur.lstrip().startswith("%"):
                    break
                m = re.search(r"\\end\{([\w*]+)\}", cur)
                if m and m.group(1) in FLOAT_ENVS and not block:
                    b = find_matching_begin(lines, k, m.group(1))
                    block = [(x + 1, lines[x]) for x in range(b, k + 1)]
                    k = b - 1
                    break
                block.insert(0, (k + 1, cur))
                k -= 1
            kind = "prev"
            if not block:  # 위가 비었으면 아래 블록을 본다
                k = c_end + 1
                while k < n and lines[k].strip() and not lines[k].lstrip().startswith("%"):
                    block.append((k + 1, lines[k]))
                    k += 1
                kind = "next"
            groups.append(Group([(x + 1, lines[x]) for x in range(c_start, c_end + 1)],
                                block, kind))
            for ln, _ in block:
                covered.add(ln)
            for x in range(c_start, c_end + 1):
                covered.add(x + 1)
            i = c_end + 1
        else:
            i += 1
    return groups, covered


# ---------------------------------------------------------------- 대조
SCALES = [(1.0, ""), (0.01, " (×1/100)"), (100.0, " (×100)")]


def match_value(v, dp, is_pct, src_vals):
    order = SCALES if not is_pct else [(0.01, " (원본=비율)"), (1.0, ""), (100.0, " (×100)")]
    for scale, note in order:
        target = v * scale
        for sv, ctx in src_vals:
            if abs(sv) > 1e12:
                continue
            try:
                if abs(rhu(sv, dp if scale == 1.0 else dp + (2 if scale == 0.01 else 0))
                       - rhu(target, dp + (2 if scale == 0.01 else 0))) < 1e-12:
                    return True, sv, ctx, note
            except Exception:  # noqa: BLE001
                continue
    return False, None, None, ""


@dataclass
class Result:
    matched: list = field(default_factory=list)
    mismatch: list = field(default_factory=list)
    unresolved: list = field(default_factory=list)
    unannotated: list = field(default_factory=list)


def audit_file(tex_path: Path) -> Result:
    lines = tex_path.read_text(encoding="utf-8").splitlines()
    roots = CHAPTER_ROOTS.get(tex_path.name, ALL_ROOTS)
    groups, covered = parse_groups(lines)
    res = Result()
    cache = {}
    prev_paths = []

    # 1) 그룹별 경로 해석 (파일 순서대로 — "같은 파일" 상속을 위해)
    resolved = []
    for g in groups:
        ctext = "\n".join(t for _, t in g.comment_lines)
        paths, bad = resolve_paths(ctext, roots)
        inherited = False
        if not paths and re.search(r"같은\s*(파일|JSON|아카이브|CSV)", ctext) and prev_paths:
            paths, inherited = list(prev_paths), True
        if paths:
            prev_paths = paths
        resolved.append({"g": g, "ctext": ctext, "cline": g.comment_lines[0][0],
                         "paths": paths, "bad": bad, "inherited": inherited})

    # 2) 블록이 겹치는 그룹은 하나로 합친다 (표 하나에 % src: 주석이 여러 개 달린 경우:
    #    셀 값은 그 주석들 중 어느 원본에서 와도 정당하다)
    clusters = []
    for item in resolved:
        blk = {ln for ln, _ in item["g"].block_lines}
        hit = None
        for c in clusters:
            if c["lines"] & blk:
                hit = c
                break
        if hit is None:
            clusters.append({"lines": set(blk), "items": [item],
                             "block": list(item["g"].block_lines)})
        else:
            known = {ln for ln, _ in hit["block"]}
            hit["block"] += [(ln, t) for ln, t in item["g"].block_lines if ln not in known]
            hit["lines"] |= blk
            hit["items"].append(item)

    for c in clusters:
        paths, bad, ctexts, clines = [], [], [], []
        inherited = False
        for it in c["items"]:
            for p in it["paths"]:
                if p not in paths:
                    paths.append(p)
            bad += it["bad"]
            ctexts.append(it["ctext"])
            clines.append(it["cline"])
            inherited |= it["inherited"]
        ctext = "\n".join(ctexts)
        cline = clines[0]

        nums = []
        for ln, raw in sorted(c["block"]):
            nums += extract_tex_numbers([raw], ln - 1)
        if not nums:
            continue

        if not paths:
            if SKIP_COMMENT_RE.search(ctext):
                continue
            for v, dp, _p, ln, snip in nums:
                res.unresolved.append((ln, v, ctext.strip().replace("\n", " ⏎ ")[:150],
                                       "; ".join(bad) or "경로 토큰 없음", snip))
            continue

        src_vals, errs = [], []
        for p in paths:
            key = str(p)
            if key not in cache:
                cache[key] = load_source_values(p)
            vv, err = cache[key]
            if err:
                errs.append(f"{p}: {err}")
            src_vals += [(x, f"{p.name}:{c}") for x, c in vv]
        if not src_vals:
            for v, dp, _p, ln, snip in nums:
                res.unresolved.append((ln, v, ctext.strip().replace("\n", " ⏎ ")[:150],
                                       "; ".join(errs) or "원본에 수치 없음", snip))
            continue

        srcdesc = ", ".join(str(p.relative_to(REPO)) if REPO in p.parents else str(p)
                            for p in paths[:3])
        if inherited:
            srcdesc += " (상속)"
        for v, dp, is_pct, ln, snip in nums:
            ok, sv, sctx, note = match_value(v, dp, is_pct, src_vals)
            row = (ln, v, dp, srcdesc, sv, sctx, note, snip, cline)
            (res.matched if ok else res.mismatch).append(row)

    # UNANNOTATED
    for i, raw in enumerate(lines, start=1):
        if i in covered or raw.lstrip().startswith("%") or not raw.strip():
            continue
        for v, dp, _pct, ln, snip in extract_tex_numbers([raw], i - 1):
            res.unannotated.append((ln, v, snip))
    return res


# ---------------------------------------------------------------- 보고서
def fmt(v):
    return f"{v:g}"


def write_report(results, out_path: Path, targets):
    L = []
    L.append("# 학위논문 수치 전수 감사 보고서\n")
    L.append("생성: `scripts/audit_numbers.py` (read-only 감사 — 어떤 tex도 수정하지 않음)\n")
    L.append("## 방법\n")
    L.append("각 `% src:` 주석에 대해 (1) 주석이 달린 tex 블록(바로 위 문단 또는 float 전체)의 "
             "모든 수치를 뽑고, (2) 주석이 가리키는 원본 파일(csv/json/tex/md/py)의 모든 수치를 "
             "펼친 뒤, (3) **본문 표기 자릿수 기준 round-half-up** 으로 값이 존재하는지 대조한다. "
             "백분율 표기는 원본의 비율(0–1) 표현과 교차 대조하며, 배율이 적용된 경우 비고에 표시한다.\n")
    L.append("- **MATCHED** — 표기 자릿수로 반올림했을 때 원본에 같은 값이 존재\n"
             "- **MISMATCH** — 원본 파일은 찾았으나 그 안에 해당 값이 없음 "
             "(오기 가능성 / 주석이 값이 아닌 서술을 가리킬 가능성 둘 다 포함 → 사람 판정 필요)\n"
             "- **UNRESOLVED** — 주석이 가리키는 원본 파일을 찾지 못함\n"
             "- **UNANNOTATED** — `% src:` 주석이 없는 위치의 수치 (연도·절/장·표/그림 번호·"
             "LaTeX 치수는 자동 제외)\n")
    L.append("\n> ⚠️ MISMATCH는 **오류 후보**이지 확정 오류가 아니다. 주석이 방법 서술 문장(수치가 "
             "없는 문단)을 가리키거나, 본문에서 계산·재서술한 값(차이·비율)일 때도 여기에 잡힌다.\n")

    L.append("\n## 집계\n")
    L.append("| 파일 | MATCHED | MISMATCH | UNRESOLVED | UNANNOTATED |")
    L.append("|---|---:|---:|---:|---:|")
    tot = [0, 0, 0, 0]
    for name, r in results:
        L.append(f"| `{name}` | {len(r.matched)} | {len(r.mismatch)} | "
                 f"{len(r.unresolved)} | {len(r.unannotated)} |")
        tot[0] += len(r.matched); tot[1] += len(r.mismatch)
        tot[2] += len(r.unresolved); tot[3] += len(r.unannotated)
    L.append(f"| **합계** | **{tot[0]}** | **{tot[1]}** | **{tot[2]}** | **{tot[3]}** |")

    for name, r in results:
        L.append(f"\n---\n\n# `{name}`\n")
        L.append(f"\n## MISMATCH ({len(r.mismatch)}건)\n")
        if not r.mismatch:
            L.append("없음.\n")
        else:
            L.append("| tex L | 본문 값 | 원본(주석이 지시) | 문맥 |")
            L.append("|---:|---:|---|---|")
            for ln, v, dp, srcdesc, sv, sctx, note, snip, cline in r.mismatch:
                sn = snip.replace("|", "\\|")
                L.append(f"| {ln} | `{fmt(v)}` | `{srcdesc}` (src 주석 L{cline}) | `{sn}` |")

        L.append(f"\n## UNRESOLVED ({len(r.unresolved)}건)\n")
        if not r.unresolved:
            L.append("없음.\n")
        else:
            L.append("| tex L | 값 | 사유 | src 주석 |")
            L.append("|---:|---:|---|---|")
            for ln, v, ctext, why, snip in r.unresolved:
                L.append(f"| {ln} | `{fmt(v)}` | {why} | `{ctext.replace('|', chr(92)+'|')}` |")

        L.append(f"\n## MATCHED ({len(r.matched)}건, 접기)\n")
        L.append("<details><summary>펼치기</summary>\n")
        L.append("| tex L | 본문 값 | 원본 값 | 원본 위치 | 비고 |")
        L.append("|---:|---:|---:|---|---|")
        for ln, v, dp, srcdesc, sv, sctx, note, snip, cline in r.matched:
            L.append(f"| {ln} | `{fmt(v)}` | `{fmt(sv)}` | `{sctx}` | {note} |")
        L.append("\n</details>\n")

        L.append(f"\n## UNANNOTATED ({len(r.unannotated)}건)\n")
        if not r.unannotated:
            L.append("없음.\n")
        else:
            L.append("| tex L | 값 | 문맥 |")
            L.append("|---:|---:|---|")
            for ln, v, snip in r.unannotated:
                L.append(f"| {ln} | `{fmt(v)}` | `{snip.replace('|', chr(92)+'|')}` |")

    L.append("\n---\n\n## 재실행\n")
    L.append("```bash\ncd <이 저장소 루트>\n"
             ".venv/bin/python3 scripts/audit_numbers.py \\\n    "
             + " \\\n    ".join(targets) + " \\\n    -o AUDIT_REPORT.md\n```\n")
    out_path.write_text("\n".join(L), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tex", nargs="+")
    ap.add_argument("-o", "--out", default=str(REPO / "AUDIT_REPORT.md"))
    ap.add_argument("--strict", action="store_true",
                    help="MISMATCH > 0 이면 exit 1")
    a = ap.parse_args()
    results, targets = [], []
    total_mismatch = 0
    for t in a.tex:
        p = Path(t)
        if not p.is_absolute():
            p = (REPO / t) if (REPO / t).exists() else p.resolve()
        if not p.is_file():
            print(f"skip (없음): {t}", file=sys.stderr)
            continue
        targets.append(str(p.relative_to(REPO)) if REPO in p.parents else str(p))
        r = audit_file(p)
        results.append((p.name, r))
        total_mismatch += len(r.mismatch)
        print(f"{p.name}: MATCHED={len(r.matched)} MISMATCH={len(r.mismatch)} "
              f"UNRESOLVED={len(r.unresolved)} UNANNOTATED={len(r.unannotated)}")
    write_report(results, Path(a.out), targets)
    print(f"보고서: {a.out}")
    if a.strict and total_mismatch > 0:
        print(f"\n# AUDIT-MISMATCH ({total_mismatch}건)")
        sys.exit(1)


if __name__ == "__main__":
    main()
