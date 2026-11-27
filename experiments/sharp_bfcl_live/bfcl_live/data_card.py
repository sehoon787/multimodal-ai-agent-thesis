"""Data card for BFCL live categories. Reads only files under DATA (v3, v4, LICENSE, provenance, HF api dump)."""
import json, re, statistics, sys
from collections import Counter
from pathlib import Path

DATA = Path("/Volumes/Barracuda/sharp_bfcl_live/data")
OUT = Path(__file__).resolve().parents[1] / "results" / "data_card.md"
CATS = ["simple", "multiple", "parallel", "parallel_multiple", "irrelevance", "relevance"]
CODE_PATTERNS = {
    "backtick": re.compile(r"`"),
    "brace": re.compile(r"[{}]"),
    "url": re.compile(r"https?://|www\."),
    "json_kv": re.compile(r'"[^"\n]+"\s*:'),
}
try:
    from langdetect import DetectorFactory, detect
    DetectorFactory.seed = 0
    HAVE_LD = True
except ImportError:
    HAVE_LD = False


def load(p):
    if not p.exists():
        return None
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def final_user(item):
    for turn in reversed(item["question"]):
        for m in reversed(turn):
            if m["role"] == "user":
                return m["content"]
    return ""


def msgs(item):
    return [m for turn in item["question"] for m in turn]


def has_prior_assistant(item):
    ms = msgs(item)
    last_user = max(i for i, m in enumerate(ms) if m["role"] == "user")
    return any(m["role"] == "assistant" for m in ms[:last_user])


def ascii_ok(t):
    letters = [c for c in t if c.isalpha()]
    return bool(letters) and sum(c.isascii() for c in letters) / len(letters) >= 0.95


def ld_lang(t):
    if not HAVE_LD:
        return "unconfirmed"
    try:
        return detect(t)
    except Exception:
        return "err"


def code_hits(t):
    return [k for k, r in CODE_PATTERNS.items() if r.search(t)]


def dist(xs):
    xs = sorted(xs)
    if not xs:
        return "n/a"
    p95 = xs[min(len(xs) - 1, int(round(0.95 * (len(xs) - 1))))]
    return f"min {xs[0]} / median {statistics.median(xs)} / p95 {p95} / max {xs[-1]}"


def counter_str(c):
    return ", ".join(f"{k}: {v}" for k, v in sorted(c.items(), key=lambda kv: str(kv[0])))


def vtypes(v, acc):
    acc[type(v).__name__] += 1
    if isinstance(v, list):
        for x in v:
            vtypes(x, acc)
    elif isinstance(v, dict):
        for x in v.values():
            vtypes(x, acc)


def analyse(cat, items, ans):
    ansd = {a["id"]: a for a in ans} if ans else {}
    r = {"n": len(items), "n_answers": len(ans) if ans else None}
    r["structure_item"] = sorted(set(k for it in items for k in it))
    r["structure_msg"] = sorted(set(k for it in items for m in msgs(it) for k in m))
    r["roles"] = Counter(m["role"] for it in items for m in msgs(it))
    r["n_turn_lists"] = Counter(len(it["question"]) for it in items)
    r["n_user_msgs"] = Counter(sum(m["role"] == "user" for m in msgs(it)) for it in items)
    r["has_system"] = sum(any(m["role"] == "system" for m in msgs(it)) for it in items)
    r["prior_assistant"] = sum(has_prior_assistant(it) for it in items)
    fu = [final_user(it) for it in items]
    r["wc"] = dist([len(t.split()) for t in fu])
    r["ascii"] = sum(ascii_ok(t) for t in fu)
    ld = Counter(ld_lang(t) for t in fu)
    r["ld_en"] = ld.get("en", 0)
    r["ld_top"] = ld.most_common(6)
    r["en_both"] = sum(ascii_ok(t) and ld_lang(t) == "en" for t in fu)
    r["code_any"] = sum(bool(code_hits(t)) for t in fu)
    r["code_by"] = Counter(k for t in fu for k in code_hits(t))
    r["n_funcs"] = dist([len(it["function"]) for it in items])
    r["n_funcs_c"] = Counter(len(it["function"]) for it in items)
    if ans:
        ncalls, nargs, types, opt, missing = Counter(), [], Counter(), 0, 0
        for it in items:
            a = ansd.get(it["id"])
            if a is None:
                missing += 1
                continue
            gt = a["ground_truth"]
            ncalls[len(gt)] += 1
            for call in gt:
                for fname, args in call.items():
                    nargs.append(len(args))
                    for vals in args.values():
                        if "" in vals:
                            opt += 1
                        for v in vals:
                            vtypes(v, types)
        r.update(ncalls=ncalls, nargs=dist(nargs), nargs_n=len(nargs), types=types, opt=opt, missing=missing)
    r["filter"] = text_filter(items) if cat in ("simple", "multiple", "irrelevance") else None
    return r


def text_filter(items):
    first, indep, passed, ids, nf = Counter(), Counter(), 0, [], Counter()
    for it in items:
        t = final_user(it)
        wc = len(t.split())
        reasons = []
        if sum(m["role"] == "user" for m in msgs(it)) != 1 or len(it["question"]) != 1 or has_prior_assistant(it):
            reasons.append("not single user msg / prior assistant msg")
        if any(m["role"] == "system" for m in msgs(it)):
            reasons.append("has system msg")
        if not ascii_ok(t):
            reasons.append("non-ASCII (heuristic)")
        elif ld_lang(t) != "en":
            reasons.append("ascii but langdetect != en")
        if wc < 3:
            reasons.append("<3 words")
        if wc > 60:
            reasons.append(">60 words")
        if code_hits(t):
            reasons.append("code-like")
        if not reasons:
            passed += 1
            ids.append(it["id"])
            nf[len(it["function"])] += 1
        else:
            first[reasons[0]] += 1
        for x in reasons:
            indep[x] += 1
    return {"pass": passed, "first": first, "indep": indep, "ids": sorted(ids), "nf": nf}


def shortest(items):
    return min(items, key=lambda x: len(json.dumps(x, ensure_ascii=False)))


def main():
    prov = json.loads((DATA / "PROVENANCE.json").read_text())
    lic = (DATA / "LICENSE").read_text().splitlines()
    lic_name = " ".join(l.strip() for l in lic[:2] if l.strip())
    hf = json.loads((DATA / "hf_bfcl_v3_audio_api.json").read_text())
    hf_files = [s["rfilename"] for s in hf["siblings"]]
    hf_cfg = [c["config_name"] for c in hf.get("cardData", {}).get("configs", [])]
    o = []
    w = o.append
    w("# BFCL live data card\n")
    w("All numbers below are produced by `bfcl_live/data_card.py` from the files listed here.\n")
    w("## Provenance\n")
    w(f"- Repo: {prov['repo']} (subdir `berkeley-function-call-leaderboard`)")
    w(f"- Download date: {prov['downloaded']}")
    for v in ("v3", "v4"):
        p = prov[v]
        w(f"- **{v}** commit `{p['commit']}` ({p['commit_date']}); path prefix `{p['path_prefix']}`; {p['note']}")
    w("- v3 files used for the card: `BFCL_v3_live_{" + ",".join(CATS) + "}.json` under `<prefix>/` and `possible_answer/BFCL_v3_live_{simple,multiple,parallel,parallel_multiple}.json`.")
    w("- The repo's v3 live names no longer exist at HEAD (renamed to `BFCL_v4_live_*` under `bfcl_eval/data/`); v3 files were taken from the last commit that still has the v3 names. Both are stored under `/Volumes/Barracuda/sharp_bfcl_live/data/{v3,v4}/`.")
    w("- `BFCL_v3_live_relevance.json` has no possible_answer file in either version (relevance items have no gold call).")
    w(f"- License (LICENSE at v4 commit, first lines verbatim): \"{lic_name}\"")
    w(f"- Language detection: ASCII heuristic (>=95% of alphabetic chars ASCII) and `langdetect` (seed 0): {'available' if HAVE_LD else 'unconfirmed (not installed)'}.")
    w("- Code-like patterns: backtick, `{`/`}`, URL (`http(s)://`, `www.`), JSON key (`\"k\":`).\n")
    w("## v3 vs v4 live files\n")
    for c in CATS:
        a, b = load(DATA / "v3" / f"BFCL_v3_live_{c}.json"), load(DATA / "v4" / f"BFCL_v4_live_{c}.json")
        same = a == b
        same_q = [(x["id"], x["question"]) for x in a] == [(x["id"], x["question"]) for x in b]
        w(f"- {c}: v3 n={len(a)}, v4 n={len(b)}, identical={same}, ids+questions identical={same_q}")
    w("\n## Overlap with ServiceNow-AI/BFCL_v3_audio\n")
    w(f"- HF API dump (dataset sha `{hf.get('sha')}`) configs: {', '.join(hf_cfg)}")
    w(f"- Files: {', '.join(hf_files)}")
    w(f"- Any config/file with 'live' in its name: {any('live' in x.lower() for x in hf_files + hf_cfg)}")
    w("- Items are not matched by id/text (audio set has no live category and its example counts for irrelevance (240) differ from live_irrelevance); overlap by content is unconfirmed beyond the absence of a live config.\n")
    for c in CATS:
        items = load(DATA / "v3" / f"BFCL_v3_live_{c}.json")
        ans = load(DATA / "v3" / "possible_answer" / f"BFCL_v3_live_{c}.json")
        r = analyse(c, items, ans)
        w(f"## live_{c}\n")
        w(f"- Items: {r['n']}; possible answers: {r['n_answers'] if ans else 'none (file absent)'}")
        w(f"- Item fields: {r['structure_item']}; message fields: {r['structure_msg']}")
        if ans:
            w(f"- Answer fields: {sorted(set(k for a in ans for k in a))}; `ground_truth` = list of calls, each `{{func: {{arg: [accepted values]}}}}` (\"\" in list = arg optional)")
        w(f"- Message roles over all items: {counter_str(r['roles'])}")
        w(f"- Turn lists per item (`len(question)`): {counter_str(r['n_turn_lists'])}")
        w(f"- User messages per item: {counter_str(r['n_user_msgs'])}; items with system msg: {r['has_system']}; items with assistant msg before final user msg: {r['prior_assistant']}")
        w(f"- Final user message language: ASCII-heuristic pass {r['ascii']}/{r['n']}; langdetect en {r['ld_en']}/{r['n']}; both {r['en_both']}/{r['n']}; langdetect top: {r['ld_top']}")
        w(f"- Final user message words: {r['wc']}")
        w(f"- Code-like final user messages: {r['code_any']}/{r['n']} (by pattern, overlapping: {counter_str(r['code_by'])})")
        w(f"- Offered functions per item: {r['n_funcs']} (counts: {counter_str(r['n_funcs_c'])})")
        if ans:
            w(f"- Gold calls per item: {counter_str(r['ncalls'])}; items without answer: {r['missing']}")
            w(f"- Args per gold call (n={r['nargs_n']}): {r['nargs']}")
            w(f"- Value types in possible answers (leaf values and containers): {counter_str(r['types'])}; args with \"\" (optional) option: {r['opt']}")
        if r["filter"]:
            f = r["filter"]
            w(f"- **Text-only filter** (single user turn, no prior assistant or system msg, English = ASCII heuristic AND langdetect en, 3-60 words, no code-like): **pass {f['pass']}/{r['n']}**")
            w(f"  - Offered functions per passing item: {dist(list(f['nf'].elements()))} (counts: {counter_str(f['nf'])})")
            (OUT.parent / f"eligible_{c}.json").write_text(json.dumps(f["ids"], indent=0), encoding="utf-8")
            w(f"  - Eligible ids written to results/eligible_{c}.json ({len(f['ids'])})")
            w(f"  - Excluded, first failing reason: {counter_str(f['first'])}")
            w(f"  - Excluded, independent counts (overlapping): {counter_str(f['indep'])}")
        ex, exa = shortest(items), None
        w("\n### Example (shortest item by JSON length, verbatim)\n")
        w("```json\n" + json.dumps(ex, ensure_ascii=False) + "\n```")
        if ans:
            exa = next(a for a in ans if a["id"] == ex["id"])
            w("```json\n" + json.dumps(exa, ensure_ascii=False) + "\n```")
        w("")
    OUT.write_text("\n".join(o), encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    sys.exit(main())
