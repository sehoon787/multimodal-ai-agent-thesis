"""The final call per item, arm and condition (PREREG_SBL sec. 4), from the outputs of both passes.

  A       condition A's output
  ORACLE  the text oracle's output
  SHARP   bfcl_stage3._effective_b(track, id, gold-free record, A, B, decline_aware, m1_guard):
          B when SHARP's gate escalated and, with the M1 guard on, B passes vab.m1_accept; else A

  python -m bfcl_live.final --arm ARM --pass1-out T2.jsonl --pass2-out T2.jsonl
      -> results/final/final_<arm>.jsonl rows {id, category, condition, output, prompt_hashes}
         plus, on SHARP rows, escalated, b_present and guard_accepts

prompt_hashes are the generations a condition consumed (its calls; tokens are in the T2 rows).
escalated (bfcl_stage3._escalates) and guard_accepts (bfcl_stage3._guard_accepts; None unless the
item escalated, has B and the M1 guard is on) are diagnostics: the output is _effective_b's.
An escalated item without a B output, or a B prompt for an item the gate does not escalate, is
an error: pass 2 must be complete and built from these A outputs.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from . import common as C
from .conditions import ARMS, DEFAULT_NBEST_ROOT, NbestTrack, SharpConfig, frozen_config, nbest_track
from .prompts import PASS1_FILE, PROMPTS_DIR, InputError, cell_hashes, load_items, outputs_for, read_outputs, read_rows
from .records import gold_free, require_gold_free
from .sharp_bridge import FROZEN_CONFIG, bfcl_stage3


def final_call(track: NbestTrack, record: Mapping[str, Any], a_raw: str, b_raw: str | None,
               config: SharpConfig) -> str:
    """SHARP's final output for one item: bfcl_stage3._effective_b on one-item output maps.
    `record` must be gold-free (else records.GoldFieldError); `b_raw` None means no B output."""
    uid = require_gold_free(record)["id"]
    b_out = {} if b_raw is None else {uid: b_raw}
    return bfcl_stage3._effective_b(track, uid, record, {uid: a_raw}, b_out,
                                    decline_aware=config.decline_aware, m1_guard=config.m1_guard)


def item_finals(category: str, record: Mapping[str, Any], outputs: Mapping[str, str | None],
                hashes: Mapping[str, str | None], track: NbestTrack, config: SharpConfig) -> list[dict[str, Any]]:
    """The three rows of one item (gold-free `record`); `outputs`/`hashes` by condition "A", "ORACLE",
    "B" (B may be None)."""
    uid, a_raw, b_raw = require_gold_free(record)["id"], outputs["A"], outputs.get("B")
    escalated = bfcl_stage3._escalates(track, uid, record, a_raw, decline_aware=config.decline_aware)
    if escalated != (b_raw is not None):
        raise InputError(f"{uid}: gate escalates={escalated} but B output present={b_raw is not None}")
    guard = bfcl_stage3._guard_accepts(track, record, b_raw) if (escalated and config.m1_guard) else None
    base = {"id": uid, "category": category}
    sharp_hashes = [hashes["A"]] + ([hashes["B"]] if b_raw is not None else [])
    return [
        {**base, "condition": "A", "output": a_raw, "prompt_hashes": [hashes["A"]]},
        {**base, "condition": "SHARP", "output": final_call(track, record, a_raw, b_raw, config),
         "prompt_hashes": sharp_hashes, "escalated": escalated, "b_present": b_raw is not None,
         "guard_accepts": guard},
        {**base, "condition": "ORACLE", "output": outputs["ORACLE"], "prompt_hashes": [hashes["ORACLE"]]},
    ]


def build_final(arm: str, results: Path, nbest_root: Path, pass1_prompts: Path, pass1_out: Path,
                pass2_prompts: Path, pass2_out: Path, config_path: Path = FROZEN_CONFIG) -> list[dict[str, Any]]:
    items = load_items(results)
    hashes1 = cell_hashes(read_rows(pass1_prompts))
    outputs1 = read_outputs(pass1_out, arm)
    a_out, oracle_out = (outputs_for(items, hashes1, outputs1, cond) for cond in ("A", "ORACLE"))
    hashes2 = cell_hashes(read_rows(pass2_prompts))
    outputs2 = read_outputs(pass2_out, arm)
    known = {record["id"] for _, record in items}
    stray = sorted(uid for uid, _ in hashes2 if uid not in known)
    if stray:
        raise InputError(f"{pass2_prompts}: B prompts for items outside the manifests, e.g. {stray[:3]}")
    configs = {c: frozen_config(c, arm, config_path) for c in C.CATEGORIES}
    rows: list[dict[str, Any]] = []
    for category, record in items:
        uid = record["id"]
        b_hash = hashes2.get((uid, "B"))
        if b_hash is not None and b_hash not in outputs2:
            raise InputError(f"{uid}: B prompt {b_hash} has no output in {pass2_out}")
        outputs = {"A": a_out[uid], "ORACLE": oracle_out[uid], "B": outputs2.get(b_hash) if b_hash else None}
        hashes = {"A": hashes1[(uid, "A")], "ORACLE": hashes1[(uid, "ORACLE")], "B": b_hash}
        rows += item_finals(category, gold_free(record), outputs, hashes, nbest_track(category, nbest_root),
                            configs[category])
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m bfcl_live.final", description=__doc__.splitlines()[0])
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--pass1-out", type=Path, required=True, help="T2.jsonl of the arm's pass-1 run")
    parser.add_argument("--pass2-out", type=Path, required=True, help="T2.jsonl of the arm's pass-2 run")
    parser.add_argument("--pass1-prompts", type=Path, default=PROMPTS_DIR / "pass1" / PASS1_FILE)
    parser.add_argument("--pass2-prompts", type=Path, default=None, help="default: prompts/pass2/prompts_<arm>.jsonl")
    parser.add_argument("--results-dir", type=Path, default=C.RESULTS)
    parser.add_argument("--nbest-root", type=Path, default=DEFAULT_NBEST_ROOT)
    parser.add_argument("--frozen-config", type=Path, default=FROZEN_CONFIG)
    parser.add_argument("--out", type=Path, default=None, help="default: results/final/final_<arm>.jsonl")
    args = parser.parse_args(argv)
    pass2_prompts = args.pass2_prompts or PROMPTS_DIR / "pass2" / f"prompts_{args.arm}.jsonl"
    out = args.out or C.RESULTS / "final" / f"final_{args.arm}.jsonl"
    try:
        rows = build_final(args.arm, args.results_dir, args.nbest_root, args.pass1_prompts, args.pass1_out,
                           pass2_prompts, args.pass2_out, args.frozen_config)
    except (InputError, OSError) as error:
        print(f"[final] FAIL {error}", file=sys.stderr)
        return 2
    C.write_jsonl(out, rows)
    sharp = [r for r in rows if r["condition"] == "SHARP"]
    print(f"[final] {args.arm}: {len(sharp)} items, {sum(r['escalated'] for r in sharp)} escalated, "
          f"{sum(r['guard_accepts'] is False for r in sharp)} guard rejections -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
