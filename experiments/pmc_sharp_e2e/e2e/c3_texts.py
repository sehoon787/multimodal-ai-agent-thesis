"""SHARP side of control C3 (PREREG_CL.md sec. 7, DEVIATIONS_CL.md CL-D3): the distinct executed
agent-A turn-1 queries of the given arms, written as JSONL {"text": ...}. Runs in its own process
(it loads SHARP's `src`); `python -m e2e.retrieval c3` calls it.

    python -m e2e.c3_texts --arms qwen35_08b llama3b qwen35_9b --out FILE
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from e2e import score_inputs


def agent_a_texts(arms: Sequence[str]) -> list[str]:
    """Executed config-A queries over the R items of every arm, distinct, first-seen order."""
    manifests = score_inputs.load_manifests()
    texts: dict[str, None] = {}
    for arm in arms:
        data = score_inputs.load_arm(arm, manifests)
        for call in score_inputs.r_calls(data, manifests.r)["A"]:
            if call.executed:
                texts[call.query] = None
    return list(texts)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m e2e.c3_texts")
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    texts = agent_a_texts(args.arms)
    args.out.write_text("".join(json.dumps({"text": t}) + "\n" for t in texts), encoding="utf-8")
    print(f"{len(texts)} distinct agent-A texts -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
