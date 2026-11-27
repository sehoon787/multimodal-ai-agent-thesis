"""The SHARP condition of PREREG_SBL sec. 4: backbones, the frozen per-category configuration
(sharp_slu/docs/DEV_FROZEN_CONFIG.json) and where SHARP's functions find an item's N-best file."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from . import common as C
from .sharp_bridge import FROZEN_CONFIG

ARMS = ("qwen35_08b", "llama3b", "qwen35_9b")
#: live_multiple applies the configuration selected on bfcl_simple (PREREG sec. 4).
TASK_BY_CATEGORY = {"simple": "bfcl_simple", "multiple": "bfcl_simple", "irrelevance": "bfcl_irrelevance"}
KNOBS = ("decline_aware", "decline_option", "m1_guard")  # a knob absent from the file is off
#: Categories whose B prompt shows SHARP's bare signature of the single offered function
#: (records.offered_call_record), the format of SHARP's own BFCL simple runs; every other prompt
#: shows the full functions list of the gold-free record (DEVIATIONS_SBL.md).
BARE_SIGNATURE_CATEGORIES = ("simple",)
DEFAULT_NBEST_ROOT = C.DATA_ROOT / "nbest"  # bfcl_live.asr writes <root>/<category>/<id>.json


@dataclass(frozen=True)
class SharpConfig:
    task: str
    decline_aware: bool = False
    decline_option: bool = False
    m1_guard: bool = False


def frozen_config(category: str, arm: str, path: Path = FROZEN_CONFIG) -> SharpConfig:
    """SHARP's frozen configuration of `arm` for the task `category` maps to."""
    task = TASK_BY_CATEGORY[category]
    config = json.loads(Path(path).read_text(encoding="utf-8"))["frozen"][task][arm]["config"]
    unknown = sorted(set(config) - set(KNOBS))
    not_bool = sorted(k for k, v in config.items() if not isinstance(v, bool))
    if unknown or not_bool:
        raise ValueError(f"{path} {task}/{arm}: unknown knobs {unknown}, non-boolean {not_bool}")
    return SharpConfig(task, **config)


@dataclass(frozen=True)
class NbestTrack:
    """The part of SHARP's BfclTrack that bfcl_stage3 and dump_a_prompts read: an item's N-best
    file is <nbest_dir>/<id>.json, and the category is single-call (no E07 multi-call path)."""

    nbest_dir: Path
    is_multicall: bool = False

    def nbest_cache_path(self, utt_id: str) -> Path:
        return Path(self.nbest_dir) / f"{C.safe_id(utt_id)}.json"


def nbest_track(category: str, nbest_root: Path = DEFAULT_NBEST_ROOT) -> NbestTrack:
    return NbestTrack(Path(nbest_root) / category)
