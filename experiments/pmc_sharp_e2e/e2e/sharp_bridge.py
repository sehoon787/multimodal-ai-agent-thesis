"""SHARP bridge: the thesis code this experiment reuses, loaded by import from `config.SHARP_ROOT`.

Nothing is copied or edited. Re-exports:
  vab, vab_official            src.experiments.vab / src.experiments.vab_official (BFCL prompt,
                               parse_tool_call, gate, escalation prompt, norm, bfcl_emits_call)
  load_whisper                 scripts/pipeline/stage0_extract.py::_load_whisper
  ensure_whisper_beam_capture  scripts/pipeline/stage0_extract.py::_ensure_whisper_beam_capture
  whisper_nbest_candidates     scripts/pipeline/stage0_extract.py::_whisper_nbest_candidates
  generate                     scripts/pipeline/vab_colab_batch.py::generate
  stage0_extract, vab_colab_batch   the two script modules themselves (MODELS, THINKING_OFF, ...)
  bfcl_stage3                  scripts/pipeline/bfcl_stage3.py (the thesis A-vs-B scorer), loaded
                               as a module for its two helpers below
  call_str                     bfcl_stage3._call_str (the "[name(k=v)]" text of the A call shown in
                               the escalation prompt; "<unparseable>" when nothing parses)
  model_output                 bfcl_stage3._model_output (raw text -> gorilla-style [{name: args}])
call_str, model_output and bfcl_stage3 are importable by name but are not in __all__, which
tests/common/test_bridges.py pins to the original export set.

Loading this pins the process to SHARP's `src`, so `e2e.pmc_bridge` cannot be loaded in the same
process (see e2e/__init__.py). Loading is read-only (no .pyc written into the repo, sys.path left
as found). stage0_extract imports SHARP's `src.asr` / `src.datasets.readers` at module level; only
the Whisper helpers are used, never a write path.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

from e2e import config, import_repo_modules, read_only_imports

vab, vab_official = import_repo_modules(
    config.SHARP_ROOT, config.PMC_ROOT, ("src.experiments.vab", "src.experiments.vab_official")
)


def _load_script(relative_path: str, module_name: str) -> ModuleType:
    """Load a SHARP script (not a package) by explicit file path, under a private module name.

    The scripts prepend SHARP_ROOT to sys.path when executed; that is undone here because `src`
    is already registered explicitly.
    """
    path = Path(config.SHARP_ROOT) / relative_path
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    saved_path = list(sys.path)
    try:
        with read_only_imports():
            spec.loader.exec_module(module)
    finally:
        sys.path[:] = saved_path
    return module


stage0_extract = _load_script("scripts/pipeline/stage0_extract.py", "sharp_stage0_extract")
vab_colab_batch = _load_script("scripts/pipeline/vab_colab_batch.py", "sharp_vab_colab_batch")

load_whisper = stage0_extract._load_whisper
ensure_whisper_beam_capture = stage0_extract._ensure_whisper_beam_capture
whisper_nbest_candidates = stage0_extract._whisper_nbest_candidates
generate = vab_colab_batch.generate

bfcl_stage3 = _load_script("scripts/pipeline/bfcl_stage3.py", "sharp_bfcl_stage3")
call_str = bfcl_stage3._call_str
model_output = bfcl_stage3._model_output

__all__ = [
    "vab",
    "vab_official",
    "stage0_extract",
    "vab_colab_batch",
    "load_whisper",
    "ensure_whisper_beam_capture",
    "whisper_nbest_candidates",
    "generate",
]
