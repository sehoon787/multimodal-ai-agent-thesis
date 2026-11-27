"""Read-only bridge to SHARP (icassp2027/current/sharp_slu), loaded the way
thesis/experiments/pmc_sharp_e2e/e2e/sharp_bridge.py loads it: SHARP's `src` package is
registered by explicit file path, no .pyc is written into SHARP, and sys.path is left as found.
Nothing is copied or edited.

Re-exports:
  vab, vab_official   src.experiments.vab / src.experiments.vab_official
  bfcl_stage3         scripts/pipeline/bfcl_stage3.py, the thesis BFCL A-vs-B scorer (_escalates,
                      _effective_b, _call_str_any, _transcripts, _model_output, _guard_accepts)
  dump_a_prompts      scripts/pipeline/dump_a_prompts.py (_one_best: the 1-best SHARP's A prompts use)
  vab_colab_batch     scripts/pipeline/vab_colab_batch.py (MODELS: arm -> model id of the
                      generation path; torch is imported only inside its generate())
  SHARP_ROOT, FROZEN_CONFIG, BFCL_GOLD_DIR
SHARP_ROOT can be overridden by the environment variable of the same name.
"""

from __future__ import annotations

import contextlib
import importlib
import importlib.util
import os
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path
from types import ModuleType

_DEFAULT_ROOT = Path(__file__).resolve().parents[4] / "icassp2027" / "current" / "sharp_slu"
SHARP_ROOT = Path(os.environ.get("SHARP_ROOT", _DEFAULT_ROOT)).resolve()
FROZEN_CONFIG = SHARP_ROOT / "docs" / "DEV_FROZEN_CONFIG.json"
BFCL_GOLD_DIR = SHARP_ROOT / "results" / "sources" / "bfcl"


class SrcConflictError(RuntimeError):
    """The process already holds a `src` package that is not SHARP's."""


@contextlib.contextmanager
def read_only_imports() -> Iterator[None]:
    """Import without writing .pyc files, so SHARP stays untouched."""
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        yield
    finally:
        sys.dont_write_bytecode = previous


def _is_under(path: Path, root: Path) -> bool:
    return root in path.resolve().parents


def _claim_src(root: Path) -> None:
    """Make `sys.modules['src']` SHARP's package (registered by file path), or refuse."""
    held = sys.modules.get("src")
    if held is not None:
        held_file = getattr(held, "__file__", None)
        if held_file is None or not _is_under(Path(held_file), root):
            raise SrcConflictError(f"sys.modules['src'] is {held_file}, not SHARP's ({root})")
        return
    package_dir = root / "src"
    spec = importlib.util.spec_from_file_location(
        "src", package_dir / "__init__.py", submodule_search_locations=[str(package_dir)]
    )
    package = importlib.util.module_from_spec(spec)
    sys.modules["src"] = package
    try:
        spec.loader.exec_module(package)
    except BaseException:
        for name in [n for n in sys.modules if n == "src" or n.startswith("src.")]:
            del sys.modules[name]
        raise


def _import_src(names: Sequence[str]) -> tuple[ModuleType, ...]:
    with read_only_imports():
        _claim_src(SHARP_ROOT)
        modules = tuple(importlib.import_module(name) for name in names)
    for module in (sys.modules["src"], *modules):
        module_file = getattr(module, "__file__", None)
        if module_file is None or not _is_under(Path(module_file), SHARP_ROOT):
            raise SrcConflictError(f"{module.__name__} was loaded from {module_file}, outside {SHARP_ROOT}")
    return modules


def _load_script(relative_path: str, module_name: str) -> ModuleType:
    """Load a SHARP script (not a package) by file path under a private module name. The scripts
    prepend SHARP_ROOT to sys.path when executed; that is undone here (`src` is already registered)."""
    spec = importlib.util.spec_from_file_location(module_name, SHARP_ROOT / relative_path)
    module = importlib.util.module_from_spec(spec)
    saved_path = list(sys.path)
    try:
        with read_only_imports():
            spec.loader.exec_module(module)
    finally:
        sys.path[:] = saved_path
    return module


vab, vab_official = _import_src(("src.experiments.vab", "src.experiments.vab_official"))
bfcl_stage3 = _load_script("scripts/pipeline/bfcl_stage3.py", "sharp_bfcl_stage3")
dump_a_prompts = _load_script("scripts/pipeline/dump_a_prompts.py", "sharp_dump_a_prompts")
vab_colab_batch = _load_script("scripts/pipeline/vab_colab_batch.py", "sharp_vab_colab_batch")

__all__ = [
    "BFCL_GOLD_DIR",
    "FROZEN_CONFIG",
    "SHARP_ROOT",
    "bfcl_stage3",
    "dump_a_prompts",
    "vab",
    "vab_colab_batch",
    "vab_official",
]
