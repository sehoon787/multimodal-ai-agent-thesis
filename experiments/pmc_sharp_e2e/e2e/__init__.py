"""PMC x SHARP end-to-end 2x2 experiment (contract: ../PREREG.md).

The two thesis repos each ship a top-level package named `src`, so one process can hold only one
of them. `import_repo_modules` is the single place a bridge loads a repo's `src`: it refuses to
run when the process already holds a `src` that is not that repo's, and checks afterwards that
everything it loaded lives under the repo root. Loading is read-only: no .pyc files are written
into the repos.
"""

from __future__ import annotations

import contextlib
import importlib
import importlib.util
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path
from types import ModuleType


class SrcConflictError(RuntimeError):
    """The process already holds a `src` package that is not the requested repo's."""


@contextlib.contextmanager
def read_only_imports() -> Iterator[None]:
    """Import without writing .pyc files, so the thesis repos stay untouched."""
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        yield
    finally:
        sys.dont_write_bytecode = previous


def _is_under(path: Path, root: Path) -> bool:
    return root in path.resolve().parents


def _drop_src_modules() -> None:
    for name in [n for n in sys.modules if n == "src" or n.startswith("src.")]:
        del sys.modules[name]


def _load_src_package(root: Path) -> None:
    """Register `<root>/src` as `sys.modules['src']` by explicit file path (no sys.path edit)."""
    package_dir = root / "src"
    spec = importlib.util.spec_from_file_location(
        "src", package_dir / "__init__.py", submodule_search_locations=[str(package_dir)]
    )
    package = importlib.util.module_from_spec(spec)
    sys.modules["src"] = package
    try:
        spec.loader.exec_module(package)
    except BaseException:
        _drop_src_modules()
        raise


def _claim_src(root: Path, other_root: Path) -> None:
    """Make `sys.modules['src']` the package of the repo at `root`, or refuse."""
    held = sys.modules.get("src")
    if held is None:
        _load_src_package(root)
        return
    held_file = getattr(held, "__file__", None)
    if held_file is not None and _is_under(Path(held_file), root):
        return
    owner = (
        f"the other repo ({other_root})"
        if held_file is not None and _is_under(Path(held_file), other_root)
        else "an unrecognised location"
    )
    raise SrcConflictError(
        f"sys.modules['src'] is already {held_file}, which belongs to {owner}, not to {root}. "
        "Both thesis repos ship a top-level `src` package: load each bridge in its own process."
    )


def import_repo_modules(
    root: Path, other_root: Path, module_names: Sequence[str]
) -> tuple[ModuleType, ...]:
    """Import the dotted `module_names` (all under `src`) from the repo at `root`.

    Raises SrcConflictError if `sys.modules['src']` already exists and is not under `root`
    (`other_root` only sharpens the message), and again if any module ended up outside `root`.
    """
    root, other_root = root.resolve(), other_root.resolve()
    with read_only_imports():
        _claim_src(root, other_root)
        modules = tuple(importlib.import_module(name) for name in module_names)
    for module in (sys.modules["src"], *modules):
        module_file = getattr(module, "__file__", None)
        if module_file is None or not _is_under(Path(module_file), root):
            raise SrcConflictError(
                f"{module.__name__} was loaded from {module_file}, outside {root}"
            )
    return modules
