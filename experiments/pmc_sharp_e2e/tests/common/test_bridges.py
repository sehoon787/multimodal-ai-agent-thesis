"""Bridge tests. Each probe runs in a fresh interpreter: `src` is a process-global name and both
thesis repos ship one, so a single process can hold only one bridge."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from e2e import config

EXPERIMENT_ROOT = Path(__file__).resolve().parents[2]
SUBPROCESS_TIMEOUT_S = 300

SHARP_EXPORTS = {
    "vab": "module",
    "vab_official": "module",
    "stage0_extract": "module",
    "vab_colab_batch": "module",
    "load_whisper": "function",
    "ensure_whisper_beam_capture": "function",
    "whisper_nbest_candidates": "function",
    "generate": "function",
}
PMC_EXPORTS = dict.fromkeys(
    (
        "compute_gap",
        "shift_db_vectors",
        "build_vanilla_rabitq",
        "compute_ground_truth",
        "l2_normalize",
    ),
    "function",
)
BRIDGES = [
    pytest.param("sharp_bridge", config.SHARP_ROOT, config.PMC_ROOT, SHARP_EXPORTS, id="sharp"),
    pytest.param("pmc_bridge", config.PMC_ROOT, config.SHARP_ROOT, PMC_EXPORTS, id="pmc"),
]


def run_probe(code: str, *argv: str) -> dict:
    """Run `code` in a fresh interpreter started in the experiment root, bytecode writing on. Its
    last stdout line must be a JSON object (earlier lines are noise, e.g. faiss progress)."""
    completed = subprocess.run(  # noqa: S603 - our own interpreter and probe code
        [sys.executable, "-c", textwrap.dedent(code), *argv],
        cwd=EXPERIMENT_ROOT,
        env={k: v for k, v in os.environ.items() if k != "PYTHONDONTWRITEBYTECODE"},
        capture_output=True,
        text=True,
        timeout=SUBPROCESS_TIMEOUT_S,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    return json.loads(completed.stdout.strip().splitlines()[-1])


LOAD_PROBE = """
    import importlib, json, sys
    from pathlib import Path

    import e2e.config

    bridge_name, own_root, other_root = sys.argv[1:4]
    own, other = Path(own_root).resolve(), Path(other_root).resolve()
    path_before = list(sys.path)
    bridge = importlib.import_module("e2e." + bridge_name)

    def under(file, root):
        return file is not None and root in Path(file).resolve().parents

    src_files = {
        name: getattr(module, "__file__", None)
        for name, module in sys.modules.items()
        if name == "src" or name.startswith("src.")
    }
    print(json.dumps({
        "src_file": sys.modules["src"].__file__,
        "src_modules_outside_own": [n for n, f in src_files.items() if not under(f, own)],
        "modules_under_other": [
            name for name, module in sys.modules.items()
            if under(getattr(module, "__file__", None), other)
        ],
        "sys_path_unchanged": sys.path == path_before,
        "exports": {name: type(getattr(bridge, name)).__name__ for name in bridge.__all__},
    }))
"""

CONFLICT_PROBE = """
    import importlib, json, sys

    first, second = sys.argv[1:3]
    importlib.import_module("e2e." + first)
    held_before = sys.modules["src"].__file__
    try:
        importlib.import_module("e2e." + second)
    except Exception as exc:
        outcome = {"error": type(exc).__name__, "message": str(exc)}
    else:
        outcome = {"error": None, "message": ""}
    outcome["second_registered"] = "e2e." + second in sys.modules
    outcome["src_unchanged"] = sys.modules["src"].__file__ == held_before
    print(json.dumps(outcome))
"""

FOREIGN_SRC_PROBE = """
    import importlib, json, sys

    bridge_name, foreign_root = sys.argv[1:3]
    sys.path.insert(0, foreign_root)
    import src  # an unrelated `src` package that got there first

    try:
        importlib.import_module("e2e." + bridge_name)
    except Exception as exc:
        print(json.dumps({"error": type(exc).__name__, "message": str(exc)}))
    else:
        print(json.dumps({"error": None, "message": ""}))
"""

REPO_PROBE = """
    import json, sys
    from pathlib import Path

    from e2e import import_repo_modules

    root, other = Path(sys.argv[1]), Path(sys.argv[2])
    first = import_repo_modules(root, other, ("src.a",))
    second = import_repo_modules(root, other, ("src.a", "src.b"))
    print(json.dumps({
        "same_module": first[0] is second[0],
        "files": [Path(module.__file__).name for module in second],
        "src_file": sys.modules["src"].__file__,
        "pycache_written": (root / "src" / "__pycache__").exists(),
        "dont_write_bytecode_after": sys.dont_write_bytecode,
    }))
"""

OUTSIDE_MODULE_PROBE = """
    import json, sys
    from pathlib import Path

    from e2e import import_repo_modules

    try:
        import_repo_modules(Path(sys.argv[1]), Path(sys.argv[2]), ("json",))
    except Exception as exc:
        print(json.dumps({"error": type(exc).__name__, "message": str(exc)}))
"""

FAILING_REPO_PROBE = """
    import json, sys
    from pathlib import Path

    from e2e import import_repo_modules

    try:
        import_repo_modules(Path(sys.argv[1]), Path(sys.argv[2]), ())
    except ImportError as exc:
        leftover = sorted(n for n in sys.modules if n == "src" or n.startswith("src."))
        print(json.dumps({"error": str(exc), "leftover": leftover}))
"""

SHARP_BEHAVIOUR_PROBE = """
    import json

    import e2e.sharp_bridge as sharp
    from e2e import config

    vab = sharp.vab
    call = vab.parse_tool_call("[search_images(query='a dog on a beach')]")
    record = {"functions": config.TOOLS}
    prompt = vab.build_bfcl_prompt(record, "show me a dog")
    print(json.dumps({
        "parsed": call,
        "clean": vab.schema_violations(call, record),
        "missing_query": vab.schema_violations({"name": "search_images", "args": {}}, record),
        "extra_arg": vab.schema_violations(
            {"name": "search_images", "args": {"query": "a dog", "top_k": 5}}, record
        ),
        "wrong_type": vab.schema_violations(
            {"name": "search_audio", "args": {"query": 7}}, record
        ),
        "false_call": sharp.vab_official.bfcl_emits_call(
            [{"search_audio": {"query": "rain"}}], config.TOOLS
        ),
        "undeclared_call": sharp.vab_official.bfcl_emits_call(
            [{"get_weather": {"city": "Seoul"}}], config.TOOLS
        ),
        "models_match": all(
            sharp.vab_colab_batch.MODELS[key] == repo for key, repo in config.BACKBONES.items()
        ),
        "thinking_off": sorted(sharp.vab_colab_batch.THINKING_OFF),
        "tools_in_prompt": [tool["name"] in prompt for tool in config.TOOLS],
    }))
"""

PMC_BEHAVIOUR_PROBE = """
    import json

    import numpy as np

    import e2e.pmc_bridge as pmc

    rng = np.random.default_rng(0)
    db = rng.normal(size=(400, 64)).astype("float32")
    queries = (rng.normal(size=(6, 64)) + 0.5).astype("float32")
    unit = pmc.l2_normalize(db)
    gap = pmc.compute_gap(db, queries)
    shifted = pmc.shift_db_vectors(db, gap, 1.0)
    truth = pmc.compute_ground_truth(queries, unit, top_k=10)
    nearest = np.argmin(((unit[None, :, :] - queries[:, None, :]) ** 2).sum(-1), axis=1)
    index = pmc.build_vanilla_rabitq(unit, 8, 42)
    _, found = index.search(pmc.l2_normalize(queries), top_k=10, nprobe=8)
    print(json.dumps({
        "unit_norm": bool(np.allclose(np.linalg.norm(unit, axis=1), 1.0, atol=1e-5)),
        "gap_is_mean_difference": bool(np.allclose(gap, queries.mean(0) - db.mean(0), atol=1e-6)),
        "shifted_unit_norm": bool(np.allclose(np.linalg.norm(shifted, axis=1), 1.0, atol=1e-5)),
        "truth_shape": list(truth.shape),
        "truth_first_is_nearest": bool((truth[:, 0] == nearest).all()),
        "found_shape": list(found.shape),
        "found_in_range": bool(((found >= 0) & (found < 400)).all()),
        "bytes_per_vec_positive": index.bytes_per_vec() > 0,
    }))
"""


def test_config_imports_neither_repo() -> None:
    probe = run_probe(
        """
        import json, sys
        import e2e.config
        print(json.dumps({"src_loaded": "src" in sys.modules}))
        """
    )
    assert probe == {"src_loaded": False}


@pytest.mark.parametrize("bridge, own, other, exports", BRIDGES)
def test_bridge_loads_alone_and_stays_in_its_repo(
    bridge: str, own: Path, other: Path, exports: dict[str, str]
) -> None:
    probe = run_probe(LOAD_PROBE, bridge, str(own), str(other))
    assert Path(probe["src_file"]).resolve() == Path(own).resolve() / "src" / "__init__.py"
    assert probe["src_modules_outside_own"] == []
    assert probe["modules_under_other"] == []
    assert probe["sys_path_unchanged"] is True
    assert probe["exports"] == exports


@pytest.mark.parametrize(
    "first, second, held_root",
    [
        ("sharp_bridge", "pmc_bridge", config.SHARP_ROOT),
        ("pmc_bridge", "sharp_bridge", config.PMC_ROOT),
    ],
    ids=["sharp-then-pmc", "pmc-then-sharp"],
)
def test_second_bridge_in_the_same_process_is_refused(
    first: str, second: str, held_root: Path
) -> None:
    probe = run_probe(CONFLICT_PROBE, first, second)
    assert probe["error"] == "SrcConflictError"
    assert str(Path(held_root).resolve() / "src" / "__init__.py") in probe["message"]
    assert "own process" in probe["message"]
    assert probe["second_registered"] is False
    assert probe["src_unchanged"] is True


@pytest.mark.parametrize("bridge", ["sharp_bridge", "pmc_bridge"])
def test_an_unrelated_src_package_is_refused(bridge: str, tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "__init__.py").write_text("")
    probe = run_probe(FOREIGN_SRC_PROBE, bridge, str(tmp_path))
    assert probe["error"] == "SrcConflictError"
    assert "unrecognised location" in probe["message"]


def make_fake_repo(root: Path, init_source: str = "") -> Path:
    (root / "src").mkdir(parents=True)
    (root / "src" / "__init__.py").write_text(init_source)
    (root / "src" / "a.py").write_text("VALUE = 1\n")
    (root / "src" / "b.py").write_text("VALUE = 2\n")
    return root


def test_import_repo_modules_loads_by_path_read_only_and_accepts_its_own_src_again(
    tmp_path: Path,
) -> None:
    repo = make_fake_repo(tmp_path / "repo")
    probe = run_probe(REPO_PROBE, str(repo), str(tmp_path / "other"))
    assert probe == {
        "same_module": True,
        "files": ["a.py", "b.py"],
        "src_file": str(repo.resolve() / "src" / "__init__.py"),
        "pycache_written": False,
        "dont_write_bytecode_after": False,
    }


def test_a_module_that_loads_from_outside_the_repo_is_refused(tmp_path: Path) -> None:
    repo = make_fake_repo(tmp_path / "repo")
    probe = run_probe(OUTSIDE_MODULE_PROBE, str(repo), str(tmp_path / "other"))
    assert probe["error"] == "SrcConflictError"
    assert "json was loaded from" in probe["message"] and "outside" in probe["message"]


def test_a_failing_src_import_leaves_no_half_loaded_package(tmp_path: Path) -> None:
    repo = make_fake_repo(tmp_path / "repo", "from . import a\nraise ImportError('boom')\n")
    probe = run_probe(FAILING_REPO_PROBE, str(repo), str(tmp_path / "other"))
    assert probe == {"error": "boom", "leftover": []}


def test_sharp_bridge_runs_the_thesis_code_on_the_experiment_tools() -> None:
    probe = run_probe(SHARP_BEHAVIOUR_PROBE)
    assert probe["parsed"] == {"name": "search_images", "args": {"query": "a dog on a beach"}}
    assert probe["clean"] == []
    assert probe["missing_query"] == ["missing_required:query"]
    assert probe["extra_arg"] == ["unknown_arg:top_k"]
    assert probe["wrong_type"] == ["type_mismatch:query"]
    assert probe["false_call"] is True
    assert probe["undeclared_call"] is False
    assert probe["models_match"] is True
    assert probe["thinking_off"] == ["qwen35_08b", "qwen35_9b"]
    assert probe["tools_in_prompt"] == [True, True]


def test_pmc_bridge_runs_the_thesis_code() -> None:
    probe = run_probe(PMC_BEHAVIOUR_PROBE)
    assert probe == {
        "unit_norm": True,
        "gap_is_mean_difference": True,
        "shifted_unit_norm": True,
        "truth_shape": [6, 10],
        "truth_first_is_nearest": True,
        "found_shape": [6, 10],
        "found_in_range": True,
        "bytes_per_vec_positive": True,
    }
