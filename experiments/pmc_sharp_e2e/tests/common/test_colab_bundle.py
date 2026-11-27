"""colab/bundle_tools.py and the bundle it builds. Real code (e2e/, the SHARP files e2e.sharp_bridge
imports) with synthetic data (3 R and 3 N items), so the tests need neither the Barracuda volume nor
a model. Interpreters that load SHARP's `src` run as subprocesses: one process holds one `src`."""

from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import textwrap
from pathlib import Path

import pytest
from colab_support import COLAB_DIR, EXPERIMENT_ROOT, bundle_tools, core

from e2e import config

SUBPROCESS_TIMEOUT_S = 300
N_ITEMS = 3
PROBE_UIDS = ("irrelevance_0", "r1_1")

IMPORT_PROBE = """
    import json, sys, sysconfig
    from pathlib import Path

    import e2e.agent, e2e.policy  # noqa: F401 - the driver's stages import exactly this
    from e2e import config, sharp_bridge

    root = Path(sys.argv[1]).resolve()
    stdlib = Path(sysconfig.get_paths()["stdlib"]).resolve()
    # sharp_bridge loads the three SHARP scripts by path, without registering them in sys.modules
    scripts = (sharp_bridge.stage0_extract, sharp_bridge.vab_colab_batch, sharp_bridge.bfcl_stage3)
    files = sorted({
        str(Path(m.__file__).resolve()) for m in [*sys.modules.values(), *scripts]
        if getattr(m, "__file__", None)
    })
    inside = [str(Path(f).relative_to(root)) for f in files if root in Path(f).parents]
    outside = [
        f for f in files
        if root not in Path(f).parents and stdlib not in Path(f).parents
        and "site-packages" not in f and "lib-dynload" not in f
    ]
    print(json.dumps({"inside": inside, "outside": outside,
                      "sharp_root": str(config.SHARP_ROOT), "exp_root": str(config.THESIS_EXP_ROOT)}))
"""

PROMPT_PROBE = """
    import json
    from e2e import agent, policy
    from e2e.sharp_bridge import vab

    model_id = "Qwen/Qwen3.5-0.8B"
    prompt = agent.prompt_a("irrelevance_0", "Calculate the area of a triangle.")
    oracle = agent.textoracle_prompt(
        {"uid": "r1_1", "carrier": "Find pictures of", "gold_caption": "A dog on the beach."}
    )
    rec = policy.record("irrelevance_0")
    transcripts = ["calculate the area", "calculate the area of"]
    gate = policy.gate("[search_images]", rec, transcripts, decline_aware=False)
    escalation = policy.escalation_prompt(rec, transcripts, "[search_images]")
    print(json.dumps({
        "prompt": vab.prompt_hash(prompt, model_id),
        "oracle": vab.prompt_hash(oracle, model_id),
        "escalation": vab.prompt_hash(escalation, model_id),
        "gate": [gate["escalate"], gate["reasons"]],
    }))
"""


def run_probe(code: str, cwd: Path, *argv: str) -> dict:
    """`code` in a fresh interpreter started in `cwd`; its last stdout line is a JSON object."""
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"SHARP_ROOT", "PMC_ROOT", "THESIS_EXP_ROOT", "RESULTS_DIR", "PYTHONPATH"}
    }
    done = subprocess.run(  # noqa: S603 - our own interpreter and probe code
        [sys.executable, "-c", textwrap.dedent(code), *argv],
        cwd=cwd,
        env={**env, "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        timeout=SUBPROCESS_TIMEOUT_S,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout.strip().splitlines()[-1])


def nbest(uid: str, size: int = bundle_tools.NBEST_SIZE) -> str:
    candidates = [{"text": f"{uid} hypothesis {rank}", "rank": rank} for rank in range(size)]
    return json.dumps({"utt_id": uid, "candidates": candidates})


@pytest.fixture
def sources(tmp_path: Path) -> bundle_tools.Sources:
    """The real code roots with a synthetic data set."""
    results, nbest_r, nbest_n = tmp_path / "results", tmp_path / "nbest_R", tmp_path / "nbest_N"
    for folder in (results, nbest_r, nbest_n):
        folder.mkdir()
    r_rows, n_rows = [], []
    for index in range(N_ITEMS):
        r_uid, n_uid = f"r{index}_{index}", f"irrelevance_{index}"
        r_rows.append(
            {"uid": r_uid, "carrier": "Find pictures of", "gold_caption": f"gold {index}"}
        )
        (nbest_r / f"{r_uid}.json").write_text(nbest(r_uid))
        (nbest_n / f"{n_uid}.json").write_text(nbest(n_uid))
        n_rows.append(
            {"uid": n_uid, "query": f"query {index}", "nbest_path": str(nbest_n / f"{n_uid}.json")}
        )
    (results / "manifest_R.jsonl").write_text("".join(json.dumps(row) + "\n" for row in r_rows))
    (results / "manifest_N.jsonl").write_text("".join(json.dumps(row) + "\n" for row in n_rows))
    (results / "excluded_N.json").write_text("{}")
    return bundle_tools.Sources(EXPERIMENT_ROOT, Path(config.SHARP_ROOT), results, nbest_r)


@pytest.fixture
def bundle(sources: bundle_tools.Sources, tmp_path: Path) -> Path:
    path = tmp_path / "out" / "bundle.tar.gz"
    bundle_tools.build(sources, path)
    return path


def members(bundle: Path) -> dict[str, bytes]:
    return bundle_tools.read_bundle(bundle)[1]


def digest(pairs: list[tuple[str, str]]) -> str:
    """sha256 over the `<sha256>  <relpath>` lines of (relpath, sha256) pairs, sorted by relpath."""
    lines = "".join(f"{sha}  {rel}\n" for rel, sha in sorted(pairs))
    return hashlib.sha256(lines.encode()).hexdigest()


# --------------------------------------------------------------------------- what ships


def test_manifest_lists_every_file_with_its_sha256(bundle: Path) -> None:
    text, files = bundle_tools.read_bundle(bundle)
    header, listed = core.parse_manifest(text)
    assert set(listed) == set(files)
    assert all(hashlib.sha256(files[rel]).hexdigest() == sha for rel, sha in listed.items())
    assert header["n_files"] == str(len(files))
    assert (bundle.parent / core.MANIFEST_NAME).read_text() == text  # the copy beside the tarball


def test_manifest_digests_of_the_experiment_code(bundle: Path) -> None:
    header, listed = core.parse_manifest(bundle_tools.read_bundle(bundle)[0])
    exp = core.EXP_REL
    code = [
        (rel, sha)
        for rel, sha in listed.items()
        if rel.startswith(f"{exp}/e2e/") or rel in (core.DRIVER_REL, core.CORE_REL, core.CL_GEN_REL)
    ]
    assert header["experiment_code_sha256"] == digest(code)
    agent = [
        (f"{exp}/e2e/{name}.py", listed[f"{exp}/e2e/{name}.py"])
        for name in bundle_tools.AGENT_MODULES
    ]
    assert header["agent_code_sha256"] == digest(agent)
    for rel in (
        f"{exp}/e2e/agent.py", f"{exp}/e2e/policy.py", core.DRIVER_REL, core.CORE_REL, core.CL_GEN_REL
    ):  # fmt: skip
        assert (
            listed[rel]
            == hashlib.sha256(
                (EXPERIMENT_ROOT / rel.removeprefix(exp + "/")).read_bytes()
            ).hexdigest()
        )


def test_bundle_holds_exactly_the_documented_files(bundle: Path) -> None:
    shipped = set(members(bundle))
    exp, sharp = core.EXP_REL, core.SHARP_REL
    expected = {f"{exp}/e2e/{p.name}" for p in (EXPERIMENT_ROOT / "e2e").glob("*.py")}
    expected |= {
        f"{sharp}/src/{p.relative_to(config.SHARP_ROOT / 'src')}"
        for p in (config.SHARP_ROOT / "src").rglob("*.py")
    }
    expected |= {f"{sharp}/scripts/pipeline/{name}" for name in bundle_tools.SHARP_SCRIPTS}
    expected |= {f"{sharp}/config/paths.yaml", core.DRIVER_REL, core.CORE_REL, core.CL_GEN_REL}
    expected |= {
        f"{exp}/results/{name}"
        for name in ("manifest_R.jsonl", "manifest_N.jsonl", "excluded_N.json")
    }
    expected |= {f"{core.NBEST_R_REL}/r{i}_{i}.json" for i in range(N_ITEMS)}
    expected |= {f"{core.NBEST_N_REL}/irrelevance_{i}.json" for i in range(N_ITEMS)}
    assert shipped == expected
    assert not [rel for rel in shipped if "__pycache__" in rel or rel.endswith(".pyc")]


def test_bundle_has_no_weights_audio_or_secret_shaped_files(bundle: Path) -> None:
    for rel, data in members(bundle).items():
        assert Path(rel).suffix not in bundle_tools.FORBIDDEN_SUFFIXES, rel
        assert len(data) <= bundle_tools.MAX_FILE_BYTES, rel
        assert not bundle_tools.TOKEN_SHAPE.search(data), rel
    with tarfile.open(bundle, "r:gz") as archive:
        assert not [n for n in archive.getnames() if Path(n).name.startswith("._")]
        assert {n.split("/")[0] for n in archive.getnames()} == {core.BUNDLE_DIRNAME}


def test_the_same_inputs_give_the_same_bytes(sources: bundle_tools.Sources, tmp_path: Path) -> None:
    first, second = tmp_path / "a.tar.gz", tmp_path / "b.tar.gz"
    bundle_tools.build(sources, first)
    bundle_tools.build(sources, second)
    assert first.read_bytes() == second.read_bytes()


# --------------------------------------------------------------------------- it works unpacked


def test_every_file_the_driver_imports_is_in_the_bundle(bundle: Path, tmp_path: Path) -> None:
    layout = core.Layout(tmp_path / "vm", "qwen35_08b", "cpu")
    core.unpack_bundle(bundle, layout, {})
    listed = core.parse_manifest((layout.bundle_dir / core.MANIFEST_NAME).read_text())[1]
    probe = run_probe(IMPORT_PROBE, layout.exp_root, str(layout.bundle_dir))
    assert probe["outside"] == []  # nothing came from the repo this test runs in
    assert set(probe["inside"]) <= set(listed)
    for rel in (
        f"{core.EXP_REL}/e2e/agent.py",
        f"{core.SHARP_REL}/src/experiments/vab.py",
        f"{core.SHARP_REL}/src/experiments/vab_official.py",
        f"{core.SHARP_REL}/src/datasets/readers.py",
        f"{core.SHARP_REL}/src/asr/nbest_extract.py",
        f"{core.SHARP_REL}/src/types.py",
        *(f"{core.SHARP_REL}/scripts/pipeline/{name}" for name in bundle_tools.SHARP_SCRIPTS),
    ):
        assert rel in probe["inside"], rel
    # config.py found the bundled SHARP by its default path: no override is needed on the VM
    assert Path(probe["sharp_root"]) == layout.sharp_root.resolve()
    assert Path(probe["exp_root"]) == layout.exp_root.resolve()


CL_IMPORT_PROBE = """
    import json, sys, sysconfig
    from pathlib import Path

    sys.path.insert(0, str(Path.cwd() / "colab"))
    import cl_gen  # noqa: F401 - what `colab/cl_gen.py t2|t2r|equivalence` loads
    import e2e.agent  # noqa: F401
    from e2e import config
    from e2e.sharp_bridge import vab  # noqa: F401

    root = Path(sys.argv[1]).resolve()
    stdlib = Path(sysconfig.get_paths()["stdlib"]).resolve()
    files = sorted({str(Path(m.__file__).resolve()) for m in sys.modules.values()
                    if getattr(m, "__file__", None)})
    inside = [str(Path(f).relative_to(root)) for f in files if root in Path(f).parents]
    outside = [f for f in files if root not in Path(f).parents and stdlib not in Path(f).parents
               and "site-packages" not in f and "lib-dynload" not in f]
    print(json.dumps({"inside": inside, "outside": outside, "results": str(config.RESULTS_DIR)}))
"""


def test_the_turn2_generator_ships_and_imports_only_from_the_bundle(
    bundle: Path, tmp_path: Path
) -> None:
    layout = core.Layout(tmp_path / "vm", "qwen35_08b", "cpu", core.CL_STAGE)
    core.unpack_bundle(bundle, layout, {})
    probe = run_probe(CL_IMPORT_PROBE, layout.exp_root, str(layout.bundle_dir))
    assert probe["outside"] == []
    for rel in (core.CL_GEN_REL, f"{core.EXP_REL}/e2e/turn2.py", f"{core.EXP_REL}/e2e/agent.py"):
        assert rel in probe["inside"], rel
    assert (layout.exp_root / "colab" / "cl_gen.py").read_bytes() == (
        COLAB_DIR / "cl_gen.py"
    ).read_bytes()


def test_the_unpacked_bundle_builds_the_same_prompts_as_the_working_tree(
    bundle: Path, tmp_path: Path
) -> None:
    layout = core.Layout(tmp_path / "vm", "qwen35_08b", "cpu")
    core.unpack_bundle(bundle, layout, {})
    unpacked = run_probe(PROMPT_PROBE, layout.exp_root)
    local = run_probe(PROMPT_PROBE, EXPERIMENT_ROOT)
    assert unpacked == local
    assert unpacked["gate"][0] is True  # a bare `[search_images]` is unparseable: the gate fires


# --------------------------------------------------------------------------- safety


def test_a_secret_held_on_this_machine_blocks_the_build(
    sources: bundle_tools.Sources, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = "wandb-key-" + "x9" * 12
    monkeypatch.setenv("WANDB_API_KEY", secret)
    manifest = sources.results_dir / "manifest_N.jsonl"
    manifest.write_text(manifest.read_text().replace("query 0", f"query {secret}"))
    with pytest.raises(bundle_tools.BundleError, match="secret held on this machine"):
        bundle_tools.build(sources, tmp_path / "bundle.tar.gz")
    assert not (tmp_path / "bundle.tar.gz").exists()


def test_a_token_shaped_string_blocks_the_build(
    sources: bundle_tools.Sources, tmp_path: Path
) -> None:
    (sources.results_dir / "excluded_N.json").write_text(json.dumps({"note": "hf_" + "A1" * 20}))
    with pytest.raises(bundle_tools.BundleError, match="token-shaped"):
        bundle_tools.build(sources, tmp_path / "bundle.tar.gz")


@pytest.mark.parametrize(
    "relpath, size, reason",
    [("data/x.npz", 10, "forbidden file type"), ("a/model.safetensors", 10, "forbidden"),
     ("a/.netrc", 10, "forbidden"), ("a/big.json", bundle_tools.MAX_FILE_BYTES + 1, "over")],
)  # fmt: skip
def test_suspicious_files_are_named(relpath: str, size: int, reason: str) -> None:
    entry = bundle_tools.Entry.of(relpath, b"x" * size)
    assert reason in (bundle_tools.suspicious(entry, []) or "")


def test_local_secrets_include_the_hf_token_file_and_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / ".cache" / "huggingface").mkdir(parents=True)
    (tmp_path / ".cache" / "huggingface" / "token").write_text("hf_fromfile_" + "z" * 20 + "\n")
    monkeypatch.setenv("HF_TOKEN", "hf_fromenv__" + "y" * 20)
    monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", "short")  # too short to be a secret worth scanning
    secrets = bundle_tools.local_secrets()
    assert "hf_fromfile_" + "z" * 20 in secrets and "hf_fromenv__" + "y" * 20 in secrets
    assert "short" not in secrets


def test_a_tarball_with_an_appledouble_member_fails_verification(
    bundle: Path, tmp_path: Path
) -> None:
    text, files = bundle_tools.read_bundle(bundle)
    entries = [bundle_tools.Entry.of(rel, data) for rel, data in sorted(files.items())]
    entries.append(bundle_tools.Entry.of(f"{core.EXP_REL}/e2e/._agent.py", b"x"))
    forged = tmp_path / "forged.tar.gz"
    bundle_tools.write_bundle(entries, bundle_tools.format_manifest(entries), forged)
    assert any("AppleDouble" in problem for problem in bundle_tools.verify_bundle(forged, []))


def test_verify_catches_a_member_that_disagrees_with_the_manifest(
    bundle: Path, tmp_path: Path
) -> None:
    text, files = bundle_tools.read_bundle(bundle)
    victim = f"{core.EXP_REL}/results/manifest_R.jsonl"
    forged = tmp_path / "forged.tar.gz"
    with tarfile.open(forged, "w:gz") as archive:
        for rel, data in [(core.MANIFEST_NAME, text.encode()), *files.items()]:
            data = b"tampered\n" if rel == victim else data
            info = tarfile.TarInfo(f"{core.BUNDLE_DIRNAME}/{rel}")
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    assert f"hash mismatch: {victim}" in bundle_tools.verify_bundle(forged, [])


# --------------------------------------------------------------------------- inputs are validated


@pytest.mark.parametrize(
    "damage, message",
    [
        (lambda p: p.write_text(nbest("r0_0", size=4)), "not a 5-best list"),
        (lambda p: p.write_text(nbest("someone_else")), "not a 5-best list"),
        (
            lambda p: p.write_text(
                json.dumps({"utt_id": "r0_0", "candidates": [{"rank": i} for i in range(5)]})
            ),
            "without text",
        ),
        (lambda p: p.unlink(), "N-best file missing"),
    ],
    ids=["four-best", "wrong-uid", "no-text", "missing"],
)
def test_a_bad_n_best_file_stops_the_build(
    sources: bundle_tools.Sources, tmp_path: Path, damage, message: str
) -> None:
    damage(sources.nbest_r_dir / "r0_0.json")
    with pytest.raises(bundle_tools.BundleError, match=message):
        bundle_tools.build(sources, tmp_path / "bundle.tar.gz")


def test_check_names_everything_that_changed_since_the_build(
    sources: bundle_tools.Sources, bundle: Path
) -> None:
    assert bundle_tools.check(sources, bundle) == []
    (sources.results_dir / "excluded_N.json").write_text('{"n_excluded": 1}')
    nbest_file = sources.nbest_r_dir / "r1_1.json"
    nbest_file.write_text(nbest("r1_1").replace("hypothesis 0", "changed"))
    problems = bundle_tools.check(sources, bundle)
    assert problems == [  # sorted by bundle path
        f"changed since the build: {core.NBEST_R_REL}/r1_1.json",
        f"changed since the build: {core.EXP_REL}/results/excluded_N.json",
    ]
    assert bundle_tools.check(sources, bundle.parent / "none.tar.gz")[0].endswith(
        "run colab/build_bundle.sh"
    )


def test_check_notices_a_new_manifest_row(sources: bundle_tools.Sources, bundle: Path) -> None:
    extra = sources.nbest_r_dir / "r9_9.json"
    extra.write_text(nbest("r9_9"))
    manifest = sources.results_dir / "manifest_R.jsonl"
    manifest.write_text(
        manifest.read_text()
        + json.dumps({"uid": "r9_9", "carrier": "c", "gold_caption": "g"})
        + "\n"
    )
    problems = bundle_tools.check(sources, bundle)
    assert f"new since the build: {core.NBEST_R_REL}/r9_9.json" in problems
    assert f"changed since the build: {core.EXP_REL}/results/manifest_R.jsonl" in problems


def test_the_shell_entry_points_are_executable_and_parse() -> None:
    for name in ("build_bundle.sh", "launch.sh"):
        path = COLAB_DIR / name
        assert os.access(path, os.X_OK), name
        subprocess.run(["bash", "-n", str(path)], check=True)
