"""Put the experiment root on sys.path so `import bfcl_live` works wherever pytest is started, and
provide the scored toy experiment shared by test_score.py and test_report.py."""

import json
import sys
from pathlib import Path

import pytest

EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
if str(EXPERIMENT_ROOT) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_ROOT))


@pytest.fixture(scope="session")
def scored(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """The toy items through the real pipeline (toys.make_scored_experiment) and the scorer. Read
    only: a test that changes anything works on a copy."""
    from toys import make_scored_experiment, score_argv

    from bfcl_live import score

    exp = make_scored_experiment(tmp_path_factory.mktemp("scored"))
    out = exp["root"] / "sbl_results.json"
    assert score.main(score_argv(exp["root"], out)) == 0
    return {**exp, "out": out, "json": json.loads(out.read_text(encoding="utf-8"))}
