"""Put the experiment root on sys.path so `import e2e` works wherever pytest is launched from.

Tests are split by which thesis repo they load (common: neither, pmc: PMC, sharp: SHARP),
because both repos ship a top-level `src` package and one process may load only one.
"""

import sys
from pathlib import Path

EXPERIMENT_ROOT = Path(__file__).resolve().parents[2]
if str(EXPERIMENT_ROOT) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_ROOT))


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def private_allocation_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """No test may touch the real shared ~/.cache/acl2027-sweep-ops/launch.lock."""
    lock = tmp_path / "ops" / "launch.lock"
    try:
        import colab_calls  # noqa: PLC0415
    except ImportError:  # colab/ is not on sys.path for every test module
        return lock
    monkeypatch.setattr(colab_calls, "ALLOC_LOCK", lock)
    return lock
