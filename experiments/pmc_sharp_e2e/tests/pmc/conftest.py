"""Put the experiment root on sys.path so `import e2e` works wherever pytest is launched from.

Tests are split by which thesis repo they load (common: neither, pmc: PMC, sharp: SHARP),
because both repos ship a top-level `src` package and one process may load only one.
"""

import sys
from pathlib import Path

EXPERIMENT_ROOT = Path(__file__).resolve().parents[2]
if str(EXPERIMENT_ROOT) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_ROOT))
