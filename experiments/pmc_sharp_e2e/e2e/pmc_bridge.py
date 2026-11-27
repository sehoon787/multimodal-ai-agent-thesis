"""PMC bridge: the thesis code this experiment reuses, loaded by import from `config.PMC_ROOT`.

Nothing is copied or edited. Re-exports:
  compute_gap, shift_db_vectors   src.core.pmc
  build_vanilla_rabitq            src.core.index_wrappers (the thesis IVF-RaBitQ builder)
  compute_ground_truth            src.core.metrics (exact L2 top-k)
  l2_normalize                    src.utils

Loading this pins the process to PMC's `src`, so `e2e.sharp_bridge` cannot be loaded in the same
process (see e2e/__init__.py). Loading is read-only (no .pyc written into the repo). PMC's
`src/__init__.py` imports faiss and does os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE").
"""

from __future__ import annotations

from e2e import config, import_repo_modules

_pmc, _index_wrappers, _metrics, _utils = import_repo_modules(
    config.PMC_ROOT,
    config.SHARP_ROOT,
    ("src.core.pmc", "src.core.index_wrappers", "src.core.metrics", "src.utils"),
)

compute_gap = _pmc.compute_gap
shift_db_vectors = _pmc.shift_db_vectors
build_vanilla_rabitq = _index_wrappers.build_vanilla_rabitq
compute_ground_truth = _metrics.compute_ground_truth
l2_normalize = _utils.l2_normalize

__all__ = [
    "compute_gap",
    "shift_db_vectors",
    "build_vanilla_rabitq",
    "compute_ground_truth",
    "l2_normalize",
]

# Re-exports added for e2e.retrieval. Deliberately not in __all__: tests/common pins that list.
shift_query_vectors = _pmc.shift_query_vectors  # src.core.pmc
recall_at_k = _metrics.recall_at_k  # src.core.metrics (the thesis recall function)
