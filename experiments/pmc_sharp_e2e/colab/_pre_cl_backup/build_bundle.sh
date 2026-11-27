#!/usr/bin/env bash
# Build the Colab bundle of the agent-generation stage: the e2e/ package, the manifests, the 1,000 R
# and 239 N ASR N-bests and the SHARP files e2e.sharp_bridge imports. No weights, wavs, tokens or
# other secrets. Output: /Volumes/Barracuda/pmc_sharp_e2e/colab/bundle.tar.gz (+ MANIFEST.txt beside
# it, also packed inside with the sha256 of every file and of the experiment code).
#
# Same pattern as the SHARP repo's scripts/colab/build_toolcall_bundle.sh (stage, MANIFEST.txt,
# pack, verify: no AppleDouble members, no credential-looking member), but staged and packed by
# colab/bundle_tools.py so the tarball is reproducible and the manifest is `sha256sum -c` shaped.
#
# Usage: colab/build_bundle.sh [--out PATH]       (BUNDLE_OUT / PMC_E2E_PYTHON override defaults)
set -euo pipefail

# macOS tar would write AppleDouble `._<name>` companions; bundle_tools.py never uses tar(1), and
# this keeps any child process honest as well.
export COPYFILE_DISABLE=1

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PMC_E2E_PYTHON:-$HOME/.cache/pmc_sharp_e2e_venv/bin/python}"
OUT="${BUNDLE_OUT:-/Volumes/Barracuda/pmc_sharp_e2e/colab/bundle.tar.gz}"

[ -x "$PY" ] || { echo "[bundle][FAIL] python not found: $PY (set PMC_E2E_PYTHON)" >&2; exit 2; }
if [ "${1:-}" = "--out" ]; then OUT="${2:?--out needs a path}"; shift 2; fi

"$PY" "$HERE/bundle_tools.py" build --out "$OUT" "$@"
echo "[bundle] OK: $OUT ($(du -h "$OUT" | awk '{print $1}'))"
