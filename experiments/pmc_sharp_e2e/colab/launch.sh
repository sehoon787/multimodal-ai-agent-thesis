#!/usr/bin/env bash
# Launch one arm's generation stage on a fresh Colab GPU and watch it to the end:
#   list the account's live runtimes (read-only), allocate through acl2027's guarded launch_session.py
#   (--sweep-fast, every live runtime named with --coexist-endpoint, both guards armed), keep the
#   runtime alive, upload, smoke gate (validated HERE), full run under a stall watchdog, pull +
#   validate the rows, release the runtime on every exit path, and print the command that would
#   install the rows into /Volumes/Barracuda/pmc_sharp_e2e/gen/<arm>/.
#
#   colab/launch.sh --arm llama3b                 # L4, guards at 120 min; --gpu A100|H100, --minutes
#   colab/launch.sh --arm llama3b --dry-run       # every check + the exact allocation command; allocates nothing
#   colab/launch.sh --arm llama3b --adopt <browser_bridge output dir>   # runtime from the browser, no allocation
#   colab/launch.sh --arm llama3b --resume-from /Volumes/Barracuda/pmc_sharp_e2e/gen_colab/<dir>
#
# Needs: colab/build_bundle.sh run (a stale bundle is refused), the 0.8.0 Colab CLI toolbundle (already
# signed in; the launcher never starts an interactive step) and acl2027's guard scripts, and for gated
# arms an HF token in $HF_TOKEN or ~/.cache/huggingface/token. The control flow lives in launcher.py;
# the patterns it follows are listed in colab/README.md.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PMC_E2E_PYTHON:-$HOME/.cache/pmc_sharp_e2e_venv/bin/python}"
[ -x "$PY" ] || { echo "[launch][FAIL] python not found: $PY (set PMC_E2E_PYTHON)" >&2; exit 2; }

# Progress lines are for whoever tails this output (a pipe or a file); never let them sit in a
# block buffer for an hour. exec: SIGINT/SIGTERM reach launcher.py itself, which releases the
# runtime before it exits.
export PYTHONUNBUFFERED=1
exec "$PY" "$HERE/launcher.py" "$@"
