#!/usr/bin/env bash
set -euo pipefail

# One-command reproducible pipeline for 2026-11_evoscan-application-note
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PAPER_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${SCRIPT_DIR}/.venv/Scripts/python.exe"
if [ ! -f "${PYTHON_BIN}" ]; then
  PYTHON_BIN="${SCRIPT_DIR}/.venv/bin/python"
fi
if [ ! -f "${PYTHON_BIN}" ]; then
  PYTHON_BIN="$(command -v python3 || command -v python)"
fi

EVOSCAN_ARGS=()
if [ -n "${EVOSCAN_REPO:-}" ]; then
  EVOSCAN_ARGS=(--evoscan-repo "${EVOSCAN_REPO}")
fi

echo "=== [1/5] Running unit tests ==="
"${PYTHON_BIN}" -m pytest "${PAPER_DIR}/03_code/tests"

echo "=== [2/5] Preparing MaveDB datasets & UCSC raw conservation cache ==="
"${PYTHON_BIN}" "${PAPER_DIR}/03_code/src/prepare_mavedb_data.py"
"${PYTHON_BIN}" "${PAPER_DIR}/03_code/src/fetch_ucsc_conservation.py"

echo "=== [3/5] Running genomic context ablation (HBB & SORT1) & BRCA1 NT diagnostic ==="
"${PYTHON_BIN}" "${PAPER_DIR}/03_code/src/run_context_ablation.py" ${EVOSCAN_ARGS[@]+"${EVOSCAN_ARGS[@]}"}
"${PYTHON_BIN}" "${PAPER_DIR}/03_code/src/run_brca1_diagnostic.py" ${EVOSCAN_ARGS[@]+"${EVOSCAN_ARGS[@]}"}

echo "=== [4/5] Running full 4-assay zero-shot benchmark (HBB, SORT1, BRCA1, SUL1) ==="
"${PYTHON_BIN}" "${PAPER_DIR}/03_code/src/run_benchmark.py" --datasets HBB SORT1 BRCA1 SUL1 --include-alphagenome --timing-reps 3 --tag full ${EVOSCAN_ARGS[@]+"${EVOSCAN_ARGS[@]}"}
"${PYTHON_BIN}" "${PAPER_DIR}/03_code/src/analyze_stats.py"

echo "=== [5/5] Generating publication figures & supplementary tables ==="
"${PYTHON_BIN}" "${PAPER_DIR}/04_figures/scripts/make_figure1.py"
"${PYTHON_BIN}" "${PAPER_DIR}/03_code/src/build_supplementary_tables.py"

echo "=== [6/6] Verifying benchmark pipeline invariants on generated artifacts ==="
"${PYTHON_BIN}" -m pytest "${PAPER_DIR}/03_code/tests"

echo "Reproducibility pipeline completed."
