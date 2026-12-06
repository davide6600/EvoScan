# EvoScan Application Note — Reproducible Benchmark Suite

This directory contains the standalone, reproducible benchmark pipeline, unit tests, data provenance ledger, and publication figure scripts accompanying the **EvoScan** *Bioinformatics — Application Notes* manuscript (tagged with **EvoScan v1.3.0**).

## Contents

- `02_data/DATA_PROVENANCE.md` — SHA-256 checksums, MaveDB/Ensembl/UCSC provenance, and GRCh38 strand-mapping documentation.
- `02_data/processed/loci_manifest.json` — Verified genomic window coordinates (`HBB`, `SORT1`, 13 `BRCA1` exons/splice windows) and non-human *S. cerevisiae* `SUL1` promoter target sequence.
- `03_code/src/` — Pipeline modules:
  - `prepare_mavedb_data.py` — Downloads and normalizes MaveDB DMS/MPRA datasets (`00000018-a-1`, `00000029-a-1`, `00000097-0-2`, `00000009-a-1`) against GRCh38 (`Ensembl REST API`).
  - `fetch_ucsc_conservation.py` — Fetches `phyloP470wayBW` and `phastCons470way` evolutionary conservation baselines from UCSC Genome Browser.
  - `run_context_ablation.py` — Nucleotide Transformer context-window ablation (`187 bp` / `600 bp` / `1,000 bp` / `4,000 bp`) with latency and peak CUDA VRAM telemetry.
  - `run_brca1_diagnostic.py` — *BRCA1* SGE reading-frame and context-window diagnostic.
  - `run_benchmark.py` — Full 4-assay zero-shot benchmark across local Nucleotide Transformer FP16 models (`marginal` / `masked`), deterministic bio-physics baseline (`simulation-biophysics-engine`), UCSC conservation, and Google DeepMind AlphaGenome Atlas gRPC (`--include-alphagenome`).
  - `analyze_stats.py` — Clustered bootstrap confidence intervals and Benjamini–Hochberg FDR statistical comparisons.
  - `build_supplementary_tables.py` — Generates supplementary tables from processed CSV summaries.
- `03_code/tests/test_benchmark_pipeline.py` — Benchmark pipeline unit tests.
- `03_code/reproduce_all.sh` — End-to-end reproduction script.
- `03_code/pyproject.toml` & `03_code/requirements-frozen.txt` — Benchmark environment specification and frozen package manifest.
- `04_figures/scripts/make_figure1.py` & `plot_style.py` — Publication Figure 1 generator (600 DPI PNG & vector PDF).

## Setup

From the **EvoScan repository root**:

```bash
# 1. Install EvoScan in editable mode
pip install -e ".[dev]"

# 2. Install benchmark-specific dependencies (from benchmarks/application_note/03_code)
pip install -e benchmarks/application_note/03_code
# Or install exact frozen versions:
# pip install -r benchmarks/application_note/03_code/requirements-frozen.txt
```

For AlphaGenome Atlas cloud queries (`--include-alphagenome`), export your personal Research Use Only API key:

```bash
export ALPHAGENOME_API_KEY="your_api_key"
```

## Reproducing the Benchmark

Run all steps from `benchmarks/application_note/`:

```bash
# Full one-command pipeline
bash 03_code/reproduce_all.sh
```

Or execute individual stages from `benchmarks/application_note/`:

```bash
# 1. Benchmark unit tests (note: root `pytest` only collects EvoScan's `tests/`)
python -m pytest 03_code/tests -v

# 2. Prepare MaveDB & UCSC conservation caches
python 03_code/src/prepare_mavedb_data.py
python 03_code/src/fetch_ucsc_conservation.py

# 3. Context ablation & BRCA1 diagnostic
python 03_code/src/run_context_ablation.py
python 03_code/src/run_brca1_diagnostic.py

# 4. Full 4-assay benchmark, statistical analysis & Figure 1
python 03_code/src/run_benchmark.py --datasets HBB SORT1 BRCA1 SUL1 --include-alphagenome --timing-reps 3 --tag full
python 03_code/src/analyze_stats.py
python 04_figures/scripts/make_figure1.py
python 03_code/src/build_supplementary_tables.py
```

Raw MaveDB downloads and intermediate processed caches are intentionally excluded from the repository release archive to keep the distribution lightweight; running the steps above regenerates `02_data/raw/`, `02_data/processed/*.csv`, and `04_figures/output/fig1.{pdf,png}` reproducibly.
