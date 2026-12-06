# Changelog

All notable changes to **EvoScan** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.3.0] - 2026-12-05

### Added
- **Reproducible CLI (`evoscan/cli.py`) & PEP 621 Packaging (`pyproject.toml`):**
  - Added `evoscan` console script entrypoint (`python -m evoscan.cli`) supporting both `--engine local` (Nucleotide Transformer / explicit bio-physics) and `--engine alphagenome` (Google DeepMind AlphaGenome Atlas gRPC).
  - Added `--sequence`, `--fasta`, `--model-id`, `--mode {marginal,masked}`, `--device {auto,cuda,cpu}`, `--no-fp16`, `--region`, `--modality`, `--api-key`, `--out-csv`, `--out-wide-csv`, `--out-json`, and `-V` / `--version`.
  - Added structured JSON run telemetry (`elapsed_seconds`, `peak_vram_mb`, `model_loaded_from_hf`, `use_half_precision`, `sequence_length`, `variants_scored`).
  - Added `[project.urls]` (`Homepage`, `Repository`, `Issues`) to `pyproject.toml`.
- **CUDA FP16 Autocast (`evoscan/model.py`):**
  - Enabled `torch.amp.autocast("cuda", dtype=torch.float16)` (falling back to `contextlib.nullcontext()` when `use_half_precision=False`) around transformer forward passes in both `marginal` and `masked` scoring modes.
- **Citation & Application Note Reproducibility Suite (`CITATION.cff`, `benchmarks/application_note/`):**
  - Added `CITATION.cff` with author ORCID and Zenodo-compatible software citation metadata.
  - Added reproducible *Bioinformatics — Application Notes* benchmark pipeline, unit tests, data provenance ledger (`02_data/DATA_PROVENANCE.md`, `02_data/processed/loci_manifest.json`), and Figure 1 generator under `benchmarks/application_note/`.
- **Regression & CLI Test Suite (`tests/test_cli.py`, `tests/test_model_scoring.py`):**
  - Expanded automated test suite from 22 to 29 tests (28 offline unit/CLI tests + 1 live AlphaGenome gRPC integration test).
  - Added `test_simulation_engine_deterministic`, `test_invalid_model_raises_no_silent_fallback`, `test_score_sequence_unloaded_model_raises_no_silent_fallback`, and 4 CLI tests in `tests/test_cli.py`.

### Changed
- **No Silent Fallback on Model Load / Inference Failure (`evoscan/model.py`, `app.py`):**
  - `EvoScanEngine.load_model()` now raises `RuntimeError` instead of silently switching to `simulation-biophysics-engine` on Hugging Face loading errors.
  - `EvoScanEngine.score_sequence()` now raises `RuntimeError` if called when `not self._is_simulation` and model/tokenizer are unloaded.
  - `app.py` now invokes `get_inference_engine(selected_model_id)` inside the `try:` block so `RuntimeError` is caught and displayed via `st.error(...)`.
- **Deterministic Offline Bio-Physics Scoring (`evoscan/model.py`):**
  - Replaced Python's process-salted `hash(...)` in `_simulate_scores()` with `hashlib.blake2b(..., digest_size=8)` for reproducible cross-process scoring.
- **Canonical GRCh38 *HBB* Promoter Preset (`evoscan/alphagenome_engine.py`, `app.py`, `tests/test_alphagenome_engine.py`):**
  - Updated `GENOMIC_PRESETS["HBB Promoter (Beta-Globin TATA & CACC Core)"]` and UI/docstring/test examples from `chr11:5225720-5225780` to `chr11:5227022-5227208`.
- **Explicit Empty `api_key` Handling (`evoscan/alphagenome_engine.py`):**
  - Updated `AlphaGenomeEngine.__init__(api_key=...)` so passing `api_key=""` explicitly preserves `""` and skips `~/.env` lookup (`~/.env` is only checked when `api_key is None`).
- **Dependency Pinning (`requirements.txt`, `pyproject.toml`):**
  - Pinned `transformers>=4.35.0,<5.0.0` for verified PyTorch + Nucleotide Transformer v2 compatibility and added `scikit-learn>=1.5.0` and `pytest>=8.0.0`.
- **Documentation & Hygiene:**
  - Synchronized `README.md`, `ALPHAGENOME_API_GUIDE.md`, `ALPHAGENOME_ATLAS_GUIDE.md`, and `EVOSCAN_ALPHAGENOME_INTEGRATION.md` with `v1.3.0` behavior, CLI usage, `~/.env` precedence, canonical *HBB* coordinates, and 29-test suite.
  - Added packaging build exclusions (`*.egg-info/`, `build/`, `dist/`) to `.gitignore`.

## [1.2.0] - 2026-09-09

### Added
- **Dual-Engine Architecture with Google DeepMind AlphaGenome Atlas (`evoscan/alphagenome_engine.py`):**
  - Cloud gRPC integration for GRCh38 human genomic loci (`parse_genomic_region`, `AlphaGenomeEngine`, `format_atlas_url`) with AVI Phred calibration (`0–70`), 18-modality feature attribution, 6 clinical presets, and direct Atlas deep-links.
  - Sequential Phred heatmap/profile/distribution/substitution visualizations in `evoscan/viz.py`.
- **Documentation & English i18n:**
  - Added `ALPHAGENOME_ATLAS_GUIDE.md`, `ALPHAGENOME_API_GUIDE.md`, and `EVOSCAN_ALPHAGENOME_INTEGRATION.md`.
  - Translated UI, visualizations, error messages, and documentation to English.

## [1.0.0] - 2026-08-07

### Added
- Initial public release of **EvoScan**: Streamlit + Plotly zero-shot *in silico* deep mutational scanning visualizer powered by Nucleotide Transformer 6-mer masked language models (`marginal` and `masked` modes), DNA/FASTA utilities (`evoscan/utils.py`), curated presets (`sample_data/sequences.json`), and 14 core unit tests.
