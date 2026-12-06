# Changelog

All notable changes to **EvoScan** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.3.1] - 2026-12-06

### Added
- **Shared API Key Resolver (`evoscan.alphagenome_engine.resolve_api_key`)**: Unified API key precedence (`explicit arg > ALPHAGENOME_API_KEY env var > ~/.env`) across both `AlphaGenomeEngine` and the Streamlit UI (`app.py`).
- **GitHub Actions CI (`.github/workflows/ci.yml`)**: Automated lint (`ruff`), bytecode compilation, offline `pytest` suites (main + benchmark clean-checkout tests), CLI smoke check, and `python -m build` across Python `3.10`, `3.11`, and `3.12`.
- **Cross-Platform Line Endings (`.gitattributes`)**: Standardized LF line endings for scripts, Python sources, Markdown, and configs.
- **Expanded Regression & UI Smoke Tests (`tests/test_app_smoke.py`, `tests/`)**: Expanded automated test suite from 29 to **38 tests** (37 offline + 1 live gRPC), including Streamlit `AppTest` end-to-end smoke checks, `max_position_embeddings` guard, `resolve_api_key` precedence, non-masked init error diagnostics, custom `metric_name` formatting, and non-Phred modality visualizations.

### Fixed
- **Streamlit UI Hardening (`app.py`)**:
  - Excluded cloud-only `"alphagenome-atlas-grpc"` from the local foundation model dropdown (`not cfg.get("is_cloud", False)`).
  - Enabled `~/.env` key detection in the AlphaGenome sidebar via `resolve_api_key` while keeping the password field unpopulated.
  - Guarded `st.multiselect` default effect filters, `st.slider` Phred bounds when `max_phred < 5.0`, literal text search (`regex=False, na=False`), UTF-8 BOM FASTA uploads (`utf-8-sig` with `UnicodeDecodeError` handling), Top-3 hotspot sorting on secondary modalities, and dynamic `evoscan.__version__` display.
- **AlphaGenome Client Error Diagnostics & Visualization (`evoscan/alphagenome_engine.py`, `evoscan/viz.py`, `evoscan/utils.py`)**:
  - Surfaced `self._init_error` instead of misreporting `"Missing AlphaGenome API key"` when client initialization fails, with an explicit hint for `anndata`/`./.env` `extra_forbidden` conflicts.
  - Added `is_signed` support in `evoscan/viz.py` so non-negative AlphaGenome single-modality attributions render sequentially instead of as signed $\Delta\text{LLR}$, and skipped `'N'` reference bases in wild-type heatmap markers.
  - Honored custom `metric_name` in `format_results_to_dataframe()`.
- **Local Model & CLI Polish (`evoscan/model.py`, `evoscan/cli.py`)**:
  - Added `max_position_embeddings` context-length validation and `attention_mask` forwarding in `_score_masked_scan()`.
  - Set `prog="evoscan"` in `build_parser()` so `python -m evoscan.cli --version` outputs `evoscan 1.3.1`.
- **Clean-Checkout Benchmark Tests & Ruff Hygiene (`benchmarks/application_note/`, `tests/test_model_scoring.py`)**:
  - Fixed `F821` (`Tuple` import in `analyze_stats.py`) and removed all `F`/`E9`/`B`/`S110` Ruff findings across `app.py`, `evoscan/`, `tests/`, and `benchmarks/`.
  - Made `benchmarks/application_note/03_code/tests/test_benchmark_pipeline.py` safe on clean checkouts (skipping generated CSV/UCSC-cache/manuscript checks when absent instead of hitting the network or failing) and updated `reproduce_all.sh` and `.gitignore`.
  - Mocked Hugging Face `AutoTokenizer.from_pretrained` in `test_invalid_model_raises_no_silent_fallback` for fast offline execution.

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
