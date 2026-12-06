<div align="center">

# 🧬 EvoScan
### Dual-Engine DNA Saturation Mutagenesis & Deep Mutational Scanning Visualizer
**Powered by Google DeepMind AlphaGenome Atlas & Genomic Foundation Models**

[![EvoScan](https://img.shields.io/badge/EvoScan-v1.3.1-blue?logo=dna&logoColor=white)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![AlphaGenome Atlas](https://img.shields.io/badge/Google%20DeepMind-AlphaGenome%20Atlas-4285F4?logo=google&logoColor=white)](https://deepmind.google.com/science/alphagenome/atlas)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/)
[![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Plotly](https://img.shields.io/badge/Visualization-Plotly-3F4F75?logo=plotly&logoColor=white)](https://plotly.com/)

*An open-source bioinformatics platform for in silico saturation mutagenesis and zero-shot variant effect prediction across human genomic loci and synthetic DNA.*

---

![EvoScan Main Interface](assets/01_input_overview.png)

</div>

---

## ⚡ What's New in v1.3.0: Reproducible CLI, PEP 621 Packaging & Dual-Engine Hardening

**EvoScan v1.3.0** upgrades the **Dual-Engine Architecture** (local genomic foundation models + **Google DeepMind AlphaGenome Atlas**) into an installable, scriptable research package and CLI (`evoscan` / `python -m evoscan.cli`), alongside the reproducible *Bioinformatics — Application Notes* benchmark suite (`benchmarks/application_note/`):

1. **🧬 Google DeepMind AlphaGenome Atlas (Human Genomic Loci GRCh38 via Cloud gRPC):**
   - **1-Megabase Context Window:** Integrates distal enhancers, silencers, and long-range 3D chromatin conformation.
   - **9,440 Multi-Omic Tracks & 18 Functional Modalities:** Captures 18 functional modalities in variant attribution (`top_modality`), with 10 selectable heatmap layers exposed in EvoScan's `MODALITY_OPTIONS` (`AVI_SCORE` + 9 single-modality scorers covering splicing, RNA-seq expression, DNase I hypersensitivity, ATAC-seq open chromatin, ChIP-TF, ChIP-Histone, AlphaMissense, Cactus conservation, and PhastCons 470-way conservation).
   - **Genome-Wide Calibrated Phred Scores ($0-70$):** Non-negative $-10 \log_{10}(1 - Q)$ scaling calibrated across all ~9 billion possible single nucleotide variants in the human genome.
   - **Direct Atlas Deep-Linking:** Each variant in the interactive table features a clickable deep-link button opening the official Google DeepMind multi-omic viewer for that specific mutation.
   - **Clinical & Biological Presets:** Instant loading for *HBB* promoter (`chr11:5227022-5227208`, canonical GRCh38 beta-thalassemia locus), *TP53* Exon 5 core, *BRCA1* splice donor, *CAPN3* Exon 10, *APOA1* TATA, and *BTK* SPI1 motif.

2. **🧪 Nucleotide Transformer, CUDA FP16 & Explicit Offline Bio-Physics:**
   - Zero-shot $\Delta\text{LLR}$ logit scoring on arbitrary DNA sequences without coordinate constraints, with CUDA FP16 `torch.amp.autocast("cuda", dtype=torch.float16)` acceleration (`--no-fp16` / `use_half_precision=False` to disable) and `transformers>=4.35.0,<5.0.0` compatibility pinning.
   - 6-mer non-overlapping tokenization with exact tensor sub-token alignment.
   - **Hardened Failure Semantics (No Silent Fallback):** Failed Hugging Face model loads and `score_sequence()` calls on unloaded models raise explicit `RuntimeError`s (surfaced via `st.error(...)` in the UI and non-zero exit in CLI).
   - **Explicit Deterministic Bio-Physics Engine (`simulation-biophysics-engine`):** Kimura 2-parameter + CpG islands heuristic using deterministic `hashlib.blake2b` scoring across processes.

3. **⌨️ Reproducible CLI & Standard Python Packaging (`pyproject.toml`, `evoscan/cli.py`):**
   - PEP 621 installable package (`pip install -e .`) exposing the `evoscan` console entrypoint (`python -m evoscan.cli`).
   - Scriptable batch scans exporting tidy long CSV (`--out-csv`), $4 \times L$ saturation matrices (`--out-wide-csv`), and hardware/runtime JSON telemetry (`--out-json` with `elapsed_seconds` and `peak_vram_mb`).

---

## 📸 Interactive Visualizations & Features

### 1. 2D Deep Mutational Scanning (DMS) Heatmap
Two-dimensional interactive saturation heatmap showing either calibrated **AVI Phred scores** ($0-70$) or log-likelihood ratio impact ($\Delta\text{LLR}$) for all single-nucleotide variants across every locus. White dot markers highlight the wild-type reference sequence.

### 2. Positional Vulnerability & Hotspot Profile
Identifies critical regulatory loci and hyper-sensitive positions with combined bar charts (peak mutation impact) and trend lines (mean positional vulnerability).

### 3. Substitution Matrix & Distribution
$4 \times 4$ transition/transversion substitution matrix ($A \to C, G, T$) and distribution histogram categorized by biological impact tiers.

### 4. Interactive Variant Table & AlphaGenome Atlas Deep-Links
Searchable and filterable variant catalog with real-time classification chips, mutation lookups (e.g. `A10G`), and direct **🔗 Explore in Atlas** deep-link buttons.

### 5. Open Data Export (Wide & Long CSV)
Export complete DMS matrices in both 2D wide format ($4 \times L$) and tidy long format (with genomic coordinates and Atlas URLs) for downstream pipelines in R/Bioconductor and Python.

---

## 🔬 Scoring Metrics & Mathematical Formulations

### AlphaGenome Variant Impact (AVI) Phred Score
For human genomic intervals queried via the AlphaGenome Atlas engine, each candidate variant is calibrated against the empirical genome-wide distribution:

$$\text{Phred} = -10 \log_{10}(1 - Q)$$

where $Q \in [0, 1]$ represents the genome-wide quantile score.

| AVI Phred Score | Quantile Tier | Biological Interpretation | UI Badge |
| :--- | :--- | :--- | :--- |
| $\text{Score} = 0.0$ | Baseline | **Wild-Type Reference** | 🟢 Reference |
| $\text{Score} < 5.0$ | Bottom 68% | **Tolerated / Neutral** | ⚪ Neutral |
| $5.0 \le \text{Score} < 10.0$ | Top 32% - 10% | **Mild Impact** | 🔵 Mild |
| $10.0 \le \text{Score} < 20.0$ | Top 10% - 1% | **Moderate Disruption** | 🟡 Moderate |
| $20.0 \le \text{Score} < 30.0$ | Top 1% - 0.1% | **High Disruption** | 🟠 High |
| $\text{Score} \ge 30.0$ | Top 0.1% | **Extremely Disruptive / Pathogenic** | 🔴 Extreme |

### Nucleotide Transformer Log-Likelihood Ratio ($\Delta\text{LLR}$)
For arbitrary DNA sequences scored via the local transformer engine:

$$\Delta \text{LLR}(j, m) = \log P_\mathcal{M}(x_j = m \mid \mathbf{x}_{\setminus j}) - \log P_\mathcal{M}(x_j = x_j^{\text{WT}} \mid \mathbf{x}_{\setminus j})$$

---

## 🔑 AlphaGenome API Key Configuration

To query Google DeepMind's AlphaGenome Atlas cloud service, users must provide their personal API key (free for academic research / Research Use Only).

1. **Obtain your personal API key:** [Google DeepMind AlphaGenome API Portal](https://deepmind.google.com/science/alphagenome/api).
2. **Option A (UI):** Paste your key directly in the EvoScan sidebar (masked with `••••••••`).
3. **Option B (Home `~/.env`):** Add `ALPHAGENOME_API_KEY="your_api_key"` to `~/.env` (consulted automatically by `AlphaGenomeEngine` / CLI only when `api_key=None` and `ALPHAGENOME_API_KEY` is unset; passing `api_key=""` explicitly skips `~/.env` lookup).
4. **Option C (Environment Variable):** Set `export ALPHAGENOME_API_KEY="your_api_key"` in your terminal.

> 📖 **Full Guide:** See [**`ALPHAGENOME_API_GUIDE.md`**](ALPHAGENOME_API_GUIDE.md) for detailed instructions, rate limits, and troubleshooting.

---

## 🏗️ Architecture Overview

```mermaid
flowchart TD
    UI["EvoScan Web Studio (Streamlit app.py)"]
    CLI["EvoScan CLI (evoscan / python -m evoscan.cli)"]
    
    subgraph "Engine Selector"
        UI -->|Mode 1: Human GRCh38| AG["evoscan.alphagenome_engine.AlphaGenomeEngine"]
        UI -->|Mode 2: Arbitrary DNA| NT["evoscan.model.EvoScanEngine (Nucleotide Transformer / Bio-Physics)"]
        CLI -->|--engine alphagenome| AG
        CLI -->|--engine local| NT
    end
    
    subgraph "AlphaGenome Atlas Cloud"
        AG -->|Personal API Key| gRPC["DeepMind Atlas gRPC Service"]
        gRPC -->|Dense Quantiles & SHAP| AG
        AG --> MatrixAG["4 x L Matrix (AVI Phred 0-70 / Modality)"]
    end
    
    subgraph "Local Foundation Models"
        NT -->|6-Mer Tokenizer + FP16 Autocast| Torch["PyTorch Logit Forward Pass / Explicit Bio-Physics"]
        Torch --> MatrixNT["4 x L Matrix (ΔLLR Logits)"]
    end
    
    subgraph "Visualizations & Reproducible Exports"
        MatrixAG --> Viz["evoscan.viz & Export Engine"]
        MatrixNT --> Viz
        Viz --> Heatmap["📊 2D Saturation Heatmap"]
        Viz --> Profile["📈 Positional Vulnerability Profile"]
        Viz --> Dist["🔄 Substitution Matrix & Histogram"]
        Viz --> Table["📋 Variant Table with Atlas Deep-Links"]
        Viz --> Export["📥 CSV & JSON Telemetry (--out-csv / --out-wide-csv / --out-json)"]
    end
```

---

## 🚀 Quick Start

### 1. Clone the Repository
```bash
git clone https://github.com/davide6600/EvoScan.git
cd EvoScan
```

### 2. Create and Activate Virtual Environment
```bash
python -m venv .venv

# Linux / macOS:
source .venv/bin/activate

# Windows (PowerShell):
.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies (PEP 621 Editable Package or Requirements)
```bash
# Recommended: install EvoScan package + CLI + pytest (dev extra)
pip install -e ".[dev]"

# Or install EvoScan CLI & runtime dependencies only:
# pip install -e .

# Or install runtime/test dependencies directly:
# pip install -r requirements.txt
```
> **Compatibility Note:** `transformers` is pinned to `>=4.35.0,<5.0.0` in both `pyproject.toml` and `requirements.txt` for verified Nucleotide Transformer v2 compatibility.

### 4. Run the Streamlit Application
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

### 5. Command-Line Interface (CLI)
After installing via `pip install -e .`, invoke either `evoscan` or `python -m evoscan.cli`:

```bash
# Local Nucleotide Transformer (CUDA FP16 autocast enabled by default)
evoscan --engine local \
  --sequence GGGCGGGACGGGGGCGGGGCGGGCGCTATAAAAGGCGGAGCTTG \
  --model-id InstaDeepAI/nucleotide-transformer-500m-human-ref \
  --mode marginal \
  --out-csv results_tidy.csv \
  --out-wide-csv results_wide.csv \
  --out-json run_meta.json

# Deterministic offline Bio-Physics engine (CPU, no Hugging Face download)
evoscan --engine local \
  --model-id simulation-biophysics-engine \
  --sequence ATGCATGCATGC \
  --out-csv biophysics_tidy.csv \
  --out-json biophysics_meta.json

# Google DeepMind AlphaGenome Atlas (GRCh38 HBB promoter preset)
evoscan --engine alphagenome \
  --region chr11:5227022-5227208 \
  --modality AVI_SCORE \
  --out-csv hbb_avi.csv \
  --out-json hbb_meta.json
```

**Supported CLI Flags:**
- `--engine {local,alphagenome}`: Scoring backend (`local` default).
- `--sequence` / `--fasta`: DNA sequence string or FASTA file path (for `--engine local`).
- `--model-id`: Hugging Face model ID or `'simulation-biophysics-engine'`.
- `--mode {marginal,masked}`: Local scoring mode (`marginal` 1-pass or `masked` per-6-mer MLM scan).
- `--device {auto,cuda,cpu}` & `--no-fp16`: Compute device selection and CUDA FP16 opt-out.
- `--region`, `--modality`, `--api-key`: GRCh38 `chr:start-end` interval, `MODALITY_OPTIONS` key, and optional AlphaGenome API key.
- `--out-csv`, `--out-wide-csv`, `--out-json`: Output paths for tidy variant table, $4 \times L$ matrix, and JSON telemetry (`elapsed_seconds`, `peak_vram_mb`, `model_loaded_from_hf`, `use_half_precision`, `sequence_length`, `variants_scored`).
- `-V`, `--version`: Print CLI version (`1.3.1`).

---

## 🧪 Automated Test Suite

EvoScan includes **38 automated tests** (**37 offline** unit/CLI/Streamlit smoke tests + **1 live** AlphaGenome Atlas gRPC integration test):

```bash
# Offline suite (37 passed, 1 live gRPC test deselected):
python -m pytest tests/ -k "not test_alphagenome_live_grpc_integration" -v

# Full suite (38 passed when ALPHAGENOME_API_KEY is set; otherwise 37 passed, 1 skipped):
python -m pytest tests/ -v
```

Tests cover:
- DNA IUPAC validation, FASTA parsing, and custom `metric_name` formatting (`tests/test_dna_utils.py`)
- Nucleotide Transformer 6-mer tensor alignment, context-length guard, deterministic `blake2b` heuristic scoring, and `RuntimeError` no-silent-fallback regression checks (`tests/test_model_scoring.py`)
- CLI argument validation, `--version`, FASTA/sequence scoring, CSV/JSON telemetry export, and `python -m evoscan.cli` execution (`tests/test_cli.py`)
- AlphaGenome coordinate parsing (`chr:start-end`), clinical preset & modality integrity, API key precedence (`resolve_api_key`), error surfacing, and live gRPC connectivity (`tests/test_alphagenome_engine.py`)
- Plotly figure generation across bidirectional $\Delta\text{LLR}$, sequential Phred, non-negative modality attributions, and degenerate `'N'` wild-type handling (`tests/test_visualization.py`)
- Streamlit web UI smoke tests via `AppTest` (`tests/test_app_smoke.py`)

---

## 📂 Repository Structure

```
EvoScan/
├── app.py                                 # Main Streamlit web application (Dual-Engine)
├── pyproject.toml                         # PEP 621 package metadata & 'evoscan' CLI entrypoint
├── requirements.txt                       # Python dependency specifications
├── CHANGELOG.md                           # Version history (Keep a Changelog / SemVer)
├── CITATION.cff                           # Machine-readable software citation metadata (Zenodo)
├── .gitignore                             # Environment, cache & packaging build exclusions
├── LICENSE                                # MIT License
├── README.md                              # Scientific & technical documentation
├── ALPHAGENOME_ATLAS_GUIDE.md             # Comprehensive AlphaGenome Atlas architectural guide
├── EVOSCAN_ALPHAGENOME_INTEGRATION.md     # Integration blueprint and Pros & Cons analysis
├── ALPHAGENOME_API_GUIDE.md               # User guide for Google DeepMind API key setup
├── evoscan/                               # Core Python package
│   ├── __init__.py                        # Package entry point, version & exports
│   ├── alphagenome_engine.py              # Google DeepMind AlphaGenome Atlas gRPC engine
│   ├── cli.py                             # Reproducible CLI (evoscan / python -m evoscan.cli)
│   ├── model.py                           # Nucleotide Transformer (CUDA FP16) & Bio-Physics engine
│   ├── utils.py                           # Sequence sanitizer, bio-stats, and Phred formatting
│   └── viz.py                             # Plotly 2D heatmaps and vulnerability profiles
├── benchmarks/                            # Reproducible benchmark suites
│   └── application_note/                  # Bioinformatics Application Note pipeline & Figure 1
├── sample_data/                           # Biological presets
│   └── sequences.json                     # Curated promoter, exon, and enhancer sequences
└── tests/                                 # Automated test suite (38 tests: 37 offline + 1 live gRPC)
    ├── test_alphagenome_engine.py         # AlphaGenome engine, presets & live gRPC tests
    ├── test_app_smoke.py                  # Streamlit AppTest UI smoke & regression tests
    ├── test_cli.py                        # CLI execution, validation & telemetry tests
    ├── test_dna_utils.py                  # DNA validation & FASTA tests
    ├── test_model_scoring.py              # Tensor alignment, determinism & no-fallback tests
    └── test_visualization.py              # Plotly chart generation tests
```

---

## 📚 References & Citations

1. **Avsec, Ž., *et al.*** (2026). *Advancing regulatory variant effect prediction with AlphaGenome*. **Nature**, 649(8099), 1206–1218.
2. **Dalla-Torre, H., Gonzalez, L., Mendoza-Revilla, J., *et al.*** (2025). *Nucleotide Transformer: building and evaluating robust foundation models for human genomics*. **Nature Methods**, 22(2), 287–297.
3. **Fowler, D. M., & Fields, S.** (2014). *Deep mutational scanning: a new style of protein and nucleic acid science*. **Nature Methods**, 11(8), 801–807.
4. **Cheng, J., *et al.*** (2023). *Accurate proteome-wide missense variant effect prediction with AlphaMissense*. **Science**, 381(6664), eadg7492.

---

## 📄 License

This project is licensed under the terms of the [MIT License](LICENSE).
