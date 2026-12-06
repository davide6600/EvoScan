"""
Unit tests for data normalization invariants, BRCA1 stratification, non-human SUL1
evaluation, position-clustered bootstrap CIs, and statistical helpers.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import requests

from run_benchmark import (
    _classify_scorer_group,
    _ensure_evoscan_importable,
    _normalize_evoscan_repo,
    _spearman_val,
    bootstrap_ci,
    compute_brca1_strata,
    evaluate_predictions,
    resolve_paper_path,
)
from prepare_mavedb_data import fetch_ensembl_grch38, load_cached_loci_sequences
from analyze_stats import bh_fdr, paired_auroc_diff_test, steiger_dependent_z_test
from fetch_ucsc_conservation import UCSC_TRACKS, fetch_or_load_ucsc_cache
from run_brca1_diagnostic import score_window_with_framing
from build_supplementary_tables import _escape_md_cell, _escape_md_code


def test_processed_datasets_manifest_invariants():
    paper_root = Path(__file__).resolve().parents[2]
    proc_dir = paper_root / "02_data" / "processed"
    manifest = json.loads((proc_dir / "loci_manifest.json").read_text(encoding="utf-8"))

    assert manifest["assembly"] == "GRCh38"
    expected = [
        ("HBB", 561, True),
        ("SORT1", 1790, True),
        ("BRCA1", 3893, True),
        ("SUL1", 1460, False),
    ]
    for ds_name, expected_n, expected_grch38 in expected:
        info = manifest["datasets"][ds_name]
        assert info["grch38_verified"] is expected_grch38
        assert info["human_grch38_eligible"] is expected_grch38
        assert info["n_snvs"] == expected_n
        for w in info["windows"]:
            assert w["length_bp"] <= 1000
            assert set(w["sequence_grch38_fwd"]).issubset({"A", "C", "G", "T"})

        rel_csv = info["processed_csv"]
        assert not Path(rel_csv).is_absolute(), f"{ds_name} processed_csv must be relative: {rel_csv}"
        assert "\\" not in rel_csv, f"{ds_name} processed_csv must use POSIX slashes: {rel_csv}"
        csv_path = resolve_paper_path(rel_csv, paper_root)
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            assert len(df) == expected_n
            assert (df["ref_grch38"] != df["alt_grch38"]).all()


def test_brca1_stratification_counts():
    proc_dir = Path(__file__).resolve().parents[2] / "02_data" / "processed"
    csv_path = proc_dir / "brca1_variants.csv"
    if not csv_path.exists():
        pytest.skip("Generated brca1_variants.csv not present on clean checkout; run prepare_mavedb_data.py first.")
    df = pd.read_csv(csv_path)
    strata = {name: int(mask.sum()) for name, mask in compute_brca1_strata(df)}
    assert strata["Coding_Exonic"] == 2803
    assert strata["UTR5_Exonic"] == 56
    assert strata["Exonic_All"] == 2859
    assert strata["Intronic/Splice"] == 1034
    assert strata["Missense"] == 2077
    assert strata["Exonic_All"] + strata["Intronic/Splice"] == 3893


def test_evaluate_predictions_monotonic_and_sul1():
    df_hbb = pd.DataFrame(
        {
            "window_id": ["w1"] * 8,
            "pos_1based": [1, 1, 2, 2, 3, 3, 4, 4],
            "score": [-2.0, -1.5, -0.2, 0.1, 0.0, -1.8, -0.1, 0.2],
            "abs_score": [2.0, 1.5, 0.2, 0.1, 0.0, 1.8, 0.1, 0.2],
            "p_value": [0.001, 0.002, 0.5, 0.6, 0.9, 0.001, 0.7, 0.4],
            "is_functional_p05": [1, 1, 0, 0, 0, 1, 0, 0],
            "pred_raw": [-3.0, -2.5, -0.3, -0.1, 0.0, -2.8, -0.2, -0.05],
        }
    )
    metrics = evaluate_predictions(df_hbb, "HBB", is_phred=False, n_bootstrap=200, seed=42)
    assert metrics["auroc"] == 1.0
    assert metrics["spearman_abs"] > 0.8
    assert "[" in metrics["auroc_cluster_ci95"]

    df_sul1 = pd.DataFrame(
        {
            "window_id": ["SUL1_locus"] * 8,
            "pos_1based": [1, 2, 3, 4, 5, 6, 7, 8],
            "score": [-0.08, -0.06, -0.01, 0.005, 0.06, -0.07, -0.01, 0.01],
            "abs_score": [0.08, 0.06, 0.01, 0.005, 0.06, 0.07, 0.01, 0.01],
            "is_effect_5pct": [1, 1, 0, 0, 1, 1, 0, 0],
            "pred_raw": [-1.2, -0.9, -0.1, 0.05, 1.1, -1.0, -0.08, 0.02],
        }
    )
    m_sul1 = evaluate_predictions(df_sul1, "SUL1", is_phred=False, n_bootstrap=200, seed=42)
    assert m_sul1["binary_target"] == "|score|>=0.05"
    assert m_sul1["auroc"] == 1.0


def test_bootstrap_ci_and_clustered_bounds():
    rng = np.random.default_rng(42)
    x = rng.normal(size=60)
    y = x + rng.normal(scale=0.2, size=60)
    clusters = np.repeat(np.arange(20), 3)
    est, lo, hi = bootstrap_ci(x, y, _spearman_val, n_resamples=200, seed=42)
    _, clo, chi = bootstrap_ci(x, y, _spearman_val, n_resamples=200, seed=42, cluster_ids=clusters)
    assert lo <= est <= hi
    assert clo <= est <= chi


def test_bh_fdr_paired_auroc_and_steiger():
    adj = bh_fdr([1e-12, 0.04, 0.5])
    assert len(adj) == 3
    assert 0.0 < adj[0] <= adj[1] <= adj[2] <= 1.0
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    sa = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9])
    sb = np.array([0.4, 0.3, 0.5, 0.2, 0.5, 0.6, 0.4, 0.7])
    clusters = np.array([1, 1, 2, 2, 3, 3, 4, 4])
    res = paired_auroc_diff_test(y, sa, sb, n_bootstrap=200, seed=42, cluster_ids=clusters)
    assert res["delta_metric"] > 0.0
    assert res["cluster_p_value"] > 0.0

    st = steiger_dependent_z_test(np.arange(20, dtype=float), np.arange(20, dtype=float) + 0.1, np.zeros(20))
    assert st["p_value"] > 0.0


def test_no_hardcoded_windows_paths():
    paper_root = Path(__file__).resolve().parents[2]
    win_path_re = re.compile(
        r"(?:^|[^A-Za-z0-9_])[A-Za-z]:\\|Google\s+Antigravity",
        re.IGNORECASE,
    )
    targets = []
    for rel_dir in ("03_code/src", "03_code/tests", "04_figures/scripts"):
        d = paper_root / rel_dir
        if d.is_dir():
            targets.extend(p for p in d.rglob("*.py") if p.is_file())
    for rel_file in ("03_code/reproduce_all.sh", "03_code/pyproject.toml"):
        p = paper_root / rel_file
        if p.is_file():
            targets.append(p)
    proc_dir = paper_root / "02_data" / "processed"
    for p in proc_dir.rglob("*"):
        if p.is_file() and p.suffix in {".json", ".csv"}:
            targets.append(p)

    violations = []
    for p in targets:
        if any(part in {".venv", "__pycache__", ".pytest_cache"} for part in p.parts):
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        for lineno, line in enumerate(text.splitlines(), start=1):
            if win_path_re.search(line):
                violations.append(f"{p.relative_to(paper_root).as_posix()}:{lineno}: {line.strip()[:120]}")

    assert not violations, "Hardcoded Windows/local paths detected:\n" + "\n".join(violations)


def test_evoscan_portability_resolver(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    fake_repo = tmp_path / "EvoScan"
    (fake_repo / "evoscan").mkdir(parents=True)
    (fake_repo / "evoscan" / "__init__.py").write_text("", encoding="utf-8")

    # 1. Explicit --evoscan-repo argument
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.delenv("EVOSCAN_REPO", raising=False)
    _ensure_evoscan_importable(fake_repo)
    assert str(fake_repo.resolve()) in sys.path

    # 2. EVOSCAN_REPO environment variable fallback
    monkeypatch.setattr(sys, "path", [p for p in sys.path if p != str(fake_repo.resolve())])
    monkeypatch.setenv("EVOSCAN_REPO", str(fake_repo))
    _ensure_evoscan_importable(None)
    assert str(fake_repo.resolve()) in sys.path

    # 3. Invalid explicit path raises RuntimeError
    bad_dir = tmp_path / "not_evoscan"
    bad_dir.mkdir()
    with pytest.raises(RuntimeError, match="Invalid --evoscan-repo path"):
        _ensure_evoscan_importable(bad_dir)

    # 4. Neither arg, env var, nor installed package raises ImportError
    orig_find_spec = importlib.util.find_spec
    monkeypatch.delenv("EVOSCAN_REPO", raising=False)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    with pytest.raises(ImportError, match="EVOSCAN_REPO"):
        _ensure_evoscan_importable(None)

    # 5. Empty or whitespace-only --evoscan-repo normalizes to None and falls back cleanly
    assert _normalize_evoscan_repo("") is None
    assert _normalize_evoscan_repo("   ") is None
    assert _normalize_evoscan_repo(None) is None
    assert _normalize_evoscan_repo(str(fake_repo)) == fake_repo
    with pytest.raises(ImportError, match="EVOSCAN_REPO"):
        _ensure_evoscan_importable("")
    monkeypatch.setenv("EVOSCAN_REPO", str(fake_repo))
    monkeypatch.setattr(sys, "path", [p for p in sys.path if p != str(fake_repo.resolve())])
    monkeypatch.setattr(importlib.util, "find_spec", orig_find_spec)
    _ensure_evoscan_importable("   ")
    assert str(fake_repo.resolve()) in sys.path

    # 6. Relative vs absolute path resolution
    paper_root = Path(__file__).resolve().parents[2]
    assert resolve_paper_path("02_data/processed/hbb_variants.csv", paper_root) == (
        paper_root / "02_data" / "processed" / "hbb_variants.csv"
    )
    abs_p = (tmp_path / "x.csv").resolve()
    assert resolve_paper_path(abs_p, paper_root) == abs_p


def test_scorer_group_classification_and_six_frame_alignment():
    assert _classify_scorer_group("alphagenome-atlas-grpc", "AVI_SCORE") == "avi_global"
    assert _classify_scorer_group("alphagenome-atlas-grpc", "PHASTCONS_470_WAY") == "avi_internal_shap_attribution"
    assert _classify_scorer_group("alphagenome-atlas-grpc", "CACTUS_241_WAY") == "avi_internal_shap_attribution"
    assert _classify_scorer_group("alphagenome-atlas-grpc", "MAX_ABS_DNASE") == "avi_feature_importance"
    assert _classify_scorer_group("ucsc-hg38-rest", "phyloP470wayBW") == "ucsc_raw_conservation"
    assert _classify_scorer_group("ucsc-hg38-rest", "phastCons470way") == "ucsc_raw_conservation"

    class _DummyPosEngine:
        def score_sequence(self, seq: str, mode: str = "marginal"):
            # Encode base's original 0-based position in `seq` (A=0, C=1, G=2, T=3) or value = position index
            mat = np.zeros((4, len(seq)), dtype=np.float32)
            for idx, ch in enumerate(seq):
                val = float({"A": 1, "C": 2, "G": 3, "T": 4}[ch])
                mat[:, idx] = val
            return mat, {}

    dummy = _DummyPosEngine()
    full_seq = "ACGTACGTACGTACGTACGTACGTACGTAC"  # 30 bp
    offset = 8
    native_len = 14
    avg_mat, counts = score_window_with_framing(
        engine=dummy,
        sequence=full_seq,
        mode="marginal",
        offset=offset,
        native_len=native_len,
        six_frame=True,
    )
    assert avg_mat.shape == (4, native_len)
    assert np.all(counts == 6)
    expected_vals = np.array([{"A": 1, "C": 2, "G": 3, "T": 4}[c] for c in full_seq[offset : offset + native_len]])
    assert np.allclose(avg_mat[0], expected_vals)


def test_ucsc_cache_offline_invariants():
    paper_root = Path(__file__).resolve().parents[2]
    proc_dir = paper_root / "02_data" / "processed"
    cache_dir = proc_dir / "ucsc_cache"
    if not cache_dir.is_dir() or len(list(cache_dir.glob("*_ucsc_conservation.csv.gz"))) < 15:
        pytest.skip("Generated UCSC cache not present on clean checkout; run fetch_ucsc_conservation.py first.")
    manifest = json.loads((proc_dir / "loci_manifest.json").read_text(encoding="utf-8"))
    human_windows = []
    for ds_name in ("HBB", "SORT1", "BRCA1"):
        human_windows.extend(manifest["datasets"][ds_name]["windows"])
    assert len(human_windows) == 15

    df, fetch_s, cache_hits, logs = fetch_or_load_ucsc_cache(human_windows, cache_dir, force_refresh=False)
    assert cache_hits == 15
    assert fetch_s == 0.0
    assert len(logs) == 15
    assert len(df) == sum(int(w["length_bp"]) for w in human_windows)
    for track in UCSC_TRACKS:
        assert track in df.columns
    for row in logs:
        if row["window_id"] != "SORT1_locus":
            assert row["missing_phyloP"] == 0
            assert row["missing_phastCons"] == 0
        else:
            assert row["missing_phyloP"] <= 2
            assert row["missing_phastCons"] <= 2


def test_supplementary_tables_markdown_pipe_escaping():
    assert _escape_md_cell("Steiger Z (|dLLR| vs exp)") == r"Steiger Z (\|dLLR\| vs exp)"
    assert _escape_md_code("a|b") == r"a`\|`b"
    assert _escape_md_cell(float("nan")) == "NA"


def test_supplementary_material_qmd_pipe_integrity():
    paper_root = Path(__file__).resolve().parents[2]
    qmd_path = paper_root / "05_manuscript" / "supplementary" / "supplementary_material.qmd"
    if not qmd_path.exists():
        pytest.skip("Generated supplementary_material.qmd not present on clean checkout; run build_supplementary_tables.py first.")
    lines = qmd_path.read_text(encoding="utf-8").splitlines()

    # Every Markdown table row must have the exact same unescaped pipe count (outside inline math $...$)
    # as its table header, and no unescaped |dLLR| may appear inside a table row.
    expected_unescaped_pipes = None
    table_count = 0
    escaped_dllr_rows = 0
    for lineno, line in enumerate(lines, start=1):
        if line.startswith("|"):
            assert "|dLLR|" not in line, f"Unescaped |dLLR| in table row at line {lineno}"
            if r"\|dLLR\|" in line:
                escaped_dllr_rows += 1
            stripped_math = re.sub(r"\$[^$]+\$", "", line)
            unescaped = len(re.findall(r"(?<!\\)\|", stripped_math))
            if expected_unescaped_pipes is None:
                expected_unescaped_pipes = unescaped
                table_count += 1
            else:
                assert unescaped == expected_unescaped_pipes, (
                    f"Column count mismatch at line {lineno}: expected {expected_unescaped_pipes} pipes, got {unescaped}"
                )
        else:
            expected_unescaped_pipes = None

    assert table_count == 5
    assert escaped_dllr_rows == 9


def test_prepare_mavedb_offline_ensembl_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    manifest_file = tmp_path / "loci_manifest.json"
    sample_seq = "ACGTACGTAC"
    manifest_payload = {
        "assembly": "GRCh38",
        "datasets": {
            "HBB": {
                "human_grch38_eligible": True,
                "windows": [
                    {
                        "window_id": "HBB_locus",
                        "chrom": "chr11",
                        "start_1based": 100,
                        "end_1based": 109,
                        "length_bp": 10,
                        "sequence_grch38_fwd": sample_seq,
                    }
                ],
            },
            "SUL1": {
                "human_grch38_eligible": False,
                "windows": [
                    {
                        "window_id": "SUL1_locus",
                        "chrom": "sacCer_SUL1_promoter",
                        "start_1based": 1,
                        "end_1based": 4,
                        "length_bp": 4,
                        "sequence_grch38_fwd": "ACGT",
                    }
                ],
            },
        },
    }
    manifest_file.write_text(json.dumps(manifest_payload), encoding="utf-8")

    cached = load_cached_loci_sequences(manifest_file)
    assert cached == {("chr11", 100, 109): sample_seq}

    def _fail_get(*args, **kwargs):
        raise requests.ConnectionError("Simulated offline environment")

    monkeypatch.setattr(requests, "get", _fail_get)

    # 1. Explicit offline mode reads cached sequence without network call
    assert fetch_ensembl_grch38("11", 100, 109, cached_windows=cached, offline=True) == sample_seq

    # 2. Automatic fallback when Ensembl REST raises RequestException
    with pytest.warns(RuntimeWarning, match="falling back to cached sequence"):
        assert fetch_ensembl_grch38("chr11", 100, 109, cached_windows=cached, offline=False) == sample_seq

    # 3. Missing window fails cleanly in both offline and online-fallback modes
    with pytest.raises(RuntimeError, match="Offline mode requested"):
        fetch_ensembl_grch38("11", 200, 209, cached_windows=cached, offline=True)
    with pytest.raises(requests.ConnectionError):
        fetch_ensembl_grch38("11", 200, 209, cached_windows=cached, offline=False)

    # 4. Real processed loci_manifest.json populates all 15 GRCh38 human windows
    real_manifest = Path(__file__).resolve().parents[2] / "02_data" / "processed" / "loci_manifest.json"
    real_cached = load_cached_loci_sequences(real_manifest)
    assert len(real_cached) == 15
    assert fetch_ensembl_grch38("11", 5227022, 5227208, cached_windows=real_cached, offline=True)[:10] == "GGTGTCTGTT"
