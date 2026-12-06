"""
Reproducible Zero-Shot Saturation Mutagenesis Benchmark Runner for EvoScan.
Evaluates EvoScanEngine (Nucleotide Transformer FP16 marginal/masked + biophysical
heuristic baseline) and AlphaGenomeEngine (AVI_SCORE + AVI_SCORE_FEATURE_IMPORTANCE
attributions via a single cached gRPC query_interval call per window) across:
  - Human GRCh38 MaveDB datasets (HBB promoter, SORT1 enhancer, BRCA1 SGE)
  - Non-human MaveDB external control (S. cerevisiae SUL1 promoter; AlphaGenome N/A)
Includes median-of-3 warm timing, position-clustered + SNV-level bootstrap CIs,
BRCA1 clean Coding/Missense/5'-UTR/Intronic stratification, and naive 50/50 rank
fusion framed as a negative control.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

ALPHABET = ["A", "C", "G", "T"]

DEFAULT_MODELS = [
    "InstaDeepAI/nucleotide-transformer-v2-100m-multi-species",
    "InstaDeepAI/nucleotide-transformer-v2-500m-multi-species",
    "InstaDeepAI/nucleotide-transformer-500m-human-ref",
    "simulation-biophysics-engine",
]

MECHANISTIC_MODALITIES_TO_EVAL = [
    "MAX_ABS_RNA_SEQ",
    "MAX_ABS_DNASE",
    "MAX_ABS_CHIP_TF",
    "MERGED_SPLICING",
    "ALPHAMISSENSE",
    "PHASTCONS_470_WAY",
    "CACTUS_241_WAY",
]

INTRON_HGVS_REGEX = r"c\.-?\d+[+-]\d+"
UTR5_EXONIC_REGEX = r"^NM_007294\.3:c\.-\d+[ACGT]>[ACGT]$"


def _normalize_evoscan_repo(evoscan_repo: Optional[str | Path]) -> Optional[Path]:
    """Normalize empty or whitespace-only --evoscan-repo values to None."""
    if evoscan_repo is None:
        return None
    if isinstance(evoscan_repo, str):
        stripped = evoscan_repo.strip()
        return Path(stripped) if stripped else None
    return evoscan_repo


def _ensure_evoscan_importable(evoscan_repo: Optional[str | Path] = None) -> None:
    """
    Ensure the `evoscan` package is importable via:
      1) explicit `--evoscan-repo` CLI path,
      2) `EVOSCAN_REPO` environment variable, or
      3) standard installed Python package (`importlib.util.find_spec("evoscan")`).
    """
    evoscan_repo = _normalize_evoscan_repo(evoscan_repo)
    candidate: Optional[Path] = None
    source_label = ""
    if evoscan_repo is not None:
        candidate = evoscan_repo.expanduser().resolve()
        source_label = "--evoscan-repo"
    else:
        env_repo = os.environ.get("EVOSCAN_REPO", "").strip()
        if env_repo:
            candidate = Path(env_repo).expanduser().resolve()
            source_label = "EVOSCAN_REPO"

    if candidate is not None:
        if not candidate.is_dir() or not (candidate / "evoscan").is_dir():
            raise RuntimeError(
                f"Invalid {source_label} path '{candidate}': expected an EvoScan repository directory "
                "containing an 'evoscan/' package folder."
            )
        repo_str = str(candidate)
        if repo_str not in sys.path:
            sys.path.insert(0, repo_str)
        if importlib.util.find_spec("evoscan") is None:
            raise ImportError(
                f"Added '{repo_str}' from {source_label} to sys.path, but 'evoscan' could not be imported."
            )
        return

    if importlib.util.find_spec("evoscan") is not None:
        return

    raise ImportError(
        "Could not locate the 'evoscan' package. Install EvoScan (e.g., `pip install -e <path/to/EvoScan>` "
        "or `pip install evoscan`), set the EVOSCAN_REPO environment variable, or pass --evoscan-repo <path>."
    )


def resolve_paper_path(raw_path: str | Path, paper_root: Path) -> Path:
    """Resolve a manifest path relative to `paper_root` when not already absolute."""
    p = Path(raw_path)
    return p if p.is_absolute() else (paper_root / p)


def _read_key_from_dotenv(dotenv_path: Path) -> str:
    if not dotenv_path.exists():
        return ""
    for line in dotenv_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("ALPHAGENOME_API_KEY="):
            val = line.split("=", 1)[1].strip().strip("\"'")
            if val:
                return val
    return ""


def _classify_scorer_group(engine: str, mode: str) -> str:
    if engine == "alphagenome-atlas-grpc":
        if mode == "AVI_SCORE":
            return "avi_global"
        if mode in ("PHASTCONS_470_WAY", "CACTUS_241_WAY"):
            return "avi_internal_shap_attribution"
        return "avi_feature_importance"
    if engine == "ucsc-hg38-rest":
        return "ucsc_raw_conservation"
    if engine == "dual-engine-ensemble":
        return "negative_control_naive_fusion"
    if engine == "simulation-biophysics-engine":
        return "biophysics_heuristic"
    return "glm_zero_shot"


def _spearman_val(a: np.ndarray, b: np.ndarray) -> float:
    if np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(spearmanr(a, b).statistic)


def bootstrap_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_resamples: int = 2000,
    seed: int = 42,
    cluster_ids: Optional[np.ndarray] = None,
) -> Tuple[float, float, float]:
    """
    Computes point estimate and 95% percentile bootstrap CI.
    If cluster_ids is provided, resamples whole positional clusters with replacement
    to account for multiple alleles per nucleotide site and local k-mer correlation.
    """
    is_clf = metric_fn in (roc_auc_score, average_precision_score)
    if len(y_true) == 0 or (is_clf and len(np.unique(y_true)) < 2):
        return float("nan"), float("nan"), float("nan")

    point = float(metric_fn(y_true, y_score))
    rng = np.random.default_rng(seed)
    vals: List[float] = []

    if cluster_ids is None:
        n = len(y_true)
        for _ in range(n_resamples):
            idx = rng.integers(0, n, size=n)
            yt = y_true[idx]
            if is_clf and len(np.unique(yt)) < 2:
                continue
            val = float(metric_fn(yt, y_score[idx]))
            if not np.isnan(val):
                vals.append(val)
    else:
        _, inverse = np.unique(cluster_ids, return_inverse=True)
        order = np.argsort(inverse)
        yt_sorted = y_true[order]
        ys_sorted = y_score[order]
        inv_sorted = inverse[order]
        split_pts = np.flatnonzero(np.diff(inv_sorted)) + 1
        starts = np.concatenate(([0], split_pts))
        ends = np.concatenate((split_pts, [len(yt_sorted)]))
        n_clusters = len(starts)
        cluster_slices = [slice(int(s), int(e)) for s, e in zip(starts, ends, strict=True)]
        for _ in range(n_resamples):
            drawn = rng.integers(0, n_clusters, size=n_clusters)
            yt = np.concatenate([yt_sorted[cluster_slices[c]] for c in drawn])
            if is_clf and len(np.unique(yt)) < 2:
                continue
            ys = np.concatenate([ys_sorted[cluster_slices[c]] for c in drawn])
            val = float(metric_fn(yt, ys))
            if not np.isnan(val):
                vals.append(val)

    if not vals:
        return point, float("nan"), float("nan")
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return point, float(lo), float(hi)


def score_local_model_on_dataset(
    model_id: str,
    mode: str,
    dataset_name: str,
    variants_df: pd.DataFrame,
    windows: List[Dict[str, Any]],
    device: str,
    use_fp16: bool,
    timing_reps: int = 3,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Runs EvoScanEngine across all genomic windows for a dataset.
    Latency is reported as the median across `timing_reps` warm runs following
    an explicit warmup pass.
    """
    from evoscan.model import EvoScanEngine

    is_sim = model_id == "simulation-biophysics-engine"
    engine = EvoScanEngine(
        model_id=model_id,
        device=device,
        use_half_precision=use_fp16,
    )

    use_cuda = (device == "cuda") and torch.cuda.is_available() and (not is_sim)
    if use_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    t_load0 = time.perf_counter()
    loaded = engine.load_model()
    if use_cuda:
        torch.cuda.synchronize()
    load_s = time.perf_counter() - t_load0

    if not is_sim and (not loaded or engine._is_simulation):
        raise RuntimeError(f"Failed to load Hugging Face model '{model_id}' on device '{device}'.")

    # Explicit warmup pass in target mode before timing
    if use_cuda:
        _ = engine.score_sequence("ATGCATGCATGCATGCATGCATGCATGCAT", mode=mode)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    n_reps = max(1, int(timing_reps))
    rep_durations: List[float] = []
    max_vram_mb = 0.0
    first_pass_matrices: Dict[str, np.ndarray] = {}

    for rep in range(n_reps):
        if use_cuda:
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        rep_s = 0.0
        for w in windows:
            seq = w["sequence_grch38_fwd"]
            wid = w["window_id"]
            if use_cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            matrix, _ = engine.score_sequence(seq, mode=mode)
            if use_cuda:
                torch.cuda.synchronize()
                peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
                max_vram_mb = max(max_vram_mb, peak_mb)
            rep_s += time.perf_counter() - t0
            if rep == 0:
                first_pass_matrices[wid] = matrix
        rep_durations.append(rep_s)

    del engine
    if use_cuda:
        torch.cuda.empty_cache()

    pred_rows: List[Dict[str, Any]] = []
    for w in windows:
        seq = w["sequence_grch38_fwd"]
        wid = w["window_id"]
        matrix = first_pass_matrices[wid]
        for pos_idx in range(len(seq)):
            local_pos = pos_idx + 1
            for b_idx, alt_base in enumerate(ALPHABET):
                pred_rows.append(
                    {
                        "window_id": wid,
                        "local_pos_1based": local_pos,
                        "alt_grch38": alt_base,
                        "pred_raw": float(matrix[b_idx, pos_idx]),
                    }
                )

    pred_df = pd.DataFrame(pred_rows)
    merged = variants_df.merge(
        pred_df, on=["window_id", "local_pos_1based", "alt_grch38"], how="inner"
    )
    if len(merged) != len(variants_df):
        raise RuntimeError(
            f"{dataset_name} ({model_id}): matched {len(merged)}/{len(variants_df)} variants."
        )

    med_s = float(np.median(rep_durations))
    min_s = float(np.min(rep_durations))
    max_s = float(np.max(rep_durations))
    col_key = f"{model_id.split('/')[-1]}__{mode}"
    telemetry = {
        "dataset": dataset_name,
        "engine": model_id,
        "mode": mode,
        "scorer_group": _classify_scorer_group(model_id, mode),
        "col_key": col_key,
        "device": device if not is_sim else "cpu",
        "fp16": bool(use_fp16 and not is_sim and device == "cuda"),
        "load_seconds": round(load_s, 3),
        "timing_reps": n_reps,
        "inference_seconds": round(med_s, 4),
        "inference_min_max_s": f"[{min_s:.4f}, {max_s:.4f}]",
        "ms_per_variant": round((med_s * 1000.0) / max(len(merged), 1), 3),
        "peak_vram_mb": round(max_vram_mb, 2),
        "n_windows": len(windows),
        "n_variants": int(len(merged)),
    }
    return merged, telemetry


def fetch_or_load_alphagenome_cache(
    windows: List[Dict[str, Any]],
    cache_dir: Path,
    evoscan_repo: Optional[Path] = None,
    force_refresh: bool = False,
) -> Tuple[Optional[pd.DataFrame], float, int, List[Dict[str, Any]]]:
    """
    Fetches AVI_SCORE and all AVI_SCORE_FEATURE_IMPORTANCE tracks via a single
    query_interval gRPC call per window, caching complete results to disk so
    subsequent runs require zero gRPC calls unless force_refresh=True.
    """
    from evoscan.alphagenome_engine import AlphaGenomeEngine

    evoscan_repo = _normalize_evoscan_repo(evoscan_repo)
    cache_dir.mkdir(parents=True, exist_ok=True)
    api_key = os.environ.get("ALPHAGENOME_API_KEY", "").strip()
    if not api_key and evoscan_repo is not None:
        api_key = _read_key_from_dotenv(evoscan_repo.expanduser().resolve() / ".env")
    if not api_key:
        env_repo = os.environ.get("EVOSCAN_REPO", "").strip()
        if env_repo:
            api_key = _read_key_from_dotenv(Path(env_repo).expanduser().resolve() / ".env")
    if not api_key:
        api_key = _read_key_from_dotenv(Path(__file__).resolve().parents[1] / ".env")

    ag_engine: Optional[AlphaGenomeEngine] = None
    all_dfs: List[pd.DataFrame] = []
    window_logs: List[Dict[str, Any]] = []
    total_s = 0.0
    cache_hits = 0

    for w in windows:
        wid = w["window_id"]
        cache_csv = cache_dir / f"{wid}__all_modalities.csv.gz"
        if cache_csv.exists() and not force_refresh:
            t_c0 = time.perf_counter()
            w_df = pd.read_csv(cache_csv)
            c_s = time.perf_counter() - t_c0
            all_dfs.append(w_df)
            cache_hits += 1
            window_logs.append(
                {
                    "window_id": wid,
                    "chrom": w["chrom"],
                    "length_bp": int(w["length_bp"]),
                    "source": "disk_cache",
                    "elapsed_seconds": round(c_s, 4),
                    "n_cached_variants": int(len(w_df)),
                }
            )
            continue

        if ag_engine is None:
            ag_engine = AlphaGenomeEngine(api_key=api_key)
            if not ag_engine.configured or not ag_engine.client:
                print(f"[WARN] AlphaGenome API key unavailable and cache missing for {wid}.")
                return None, 0.0, cache_hits, window_logs

        from alphagenome.data import genome

        chrom = w["chrom"]
        start_1 = int(w["start_1based"])
        end_1 = int(w["end_1based"])
        interval = genome.Interval(chromosome=chrom, start=start_1 - 1, end=end_1)

        t0 = time.perf_counter()
        res = ag_engine.client.query_interval(
            interval,
            requested_scorers=["AVI_SCORE", "AVI_SCORE_FEATURE_IMPORTANCE"],
            progress_bar=False,
        )
        call_s = time.perf_counter() - t0
        total_s += call_s

        avi_adata = res["AVI_SCORE"]
        fi_adata = res.get("AVI_SCORE_FEATURE_IMPORTANCE")
        variants = avi_adata.obs["variant"].tolist()
        quantiles = (
            avi_adata.layers["quantiles"]
            if (hasattr(avi_adata, "layers") and avi_adata.layers and "quantiles" in avi_adata.layers)
            else avi_adata.X
        )

        feat_names: List[str] = []
        if fi_adata is not None:
            if hasattr(fi_adata, "var") and fi_adata.var is not None and "name" in fi_adata.var.columns:
                feat_names = fi_adata.var["name"].tolist()
            elif hasattr(fi_adata, "var_names"):
                feat_names = list(fi_adata.var_names)

        recs: List[Dict[str, Any]] = []
        for idx, var in enumerate(variants):
            alt_base = str(var.alternate_bases)
            if alt_base not in ALPHABET:
                continue
            q_val = quantiles[idx][0] if hasattr(quantiles[idx], "__getitem__") else quantiles[idx]
            phred = -10.0 * math.log10(max(1e-7, 1.0 - float(q_val)))
            rec: Dict[str, Any] = {
                "window_id": wid,
                "local_pos_1based": int(var.position) - start_1 + 1,
                "pos_1based": int(var.position),
                "ref_grch38": str(var.reference_bases),
                "alt_grch38": alt_base,
                "AVI_SCORE": phred,
            }
            if fi_adata is not None and idx < fi_adata.X.shape[0] and feat_names:
                fi_row = fi_adata.X[idx]
                for j, fname in enumerate(feat_names):
                    rec[fname] = float(fi_row[j])
            recs.append(rec)

        w_df = pd.DataFrame(recs)
        w_df.to_csv(cache_csv, index=False, compression="gzip")
        all_dfs.append(w_df)
        window_logs.append(
            {
                "window_id": wid,
                "chrom": chrom,
                "length_bp": int(w["length_bp"]),
                "source": "live_grpc",
                "elapsed_seconds": round(call_s, 4),
                "n_cached_variants": int(len(w_df)),
            }
        )

    return pd.concat(all_dfs, ignore_index=True), total_s, cache_hits, window_logs


def evaluate_predictions(
    merged: pd.DataFrame,
    dataset_name: str,
    is_phred: bool,
    pred_col: str = "pred_raw",
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Computes Spearman rho, AUROC, and AUPRC with both SNV-level and
    position-clustered 95% bootstrap CIs.
    Sign conventions:
      - Local NT dLLR: disruption_mag = |dLLR|; deleterious_score = -dLLR (higher = more deleterious).
      - AlphaGenome scores (AVI_SCORE / attribution tracks): non-negative disruption / attribution signal.
      - HBB / SORT1 primary binary target: is_functional_p05 (p < 0.05) evaluated via disruption_mag;
        secondary loss-of-expression target: (score < 0 & p < 0.05) vs (p >= 0.05) via deleterious_score.
      - SUL1 primary binary target: is_effect_5pct (|score| >= 0.05, Rich et al. 2016 >5% criterion)
        via disruption_mag; loss subgroup: (score <= -0.05) vs (|score| < 0.05) via deleterious_score.
      - BRCA1 binary target: is_non_functional (score <= -1.328) evaluated via deleterious_score.
    """
    pred = merged[pred_col].to_numpy(dtype=float)
    exp_score = merged["score"].to_numpy(dtype=float)
    exp_abs = merged["abs_score"].to_numpy(dtype=float)

    if "window_id" in merged.columns and "pos_1based" in merged.columns:
        clusters = (merged["window_id"].astype(str) + ":" + merged["pos_1based"].astype(str)).to_numpy()
    else:
        clusters = None

    disruption_mag = pred if is_phred else np.abs(pred)
    deleterious_score = pred if is_phred else -pred

    rho_abs, rho_abs_lo, rho_abs_hi = bootstrap_ci(
        exp_abs, disruption_mag, _spearman_val, n_resamples=n_bootstrap, seed=seed
    )
    _, rho_abs_clo, rho_abs_chi = bootstrap_ci(
        exp_abs, disruption_mag, _spearman_val, n_resamples=n_bootstrap, seed=seed, cluster_ids=clusters
    )
    rho_dir, rho_dir_lo, rho_dir_hi = bootstrap_ci(
        -exp_score, deleterious_score, _spearman_val, n_resamples=n_bootstrap, seed=seed
    )

    if dataset_name in ("HBB", "SORT1"):
        y_bin = merged["is_functional_p05"].to_numpy(dtype=int)
        roc_score = disruption_mag
        bin_label = "p<0.05"
        mask_loss_sub = ((merged["score"] < 0) & (merged["p_value"] < 0.05)) | (merged["p_value"] >= 0.05)
        y_loss = ((merged.loc[mask_loss_sub, "score"] < 0) & (merged.loc[mask_loss_sub, "p_value"] < 0.05)).to_numpy(dtype=int)
        s_loss = deleterious_score[mask_loss_sub.to_numpy()]
        c_loss = clusters[mask_loss_sub.to_numpy()] if clusters is not None else None
        auroc_loss, al_lo, al_hi = bootstrap_ci(y_loss, s_loss, roc_auc_score, n_resamples=n_bootstrap, seed=seed, cluster_ids=c_loss)
    elif dataset_name == "SUL1":
        y_bin = merged["is_effect_5pct"].to_numpy(dtype=int)
        roc_score = disruption_mag
        bin_label = "|score|>=0.05"
        mask_loss_sub = (merged["score"] <= -0.05) | (merged["abs_score"] < 0.05)
        y_loss = (merged.loc[mask_loss_sub, "score"] <= -0.05).to_numpy(dtype=int)
        s_loss = deleterious_score[mask_loss_sub.to_numpy()]
        c_loss = clusters[mask_loss_sub.to_numpy()] if clusters is not None else None
        auroc_loss, al_lo, al_hi = bootstrap_ci(y_loss, s_loss, roc_auc_score, n_resamples=n_bootstrap, seed=seed, cluster_ids=c_loss)
    else:
        y_bin = merged["is_non_functional"].to_numpy(dtype=int)
        roc_score = deleterious_score
        bin_label = "score<=-1.328"
        auroc_loss = float("nan")
        al_lo = al_hi = float("nan")

    auroc, auroc_lo, auroc_hi = bootstrap_ci(
        y_bin, roc_score, roc_auc_score, n_resamples=n_bootstrap, seed=seed
    )
    _, auroc_clo, auroc_chi = bootstrap_ci(
        y_bin, roc_score, roc_auc_score, n_resamples=n_bootstrap, seed=seed, cluster_ids=clusters
    )
    auprc, auprc_lo, auprc_hi = bootstrap_ci(
        y_bin, roc_score, average_precision_score, n_resamples=n_bootstrap, seed=seed
    )
    if dataset_name == "BRCA1":
        auroc_loss, al_lo, al_hi = auroc, auroc_clo, auroc_chi

    return {
        "binary_target": bin_label,
        "n_positives": int(y_bin.sum()),
        "spearman_abs": round(rho_abs, 4),
        "spearman_abs_ci95": f"[{rho_abs_lo:.4f}, {rho_abs_hi:.4f}]",
        "spearman_abs_cluster_ci95": f"[{rho_abs_clo:.4f}, {rho_abs_chi:.4f}]",
        "spearman_dir": round(rho_dir, 4),
        "spearman_dir_ci95": f"[{rho_dir_lo:.4f}, {rho_dir_hi:.4f}]",
        "auroc": round(auroc, 4),
        "auroc_ci95": f"[{auroc_lo:.4f}, {auroc_hi:.4f}]",
        "auroc_cluster_ci95": f"[{auroc_clo:.4f}, {auroc_chi:.4f}]",
        "auprc": round(auprc, 4),
        "auprc_ci95": f"[{auprc_lo:.4f}, {auprc_hi:.4f}]",
        "auroc_loss_dir": round(auroc_loss, 4),
        "auroc_loss_dir_ci95": f"[{al_lo:.4f}, {al_hi:.4f}]",
    }


def compute_brca1_strata(df: pd.DataFrame) -> List[Tuple[str, pd.Series]]:
    """
    Returns mutually checked, anatomically exact BRCA1 SGE variant strata:
      - Exonic_All (Coding + 5'-UTR exonic)
      - Coding_Exonic
      - Missense (protein_consequence == 'Missense')
      - UTR5_Exonic
      - Intronic/Splice
    """
    if "variant_region" in df.columns:
        is_intronic = df["variant_region"] == "Intronic_Splice"
        is_coding = df["variant_region"] == "Coding_Exonic"
        is_utr5 = df["variant_region"] == "UTR5_Exonic"
    else:
        hgvs = df["hgvs_nt"].astype(str)
        is_intronic = hgvs.str.contains(INTRON_HGVS_REGEX, regex=True)
        is_utr5 = hgvs.str.match(UTR5_EXONIC_REGEX)
        is_coding = (~is_intronic) & (~is_utr5)

    strata: List[Tuple[str, pd.Series]] = [
        ("Exonic_All", ~is_intronic),
        ("Coding_Exonic", is_coding),
        ("UTR5_Exonic", is_utr5),
        ("Intronic/Splice", is_intronic),
    ]
    if "protein_consequence" in df.columns:
        is_missense = df["protein_consequence"] == "Missense"
        strata.insert(2, ("Missense", is_missense))
    return strata


def append_brca1_split_metrics(
    split_rows: List[Dict[str, Any]],
    df: pd.DataFrame,
    engine: str,
    mode: str,
    col_key: str,
    is_phred: bool,
    pred_col: str,
    n_bootstrap: int,
    seed: int,
) -> None:
    for split_name, sub_mask in compute_brca1_strata(df):
        sub_df = df.loc[sub_mask].reset_index(drop=True)
        sm = evaluate_predictions(
            sub_df, "BRCA1", is_phred=is_phred, pred_col=pred_col, n_bootstrap=n_bootstrap, seed=seed
        )
        split_rows.append(
            {
                "split": split_name,
                "engine": engine,
                "mode": mode,
                "scorer_group": _classify_scorer_group(engine, mode),
                "col_key": col_key,
                "n_variants": int(len(sub_df)),
                **sm,
            }
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run EvoScan MaveDB zero-shot benchmark.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["HBB", "SORT1", "BRCA1", "SUL1"],
        choices=["HBB", "SORT1", "BRCA1", "SUL1"],
    )
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--modes", nargs="+", default=["marginal", "masked"], choices=["marginal", "masked"])
    parser.add_argument("--include-alphagenome", action="store_true")
    parser.add_argument("--refresh-alphagenome-cache", action="store_true")
    parser.add_argument("--skip-ucsc", action="store_true")
    parser.add_argument("--refresh-ucsc-cache", action="store_true")
    parser.add_argument("--timing-reps", type=int, default=3)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-fp16", action="store_true")
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    env_evoscan = os.environ.get("EVOSCAN_REPO", "").strip()
    parser.add_argument(
        "--evoscan-repo",
        type=_normalize_evoscan_repo,
        default=Path(env_evoscan) if env_evoscan else None,
        help="Optional path to local EvoScan repository (defaults to EVOSCAN_REPO env var or installed evoscan package).",
    )
    parser.add_argument("--tag", type=str, default="full")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    _ensure_evoscan_importable(args.evoscan_repo)

    paper_root = Path(__file__).resolve().parents[2]
    proc_dir = paper_root / "02_data" / "processed"
    manifest = json.loads((proc_dir / "loci_manifest.json").read_text(encoding="utf-8"))

    summary_rows: List[Dict[str, Any]] = []
    brca1_split_rows: List[Dict[str, Any]] = []
    ag_telemetry_path = proc_dir / "alphagenome_telemetry.json"
    existing_ag_tele: Dict[str, Any] = {}
    if ag_telemetry_path.exists():
        existing_ag_tele = json.loads(ag_telemetry_path.read_text(encoding="utf-8"))
    new_ag_tele: Dict[str, Any] = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "datasets": dict(existing_ag_tele.get("datasets", {})),
    }

    for ds_name in args.datasets:
        ds_meta = manifest["datasets"][ds_name]
        variants_df = pd.read_csv(resolve_paper_path(ds_meta["processed_csv"], paper_root))
        windows = ds_meta["windows"]
        merged_preds = variants_df.copy()

        for model_id in args.models:
            modes_to_run = ["heuristic"] if model_id == "simulation-biophysics-engine" else args.modes
            for mode in modes_to_run:
                print(f"Running {ds_name} | {model_id} | mode={mode} | device={args.device}...", flush=True)
                merged, tele = score_local_model_on_dataset(
                    model_id=model_id,
                    mode=mode,
                    dataset_name=ds_name,
                    variants_df=variants_df,
                    windows=windows,
                    device=args.device,
                    use_fp16=not args.no_fp16,
                    timing_reps=args.timing_reps,
                )
                metrics = evaluate_predictions(
                    merged, ds_name, is_phred=False, n_bootstrap=args.n_bootstrap, seed=args.seed
                )
                summary_rows.append({**tele, **metrics})
                merged_preds[tele["col_key"]] = merged["pred_raw"].values

                if ds_name == "BRCA1":
                    append_brca1_split_metrics(
                        brca1_split_rows,
                        merged,
                        engine=model_id,
                        mode=mode,
                        col_key=tele["col_key"],
                        is_phred=False,
                        pred_col="pred_raw",
                        n_bootstrap=args.n_bootstrap,
                        seed=args.seed,
                    )

        if args.include_alphagenome:
            if not ds_meta.get("human_grch38_eligible", True):
                print(
                    f"Skipping AlphaGenome Atlas for non-human locus {ds_name} "
                    f"({ds_meta.get('organism', 'non-GRCh38')}; GRCh38/mm10 only).",
                    flush=True,
                )
            else:
                print(f"Running {ds_name} | AlphaGenome Atlas (gRPC / cache)...", flush=True)
                ag_df, ag_s, cache_hits, win_logs = fetch_or_load_alphagenome_cache(
                    windows=windows,
                    cache_dir=proc_dir / "alphagenome_cache",
                    evoscan_repo=args.evoscan_repo,
                    force_refresh=args.refresh_alphagenome_cache,
                )
                if ag_df is not None:
                    prev_ds_tele = new_ag_tele["datasets"].get(ds_name, {})
                    if ag_s > 0 or not prev_ds_tele:
                        new_ag_tele["datasets"][ds_name] = {
                            "n_windows": len(windows),
                            "n_variants": int(len(variants_df)),
                            "cold_grpc_seconds": round(ag_s, 4) if ag_s > 0 else prev_ds_tele.get("cold_grpc_seconds"),
                            "cache_hits": cache_hits,
                            "windows": win_logs,
                        }
                    else:
                        new_ag_tele["datasets"][ds_name]["replay_cache_hits"] = cache_hits

                    cold_s = new_ag_tele["datasets"][ds_name].get("cold_grpc_seconds") or ag_s

                    merged_ag = variants_df.merge(
                        ag_df,
                        on=["window_id", "local_pos_1based", "alt_grch38"],
                        how="inner",
                        suffixes=("", "_ag"),
                    )
                    if len(merged_ag) != len(variants_df):
                        raise RuntimeError(f"AlphaGenome {ds_name}: matched {len(merged_ag)}/{len(variants_df)}")

                    modalities = ["AVI_SCORE"] + [
                        m for m in MECHANISTIC_MODALITIES_TO_EVAL
                        if m in merged_ag.columns and np.std(merged_ag[m].to_numpy(dtype=float)) > 0
                    ]
                    for mod in modalities:
                        merged_preds[f"alphagenome__{mod}"] = merged_ag[mod].values
                        metrics_ag = evaluate_predictions(
                            merged_ag,
                            ds_name,
                            is_phred=True,
                            pred_col=mod,
                            n_bootstrap=args.n_bootstrap,
                            seed=args.seed,
                        )
                        tele_ag = {
                            "dataset": ds_name,
                            "engine": "alphagenome-atlas-grpc",
                            "mode": mod,
                            "scorer_group": _classify_scorer_group("alphagenome-atlas-grpc", mod),
                            "col_key": f"alphagenome__{mod}",
                            "device": "cloud-grpc",
                            "fp16": False,
                            "load_seconds": 0.0,
                            "timing_reps": 1,
                            "inference_seconds": round(float(cold_s), 4),
                            "inference_min_max_s": "cold_single_query_interval",
                            "ms_per_variant": round((float(cold_s) * 1000.0) / max(len(merged_ag), 1), 3),
                            "peak_vram_mb": 0.0,
                            "n_windows": len(windows),
                            "n_variants": int(len(merged_ag)),
                            "cache_hits": cache_hits,
                        }
                        summary_rows.append({**tele_ag, **metrics_ag})

                        if ds_name == "BRCA1":
                            append_brca1_split_metrics(
                                brca1_split_rows,
                                merged_ag,
                                engine="alphagenome-atlas-grpc",
                                mode=mod,
                                col_key=f"alphagenome__{mod}",
                                is_phred=True,
                                pred_col=mod,
                                n_bootstrap=args.n_bootstrap,
                                seed=args.seed,
                            )

                    # Negative control: naive equal-weight rank average (AlphaGenome AVI + NT-v2-500m masked)
                    nt_col = "nucleotide-transformer-v2-500m-multi-species__masked"
                    if nt_col in merged_preds.columns and "alphagenome__AVI_SCORE" in merged_preds.columns:
                        r_ag = rankdata(merged_preds["alphagenome__AVI_SCORE"].to_numpy()) / len(merged_preds)
                        nt_vals = merged_preds[nt_col].to_numpy()
                        nt_score = np.abs(nt_vals) if ds_name in ("HBB", "SORT1") else -nt_vals
                        r_nt = rankdata(nt_score) / len(merged_preds)
                        ens_col = "dual_engine__AVI_plus_NTv2_500m_masked"
                        ens_mode = "naive_50_50_rank_avg(AVI+NTv2_500m_masked)"
                        merged_preds[ens_col] = 0.5 * (r_ag + r_nt)
                        ens_metrics = evaluate_predictions(
                            merged_preds,
                            ds_name,
                            is_phred=True,
                            pred_col=ens_col,
                            n_bootstrap=args.n_bootstrap,
                            seed=args.seed,
                        )
                        summary_rows.append(
                            {
                                "dataset": ds_name,
                                "engine": "dual-engine-ensemble",
                                "mode": ens_mode,
                                "scorer_group": "negative_control_naive_fusion",
                                "col_key": ens_col,
                                "device": "hybrid",
                                "fp16": True,
                                "load_seconds": 0.0,
                                "timing_reps": 1,
                                "inference_seconds": 0.0,
                                "inference_min_max_s": "derived",
                                "ms_per_variant": 0.0,
                                "peak_vram_mb": 0.0,
                                "n_windows": len(windows),
                                "n_variants": int(len(merged_preds)),
                                **ens_metrics,
                            }
                        )
                        if ds_name == "BRCA1":
                            append_brca1_split_metrics(
                                brca1_split_rows,
                                merged_preds,
                                engine="dual-engine-ensemble",
                                mode=ens_mode,
                                col_key=ens_col,
                                is_phred=True,
                                pred_col=ens_col,
                                n_bootstrap=args.n_bootstrap,
                                seed=args.seed,
                            )

                    # Negative control (Minor #19): naive 50/50 rank average with best local NT model on dataset
                    local_nt_rows = [
                        r
                        for r in summary_rows
                        if r["dataset"] == ds_name and r["scorer_group"] == "glm_zero_shot"
                    ]
                    if local_nt_rows and "alphagenome__AVI_SCORE" in merged_preds.columns:
                        best_nt_row = max(local_nt_rows, key=lambda r: float(r["auroc"]))
                        best_nt_col = str(best_nt_row["col_key"])
                        best_nt_short = (
                            best_nt_col.replace("nucleotide-transformer-", "NT")
                            .replace("-multi-species", "")
                            .replace("-human-ref", "-human")
                            .replace("__", "_")
                        )
                        r_ag = rankdata(merged_preds["alphagenome__AVI_SCORE"].to_numpy()) / len(merged_preds)
                        nt_vals = merged_preds[best_nt_col].to_numpy()
                        nt_score = np.abs(nt_vals) if ds_name in ("HBB", "SORT1") else -nt_vals
                        r_nt = rankdata(nt_score) / len(merged_preds)
                        ens_best_col = "dual_engine__AVI_plus_best_local_NT"
                        ens_best_mode = f"naive_50_50_rank_avg(AVI+{best_nt_short})"
                        merged_preds[ens_best_col] = 0.5 * (r_ag + r_nt)
                        ens_best_metrics = evaluate_predictions(
                            merged_preds,
                            ds_name,
                            is_phred=True,
                            pred_col=ens_best_col,
                            n_bootstrap=args.n_bootstrap,
                            seed=args.seed,
                        )
                        summary_rows.append(
                            {
                                "dataset": ds_name,
                                "engine": "dual-engine-ensemble",
                                "mode": ens_best_mode,
                                "scorer_group": "negative_control_naive_fusion",
                                "col_key": ens_best_col,
                                "device": "hybrid",
                                "fp16": True,
                                "load_seconds": 0.0,
                                "timing_reps": 1,
                                "inference_seconds": 0.0,
                                "inference_min_max_s": "derived",
                                "ms_per_variant": 0.0,
                                "peak_vram_mb": 0.0,
                                "n_windows": len(windows),
                                "n_variants": int(len(merged_preds)),
                                **ens_best_metrics,
                            }
                        )
                        if ds_name == "BRCA1":
                            append_brca1_split_metrics(
                                brca1_split_rows,
                                merged_preds,
                                engine="dual-engine-ensemble",
                                mode=ens_best_mode,
                                col_key=ens_best_col,
                                is_phred=True,
                                pred_col=ens_best_col,
                                n_bootstrap=args.n_bootstrap,
                                seed=args.seed,
                            )

        if not args.skip_ucsc:
            if not ds_meta.get("human_grch38_eligible", True):
                print(
                    f"Skipping UCSC hg38 conservation for non-human locus {ds_name} "
                    f"({ds_meta.get('organism', 'non-GRCh38')}).",
                    flush=True,
                )
            else:
                from fetch_ucsc_conservation import UCSC_TRACKS, fetch_or_load_ucsc_cache

                print(f"Running {ds_name} | UCSC raw hg38 conservation (cache / REST)...", flush=True)
                ucsc_df, ucsc_s, ucsc_hits, _ = fetch_or_load_ucsc_cache(
                    windows=windows,
                    cache_dir=proc_dir / "ucsc_cache",
                    force_refresh=args.refresh_ucsc_cache,
                )
                merged_ucsc = variants_df.merge(
                    ucsc_df,
                    on=["window_id", "local_pos_1based"],
                    how="inner",
                    suffixes=("", "_ucsc"),
                )
                if len(merged_ucsc) != len(variants_df):
                    raise RuntimeError(f"UCSC {ds_name}: matched {len(merged_ucsc)}/{len(variants_df)}")

                for track in UCSC_TRACKS:
                    merged_preds[f"ucsc__{track}"] = merged_ucsc[track].values
                    valid_ucsc = merged_ucsc[merged_ucsc[track].notna()].reset_index(drop=True)
                    n_missing = len(merged_ucsc) - len(valid_ucsc)
                    if n_missing > 0:
                        print(
                            f"  [INFO] UCSC {ds_name} {track}: {n_missing}/{len(merged_ucsc)} SNVs lack bigWig coverage; "
                            f"evaluating complete cases (n={len(valid_ucsc)}).",
                            flush=True,
                        )
                    metrics_ucsc = evaluate_predictions(
                        valid_ucsc,
                        ds_name,
                        is_phred=True,
                        pred_col=track,
                        n_bootstrap=args.n_bootstrap,
                        seed=args.seed,
                    )
                    tele_ucsc = {
                        "dataset": ds_name,
                        "engine": "ucsc-hg38-rest",
                        "mode": track,
                        "scorer_group": _classify_scorer_group("ucsc-hg38-rest", track),
                        "col_key": f"ucsc__{track}",
                        "device": "rest-cache",
                        "fp16": False,
                        "load_seconds": 0.0,
                        "timing_reps": 1,
                        "inference_seconds": round(float(ucsc_s), 4),
                        "inference_min_max_s": "ucsc_rest_bigwig_cache",
                        "ms_per_variant": round((float(ucsc_s) * 1000.0) / max(len(valid_ucsc), 1), 3),
                        "peak_vram_mb": 0.0,
                        "n_windows": len(windows),
                        "n_variants": int(len(valid_ucsc)),
                        "cache_hits": ucsc_hits,
                    }
                    summary_rows.append({**tele_ucsc, **metrics_ucsc})
                    if ds_name == "BRCA1":
                        append_brca1_split_metrics(
                            brca1_split_rows,
                            valid_ucsc,
                            engine="ucsc-hg38-rest",
                            mode=track,
                            col_key=f"ucsc__{track}",
                            is_phred=True,
                            pred_col=track,
                            n_bootstrap=args.n_bootstrap,
                            seed=args.seed,
                        )

        pred_out = proc_dir / f"predictions_{args.tag}_{ds_name.lower()}.csv"
        merged_preds.to_csv(pred_out, index=False)

    if args.include_alphagenome and new_ag_tele["datasets"]:
        total_cold = sum(
            float(v["cold_grpc_seconds"])
            for v in new_ag_tele["datasets"].values()
            if v.get("cold_grpc_seconds") is not None
        )
        new_ag_tele["total_cold_grpc_seconds"] = round(total_cold, 4)
        new_ag_tele["total_windows"] = sum(int(v["n_windows"]) for v in new_ag_tele["datasets"].values())
        ag_telemetry_path.write_text(json.dumps(new_ag_tele, indent=2), encoding="utf-8")

    summary_df = pd.DataFrame(summary_rows)
    out_summary = proc_dir / f"benchmark_summary_{args.tag}.csv"
    summary_df.to_csv(out_summary, index=False)
    print("\n=== BENCHMARK SUMMARY ===")
    print(summary_df.to_string(index=False))

    if brca1_split_rows:
        split_df = pd.DataFrame(brca1_split_rows)
        split_out = proc_dir / f"brca1_split_summary_{args.tag}.csv"
        split_df.to_csv(split_out, index=False)
        print("\n=== BRCA1 STRATIFIED SPLIT ===")
        print(split_df.to_string(index=False))


if __name__ == "__main__":
    main()
