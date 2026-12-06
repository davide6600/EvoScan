"""
Post-benchmark Statistical Analysis for EvoScan Application Note.
Computes Benjamini-Hochberg FDR corrections (across the full test family as well as
paired AUROC and position-clustered subsets), paired AUROC bootstrap tests (both
SNV-level and position-clustered, N=2000, seed=42), exact Spearman rank concordance,
and Steiger's dependent correlation Z-tests comparing:
  1. AlphaGenome AVI_SCORE vs. best local baseline & NT-v2-500m masked (human loci)
  2. Negative controls: naive 50/50 rank fusion (vs NT-v2-500m masked and vs best local NT)
     vs. AlphaGenome AVI_SCORE
  3. Post-hoc exploratory: AlphaGenome MAX_ABS_DNASE vs. AVI_SCORE on SORT1;
     AlphaGenome AVI_SCORE vs. PHASTCONS_470_WAY internal SHAP attribution on BRCA1
  4. Post-hoc protocol amendments (2026-12-01):
     - External raw UCSC phyloP470wayBW & phastCons470way vs. AlphaGenome AVI_SCORE (and
       SORT1 MAX_ABS_DNASE) across HBB, SORT1, and BRCA1
     - Non-human control (SUL1): multi-species NT-v2-500m vs. human-only NT-500m-human-ref,
       heuristic baseline vs. NT-v2-500m marginal, and marginal vs. masked tests
  5. Local NT marginal (1-pass) vs. masked (MLM) rank concordance and Steiger's Z-test
     against experimental effect magnitudes (|dLLR| on HBB/SORT1/SUL1; -dLLR on BRCA1).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata, spearmanr
from sklearn.metrics import roc_auc_score

LOCAL_NT_MODELS = (
    "nucleotide-transformer-v2-100m-multi-species",
    "nucleotide-transformer-v2-500m-multi-species",
    "nucleotide-transformer-500m-human-ref",
)


def bh_fdr(p_values: List[float]) -> List[float]:
    """Benjamini-Hochberg FDR adjustment preserving full floating precision."""
    m = len(p_values)
    if m == 0:
        return []
    order = np.argsort(p_values)
    ranked = np.empty(m, dtype=float)
    prev = 1.0
    for rank_idx in range(m - 1, -1, -1):
        orig_idx = order[rank_idx]
        val = (p_values[orig_idx] * m) / (rank_idx + 1)
        prev = min(prev, val)
        ranked[orig_idx] = prev
    return [float(f"{x:.4e}") for x in ranked]


def steiger_dependent_z_test(
    y: np.ndarray,
    x1: np.ndarray,
    x2: np.ndarray,
) -> Dict[str, Any]:
    """
    Steiger's (1980) asymptotic Z-test for two dependent Spearman correlations
    sharing target y: rho(y, x1) vs rho(y, x2), using rank-transformed variables.
    """
    ry = rankdata(y)
    r1 = rankdata(x1)
    r2 = rankdata(x2)
    n = len(ry)
    if n < 5 or np.std(r1) == 0 or np.std(r2) == 0 or np.std(ry) == 0:
        return {"delta": float("nan"), "stat": float("nan"), "p_value": 1.0}

    r_y1 = float(np.corrcoef(ry, r1)[0, 1])
    r_y2 = float(np.corrcoef(ry, r2)[0, 1])
    r_12 = float(np.corrcoef(r1, r2)[0, 1])

    # Clamp strictly inside (-0.999999, 0.999999) for Fisher-z numerical stability
    eps = 1e-6
    r_y1_c = float(np.clip(r_y1, -1 + eps, 1 - eps))
    r_y2_c = float(np.clip(r_y2, -1 + eps, 1 - eps))
    r_12_c = float(np.clip(r_12, -1 + eps, 1 - eps))

    r_mean2 = 0.5 * (r_y1_c ** 2 + r_y2_c ** 2)
    denom = max(1e-9, 1.0 - r_mean2)
    f = (1.0 - r_12_c) / (2.0 * denom)
    # Steiger's h factor:
    h = (1.0 - f * r_mean2) / denom
    z1 = np.arctanh(r_y1_c)
    z2 = np.arctanh(r_y2_c)
    se = math.sqrt(2.0 * (1.0 - r_12_c) * h / max(1, n - 3))
    z_stat = (z1 - z2) / max(1e-12, se)
    p_val = float(2.0 * norm.sf(abs(z_stat)))
    return {
        "delta": round(r_y1 - r_y2, 4),
        "z_stat": round(z_stat, 3),
        "p_value": max(p_val, 1e-300),
        "r_y1": round(r_y1, 4),
        "r_y2": round(r_y2, 4),
        "r_12": round(r_12, 4),
    }


def paired_auroc_diff_test(
    y_true: np.ndarray,
    score_a: np.ndarray,
    score_b: np.ndarray,
    n_bootstrap: int = 2000,
    seed: int = 42,
    cluster_ids: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Two-sided paired bootstrap test for AUROC(score_a) - AUROC(score_b),
    computing both SNV-level and position-clustered intervals/p-values.
    """
    diff_obs = float(roc_auc_score(y_true, score_a) - roc_auc_score(y_true, score_b))

    def _run_boot(clustered: bool) -> Tuple[str, float]:
        rng = np.random.default_rng(seed)
        diffs: List[float] = []
        if not clustered or cluster_ids is None:
            n = len(y_true)
            for _ in range(n_bootstrap):
                idx = rng.integers(0, n, size=n)
                yt = y_true[idx]
                if len(np.unique(yt)) < 2:
                    continue
                diffs.append(float(roc_auc_score(yt, score_a[idx]) - roc_auc_score(yt, score_b[idx])))
        else:
            _, inverse = np.unique(cluster_ids, return_inverse=True)
            order = np.argsort(inverse)
            yt_s = y_true[order]
            sa_s = score_a[order]
            sb_s = score_b[order]
            inv_s = inverse[order]
            splits = np.flatnonzero(np.diff(inv_s)) + 1
            starts = np.concatenate(([0], splits))
            ends = np.concatenate((splits, [len(yt_s)]))
            slices = [slice(int(s), int(e)) for s, e in zip(starts, ends, strict=True)]
            nc = len(slices)
            for _ in range(n_bootstrap):
                drawn = rng.integers(0, nc, size=nc)
                yt = np.concatenate([yt_s[slices[c]] for c in drawn])
                if len(np.unique(yt)) < 2:
                    continue
                sa = np.concatenate([sa_s[slices[c]] for c in drawn])
                sb = np.concatenate([sb_s[slices[c]] for c in drawn])
                diffs.append(float(roc_auc_score(yt, sa) - roc_auc_score(yt, sb)))
        arr = np.array(diffs)
        lo, hi = np.percentile(arr, [2.5, 97.5])
        p_val = 2.0 * min(np.mean(arr <= 0.0), np.mean(arr >= 0.0))
        p_val = max(float(p_val), 2.0 / (len(arr) + 1))
        return f"[{lo:.4f}, {hi:.4f}]", float(min(p_val, 1.0))

    ci_snv, p_snv = _run_boot(clustered=False)
    ci_cl, p_cl = _run_boot(clustered=True)
    return {
        "delta_metric": round(diff_obs, 4),
        "ci95": ci_snv,
        "p_value": float(f"{p_snv:.4e}"),
        "cluster_ci95": ci_cl,
        "cluster_p_value": float(f"{p_cl:.4e}"),
    }


def _local_score_for_dataset(vals: np.ndarray, ds_name: str) -> np.ndarray:
    return np.abs(vals) if ds_name in ("HBB", "SORT1", "SUL1") else -vals


def main() -> None:
    paper_root = Path(__file__).resolve().parents[2]
    proc_dir = paper_root / "02_data" / "processed"
    summary_path = proc_dir / "benchmark_summary_full.csv"
    summary_df = pd.read_csv(summary_path) if summary_path.exists() else pd.DataFrame()

    comparisons: List[Dict[str, Any]] = []

    for ds_name in ("HBB", "SORT1", "BRCA1", "SUL1"):
        pred_path = proc_dir / f"predictions_full_{ds_name.lower()}.csv"
        if not pred_path.exists():
            continue
        df = pd.read_csv(pred_path)
        clusters = (
            (df["window_id"].astype(str) + ":" + df["pos_1based"].astype(str)).to_numpy()
            if ("window_id" in df.columns and "pos_1based" in df.columns)
            else None
        )

        # 1. Marginal vs Masked rank concordance + Steiger's Z-test against experimental effect
        exp_target = df["abs_score"].to_numpy(dtype=float) if ds_name != "BRCA1" else -df["score"].to_numpy(dtype=float)
        nt_tier = "post_hoc_amendment" if ds_name == "SUL1" else "pre_specified"
        score_label = "-dLLR" if ds_name == "BRCA1" else "|dLLR|"
        for mname in LOCAL_NT_MODELS:
            c_marg = f"{mname}__marginal"
            c_mask = f"{mname}__masked"
            if c_marg in df.columns and c_mask in df.columns:
                s_marg = _local_score_for_dataset(df[c_marg].to_numpy(dtype=float), ds_name)
                s_mask = _local_score_for_dataset(df[c_mask].to_numpy(dtype=float), ds_name)
                sp = spearmanr(-df[c_marg], -df[c_mask])
                rho_mm = float(sp.statistic)
                p_mm = max(float(sp.pvalue), 1e-300)
                z_half = np.arctanh(np.clip(rho_mm, -0.999999, 0.999999))
                se_z = 1.0 / math.sqrt(max(1, len(df) - 3))
                ci_lo = math.tanh(z_half - 1.96 * se_z)
                ci_hi = math.tanh(z_half + 1.96 * se_z)
                comparisons.append(
                    {
                        "dataset": ds_name,
                        "test_type": "spearman_rank_concordance",
                        "hypothesis_tier": nt_tier,
                        "comparison": f"{mname}: marginal vs masked rank rho",
                        "delta_metric": round(rho_mm, 4),
                        "ci95": f"[{ci_lo:.4f}, {ci_hi:.4f}]",
                        "p_value": float(f"{p_mm:.4e}"),
                        "cluster_ci95": "n/a",
                        "cluster_p_value": np.nan,
                    }
                )
                st = steiger_dependent_z_test(exp_target, s_marg, s_mask)
                comparisons.append(
                    {
                        "dataset": ds_name,
                        "test_type": "steiger_z_rho",
                        "hypothesis_tier": nt_tier,
                        "comparison": f"{mname}: Steiger Z (marginal vs masked {score_label} vs exp)",
                        "delta_metric": st["delta"],
                        "ci95": f"Z={st['z_stat']}",
                        "p_value": float(f"{st['p_value']:.4e}"),
                        "cluster_ci95": "n/a",
                        "cluster_p_value": np.nan,
                    }
                )

        # 2. Paired AUROC comparisons
        if ds_name in ("HBB", "SORT1"):
            y_col = "is_functional_p05"
        elif ds_name == "SUL1":
            y_col = "is_effect_5pct"
        else:
            y_col = "is_non_functional"
        y = df[y_col].to_numpy(dtype=int)

        ag_avi = "alphagenome__AVI_SCORE"
        ens_col = "dual_engine__AVI_plus_NTv2_500m_masked"
        nt_mask_col = "nucleotide-transformer-v2-500m-multi-species__masked"

        # Identify best local baseline on this dataset from summary_df (highest AUROC among local models)
        best_local_col = None
        if not summary_df.empty:
            sub_loc = summary_df[
                (summary_df["dataset"] == ds_name)
                & (summary_df["scorer_group"].isin(["glm_zero_shot", "biophysics_heuristic"]))
            ].sort_values("auroc", ascending=False)
            if not sub_loc.empty:
                best_local_col = str(sub_loc.iloc[0]["col_key"])

        if ag_avi in df.columns and best_local_col and best_local_col in df.columns:
            best_score = _local_score_for_dataset(df[best_local_col].to_numpy(dtype=float), ds_name)
            res = paired_auroc_diff_test(y, df[ag_avi].to_numpy(), best_score, cluster_ids=clusters)
            comparisons.append(
                {
                    "dataset": ds_name,
                    "test_type": "paired_auroc_bootstrap",
                    "hypothesis_tier": "pre_specified",
                    "comparison": f"AlphaGenome AVI vs Best Local ({best_local_col})",
                    **res,
                }
            )

        if ag_avi in df.columns and nt_mask_col in df.columns and best_local_col != nt_mask_col:
            nt_score = _local_score_for_dataset(df[nt_mask_col].to_numpy(dtype=float), ds_name)
            res = paired_auroc_diff_test(y, df[ag_avi].to_numpy(), nt_score, cluster_ids=clusters)
            comparisons.append(
                {
                    "dataset": ds_name,
                    "test_type": "paired_auroc_bootstrap",
                    "hypothesis_tier": "pre_specified",
                    "comparison": "AlphaGenome AVI vs NT-v2-500m masked",
                    **res,
                }
            )

        if ens_col in df.columns and ag_avi in df.columns:
            res = paired_auroc_diff_test(y, df[ens_col].to_numpy(), df[ag_avi].to_numpy(), cluster_ids=clusters)
            comparisons.append(
                {
                    "dataset": ds_name,
                    "test_type": "paired_auroc_bootstrap",
                    "hypothesis_tier": "pre_specified",
                    "comparison": "Neg-Control Naive 50/50 Fusion vs AlphaGenome AVI",
                    **res,
                }
            )

        ens_best_col = "dual_engine__AVI_plus_best_local_NT"
        if ens_best_col in df.columns and ag_avi in df.columns:
            res = paired_auroc_diff_test(y, df[ens_best_col].to_numpy(), df[ag_avi].to_numpy(), cluster_ids=clusters)
            comparisons.append(
                {
                    "dataset": ds_name,
                    "test_type": "paired_auroc_bootstrap",
                    "hypothesis_tier": "post_hoc_amendment",
                    "comparison": "Neg-Control Naive 50/50 Fusion (AVI+Best Local NT) vs AlphaGenome AVI",
                    **res,
                }
            )

        if ds_name == "SORT1" and "alphagenome__MAX_ABS_DNASE" in df.columns and ag_avi in df.columns:
            res = paired_auroc_diff_test(
                y, df["alphagenome__MAX_ABS_DNASE"].to_numpy(), df[ag_avi].to_numpy(), cluster_ids=clusters
            )
            comparisons.append(
                {
                    "dataset": ds_name,
                    "test_type": "paired_auroc_bootstrap",
                    "hypothesis_tier": "post_hoc_exploratory",
                    "comparison": "AlphaGenome MAX_ABS_DNASE vs AVI_SCORE",
                    **res,
                }
            )

        if ds_name == "BRCA1" and "alphagenome__PHASTCONS_470_WAY" in df.columns and ag_avi in df.columns:
            res = paired_auroc_diff_test(
                y, df[ag_avi].to_numpy(), df["alphagenome__PHASTCONS_470_WAY"].to_numpy(), cluster_ids=clusters
            )
            comparisons.append(
                {
                    "dataset": ds_name,
                    "test_type": "paired_auroc_bootstrap",
                    "hypothesis_tier": "post_hoc_exploratory",
                    "comparison": "AlphaGenome AVI_SCORE vs PHASTCONS_470_WAY internal SHAP attribution",
                    **res,
                }
            )

        if ds_name in ("HBB", "SORT1", "BRCA1"):
            for ucsc_track in ("phyloP470wayBW", "phastCons470way"):
                ucsc_col = f"ucsc__{ucsc_track}"
                if ucsc_col in df.columns and ag_avi in df.columns:
                    valid_mask = df[ucsc_col].notna().to_numpy()
                    cl_sub = clusters[valid_mask] if clusters is not None else None
                    res = paired_auroc_diff_test(
                        y[valid_mask],
                        df.loc[valid_mask, ag_avi].to_numpy(),
                        df.loc[valid_mask, ucsc_col].to_numpy(),
                        cluster_ids=cl_sub,
                    )
                    comparisons.append(
                        {
                            "dataset": ds_name,
                            "test_type": "paired_auroc_bootstrap",
                            "hypothesis_tier": "post_hoc_amendment",
                            "comparison": f"AlphaGenome AVI_SCORE vs UCSC {ucsc_track}",
                            **res,
                        }
                    )
                if (
                    ds_name == "SORT1"
                    and ucsc_col in df.columns
                    and "alphagenome__MAX_ABS_DNASE" in df.columns
                ):
                    valid_mask = df[ucsc_col].notna().to_numpy()
                    cl_sub = clusters[valid_mask] if clusters is not None else None
                    res = paired_auroc_diff_test(
                        y[valid_mask],
                        df.loc[valid_mask, "alphagenome__MAX_ABS_DNASE"].to_numpy(),
                        df.loc[valid_mask, ucsc_col].to_numpy(),
                        cluster_ids=cl_sub,
                    )
                    comparisons.append(
                        {
                            "dataset": ds_name,
                            "test_type": "paired_auroc_bootstrap",
                            "hypothesis_tier": "post_hoc_amendment",
                            "comparison": f"AlphaGenome MAX_ABS_DNASE vs UCSC {ucsc_track}",
                            **res,
                        }
                    )

        if ds_name == "SUL1":
            nt_v2 = "nucleotide-transformer-v2-500m-multi-species__marginal"
            nt_hum = "nucleotide-transformer-500m-human-ref__marginal"
            heur = "simulation-biophysics-engine__heuristic"
            if nt_v2 in df.columns and nt_hum in df.columns:
                res = paired_auroc_diff_test(
                    y,
                    np.abs(df[nt_v2].to_numpy()),
                    np.abs(df[nt_hum].to_numpy()),
                    cluster_ids=clusters,
                )
                comparisons.append(
                    {
                        "dataset": ds_name,
                        "test_type": "paired_auroc_bootstrap",
                        "hypothesis_tier": "post_hoc_amendment",
                        "comparison": "Multi-species NT-v2-500m marginal vs Human-only NT-500m marginal",
                        **res,
                    }
                )
            if heur in df.columns and nt_v2 in df.columns:
                res = paired_auroc_diff_test(
                    y,
                    np.abs(df[heur].to_numpy()),
                    np.abs(df[nt_v2].to_numpy()),
                    cluster_ids=clusters,
                )
                comparisons.append(
                    {
                        "dataset": ds_name,
                        "test_type": "paired_auroc_bootstrap",
                        "hypothesis_tier": "post_hoc_amendment",
                        "comparison": "Biophysics Heuristic vs NT-v2-500m marginal (non-human)",
                        **res,
                    }
                )

    out_df = pd.DataFrame(comparisons)
    if not out_df.empty:
        # Full family BH FDR across ALL statistical tests (paired AUROC + Steiger + concordance)
        out_df["fdr_bh_all"] = bh_fdr(out_df["p_value"].tolist())
        # Subgroup BH FDR across paired AUROC tests only (for clear comparison)
        auroc_mask = out_df["test_type"] == "paired_auroc_bootstrap"
        out_df.loc[auroc_mask, "fdr_bh_auroc"] = bh_fdr(out_df.loc[auroc_mask, "p_value"].tolist())
        cl_mask = out_df["cluster_p_value"].notna()
        if cl_mask.any():
            out_df.loc[cl_mask, "fdr_bh_cluster"] = bh_fdr(out_df.loc[cl_mask, "cluster_p_value"].tolist())

        out_path = proc_dir / "statistical_comparisons_full.csv"
        out_df.to_csv(out_path, index=False)
        print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()
