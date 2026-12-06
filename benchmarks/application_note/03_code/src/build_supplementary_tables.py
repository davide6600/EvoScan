#!/usr/bin/env python3
"""
Deterministic generator for Supplementary Tables S1-S5 in
05_manuscript/supplementary/supplementary_material.qmd directly from 02_data/processed/*.csv
and alphagenome_telemetry.json.
"""

from __future__ import annotations

import json
from pathlib import Path
import pandas as pd

PAPER_ROOT = Path(__file__).resolve().parents[2]


def _fmt_float(val: object, digits: int = 4) -> str:
    if pd.isna(val):
        return "NA"
    return f"{float(val):.{digits}f}"


def _fmt_pval(val: object) -> str:
    if pd.isna(val):
        return "NA"
    v = float(val)
    if v < 1e-4:
        return f"{v:.2e}"
    return f"{v:.4f}"


def _escape_md_cell(val: object) -> str:
    if pd.isna(val):
        return "NA"
    s = str(val).strip()
    if not s or s.lower() == "nan":
        return "NA"
    return s.replace("|", r"\|")


def _escape_md_code(val: object) -> str:
    s = _escape_md_cell(val)
    if s == "NA":
        return "NA"
    return s.replace(r"\|", r"`\|`")


def _fmt_str(val: object) -> str:
    if pd.isna(val):
        return "NA"
    s = str(val).strip()
    if not s or s.lower() == "nan":
        return "NA"
    return _escape_md_cell(s.replace("nan", "NA"))


def _clean_engine_name(engine: str, mode: str) -> str:
    short = (
        engine.replace("InstaDeepAI/", "")
        .replace("nucleotide-transformer-", "NT-")
        .replace("-multi-species", "")
        .replace("-human-ref", "-human")
        .replace("alphagenome-atlas-grpc", "AlphaGenome")
        .replace("ucsc-hg38-rest", "UCSC-hg38")
        .replace("simulation-biophysics-engine", "BioPhysics-Heuristic")
        .replace("dual-engine-ensemble", "NegCtrl-DualEngine")
    )
    return f"{short} ({mode})"


def main() -> None:
    proc_dir = PAPER_ROOT / "02_data" / "processed"
    bench_df = pd.read_csv(proc_dir / "benchmark_summary_full.csv")
    split_df = pd.read_csv(proc_dir / "brca1_split_summary_full.csv")
    ablation_df = pd.read_csv(proc_dir / "context_ablation_summary.csv")
    stats_df = pd.read_csv(proc_dir / "statistical_comparisons_full.csv")
    diag_path = proc_dir / "brca1_nt_diagnostic.csv"
    diag_df = pd.read_csv(diag_path) if diag_path.exists() else pd.DataFrame()
    tele_json = json.loads((proc_dir / "alphagenome_telemetry.json").read_text(encoding="utf-8"))
    cold_s = float(tele_json["total_cold_grpc_seconds"])
    n_win = int(tele_json["total_windows"])
    n_tests = len(stats_df)

    lines: list[str] = [
        "---",
        'title: "Supplementary Material: EvoScan dual-engine zero-shot in silico saturation mutagenesis on consumer GPUs"',
        "format:",
        "  pdf:",
        "    documentclass: article",
        "    geometry:",
        "      - margin=0.6in",
        "    fontsize: 8pt",
        "  gfm: default",
        "---",
        "",
        "This supplementary document contains Tables S1-S5 generated deterministically from the executed benchmark outputs in `02_data/processed/` via `03_code/src/build_supplementary_tables.py`.",
        "",
        "# Supplementary Table S1: Full Zero-Shot Benchmark Across Four MaveDB Assays",
        "",
        (
            f"Evaluation across human GRCh38 loci (*HBB* promoter `urn:mavedb:00000018-a-1`, $n = 561$ SNVs, "
            f"244 at $p < 0.05$; *SORT1* enhancer `urn:mavedb:00000029-a-1`, $n = 1{{,}}790$ SNVs, 1,155 at "
            f"$p < 0.05$; *BRCA1* SGE `urn:mavedb:00000097-0-2`, $n = 3{{,}}893$ SNVs, 823 non-functional at "
            f"score $\\le -1.328$) plus the post-review *S. cerevisiae SUL1* promoter control "
            f"(`urn:mavedb:00000009-a-1`, $n = 1{{,}}460$ SNVs, 108 with $|\\text{{score}}| \\ge 0.05$; "
            f"AlphaGenome and UCSC GRCh38 tracks N/A). Confidence intervals reflect 2,000 bootstrap resamples "
            f"(seed 42; position-clustered CIs resample genomic sites). Local GPU inference times report median "
            f"duration across 3 warm runs on an NVIDIA RTX 4060 Laptop GPU (8 GiB VRAM) under FP16 autocast; "
            f"AlphaGenome cold gRPC queries totaled {cold_s:.2f} s across {n_win} GRCh38 windows before disk "
            f"caching. Tracks labeled `avi_feature_importance` and `avi_internal_shap_attribution` represent "
            f"AlphaGenome internal SHAP feature attributions explaining `AVI_SCORE`; `ucsc_raw_conservation` "
            f"reports independent raw UCSC hg38 bigWig tracks (`phyloP470wayBW`, `phastCons470way`; on *SORT1*, "
            f"6 SNVs across 2 unaligned bases at `chr1:109274969-109274970` lack UCSC 470-way coverage, leaving "
            f"$n = 1{{,}}784$ complete cases); and `NegCtrl` denotes naive 50/50 rank-average negative controls."
        ),
        "",
        "| Dataset | Engine (Mode) | Scorer Group | Med. Time (s) | Peak VRAM (MB) | Spearman $|\\rho|$ (95% SNV CI) | AUROC (95% Clustered CI) | AUPRC (95% CI) | Loss-Only AUROC |",
        "| :--- | :--- | :--- | ---: | ---: | :--- | :--- | :--- | ---: |",
    ]

    for _, r in bench_df.iterrows():
        lines.append(
            f"| {_escape_md_cell(r['dataset'])} | `{_escape_md_code(_clean_engine_name(str(r['engine']), str(r['mode'])))}` | `{_escape_md_code(r['scorer_group'])}` | "
            f"{_fmt_float(r['inference_seconds'], 3)} | {_fmt_float(r['peak_vram_mb'], 1)} | "
            f"{_fmt_float(r['spearman_abs'])} {_fmt_str(r['spearman_abs_ci95'])} | "
            f"{_fmt_float(r['auroc'])} {_fmt_str(r['auroc_cluster_ci95'])} | "
            f"{_fmt_float(r['auprc'])} {_fmt_str(r['auprc_ci95'])} | "
            f"{_fmt_float(r['auroc_loss_dir'])} |"
        )

    lines.extend(
        [
            "",
            "# Supplementary Table S2: BRCA1 SGE Variant-Class Stratification",
            "",
            "Stratified performance on *BRCA1* (`n = 3,893`) separating all exonic SNVs (`Exonic_All`, $n = 2{,}859$, 588 positives), `Coding_Exonic` ($n = 2{,}803$, 588 positives), `Missense`-only ($n = 2{,}077$, 432 positives), exonic 5'-UTR (`UTR5_Exonic`, $n = 56$, 0 LOF positives; AUROC/AUPRC undefined), and `Intronic/Splice` flanking SNVs (`r\"c\\.-?\\d+[+-]\\d+\"`, $n = 1{,}034$, 235 positives).",
            "",
            "| Variant Class | Engine (Mode) | $n$ (Pos) | Spearman $|\\rho|$ (95% Clustered CI) | AUROC (95% Clustered CI) | AUPRC (95% CI) |",
            "| :--- | :--- | ---: | :--- | :--- | :--- |",
        ]
    )

    for _, r in split_df.iterrows():
        lines.append(
            f"| {_escape_md_cell(r['split'])} | `{_escape_md_code(_clean_engine_name(str(r['engine']), str(r['mode'])))}` | "
            f"{int(r['n_variants'])} ({int(r['n_positives'])}) | "
            f"{_fmt_float(r['spearman_abs'])} {_fmt_str(r['spearman_abs_cluster_ci95'])} | "
            f"{_fmt_float(r['auroc'])} {_fmt_str(r['auroc_cluster_ci95'])} | "
            f"{_fmt_float(r['auprc'])} {_fmt_str(r['auprc_ci95'])} |"
        )

    lines.extend(
        [
            "",
            "# Supplementary Table S3: Genomic Context Ablation and Hardware Scaling on RTX 4060 (8 GiB)",
            "",
            "Sensitivity of local Nucleotide Transformer models in FP16 autocast across centered GRCh38 window widths (native MaveDB interval, 1,000 bp, and 4,000 bp), reporting median warm latency across 3 passes and peak allocated VRAM over identical central 561 (*HBB*) and 1,790 (*SORT1*) SNVs.",
            "",
            "| Dataset | Model | Context (bp) | Mode | Med. Time (s) | Peak VRAM (MB) | Spearman $|\\rho|$ | AUROC (95% Clustered CI) | AUPRC | Loss-Only AUROC |",
            "| :--- | :--- | ---: | :--- | ---: | ---: | ---: | :--- | ---: | ---: |",
        ]
    )

    for _, r in ablation_df.iterrows():
        short_m = (
            str(r["model"])
            .replace("nucleotide-transformer-", "NT-")
            .replace("-multi-species", "")
            .replace("-human-ref", "-human")
        )
        lines.append(
            f"| {_escape_md_cell(r['dataset'])} | `{_escape_md_code(short_m)}` | {int(r['context_bp'])} | {_escape_md_cell(r['mode'])} | "
            f"{_fmt_float(r['inference_seconds'], 3)} | {_fmt_float(r['peak_vram_mb'], 1)} | "
            f"{_fmt_float(r['spearman_abs'])} | {_fmt_float(r['auroc'])} {_fmt_str(r['auroc_cluster_ci95'])} | "
            f"{_fmt_float(r['auprc'])} | {_fmt_float(r['auroc_loss_dir'])} |"
        )

    lines.extend(
        [
            "",
            "# Supplementary Table S4: Paired Statistical Comparisons, Steiger's Z-Tests, and Full BH FDR Corrections",
            "",
            (
                f"Complete family of {n_tests} hypothesis tests: two-sided paired bootstrap AUROC differences "
                f"($N = 2{{,}}000$ resamples, SNV and position-clustered, two-sided bootstrap floor $2/(B+1)$), "
                f"two-sided Spearman rank concordance tests, and Steiger's dependent correlation Z-tests comparing "
                f"`marginal` vs. `masked` scoring against experimental effects (`|dLLR|` on *HBB*/*SORT1*/*SUL1*; "
                f"`-dLLR` on *BRCA1*). `fdr_bh_all` applies Benjamini-Hochberg adjustment across all {n_tests} tests; "
                f"`fdr_bh_cluster` adjusts all position-clustered AUROC contrasts. All *SUL1*, external UCSC, "
                f"and the 3 `AVI + Best Local NT` negative-control fusion contrasts are tagged "
                f"`post_hoc_amendment` per Protocol Amendment (2026-12-01)."
            ),
            "",
            "| Dataset | Tier | Test | Comparison | Estimate | SNV 95% CI / Stat | Clustered 95% CI | Raw $p$ | Cluster $p$ | BH FDR (All) | BH FDR (Clustered) |",
            "| :--- | :--- | :--- | :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: |",
        ]
    )

    for _, r in stats_df.iterrows():
        lines.append(
            f"| {_escape_md_cell(r['dataset'])} | `{_escape_md_code(r['hypothesis_tier'])}` | `{_escape_md_code(r['test_type'])}` | {_escape_md_cell(r['comparison'])} | "
            f"{_fmt_float(r['delta_metric'])} | {_fmt_str(r['ci95'])} | {_fmt_str(r['cluster_ci95'])} | "
            f"{_fmt_pval(r['p_value'])} | {_fmt_pval(r['cluster_p_value'])} | "
            f"{_fmt_pval(r['fdr_bh_all'])} | {_fmt_pval(r.get('fdr_bh_cluster'))} |"
        )

    if not diag_df.empty:
        total_diag_s = float(diag_df["total_script_seconds"].iloc[0])
        lines.extend(
            [
                "",
                "# Supplementary Table S5: BRCA1 NT-v2-500m Context Extension (1,000 bp) and 6-Frame Shift-Averaging Diagnostic",
                "",
                (
                    f"Diagnostic evaluation of `NT-v2-500m` (`FP16`, RTX 4060 8 GiB, total diagnostic runtime "
                    f"{total_diag_s:.2f} s) across all 13 *BRCA1* windows (`N = 3,893` SNVs; `Coding_Exonic` "
                    f"$n = 2{{,}}803$, `Missense` $n = 2{{,}}077$, `Intronic/Splice` $n = 1{{,}}034$) comparing "
                    f"native (`122-133 bp`) vs. centered `1,000 bp` GRCh38 context and single-frame vs. 6-frame "
                    f"shift-averaged (`s = 0..5`) `marginal` scoring. Because every *BRCA1* SNV lies at least "
                    f"12 bp inside window boundaries, 0/3,893 SNVs hit the `-1.5` unseen-kmer fallback and all "
                    f"3,893 SNVs receive full 6/6 frame coverage."
                ),
                "",
                "| Condition | Context | Framing | Mode | Split | $n$ (Pos) | Time (s) | VRAM (MB) | Spearman $|\\rho|$ | AUROC (95% Clustered CI) | AUPRC (95% CI) |",
                "| :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |",
            ]
        )
        for _, r in diag_df.iterrows():
            lines.append(
                f"| `{_escape_md_code(r['condition'])}` | `{_escape_md_code(r['context_label'])}` | `{_escape_md_code(r['framing'])}` | `{_escape_md_code(r['mode'])}` | "
                f"{_escape_md_cell(r['split'])} | {int(r['n_variants'])} ({int(r['n_positives'])}) | "
                f"{_fmt_float(r['inference_seconds'], 3)} | {_fmt_float(r['peak_vram_mb'], 1)} | "
                f"{_fmt_float(r['spearman_abs'])} | {_fmt_float(r['auroc'])} {_fmt_str(r['auroc_cluster_ci95'])} | "
                f"{_fmt_float(r['auprc'])} {_fmt_str(r['auprc_ci95'])} |"
            )

    out_path = PAPER_ROOT / "05_manuscript" / "supplementary" / "supplementary_material.qmd"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
