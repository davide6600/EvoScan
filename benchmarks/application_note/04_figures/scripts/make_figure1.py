#!/usr/bin/env python3
"""
Deterministic publication figure generator for Figure 1 (4-panel composite, 178 mm).
Reads all numerical data directly from 02_data/processed/*.csv without hardcoding.
Outputs vector PDF (TrueType fonttype 42) and 600 DPI PNG to 04_figures/output/.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Tuple

import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
PAPER_ROOT = Path(__file__).resolve().parents[2]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

try:
    from plot_style import OKABE_ITO, apply_publication_style, save_figure  # noqa: E402
except ImportError:
    import matplotlib as mpl

    OKABE_ITO = {
        "orange": "#E69F00",
        "sky_blue": "#56B4E9",
        "bluish_green": "#009E73",
        "yellow": "#F0E442",
        "blue": "#0072B2",
        "vermillion": "#D55E00",
        "reddish_purple": "#CC79A7",
        "black": "#000000",
        "grey": "#666666",
    }

    def apply_publication_style(
        base_fontsize: float = 9.0,
        dpi: int = 300,
        font_family: str = "sans-serif",
        use_seaborn_ticks: bool = True,
    ) -> None:
        if use_seaborn_ticks:
            try:
                import seaborn as sns

                sns.set_style("ticks")
            except ImportError:
                pass
        mpl.rcParams.update(
            {
                "font.family": font_family,
                "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                "font.size": base_fontsize,
                "axes.titlesize": base_fontsize + 1.0,
                "axes.titleweight": "bold",
                "axes.labelsize": base_fontsize,
                "xtick.labelsize": max(base_fontsize - 1.0, 6.5),
                "ytick.labelsize": max(base_fontsize - 1.0, 6.5),
                "legend.fontsize": max(base_fontsize - 1.0, 6.5),
                "legend.frameon": False,
                "axes.spines.top": False,
                "axes.spines.right": False,
                "axes.linewidth": 0.8,
                "xtick.major.width": 0.8,
                "ytick.major.width": 0.8,
                "lines.linewidth": 1.4,
                "lines.markersize": 4.5,
                "figure.dpi": 150,
                "savefig.dpi": dpi,
                "savefig.bbox": "tight",
                "savefig.pad_inches": 0.05,
                "pdf.fonttype": 42,
                "ps.fonttype": 42,
                "svg.fonttype": "none",
            }
        )

    def save_figure(
        fig: mpl.figure.Figure,
        output_stem: str | Path,
        formats: Tuple[str, ...] = ("pdf", "png"),
        dpi: int = 300,
        close: bool = True,
    ) -> list[Path]:
        stem = Path(output_stem)
        stem.parent.mkdir(parents=True, exist_ok=True)
        saved: list[Path] = []
        for fmt in formats:
            ext = fmt.lstrip(".").lower()
            target = stem.with_suffix(f".{ext}")
            save_kwargs = {"bbox_inches": "tight", "pad_inches": 0.05}
            if ext in {"png", "tiff", "tif", "jpg", "jpeg"}:
                save_kwargs["dpi"] = dpi
            fig.savefig(target, format=ext, **save_kwargs)
            saved.append(target)
        if close:
            plt.close(fig)
        return saved


def _parse_ci(ci_str: str) -> Tuple[float, float]:
    """Parse '[lo, hi]' string from summary CSV into numeric bounds."""
    nums = re.findall(r"[-+]?\d*\.\d+|\d+", str(ci_str))
    if len(nums) != 2:
        return (np.nan, np.nan)
    return (float(nums[0]), float(nums[1]))


def _panel_label(ax: plt.Axes, letter: str, x: float = -0.06, y: float = 1.04) -> None:
    ax.text(
        x,
        y,
        letter,
        transform=ax.transAxes,
        fontsize=11,
        fontweight="bold",
        va="bottom",
        ha="left",
        color="#000000",
    )


def draw_panel_a(ax: plt.Axes, max_vram_gib: float) -> None:
    """Panel A: Dual-engine domain-complementarity architecture schematic (>=7 pt text)."""
    ax.set_xlim(-0.15, 10.15)
    ax.set_ylim(0, 10)
    ax.axis("off")
    _panel_label(ax, "A", x=-0.02, y=1.03)
    ax.set_title("Dual-engine domain routing", loc="left", pad=8, x=0.06)

    def box(
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        body: str,
        fc: str,
        ec: str,
        title_color: str = "#111111",
    ) -> None:
        patch = patches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.10,rounding_size=0.22",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.05,
        )
        ax.add_patch(patch)
        ax.text(
            x + w / 2,
            y + h * 0.75,
            title,
            ha="center",
            va="center",
            fontsize=7.3,
            fontweight="bold",
            color=title_color,
        )
        ax.text(
            x + w / 2,
            y + h * 0.30,
            body,
            ha="center",
            va="center",
            fontsize=7.0,
            color="#222222",
            linespacing=1.18,
        )

    def arrow(x1: float, y1: float, x2: float, y2: float, color: str = "#444444", zorder: int = 2) -> None:
        arr = patches.FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>,head_length=4.5,head_width=2.8",
            linewidth=1.1,
            color=color,
            mutation_scale=1.0,
            zorder=zorder,
        )
        ax.add_patch(arr)

    box(
        0.05,
        7.80,
        9.90,
        1.70,
        "Sequence or Interval Input",
        "4 × L SNV scan routed by domain",
        fc="#F4F6F8",
        ec="#555555",
    )

    box(
        0.05,
        4.15,
        4.70,
        2.65,
        "EvoScanEngine (Local)",
        f"Non-human / synthetic\nNT FP16 (≤ {max_vram_gib:.2f} GiB)\n1-pass & masked ΔLLR",
        fc="#EBF4FA",
        ec=OKABE_ITO["blue"],
        title_color=OKABE_ITO["blue"],
    )

    box(
        5.25,
        4.15,
        4.70,
        2.65,
        "AlphaGenome (Cloud)",
        "Human GRCh38 (≤ 1 kb)\nAVI Phred (0–70)\n18 SHAP / 10 UI tracks",
        fc="#E8F6F0",
        ec=OKABE_ITO["bluish_green"],
        title_color=OKABE_ITO["bluish_green"],
    )

    ax.text(
        2.40,
        3.55,
        "Heuristic: Kimura-2P+CpG",
        ha="center",
        va="center",
        fontsize=7.0,
        style="italic",
        color="#444444",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.94, "pad": 1.2},
        zorder=4,
    )
    ax.text(
        7.60,
        3.55,
        "Atlas variant URLs",
        ha="center",
        va="center",
        fontsize=7.0,
        style="italic",
        color="#444444",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.94, "pad": 1.2},
        zorder=4,
    )

    box(
        0.05,
        0.35,
        9.90,
        2.50,
        "Unified Studio & CLI Export",
        "Streamlit UI: Plotly DMS heatmaps\nCLI (evoscan.cli): CSV & JSON",
        fc="#FFF6EA",
        ec=OKABE_ITO["orange"],
        title_color="#995800",
    )

    arrow(2.40, 7.68, 2.40, 6.92, color=OKABE_ITO["blue"], zorder=2)
    arrow(7.60, 7.68, 7.60, 6.92, color=OKABE_ITO["bluish_green"], zorder=2)
    arrow(2.40, 4.05, 2.40, 2.95, color=OKABE_ITO["blue"], zorder=2)
    arrow(7.60, 4.05, 7.60, 2.95, color=OKABE_ITO["bluish_green"], zorder=2)

    ax.text(2.60, 7.32, "Non-GRCh38", fontsize=7.0, color=OKABE_ITO["blue"], va="center")
    ax.text(7.80, 7.32, "Human GRCh38", fontsize=7.0, color=OKABE_ITO["bluish_green"], va="center")


def draw_panel_b(
    ax: plt.Axes,
    bench_df: pd.DataFrame,
    stats_df: pd.DataFrame,
) -> None:
    """Panel B: Regulatory & non-human MPRA/DMS validation (point-and-95%-CI plot)."""
    _panel_label(ax, "B", x=-0.13, y=1.03)
    ax.set_title("Regulatory & non-human validation", loc="left", pad=8)

    loci = ["HBB", "SORT1", "SUL1"]
    n_map = {ds: int(bench_df[bench_df["dataset"] == ds]["n_variants"].iloc[0]) for ds in loci}
    locus_labels = [
        f"HBB (human)\n(n = {n_map['HBB']:,})",
        f"SORT1 (human)\n(n = {n_map['SORT1']:,})",
        f"SUL1 (yeast)\n(n = {n_map['SUL1']:,})",
    ]

    categories = [
        ("Best NT (local)", OKABE_ITO["sky_blue"], "o"),
        ("Heuristic (CPU)", OKABE_ITO["vermillion"], "s"),
        ("AG AVI_SCORE", OKABE_ITO["orange"], "D"),
        ("AG MAX_ABS_DNASE", OKABE_ITO["bluish_green"], "^"),
        ("AG MAX_ABS_RNA_SEQ", OKABE_ITO["reddish_purple"], "v"),
    ]

    x = np.arange(len(loci), dtype=float)
    offsets = np.linspace(-0.28, 0.28, len(categories))

    ax.axhline(0.50, linestyle="--", linewidth=0.9, color="#777777", zorder=1)

    pts_lookup = {}
    for c_idx, (cat, color, marker) in enumerate(categories):
        xs_c, ys_c, lo_c, hi_c = [], [], [], []
        for l_idx, ds in enumerate(loci):
            sub_ds = bench_df[bench_df["dataset"] == ds]
            if cat == "Best NT (local)":
                row = sub_ds[sub_ds["engine"].str.contains("nucleotide-transformer")].sort_values(
                    "auroc", ascending=False
                ).iloc[0]
            elif cat == "Heuristic (CPU)":
                row = sub_ds[sub_ds["engine"] == "simulation-biophysics-engine"].iloc[0]
            else:
                mode_key = cat.replace("AG ", "")
                match = sub_ds[sub_ds["mode"] == mode_key]
                if match.empty:
                    continue
                row = match.iloc[0]

            pt = float(row["auroc"])
            lo, hi = _parse_ci(row["auroc_cluster_ci95"])
            xs_c.append(x[l_idx] + offsets[c_idx])
            ys_c.append(pt)
            lo_c.append(max(0.0, pt - lo))
            hi_c.append(max(0.0, hi - pt))
            pts_lookup[(ds, cat)] = (x[l_idx] + offsets[c_idx], pt, hi)

        ax.errorbar(
            xs_c,
            ys_c,
            yerr=[lo_c, hi_c],
            fmt=marker,
            color=color,
            markeredgecolor="#222222",
            markeredgewidth=0.55,
            markersize=5.2,
            elinewidth=1.05,
            capsize=2.2,
            label=cat,
            zorder=3,
        )

    sort1_comp = stats_df[
        (stats_df["dataset"] == "SORT1")
        & (stats_df["comparison"] == "AlphaGenome MAX_ABS_DNASE vs AVI_SCORE")
    ].iloc[0]
    delta_val = float(sort1_comp["delta_metric"])
    fdr_val = float(sort1_comp["fdr_bh_cluster"])

    x_avi, _, _ = pts_lookup[("SORT1", "AG AVI_SCORE")]
    x_dnase, _, hi_dnase = pts_lookup[("SORT1", "AG MAX_ABS_DNASE")]
    y_top = hi_dnase + 0.025
    ax.plot(
        [x_avi, x_avi, x_dnase, x_dnase],
        [y_top - 0.014, y_top, y_top, y_top - 0.014],
        color="#111111",
        linewidth=0.95,
        zorder=5,
    )
    ax.text(
        (x_avi + x_dnase) / 2,
        y_top + 0.010,
        f"+{delta_val:.3f} (FDR={fdr_val:.1e})",
        ha="center",
        va="bottom",
        fontsize=7.0,
        fontweight="bold",
        color="#111111",
    )

    ax.text(
        x[2] + 0.08,
        0.65,
        "AlphaGenome:\nN/A (yeast)",
        ha="center",
        va="center",
        fontsize=7.0,
        style="italic",
        color="#555555",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(locus_labels, fontsize=7.3)
    ax.tick_params(axis="y", labelsize=7.5)
    ax.set_ylabel("AUROC (95% clustered CI)", fontsize=8.0)
    ax.set_xlim(-0.48, 2.52)
    ax.set_ylim(0.36, 0.96)
    ax.legend(
        loc="upper left",
        ncol=2,
        fontsize=7.0,
        frameon=False,
        columnspacing=0.65,
        handletextpad=0.25,
        bbox_to_anchor=(0.0, 1.02),
    )


def draw_panel_c(ax: plt.Axes, split_df: pd.DataFrame, total_brca1_n: int) -> None:
    """Panel C: BRCA1 SGE variant-class stratification across Coding, Missense, and Intronic."""
    _panel_label(ax, "C", x=-0.12, y=1.03)
    ax.set_title(f"BRCA1 SGE stratification (n = {total_brca1_n:,})", loc="left", pad=8)

    models = [
        ("NT", "InstaDeepAI/nucleotide-transformer-v2-500m-multi-species", "marginal"),
        ("AM", "alphagenome-atlas-grpc", "ALPHAMISSENSE"),
        ("Splice", "alphagenome-atlas-grpc", "MERGED_SPLICING"),
        ("AVI", "alphagenome-atlas-grpc", "AVI_SCORE"),
    ]
    n_cod = int(split_df[split_df["split"] == "Coding_Exonic"]["n_variants"].iloc[0])
    n_mis = int(split_df[split_df["split"] == "Missense"]["n_variants"].iloc[0])
    n_int = int(split_df[split_df["split"] == "Intronic/Splice"]["n_variants"].iloc[0])

    splits = [
        ("Coding_Exonic", f"Coding ({n_cod:,})", OKABE_ITO["blue"]),
        ("Missense", f"Missense ({n_mis:,})", OKABE_ITO["bluish_green"]),
        ("Intronic/Splice", f"Intronic ({n_int:,})", OKABE_ITO["vermillion"]),
    ]

    x_auroc = np.arange(len(models), dtype=float)
    x_auprc = np.arange(len(models), dtype=float) + 4.55
    bar_w = 0.25
    shifts = [-bar_w, 0.0, bar_w]

    ax.plot([-0.48, 3.48], [0.50, 0.50], linestyle="--", linewidth=0.8, color="#777777", zorder=1)
    avi_ex_int = split_df[
        (split_df["mode"] == "AVI_SCORE") & (split_df["split"].isin(["Exonic_All", "Intronic/Splice"]))
    ]
    pos_rate = float(avi_ex_int["n_positives"].sum()) / float(avi_ex_int["n_variants"].sum())
    ax.plot([4.08, 8.02], [pos_rate, pos_rate], linestyle=":", linewidth=0.9, color="#777777", zorder=1)
    ax.axvline(3.78, linestyle="-", linewidth=0.7, color="#CCCCCC", zorder=1)

    for s_idx, (split_key, split_label, color) in enumerate(splits):
        shift = shifts[s_idx]
        roc_pts, roc_lo, roc_hi = [], [], []
        prc_pts, prc_lo, prc_hi = [], [], []
        for _, eng, mode in models:
            row = split_df[
                (split_df["split"] == split_key)
                & (split_df["engine"] == eng)
                & (split_df["mode"] == mode)
            ].iloc[0]
            r_pt = float(row["auroc"])
            r_l, r_h = _parse_ci(row["auroc_cluster_ci95"])
            p_pt = float(row["auprc"])
            p_l, p_h = _parse_ci(row["auprc_ci95"])

            roc_pts.append(r_pt)
            roc_lo.append(max(0.0, r_pt - r_l))
            roc_hi.append(max(0.0, r_h - r_pt))
            prc_pts.append(p_pt)
            prc_lo.append(max(0.0, p_pt - p_l))
            prc_hi.append(max(0.0, p_h - p_pt))

        ax.bar(
            x_auroc + shift,
            roc_pts,
            width=bar_w * 0.90,
            color=color,
            edgecolor="#222222",
            linewidth=0.45,
            label=split_label,
            yerr=[roc_lo, roc_hi],
            error_kw={"elinewidth": 0.75, "capsize": 1.4, "ecolor": "#222222"},
            zorder=3,
        )
        ax.bar(
            x_auprc + shift,
            prc_pts,
            width=bar_w * 0.90,
            color=color,
            alpha=1.0,
            edgecolor="#222222",
            linewidth=0.45,
            yerr=[prc_lo, prc_hi],
            error_kw={"elinewidth": 0.75, "capsize": 1.4, "ecolor": "#222222"},
            zorder=3,
        )

    am_intronic_auc = float(
        split_df[
            (split_df["split"] == "Intronic/Splice") & (split_df["mode"] == "ALPHAMISSENSE")
        ]["auroc"].iloc[0]
    )
    ax.text(
        x_auroc[1] + shifts[2],
        am_intronic_auc + 0.032,
        f"{am_intronic_auc:.3f}",
        ha="center",
        va="bottom",
        fontsize=7.0,
        color=OKABE_ITO["vermillion"],
        fontweight="bold",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.88, "pad": 0.35},
        zorder=5,
    )

    ax.text(1.5, 1.015, "AUROC", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#222222")
    ax.text(6.05, 1.015, "AUPRC", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#222222")

    short_labels = [m[0] for m in models]
    ax.set_xticks(list(x_auroc) + list(x_auprc))
    ax.set_xticklabels(short_labels + short_labels, fontsize=7.2)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.tick_params(axis="y", labelsize=7.5)
    ax.set_ylabel("Score (95% bootstrap CI)", fontsize=8.0)
    ax.set_xlim(-0.55, 8.10)
    ax.set_ylim(0.0, 1.24)
    ax.legend(
        loc="upper center",
        ncol=3,
        fontsize=7.0,
        frameon=False,
        bbox_to_anchor=(0.50, 1.02),
        columnspacing=0.6,
        handletextpad=0.3,
    )


def draw_panel_d(gs_slot: gridspec.SubplotSpec, ablation_df: pd.DataFrame) -> None:
    """Panel D: Consumer-GPU hardware scaling on proportional log10 context axis."""
    inner = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=gs_slot, height_ratios=[1.32, 1.0], hspace=0.14
    )
    ax_lat = plt.gcf().add_subplot(inner[0])
    ax_vram = plt.gcf().add_subplot(inner[1], sharex=ax_lat)

    _panel_label(ax_lat, "D", x=-0.13, y=1.05)
    ax_lat.set_title("Hardware scaling (RTX 4060 8 GiB)", loc="left", pad=8)

    ctx_order = sorted(int(v) for v in ablation_df["context_bp"].unique())
    ctx_labels = [
        f"{bp}\n(HBB)" if bp < 300 else (f"{bp}\n(SORT1)" if bp == 600 else f"{bp:,}")
        for bp in ctx_order
    ]

    model_specs = [
        ("nucleotide-transformer-v2-100m-multi-species", "NT-v2-100M", OKABE_ITO["sky_blue"]),
        ("nucleotide-transformer-v2-500m-multi-species", "NT-v2-500M", OKABE_ITO["orange"]),
        ("nucleotide-transformer-500m-human-ref", "NT-500M-hum", OKABE_ITO["bluish_green"]),
    ]

    ax_lat.axhspan(0.01, 1.0, color="#EEF7F2", alpha=0.75, zorder=0)
    ax_lat.axhline(1.0, linestyle="--", linewidth=0.8, color="#666666", zorder=1)
    ax_lat.text(ctx_order[-1] * 0.96, 0.030, "Sub-second (<1 s)", ha="right", va="bottom", fontsize=7.0, color="#2D6A4F")

    vram_styles = {
        "nucleotide-transformer-v2-100m-multi-species": {"marker": "o", "markersize": 3.6, "mfc": OKABE_ITO["sky_blue"], "mew": 0.8, "zorder": 3},
        "nucleotide-transformer-v2-500m-multi-species": {"marker": "s", "markersize": 4.4, "mfc": OKABE_ITO["orange"], "mew": 0.8, "zorder": 4},
        "nucleotide-transformer-500m-human-ref": {"marker": "D", "markersize": 3.8, "mfc": "white", "mew": 1.2, "zorder": 5},
    }
    for model_id, short_name, color in model_specs:
        sub_m = ablation_df[ablation_df["model"] == model_id]
        for mode, ls, marker in [("marginal", "-", "o"), ("masked", "--", "^")]:
            ys_lat = [
                float(sub_m[(sub_m["context_bp"] == bp) & (sub_m["mode"] == mode)]["inference_seconds"].mean())
                for bp in ctx_order
            ]
            ax_lat.plot(
                ctx_order,
                ys_lat,
                linestyle=ls,
                marker=marker,
                markersize=3.8,
                linewidth=1.2,
                color=color,
                label=f"{short_name} ({mode})",
                zorder=3,
            )

        # Peak VRAM across both marginal and masked per (model, bp)
        ys_vram_gib = [
            float(sub_m[sub_m["context_bp"] == bp]["peak_vram_mb"].max()) / 1024.0
            for bp in ctx_order
        ]
        st = vram_styles[model_id]
        ax_vram.plot(
            ctx_order,
            ys_vram_gib,
            linestyle="-",
            marker=st["marker"],
            markersize=st["markersize"],
            markerfacecolor=st["mfc"],
            markeredgewidth=st["mew"],
            linewidth=1.2,
            color=color,
            label=short_name,
            zorder=st["zorder"],
        )

    ax_lat.set_xscale("log")
    ax_lat.set_yscale("log")
    ax_lat.set_ylim(0.020, 1500.0)
    ax_lat.set_ylabel("Median latency (s)", fontsize=8.0)
    ax_lat.tick_params(axis="y", labelsize=7.5)
    plt.setp(ax_lat.get_xticklabels(), visible=False)
    ax_lat.legend(
        loc="upper left",
        ncol=2,
        fontsize=7.0,
        frameon=False,
        columnspacing=0.45,
        handlelength=1.2,
        handletextpad=0.25,
        bbox_to_anchor=(0.0, 1.03),
    )

    max_vram_mb = float(ablation_df["peak_vram_mb"].max())
    max_vram_gib = max_vram_mb / 1024.0
    vram_pct = 100.0 * max_vram_mb / 8188.0
    ax_vram.axhline(max_vram_gib, linestyle=":", linewidth=0.9, color=OKABE_ITO["vermillion"], zorder=2)
    ax_vram.text(
        ctx_order[0] * 1.03,
        max_vram_gib + 0.08,
        f"Max: {max_vram_gib:.2f} GiB ({max_vram_mb:,.1f} MB, {vram_pct:.1f}%)",
        fontsize=7.0,
        fontweight="bold",
        color=OKABE_ITO["vermillion"],
    )
    ax_vram.set_xscale("log")
    ax_vram.set_xlim(ctx_order[0] * 0.85, ctx_order[-1] * 1.18)
    ax_vram.set_ylim(0.0, 1.45)
    ax_vram.set_ylabel("Peak VRAM (GiB)", fontsize=8.0)
    ax_vram.tick_params(axis="y", labelsize=7.5)
    ax_vram.xaxis.set_major_locator(mticker.FixedLocator(ctx_order))
    ax_vram.xaxis.set_minor_locator(mticker.NullLocator())
    ax_vram.set_xticklabels(ctx_labels, fontsize=7.2)
    ax_vram.set_xlabel("Genomic context length (bp, log scale)", fontsize=8.0)


def main() -> None:
    apply_publication_style(base_fontsize=8.0, dpi=600, use_seaborn_ticks=True)
    proc_dir = PAPER_ROOT / "02_data" / "processed"
    bench_df = pd.read_csv(proc_dir / "benchmark_summary_full.csv")
    split_df = pd.read_csv(proc_dir / "brca1_split_summary_full.csv")
    ablation_df = pd.read_csv(proc_dir / "context_ablation_summary.csv")
    stats_df = pd.read_csv(proc_dir / "statistical_comparisons_full.csv")

    max_vram_gib = float(ablation_df["peak_vram_mb"].max()) / 1024.0
    total_brca1_n = int(bench_df[bench_df["dataset"] == "BRCA1"]["n_variants"].iloc[0])

    fig = plt.figure(figsize=(7.01, 6.90))
    gs = gridspec.GridSpec(
        2,
        2,
        figure=fig,
        width_ratios=[1.0, 1.06],
        height_ratios=[1.0, 1.18],
        wspace=0.34,
        hspace=0.38,
    )

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])

    draw_panel_a(ax_a, max_vram_gib=max_vram_gib)
    draw_panel_b(ax_b, bench_df, stats_df)
    draw_panel_c(ax_c, split_df, total_brca1_n=total_brca1_n)
    draw_panel_d(gs[1, 1], ablation_df)

    out_stem = PAPER_ROOT / "04_figures" / "output" / "fig1"
    saved = save_figure(fig, out_stem, formats=("pdf", "png"), dpi=600)
    print(f"Saved Figure 1 outputs: {[str(p) for p in saved]}")


if __name__ == "__main__":
    main()
