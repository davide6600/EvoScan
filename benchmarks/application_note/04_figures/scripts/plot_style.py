#!/usr/bin/env python3
"""Publication-grade Matplotlib and Seaborn styling utilities.

Provides Okabe-Ito colorblind-safe palettes, journal column-width presets,
clean typography with embedded TrueType fonts (PDF/PS fonttype 42), and
consistent 300/600 DPI multi-format figure saving.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt

# Okabe-Ito colorblind-safe categorical palette
OKABE_ITO: dict[str, str] = {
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

OKABE_ITO_LIST: list[str] = [
    OKABE_ITO["blue"],
    OKABE_ITO["vermillion"],
    OKABE_ITO["bluish_green"],
    OKABE_ITO["orange"],
    OKABE_ITO["reddish_purple"],
    OKABE_ITO["sky_blue"],
    OKABE_ITO["yellow"],
    OKABE_ITO["black"],
]

# Standard journal width presets in inches
SINGLE_COL_IN: float = 3.5
ONE_HALF_COL_IN: float = 5.5
DOUBLE_COL_IN: float = 7.2


def apply_publication_style(
    base_fontsize: float = 9.0,
    dpi: int = 300,
    font_family: str = "sans-serif",
    use_seaborn_ticks: bool = True,
) -> None:
    """Configure Matplotlib rcParams for publication-ready scientific figures."""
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
            "axes.prop_cycle": mpl.cycler(color=OKABE_ITO_LIST),
            "figure.dpi": 150,
            "savefig.dpi": dpi,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.05,
            # Embed TrueType fonts so journals and Illustrator edit text cleanly
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def get_figsize(
    width: str = "single",
    aspect_ratio: float = 0.72,
    nrows: int = 1,
) -> Tuple[float, float]:
    """Return (width, height) in inches matching standard journal column widths."""
    width_map = {
        "single": SINGLE_COL_IN,
        "1.5": ONE_HALF_COL_IN,
        "double": DOUBLE_COL_IN,
    }
    w = width_map.get(width, SINGLE_COL_IN)
    h = w * aspect_ratio * max(1, nrows * 0.85 if nrows > 1 else 1)
    return (round(w, 2), round(h, 2))


def save_figure(
    fig: mpl.figure.Figure,
    output_stem: str | Path,
    formats: Iterable[str] = ("pdf", "png"),
    dpi: int = 300,
    close: bool = True,
) -> list[Path]:
    """Save a figure in multiple formats (e.g. vector PDF + 300/600 DPI PNG)."""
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
