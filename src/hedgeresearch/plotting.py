"""One consistent, print-friendly figure style for the paper and the guide.

Colours follow a validated categorical order (colour-vision-deficiency safe for
adjacent series), a single-hue sequential ramp and a blue/red diverging pair with
a grey midpoint. Lines are thin, gridlines are hairlines, text never wears a
series colour, and charts never use two y-axes.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = SERIES
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df", "#ffffff"
GRAY = "#b5b4ae"
SEQ_BLUE = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5",
            "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
SEQ_CMAP = LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUE)
DIV_CMAP = LinearSegmentedColormap.from_list("div_blue_red", ["#104281", "#3987e5", "#9ec5f4", "#f0efec",
                                                               "#f3b0ad", "#e66767", "#a8292a"])

CATEGORY_COLORS = {"ETF-same-index": BLUE, "ETF-same-sector": ORANGE, "ETF-related": AQUA, "Stock-industry": YELLOW,
                   "Mixed": GRAY}
CATEGORY_LABELS = {"ETF-same-index": "ETFs, same index", "ETF-same-sector": "ETFs, same sector",
                   "ETF-related": "ETFs, related", "Stock-industry": "stocks, same industry", "Mixed": "mixed"}


def setup(font_size: float = 9.0):
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "font.family": "DejaVu Sans", "font.size": font_size,
        "axes.titlesize": font_size + 1, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelsize": font_size, "axes.labelcolor": INK2, "axes.edgecolor": GRID,
        "axes.linewidth": 0.8, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "grid.linestyle": "-", "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": font_size - 0.5,
        "ytick.labelsize": font_size - 0.5, "xtick.major.size": 0, "ytick.major.size": 0,
        "legend.frameon": False, "legend.fontsize": font_size - 0.5, "text.color": INK,
        "lines.linewidth": 1.5, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
        "axes.prop_cycle": matplotlib.cycler(color=SERIES), "patch.linewidth": 0,
    })


def save(fig, path, also_png: bool = True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".pdf"))
    if also_png:
        fig.savefig(path.with_suffix(".png"), dpi=200)
    plt.close(fig)


def label_end(ax, x, y, text, color=INK2, dx=4, fontsize=None):
    """Direct label at the end of a line (text in ink, not the series colour)."""
    ax.annotate(text, (x, y), xytext=(dx, 0), textcoords="offset points", va="center", ha="left",
                color=color, fontsize=fontsize or plt.rcParams["font.size"] - 1)
