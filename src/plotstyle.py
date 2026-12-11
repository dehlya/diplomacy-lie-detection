"""Shared chart style for the notebooks (same colours as notebooks/01_eda.ipynb).

    from src.plotstyle import TRUTH, LIE, FOLD_COL, INK, INK2, SURF, use_style, save
    use_style()
"""
from pathlib import Path

import matplotlib.pyplot as plt

TRUTH, LIE = "#2a78d6", "#eb6834"                         # blue = truth, orange = lie
FOLD_COL = {"Train": "#52514e", "Validation": "#9a998f", "Test": "#c3c2b7"}
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]   # fixed order
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e8e7e3", "#fcfcfb"
FIG_DIR = Path(__file__).resolve().parents[1] / "results" / "figures"


def use_style():
    plt.rcParams.update({
        "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
        "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
        "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "font.size": 9.5,
        "legend.frameon": False, "figure.dpi": 110, "lines.linewidth": 2,
    })


def save(fig, name: str):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png", dpi=160, bbox_inches="tight")
