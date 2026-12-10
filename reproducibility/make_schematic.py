"""Schematic of three ways to constrain the TF activity matrix A. Run from the repo root:
    python reproducibility/make_schematic.py
Writes docs/figures/fig5_activity_schematic.png (16:9).
"""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "docs" / "figures"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
ACT_FILL, ACT_EDGE = "#dbe8f8", "#2a78d6"     # activity a_j
CHG_FILL, CHG_EDGE = "#fbdccd", "#eb6834"     # learned change under a knockdown
ZERO_FILL = "#ffffff"
plt.rcParams.update({"font.size": 13, "text.color": INK, "figure.facecolor": "white", "savefig.dpi": 240})

TFS = ["TF1", "TF2", "TF3", "TF4"]
ROWS = ["Control", "KD TF1", "KD TF2", "KD TF3", "KD TF4"]
SUB = "₁₂₃₄"


def cell(ax, x, y, fill, edge, text="", color=INK, lw=1.2):
    ax.add_patch(Rectangle((x, y), 1, 1, facecolor=fill, edgecolor=edge, lw=lw))
    if text:
        ax.text(x + 0.5, y + 0.5, text, ha="center", va="center", fontsize=13, color=color)


def frame(ax, rows, title):
    n_r, n_c = len(rows), len(TFS)
    ax.set_xlim(-1.9, n_c + 0.3)
    ax.set_ylim(-1.75, n_r + 1.35)
    ax.invert_yaxis()
    ax.axis("off")
    for j, tf in enumerate(TFS):
        ax.text(j + 0.5, -0.15, tf, ha="center", va="bottom", fontsize=12, color=INK2)
    for i, r in enumerate(rows):
        ax.text(-0.15, i + 0.5, r, ha="right", va="center", fontsize=12, color=INK2)
    head, sub = title.split("\n")
    ax.text(n_c / 2, -1.25, head, ha="center", va="bottom", fontsize=14, fontweight="bold")
    ax.text(n_c / 2, -1.2, sub, ha="center", va="top", fontsize=12.5, color=INK2)


def panel_design(ax):
    frame(ax, ROWS, "Current\nset by the design")
    for i in range(len(ROWS)):
        for j in range(len(TFS)):
            if i == j + 1:
                cell(ax, j, i, ZERO_FILL, INK2, "0", INK2)
            else:
                cell(ax, j, i, ACT_FILL, ACT_EDGE, f"a{SUB[j]}")


def panel_sparse(ax):
    frame(ax, ROWS, "Proposed\nsparse changes per knockdown")
    changed = {(1, 2), (3, 3), (4, 1)}  # (row, column): e.g. knocking down TF1 changes TF3's activity
    for i in range(len(ROWS)):
        for j in range(len(TFS)):
            if i == j + 1:
                cell(ax, j, i, ZERO_FILL, INK2, "0", INK2)
            elif (i, j) in changed:
                cell(ax, j, i, CHG_FILL, CHG_EDGE, f"a{SUB[j]}′", lw=1.8)
            else:
                cell(ax, j, i, ACT_FILL, ACT_EDGE, f"a{SUB[j]}")


def panel_free(ax):
    rows = ["cell 1", "cell 2", "cell 3", "cell 4", "cell 5"]
    frame(ax, rows, "Fully free\nper-cell activities")
    rng = np.random.default_rng(3)
    ramp = ["#eaf2fc", "#cfe0f6", "#a9c8ef", "#7eabe5", "#4f8edc"]
    for i in range(len(rows)):
        for j in range(len(TFS)):
            cell(ax, j, i, ramp[rng.integers(len(ramp))], ACT_EDGE, "?", INK2)


def note(ax, lines):
    ax.text(len(TFS) / 2, len(ROWS) + 0.3, "\n".join(lines), ha="center", va="top", fontsize=12, color=INK2,
            linespacing=1.45)


def main():
    fig, axes = plt.subplots(1, 3, figsize=(10, 5.625))
    fig.subplots_adjust(left=0.03, right=0.99, top=0.90, bottom=0.02, wspace=0.12)
    panel_design(axes[0])
    note(axes[0], ["186 parameters", "G identified as knockdown response"])
    panel_sparse(axes[1])
    note(axes[1], ["+ up to 186 × 185 sparse changes", "needs sparsity or an anchor"])
    panel_free(axes[2])
    note(axes[2], ["10,209 × 186 ≈ 1.9 million", "G not identified"])
    fig.suptitle("Three ways to constrain TF activity A", fontsize=16, fontweight="bold", y=0.975)
    fig.savefig(OUT / "fig5_activity_schematic.png")
    print("wrote", OUT / "fig5_activity_schematic.png")


if __name__ == "__main__":
    main()
