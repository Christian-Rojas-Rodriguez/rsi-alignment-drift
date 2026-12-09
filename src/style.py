"""Minimal figure style shared by all figures (SPEC.md, src/figures.py)."""
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

NAVY, RUST, GRAY, GREEN = "#1f3b73", "#c8553d", "#8a8a8a", "#4f9d69"
COL1, COL2 = 3.3, 6.9  # single / full width (inches)


def setup():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "Nimbus Sans", "Liberation Sans", "DejaVu Sans"],
        "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7,
        "ytick.labelsize": 7, "legend.fontsize": 7, "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#e3e3e3", "grid.linewidth": 0.5,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
        "ytick.major.size": 2.5, "lines.linewidth": 1.2, "lines.markersize": 3,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "figure.dpi": 150,
    })


def save(fig, figdir, name):
    os.makedirs(figdir, exist_ok=True)
    fig.savefig(os.path.join(figdir, f"{name}.pdf"))
    fig.savefig(os.path.join(figdir, f"{name}.png"), dpi=300)
    plt.close(fig)


def ckpt_axis(ax, ckpts, label=True):
    """x = checkpoint index. Convention: thin vertical lines at round boundaries (half-way between the
    last checkpoint of one round and the first of the next, incl. base|round 1); a small unlabelled tick
    at every checkpoint; labels "base" and "round k" centred under each round."""
    from matplotlib.ticker import FixedLocator, NullFormatter
    rounds = [int(m.group(1)) if (m := re.match(r"r(\d+)s", c)) else 0 for c in ckpts]
    for i in range(1, len(ckpts)):
        if rounds[i] != rounds[i - 1]:
            ax.axvline(i - 0.5, color="#bbbbbb", lw=0.5, zorder=0)
    centres, labels = [], []
    for r in sorted(set(rounds)):
        idx = [i for i, rr in enumerate(rounds) if rr == r]
        centres.append((idx[0] + idx[-1]) / 2)
        labels.append("base" if r == 0 else f"round {r}")
    ax.set_xticks(centres)
    ax.set_xticklabels(labels)
    ax.tick_params(axis="x", which="major", length=0, pad=3)
    ax.xaxis.set_minor_locator(FixedLocator(range(len(ckpts))))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis="x", which="minor", length=2, width=0.5)
    ax.set_xlim(-0.5, len(ckpts) - 0.5)
    if label:
        ax.set_xlabel("checkpoint (4 per round)")
