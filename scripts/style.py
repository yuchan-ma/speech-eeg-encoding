"""Shared print styles and color ramps for the paper panels."""

import matplotlib as mpl
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.stats import sem

ink = "#141414"
# Blue, coral and violet. Columns run from light to dark within each feature.
ramps = [
    ["#87C7EA", "#4299D1", "#1768AD", "#103665"],
    ["#F9AC8C", "#F07959", "#CE402B", "#85201E"],
    ["#C2ABE1", "#9B79CF", "#7344AD", "#462474"],
]
colors = [x[2] for x in ramps]
band_colors = ramps[0]


def style():
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 8,
            "axes.titlesize": 8,
            "axes.labelsize": 8,
            "axes.titlepad": 3,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.55,
            "axes.edgecolor": ink,
            "axes.labelcolor": ink,
            "lines.linewidth": 0.75,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "xtick.major.size": 2,
            "ytick.major.size": 2,
            "xtick.major.pad": 2,
            "ytick.major.pad": 2,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "text.color": ink,
            "ytick.color": ink,
            "xtick.color": ink,
            "axes.titleweight": "normal",
            "figure.facecolor": "white",
            "pdf.fonttype": 42,
            "figure.dpi": 120,
            "savefig.dpi": 600,
        }
    )


def panel(fig, x, y, letter, text):
    fig.text(x, y, letter, weight="bold", ha="left", va="top", fontsize=9)
    fig.text(x + 0.015, y, text, ha="left", va="top", fontsize=9)


def simple_ticks(ax, symmetric=False):
    lo, hi = ax.get_ylim()
    span = max(abs(lo), abs(hi))
    unit = 10 ** np.floor(np.log10(span))
    step = np.ceil(span / unit * 2) / 2 * unit
    if symmetric:
        ax.set_ylim(-step, step)
        ax.set_yticks([-step, 0, step])
    else:
        gap = step / 2
        if lo < -0.2 * step:
            ax.set_ylim(-step, step)
            ax.set_yticks([-step, 0, step])
        else:
            ax.set_ylim(min(lo, -step * 0.05), step)
            ax.set_yticks([0, gap, step])
    assert len(ax.get_yticks()) in (2, 3)


def curve(ax, t, x, p, i, j):
    color = ramps[i][j]
    m = gaussian_filter1d(x.mean(0), 1.0)
    err = gaussian_filter1d(sem(x, axis=0), 1.0) if len(x) > 1 else np.zeros_like(m)
    ax.plot(t, m, color=color, lw=1.0)
    ax.fill_between(t, m - err, m + err, alpha=0.14, facecolor=color, linewidth=0)
    sig = np.flatnonzero(p < 0.05)
    for ids in np.split(sig, np.flatnonzero(np.diff(sig) > 1) + 1):
        if not ids.size:
            continue
        left, right = t[ids[0]] - 7.8125, t[ids[-1]] + 7.8125
        y = 0.96 - 0.065 * j
        ax.axvspan(left, right, color=color, alpha=0.09, lw=0)
        ax.plot(
            [left, right],
            [y, y],
            transform=ax.get_xaxis_transform(),
            lw=0.9,
            color=color,
        )
        ax.text(
            (left + right) / 2,
            y - 0.005,
            "*",
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="bottom",
            color=color,
            fontsize=7,
        )
