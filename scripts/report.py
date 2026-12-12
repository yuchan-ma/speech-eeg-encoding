import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from clusters import inference
from common import C, R, info, labels, roi, save
from figures import finish, topo
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats
from style import band_colors, curve, panel, ramps, simple_ticks


def interval(x):
    if len(x) < 2:
        return np.zeros_like(x[0])
    return stats.sem(x, axis=0)


def layer_profiles(gain, prefix=""):
    """Plot participant means and SEM for each EEG band."""
    z = 1000 * gain.mean(axis=0)
    fig, axes = plt.subplots(1, 4, figsize=(7.65, 2.03))
    fig.subplots_adjust(left=0.075, right=0.99, bottom=0.23, top=0.78, wspace=0.34)
    x = np.arange(1, 13)
    for j, ax in enumerate(axes):
        c = band_colors[j]
        err = interval(gain[:, j]) * 1000
        ax.axhline(0, color="k", lw=0.6, ls=":")
        ax.fill_between(x, z[j] - err, z[j] + err, color=c, alpha=0.17, lw=0)
        ax.plot(x, z[j], color=c, marker="o", lw=1, ms=2.6, mew=0)
        ax.set(xlim=(0.5, 12.5), xticks=[1, 4, 8, 12], xlabel="GPT-2 layer")
        if j == 0:
            ax.set_ylabel("Δr (×10$^{-3}$)")
        lo, hi = [(-6, 2), (-6, 2), (-2, 36), (-2, 18)][j]
        ax.set(ylim=(lo, hi), yticks=[-6, -3, 0] if j < 2 else [0, hi / 2, hi])
        panel(
            fig,
            ax.get_position().x0 - 0.025,
            0.965,
            "abcd"[j],
            labels[j].replace(" · ", "  "),
        )
    finish(fig, prefix + "04_layer_profiles")


def report(count=20, masked=True):
    files = sorted(C.glob(f"score??_{count}.npz"))
    n = len(files)
    group = n == 19 and count == 20
    prefix = ("" if masked else "all_") if group else "pilot_"
    if not group and not masked:
        prefix = "pilot_all_"
    tag = f"{n} participants" if group else f"Pilot · n = {n}"
    tag += f"     /     {count} runs each     /     5 held-out run folds"
    raw = np.array([np.load(p)["scores"] for p in files])
    scores = raw.mean(1)
    lags = np.load(files[0])["lags"] * 1000
    trf = np.array([np.load(p)["trf"].mean(0) for p in files])[:, [0, 1, 3]].transpose(
        0, 1, 3, 2
    )
    r = scores[:, :, 0]
    delta = np.stack([r[:, 0], r[:, 2] - r[:, 0], r[:, 15] - r[:, 2]], axis=1)
    if not masked:
        tests = np.load(R / ("estimates.npz" if group else "pilot_estimates.npz"))
        topo_p, trf_p = tests["topo_p"], tests["trf_p"]
    else:
        topo_p = inference(delta, True) if group else np.ones_like(delta[0])
        trf_p = inference(trf, False) if group else np.ones_like(trf[0])
    if masked:
        save(
            R / f"{prefix}estimates.npz",
            fold_scores=raw,
            trf=trf,
            lags_ms=lags,
            delta=delta,
            topo_p=topo_p,
            trf_p=trf_p,
            channels=info.ch_names,
            roi=roi,
        )
    fig = plt.figure(figsize=(7.65, 5.55))
    note = "" if group else f" (pilot, n = {n})"
    panel(
        fig,
        0.002,
        0.994,
        "a",
        (
            "Significant EEG sensor clusters"
            if group and masked
            else "EEG prediction by sensor"
        )
        + note,
    )
    panel(fig, 0.676, 0.994, "b", "Frontocentral TRFs")
    names = ["Acoustic", "Lexical", "Contextual"]
    for j, title in enumerate(["Delta", "Theta", "Alpha", "Beta"]):
        fig.text(0.113 + 0.132 * j, 0.912, title, ha="center")
    for i, name in enumerate(names):
        y = 0.671 - 0.281 * i
        fig.text(
            0.018,
            y + 0.103,
            name,
            va="center",
            ha="center",
            rotation=90,
            color=ramps[i][2],
            fontsize=8.5,
        )
        avg = delta[:, i].mean(0)
        vmax = max(1, round(np.max(abs(avg)) * 1000 + 0.5))
        for j in range(4):
            ax = fig.add_axes([0.047 + 0.132 * j, y, 0.133, 0.217])
            values = avg[j] * 1000
            sig = topo_p[i, j] < 0.05
            if masked:
                values = np.maximum(values, 0)
                if group:
                    values = values * sig
            cmap = (
                LinearSegmentedColormap.from_list(name, ["white", *ramps[i]])
                if masked
                else "RdBu_r"
            )
            im = topo(ax, values, vmax, cmap, positive=masked)
            ax.apply_aspect()
            # Measure from the outside of the head stroke to the top of the key.
            bottom = min(
                line.get_window_extent().y0 - line.get_linewidth() * fig.dpi / 144
                for line in ax.lines
            )
            key_y = (bottom / fig.dpi - (14 + 1) / 72) / fig.get_figheight()
            fig.add_artist(
                plt.Line2D(
                    [0.095 + 0.132 * j, 0.131 + 0.132 * j],
                    [key_y] * 2,
                    transform=fig.transFigure,
                    color=ramps[i][j],
                    lw=2,
                )
            )
        bar = fig.add_axes([0.609, y + 0.034, 0.0065, 0.144])
        cb = fig.colorbar(im, cax=bar, ticks=[0, vmax] if masked else [-vmax, 0, vmax])
        cb.ax.tick_params(labelsize=6, length=1.5)
        bar.set_title("r" if i == 0 else "Δr", fontsize=7)
        ax = fig.add_axes([0.729, y + 0.01, 0.258, 0.198])
        ax.axvline(0, ls=":", lw=0.55, color="k")
        ax.axhline(0, ls=":", lw=0.55, color="k")
        for j in range(4):
            curve(ax, lags, trf[:, i, j] * 1000, trf_p[i, j], i, j)
        ax.set(xlim=(-100, 600), xticks=[-100, 0, 200, 400, 600])
        simple_ticks(ax, True)
        ax.set_title(["Envelope", "Word onset", "Surprisal"][i])
        if i == 2:
            ax.set_xlabel("Time lag (ms)", labelpad=1)
        if i == 1:
            ax.set_ylabel("TRF weight (×10$^{-3}$)", labelpad=2)
    fig.text(0.307, 0.032, "Pearson’s r and Δr (×10$^{-3}$)", ha="center")
    finish(fig, prefix + "01_tracking")
    if not masked:
        return
    gain = (r[:, 4:] - r[:, 3:4]).mean(-1).transpose(0, 2, 1)
    layer_profiles(gain, prefix)
    fig, axs = plt.subplots(1, 4, figsize=(7.65, 1.85))
    fig.subplots_adjust(left=0.075, right=0.99, bottom=0.23, top=0.78, wspace=0.33)
    vals = r[:, [0, 1, 2, 3, 15]].mean(-1)
    for j, ax in enumerate(axs):
        y = vals[:, :, j] * 1000
        ax.axhline(0, ls=":", lw=0.6, color="k")
        ax.plot(range(5), y.T, color="#96ABC0", alpha=0.5, lw=0.4)
        ax.errorbar(
            range(5),
            y.mean(0),
            yerr=interval(y),
            color=band_colors[j],
            marker="o",
            ms=2.5,
            capsize=1.6,
            lw=1,
        )
        ax.set(
            xticks=range(5),
            xticklabels=["M1", "M2", "M3", "M4", "M5"],
            xlim=(-0.25, 4.25),
        )
        simple_ticks(ax)
        if j == 0:
            ax.set_ylabel("Pearson’s r (×10$^{-3}$)")
        panel(
            fig,
            ax.get_position().x0 - 0.025,
            0.964,
            "abcd"[j],
            labels[j].replace(" · ", "  "),
        )
    if not group:
        fig.text(0.5, 0.028, note, ha="center", fontsize=7)
    finish(fig, prefix + "05_models")
    rows = []
    for s, m, b in np.ndindex(n, 16, 4):
        rows.append(
            [
                s + 1,
                "M" + str(m + 1) if m < 4 else "M4+L" + str(m - 3),
                labels[b],
                *scores[s, m, :, b].mean(-1),
            ]
        )
    pd.DataFrame(rows, columns=["subject", "model", "band", "pearson_r", "r2"]).to_csv(
        R / f"{prefix}scores.csv", index=False
    )
    print(tag, vals.mean(0), flush=True)
    if masked:
        report(count, False)


if __name__ == "__main__":
    report(int(sys.argv[1]) if len(sys.argv) > 1 else 20)
