import matplotlib as mpl
import matplotlib.pyplot as plt
import mne
import numpy as np
from common import FS, C, R, bands, info, labels, roi
from style import colors, ink

mpl.use("Agg")
from style import panel, simple_ticks, style

style()


def finish(fig, name):
    fig.savefig(R / (name + ".png"), dpi=600, bbox_inches="tight")
    plt.close(fig)


def topo(ax, x, lim, cmap="RdBu_r", mask=None, positive=False):
    im = mne.viz.plot_topomap(
        x,
        info,
        axes=ax,
        show=False,
        cmap=cmap,
        contours=(np.linspace(0, lim, 7)[1:-1] if positive else 5)
        if np.ptp(x) > 0
        else 0,
        sensors=False,
        vlim=(0 if positive else -lim, lim),
        mask=mask,
        mask_params={
            "marker": "o",
            "markerfacecolor": "white",
            "markeredgecolor": ink,
            "linewidth": 0,
            "markersize": 3,
            "markeredgewidth": 0.5,
        },
    )[0]

    for line in ax.lines:
        line.set_linewidth(0.65)
    return im


def qc():
    d = np.load(C / "qc.npz")
    fig = plt.figure(figsize=(7.65, 4.86))
    panel(fig, 0.002, 0.995, "a", "Raw EEG")
    panel(fig, 0.512, 0.995, "b", "Preprocessed EEG")
    for i, (x, fs) in enumerate([(d["x"], 512), (d["y"], 128)]):
        ax = fig.add_axes([0.054 + i * 0.501, 0.742, 0.427, 0.192])
        ind = roi[:3]
        y = x[ind, fs * 2 : fs * 7]
        y = y - y.mean(1, keepdims=True)
        dy = np.percentile(abs(y), 98) * 2.3
        ax.plot(
            np.arange(y.shape[1]) / fs + 2,
            y.T + np.arange(3) * dy,
            color=colors[i],
            lw=0.45,
        )
        ax.set(
            yticks=np.arange(3) * dy,
            yticklabels=np.array(info.ch_names)[ind],
            xlim=(2, 7),
            xlabel="Time (s)",
        )
        ax.text(
            1,
            1.02,
            f"{dy:.1f} a.u. spacing",
            fontsize=6.5,
            ha="right",
            transform=ax.transAxes,
        )
    panel(fig, 0.002, 0.625, "c", "Power spectral density")
    panel(fig, 0.512, 0.625, "d", "Independent components")
    ax = fig.add_axes([0.075, 0.368, 0.403, 0.19])
    for f, p, c, n in [
        (d["f"], d["raw_psd"], colors[0], "Raw"),
        (d["g"], d["q"], colors[1], "Clean"),
    ]:
        ax.plot(f, 10 * np.log10(np.median(p, 0)), color=c, label=n, lw=0.85)
    ax.set(
        xlim=(0, 50),
        ylim=(-49, 31),
        yticks=[-40, 0, 30],
        xlabel="Frequency (Hz)",
        ylabel="PSD (dB, a.u.²/Hz)",
    )
    ax.legend(frameon=False, loc="lower left", fontsize=7, ncol=2)
    for j, k in enumerate(np.argsort(-d["score"])[:4]):
        ax = fig.add_axes([0.52 + 0.119 * j, 0.367, 0.111, 0.193])
        x = d["A"][:, k]
        topo(ax, x, max(abs(x)))
        ax.set_title(f"IC {k:02}", fontsize=7)
        ax.set_xlabel("Removed" if k in d["blink"] else "Retained", fontsize=7)
    panel(fig, 0.002, 0.256, "e", "Band power (dB, a.u.²)")
    pw = 10 * d["power"]
    for j, (lo, hi) in enumerate(bands):
        ax = fig.add_axes([0.053 + 0.237 * j, 0.001, 0.15, 0.19])
        x = pw[j]
        im = topo(ax, x, max(abs(x)), "Reds")
        im.set_clim(x.min(), x.max())
        ax.set_title(f"{labels[j].split()[0]} ({lo}–{hi} Hz)", fontsize=7)
        cb = fig.colorbar(
            im,
            cax=fig.add_axes([0.193 + 0.237 * j, 0.025, 0.006, 0.135]),
            ticks=[x.min(), x.max()],
            format="%.1f",
        )
        cb.ax.tick_params(labelsize=6)
    finish(fig, "02_quality")


def alignment():
    a = np.load(C / "a01.npz")
    l = np.load(C / "l01.npz")
    d = np.load(C / "qc.npz")
    fig, axs = plt.subplots(
        8,
        1,
        figsize=(7.65, 4.36),
        sharex=True,
        gridspec_kw={"height_ratios": [1, 1, 0.65, 0.65, 1, 1, 1.6, 1]},
    )
    fig.subplots_adjust(top=0.966, left=0.186, right=0.98, bottom=0.103, hspace=0.29)
    on = l["on"]
    axs[0].plot(
        np.arange(len(a["wave"])) / a["fs"],
        a["wave"],
        lw=0.25,
        color=colors[0],
        rasterized=True,
    )
    axs[1].plot(np.arange(640) / FS, a["env"][:640], color=colors[0], lw=0.65)
    for i, t in enumerate([on, l["ph"]]):
        axs[2 + i].vlines(t, 0, 1, color=colors[1], lw=0.55)
    for i, k in enumerate(["freq", "bits"]):
        axs[4 + i].vlines(on, 0, l[k], color=colors[i + 1], lw=1.6)
    H = l["H"][-1].T
    H = (H - H.mean(1, keepdims=True)) / (H.std(1, keepdims=True) + 1e-6)
    axs[6].pcolormesh(
        np.r_[on, on[-1] + 0.2],
        np.arange(65),
        H[:64],
        cmap="RdBu_r",
        vmin=-2,
        vmax=2,
        rasterized=True,
    )
    axs[7].plot(np.arange(1280) / 128, d["y"][roi, :1280].mean(0), color=ink, lw=0.55)
    for j, (ax, label) in enumerate(
        zip(
            axs,
            [
                "Waveform",
                "Envelope",
                "Word onset",
                "Phone onset",
                "Frequency (Zipf)",
                "Surprisal (bits)",
                "GPT-2 layer 12",
                "EEG (a.u.)",
            ],
        )
    ):
        ax.set_xlim(0, 8)
        ax.text(
            -0.074,
            0.5,
            label,
            transform=ax.transAxes,
            ha="right",
            va="center",
            fontsize=8,
        )
        fig.text(
            0.004,
            ax.get_position().y0 + ax.get_position().height / 2,
            "abcdefgh"[j],
            va="center",
            weight="bold",
        )
        ax.spines[["left", "bottom"]].set_visible(False)
        ax.set_yticks([])
        ax.tick_params(length=0)
        for t in on[on < 8]:
            ax.axvline(t, color=ink, alpha=0.1, lw=0.4)
    for j in [0, 1, 7]:
        ax = axs[j]
        ax.spines["left"].set_visible(True)
        ax.tick_params(axis="y", length=2, labelsize=6)
        if j == 1:
            ax.set_yticks([0, 0.25])
        else:
            simple_ticks(ax, True)
    axs[-1].spines["bottom"].set_visible(True)
    axs[-1].set_xlabel("Time (s)")
    finish(fig, "03_alignment")


if __name__ == "__main__":
    qc()
    alignment()
