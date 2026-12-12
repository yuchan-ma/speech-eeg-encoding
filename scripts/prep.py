import time
import warnings
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from common import C, band, bands, base, mont, pos, save
from scipy import signal
from scipy.stats import kurtosis
from sklearn.decomposition import FastICA
from sklearn.exceptions import ConvergenceWarning


def prepare(s, r):
    b = str(base(s, r))
    raw = mne.io.read_raw_brainvision(b + "_eeg.vhdr", preload=True)
    assert raw.info["sfreq"] == 512 and set(raw.ch_names) == set(mont.ch_names)
    raw.reorder_channels(mont.ch_names).set_montage(mont)
    ts = pd.read_csv(b + "_channels.tsv", sep="\t")
    bad = set(ts.name[ts.status == "bad"])
    x = raw.get_data()
    dev = np.median(abs(np.diff(x[:, ::4])), axis=1)
    bad.update(
        np.array(raw.ch_names)[
            (dev < 0.1 * np.median(dev)) | (dev > 5 * np.median(dev))
        ]
    )
    if len(bad) > 40:
        raise ValueError((s, r, bad))
    raw.info["bads"] = sorted(bad)
    if bad:
        raw.interpolate_bads()
    raw.set_eeg_reference("average")
    z = signal.resample_poly(raw.get_data(), 1, 4, axis=1, padtype="line")
    z = band(z, 0.5, 45)
    # Fit on a decimated copy; retain the residual outside the ICA subspace.
    fit = band(z, 1, 30)[:, ::2].T
    for components, iterations in [(16, 350), (16, 1200), (12, 1200), (8, 1200)]:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", ConvergenceWarning)
            ica = FastICA(
                n_components=components,
                whiten="unit-variance",
                random_state=42,
                max_iter=iterations,
                tol=0.001,
                whiten_solver="eigh",
            ).fit(fit)
            converged = not any(issubclass(i.category, ConvergenceWarning) for i in w)
        if converged:
            break
    A = ica.mixing_
    src = ica.transform(z.T)
    front = np.argsort(pos[:, 1])[-12:]
    score = (A[front] ** 2).mean(0) / (A**2).mean(0)
    blink = np.where((score > 3) & (kurtosis(src) > 4))[0]
    blink = blink[np.argsort(-score[blink])][:2]
    if not converged:
        blink = blink[:0]
    y = z - A[:, blink] @ src[:, blink].T
    scale = np.median(np.median(abs(y), axis=1)) / 0.67449
    x = x / scale
    y = (y / scale).clip(-12, 12)
    bands_y = np.array([band(y, *pair) for pair in bands])
    power = np.log10(np.mean(bands_y[:, :, 256:-256] ** 2, axis=2) + 1e-12)
    bands_y[2:] = np.log(abs(signal.hilbert(bands_y[2:])) ** 2 + 1e-6)
    out = signal.resample_poly(bands_y, 1, 2, axis=-1, padtype="line")
    assert np.isfinite(out).all()
    if s == 1 and r == 1:
        f, p = signal.welch(x, 512, nperseg=1024)
        g, q = signal.welch(y, 128, nperseg=256)
        save(
            C / "qc.npz",
            f=f,
            raw_psd=p,
            g=g,
            q=q,
            x=x[:, :5120],
            y=y,
            A=A,
            score=score,
            power=power,
            blink=blink,
        )
    save(
        C / f"e{s:02}_{r:02}.npz",
        Y=out.astype("f"),
        bad=sorted(bad),
        blink=blink,
        converged=converged,
        components=components,
        scale=scale,
        clipped=np.mean(abs(y) >= 12),
        power=power,
    )
    print(s, r, len(bad), blink, converged, flush=True)


if __name__ == "__main__":
    pending = {(s, r) for s in range(1, 20) for r in range(1, 21)}
    while pending:
        for s, r in sorted(pending):
            if not (C / f"e{s:02}_{r:02}.npz").exists():
                if not all(
                    Path(str(base(s, r)) + suffix).exists()
                    for suffix in [
                        "_channels.tsv",
                        "_eeg.vhdr",
                        "_eeg.eeg",
                        "_eeg.vmrk",
                    ]
                ):
                    continue
                prepare(s, r)
            pending.remove((s, r))
        if pending:
            time.sleep(8)
