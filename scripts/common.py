from pathlib import Path

import mne
import numpy as np
from scipy import signal

mne.set_log_level("ERROR")
D = Path("data/ds004408")
C = Path("cache")
R = Path("results")
C.mkdir(exist_ok=True)
R.mkdir(exist_ok=True)
FS = 64
bands = [(1, 4), (4, 8), (8, 12), (13, 30)]
labels = ["Delta · voltage", "Theta · voltage", "Alpha · log power", "Beta · log power"]
mont = mne.channels.make_standard_montage("biosemi128")
info = mne.create_info(mont.ch_names, FS, "eeg").set_montage(mont)
pos = np.array([ch["loc"][:3] for ch in info["chs"]])
roi = np.argsort(np.linalg.norm(pos[:, :2] - [0, 0.025], axis=1))[:12]


def base(s, r):
    return D / f"sub-{s:03}/eeg/sub-{s:03}_task-listening_run-{r:02}"


def band(x, lo, hi, fs=128):
    return signal.sosfiltfilt(
        signal.butter(4, [lo, hi], fs=fs, btype="bandpass", output="sos"), x
    )


def save(p, **kw):
    tmp = p.with_suffix(".tmp.npz")
    np.savez(tmp, **kw)
    tmp.replace(p)
