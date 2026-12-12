"""Check the download, alignment and processing metadata for each recording."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from common import FS, C, D, R, base


def audit(full=False):
    m = json.loads(Path("manifest.json").read_text())
    done = 0
    for f, (size, md5) in m.items():
        p = D / f
        if p.exists():
            assert p.stat().st_size == size, f
            if full:
                assert hashlib.md5(p.read_bytes()).hexdigest() == md5, f
            done += size
        elif full:
            raise FileNotFoundError(p)
    rows = []
    for p in sorted(C.glob("e??_??.npz")):
        s, r = map(int, p.stem[1:].split("_"))
        a = np.load(C / f"a{r:02}.npz")
        l = np.load(C / f"l{r:02}.npz")
        e = np.load(p)
        n = Path(str(base(s, r)) + "_eeg.eeg").stat().st_size // 512
        rows.append(
            [
                s,
                r,
                n / 512,
                len(a["env"]) / FS,
                len(l["on"]),
                sum(l["on"] > n / 512),
                ",".join(e["bad"]),
                len(e["bad"]),
                ",".join(map(str, e["blink"])),
                bool(e["converged"]),
                int(e.get("components", 16)),
                float(e["clipped"]),
                float(e["scale"]),
            ]
        )
    df = pd.DataFrame(
        rows,
        columns=[
            "subject",
            "run",
            "eeg_s",
            "audio_s",
            "words",
            "words_beyond_eeg",
            "bad_channels",
            "n_bad",
            "ica_removed",
            "converged",
            "ica_components",
            "clipped_fraction",
            "robust_scale",
        ],
    )
    df.to_csv(R / "quality.csv", index=False)
    print(
        f"{done / 1e9:.3f} GB verified by size, {len(rows)}/380 processed, {len(list(C.glob('score??_20.npz')))}/19 modeled"
    )
    print(
        df[["n_bad", "converged", "clipped_fraction", "words_beyond_eeg"]].agg(
            ["mean", "min", "max"]
        )
    )
    if full:
        assert len(rows) == 380


if __name__ == "__main__":
    audit("--full" in sys.argv)
