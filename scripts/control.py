"""Exploratory control for shared time-within-run effects."""

import time

import numpy as np
import pandas as pd
from common import FS, C, R, labels, save
from encode import B, K, design, moments, pool, project, ridge, summarize


def control(s, pcs):
    summaries = []
    for r in range(1, 21):
        y = np.load(C / f"e{s:02}_{r:02}.npz")["Y"]
        n = min(y.shape[-1], len(np.load(C / f"a{r:02}.npz")["env"]))
        X, E = design(r, n)
        # Capture both early recording transients and slower changes in power.
        t = np.arange(FS, n - FS) / FS
        times = np.c_[
            np.polynomial.legendre.legvander(np.linspace(-1, 1, len(t)), 3)[:, 1:],
            np.exp(-t / 2),
            np.exp(-t / 10),
        ]
        X = np.c_[X, (times - times.mean(0)).astype("f")]
        Y = y[:, :, FS : n - FS].reshape(512, -1).T.copy()
        Y -= Y.mean(0)
        Y /= np.maximum(Y.std(0), 1e-7)
        summaries.append(summarize(X, E, Y))
    split = np.cumsum([x[2].shape[0] // B for x in summaries])[:-1]
    scores = np.zeros((5, 2, 2, 4, 128))
    for f in range(5):
        z = np.split(pcs[f, 11], split)
        items = [moments(a, v) for a, v in zip(summaries, z)]
        train, test = [
            pool([a for j, a in enumerate(items) if (j % 5 == f) == held])
            for held in (False, True)
        ]
        for k, dim in enumerate([X.shape[1], X.shape[1] + K * B]):
            scores[f, k] = np.stack(ridge(train, test, dim)[:2]).reshape(2, 4, 128)
    save(C / f"control{s:02}.npz", scores=scores)
    print(
        "Time control", s, (scores[:, 1, 0] - scores[:, 0, 0]).mean((0, 2)), flush=True
    )


if __name__ == "__main__":
    pcs = project(list(range(1, 21)))
    rows = []
    for s in range(1, 20):
        while not (C / f"score{s:02}_20.npz").exists():
            time.sleep(12)
        if not (C / f"control{s:02}.npz").exists():
            control(s, pcs)
        score = np.load(C / f"control{s:02}.npz")["scores"].mean((0, 4))
        raw = np.load(C / f"score{s:02}_20.npz")["scores"].mean((0, 4))
        for b in range(4):
            rows.append(
                [
                    s,
                    labels[b],
                    raw[15, 0, b] - raw[3, 0, b],
                    score[1, 0, b] - score[0, 0, b],
                    score[1, 1, b] - score[0, 1, b],
                ]
            )
        pd.DataFrame(
            rows,
            columns=[
                "subject",
                "band",
                "delta_r",
                "adjusted_delta_r",
                "adjusted_delta_r2",
            ],
        ).to_csv(R / "position_control.csv", index=False)
