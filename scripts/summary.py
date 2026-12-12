"""Export group contrasts, temporal windows and sensor clusters."""

import mne
import numpy as np
import pandas as pd
from common import R, info, labels
from scipy import stats
from scipy.sparse.csgraph import connected_components


def summarize():
    d = np.load(R / "estimates.npz")
    assert d["fold_scores"].shape == (19, 5, 16, 2, 4, 128)
    scores = pd.read_csv(R / "scores.csv")
    controls = pd.read_csv(R / "position_control.csv")
    assert controls.subject.nunique() == 19
    scores.groupby(["band", "model"])[["pearson_r", "r2"]].agg(["mean", "sem"]).to_csv(
        R / "model_summary.csv"
    )
    maps = d["delta"]
    courses = d["trf"]
    adjacency = mne.channels.find_ch_adjacency(info, "eeg")[0].toarray()
    summary = []
    clusters = []
    for i, name in enumerate(
        ["Envelope", "Onset and frequency", "Surprisal and layer 12"]
    ):
        for j, band in enumerate(labels):
            values = maps[:, i, j].mean(-1)
            prob = d["topo_p"][i, j]
            ids = np.flatnonzero(prob < 0.05)
            summary.append(
                [name, band, values.mean(), stats.sem(values), len(ids), prob.min()]
            )
            if len(ids):
                count, idx = connected_components(
                    adjacency[ids][:, ids], directed=False
                )
                for k in range(count):
                    sensors = ids[idx == k]
                    clusters.append(
                        [
                            "sensor",
                            name,
                            band,
                            prob[sensors[0]],
                            len(sensors),
                            " ".join(d["channels"][sensors]),
                            None,
                            None,
                            "positive",
                        ]
                    )
            tp = d["trf_p"][i, j]
            t = courses[:, i, j].mean(0)
            times = np.flatnonzero(tp < 0.05)
            if len(times):
                edges = (np.diff(times) > 1) | (np.diff(np.sign(t[times])) != 0)
                for win in np.split(times, np.flatnonzero(edges) + 1):
                    start, stop = d["lags_ms"][win[[0, -1]]]
                    clusters.append(
                        [
                            "lag",
                            ["Envelope", "Word onset", "Surprisal"][i],
                            band,
                            tp[win[0]],
                            len(win),
                            "",
                            start,
                            stop,
                            "positive" if t[win].mean() > 0 else "negative",
                        ]
                    )
    pd.DataFrame(
        summary,
        columns=[
            "contrast",
            "band",
            "mean_r_or_delta_r",
            "sem",
            "sensors_in_clusters",
            "smallest_cluster_p",
        ],
    ).to_csv(R / "contrasts.csv", index=False)
    pd.DataFrame(
        clusters,
        columns=[
            "domain",
            "contrast",
            "band",
            "corrected_p",
            "size",
            "sensors",
            "first_lag_ms",
            "last_lag_ms",
            "direction",
        ],
    ).to_csv(R / "clusters.csv", index=False)
    # Descriptive robustness to any single participant, including high-interpolation cases.
    loo = []
    for i in range(19):
        for j, b in enumerate(labels):
            x = np.delete(maps[:, :, j], i, axis=0).mean((0, 2))
            adjusted = controls[
                (controls.subject != i + 1) & (controls.band == b)
            ].adjusted_delta_r.mean()
            loo.append([i + 1, b, *x, adjusted])
    pd.DataFrame(
        loo,
        columns=[
            "omitted_subject",
            "band",
            "acoustic_r",
            "lexical_delta_r",
            "context_delta_r",
            "adjusted_embedding_delta_r",
        ],
    ).to_csv(R / "leave_one_out.csv", index=False)
    print(controls.groupby("band").mean())


if __name__ == "__main__":
    summarize()
