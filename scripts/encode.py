"""Forward ridge encoding. Folds hold out entire story runs."""

import time

import numpy as np
from common import FS, C, roi, save
from scipy.linalg import solve
from scipy.sparse import csr_matrix
from sklearn.decomposition import PCA

LAGS = np.arange(-6, 39)
N = len(LAGS)
K = 8
B = 9


# A compact temporal basis for the embedding PCs: five samples per bin.
def design(r, n):
    env = np.load(C / f"a{r:02}.npz")["env"][:n]
    l = np.load(C / f"l{r:02}.npz")
    times = np.rint(l["on"] * FS).astype(int)
    x = np.zeros((n, 4), "f")
    x[:, 0] = env
    keep = times < n
    np.add.at(
        x[:, 1:], times[keep], np.c_[np.ones(len(times)), l["freq"], l["bits"]][keep]
    )
    rows = np.arange(FS, n - FS)
    X = x[rows[:, None] - LAGS].transpose(0, 2, 1).reshape(len(rows), -1)
    X -= X.mean(0)
    # One column per word and lag bin; no roll-over between runs.
    row = times[:, None] + LAGS - FS
    col = np.arange(len(times) * B).repeat(5).reshape(row.shape)
    ok = (row >= 0) & (row < len(rows))
    E = csr_matrix(
        (np.ones(ok.sum(), "f"), (row[ok], col[ok])), shape=(len(rows), len(times) * B)
    )
    return X, E


def project(runs):
    key = f"{len(runs)}runs"
    path = C / f"pcs_{key}.npy"
    if path.exists():
        return np.load(path)
    hidden = [np.load(C / f"l{r:02}.npz")["H"] for r in runs]
    out = np.empty((5, 12, sum(h.shape[1] for h in hidden), K), "f")
    for i in range(12):
        h = np.concatenate([x[i] for x in hidden])
        ids = np.concatenate([np.full(x.shape[1], j % 5) for j, x in enumerate(hidden)])
        for f in range(5):
            p = PCA(n_components=K, random_state=42, svd_solver="randomized").fit(
                h[ids != f]
            )
            out[f, i] = p.transform(h)
        print("PCA layer", i + 1, flush=True)
    np.save(path, out)
    return out


def ridge(train, test, dim, alpha=0.1):
    G, H, _ = train
    g, h, n = test
    scale = np.sqrt(np.maximum(np.diag(G)[:dim], 1e-10))
    M = G[:dim, :dim] / scale[:, None] / scale
    W = solve(
        M + alpha * np.eye(dim),
        H[:dim] / scale[:, None],
        assume_a="pos",
        check_finite=False,
    )
    W /= scale[:, None]
    pred_norm = np.sum(W * (g[:dim, :dim] @ W), axis=0)
    cross = np.sum(W * h[:dim], axis=0)
    corr = cross / np.sqrt(np.maximum(n * pred_norm, 1e-15))
    r2 = (2 * cross - pred_norm) / n
    return corr, r2, W * scale[:, None] / np.sqrt(train[2])


def summarize(X, E, Y):
    return (
        X.T @ X,
        X.T @ Y,
        E.T @ X,
        E.T @ Y,
        E.T @ E,
        np.asarray(E.sum(0)).ravel(),
        len(X),
    )


def moments(stats, Z=None):
    xx, xy, ex, ey, ee, es, n = stats
    if Z is None:
        return xx, xy, n
    T = np.kron(Z, np.eye(B, dtype="f"))
    zx = T.T @ ex
    zs = T.T @ es
    zz = T.T @ (ee @ T) - np.outer(zs, zs) / n
    return np.block([[xx, zx.T], [zx, zz]]), np.vstack([xy, T.T @ ey]), n


def pool(items):
    return tuple(sum(col) for col in zip(*items))


def encode(s, runs, pcs):
    stats = []
    for r in runs:
        y = np.load(C / f"e{s:02}_{r:02}.npz")["Y"]
        n = min(y.shape[-1], len(np.load(C / f"a{r:02}.npz")["env"]))
        X, E = design(r, n)
        Y = y[:, :, FS : n - FS].reshape(512, -1).T.copy()
        Y -= Y.mean(0)
        Y /= np.maximum(Y.std(0), 1e-7)
        stats.append(summarize(X, E, Y))
    splits = np.cumsum([x[2].shape[0] // B for x in stats])[:-1]
    scores = np.zeros((5, 16, 2, 4, 128))
    trf = []
    for f in range(5):
        for i in range(-1, 12):
            z = [None] * len(runs) if i == -1 else np.split(pcs[f, i], splits)
            train, test = [
                pool(
                    [
                        moments(a, v)
                        for j, (a, v) in enumerate(zip(stats, z))
                        if (j % 5 == f) == held
                    ]
                )
                for held in [False, True]
            ]
            for idx, dim in (
                enumerate(range(N, 4 * N + 1, N))
                if i == -1
                else [(i + 4, 4 * N + K * B)]
            ):
                corr, r2, w = ridge(train, test, dim)
                scores[f, idx] = np.stack([corr, r2]).reshape(2, 4, 128)
                if idx == 3:
                    trf.append(w.reshape(4, N, 4, 128)[:, :, :, roi].mean(-1))
    assert np.isfinite(scores).all() and abs(scores[:, :, 0]).max() < 1.001
    save(C / f"score{s:02}_{len(runs)}.npz", scores=scores, trf=trf, lags=LAGS / FS)
    print("Finished", s, len(runs), scores.mean(axis=(0, 3, 4))[[0, 3, 15]], flush=True)


if __name__ == "__main__":
    for count in [5, 20]:
        runs = list(range(1, count + 1))
        while not all(
            (C / f"{k}{r:02}.npz").exists() for r in runs for k in ["a", "l"]
        ):
            time.sleep(5)
        pcs = project(runs)
        for s in range(1, 2 if count == 5 else 20):
            if (C / f"score{s:02}_{count}.npz").exists():
                continue
            while not all((C / f"e{s:02}_{r:02}.npz").exists() for r in runs):
                time.sleep(6)
            encode(s, runs, pcs)
