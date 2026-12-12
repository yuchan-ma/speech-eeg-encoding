"""One-sample sign-flip test. Joint maximum over maps within each family."""

import mne
import numpy as np
from common import info
from scipy import stats
from scipy.sparse import diags


def inference(x, spatial, perms=10000):
    n, _rows, _cols, width = x.shape
    if spatial:
        adjacency, names = mne.channels.find_ch_adjacency(info, "eeg")
        assert names == info.ch_names
    else:
        adjacency = diags([1.0, 1.0], [-1, 1], shape=(width, width)).tocsr()
    neighbors = [np.flatnonzero(a).tolist() for a in adjacency.toarray()]
    flat = x.reshape(n, -1)
    ss = (flat**2).sum(0)
    crit = stats.t.ppf(0.95 if spatial else 0.975, n - 1)

    def clusters(t):
        mask = t > crit if spatial else abs(t) > crit
        for start in np.flatnonzero(mask):
            if not mask[start]:
                continue
            members = [start]
            mask[start] = False
            offset = start - start % width
            for i in members:
                for k in neighbors[i % width]:
                    j = offset + k
                    if mask[j] and t[i] * t[j] > 0:
                        members.append(j)
                        mask[j] = False
            yield members, abs(t[members].sum())

    def tscore(total):
        return total * np.sqrt((n - 1) / np.maximum(n * ss - total**2, 1e-25))

    obs = tscore(flat.sum(0))
    rng = np.random.default_rng(42)
    null = []
    for i in range(0, perms, 250):
        weights = rng.choice([-1.0, 1.0], size=(min(250, perms - i), n))
        for t in tscore(weights @ flat):
            null.append(max((mass for _, mass in clusters(t)), default=0.0))
    null = np.asarray(null)
    p = np.ones_like(obs)
    for ids, mass in clusters(obs):
        p[ids] = (1 + (null >= mass).sum()) / (1 + perms)
    return p.reshape(x.shape[1:])
