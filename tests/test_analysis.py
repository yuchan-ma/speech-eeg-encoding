import unittest

import numpy as np
from clusters import inference
from encode import B, moments, ridge, summarize
from scipy.sparse import csr_matrix


class AnalysisTests(unittest.TestCase):
    def test_sparse_lagged_regression_matches_dense(self):
        rng = np.random.default_rng(123)
        n = 360
        z = rng.normal(size=(15, 3))
        observed = []
        for k in range(2):
            x = rng.normal(size=(n, 7))
            x -= x.mean(0)
            e = csr_matrix((rng.uniform(size=(n, 15 * B)) < 0.04).astype(float))
            y = rng.normal(size=(n, 5))
            y = (y - y.mean(0)) / y.std(0)
            dense = e @ np.kron(z, np.eye(B))
            design = np.c_[x, dense - dense.mean(0)]
            g, h, count = moments(summarize(x, e, y), z)
            np.testing.assert_allclose(g, design.T @ design, atol=1e-10)
            np.testing.assert_allclose(h, design.T @ y, atol=1e-10)
            observed.append(((g, h, count), design, y))
        (tr, X, Y), (te, x, y) = observed
        cor, r2, _ = ridge(tr, te, X.shape[1])
        b = np.linalg.solve(X.T @ X + 0.1 * np.diag((X**2).sum(0)), X.T @ Y)
        pred = x @ b
        np.testing.assert_allclose(cor, (pred * y).mean(0) / pred.std(0), atol=1e-10)
        np.testing.assert_allclose(r2, 1 - ((pred - y) ** 2).mean(0), atol=1e-10)

    def test_cluster_mass(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=(19, 3, 4, 45))
        x[:, 0, 0, 10:15] -= 3
        p = inference(x, False, 199)
        self.assertTrue((p[0, 0, 10:15] < 0.05).all())
        x = rng.normal(size=(19, 3, 4, 128))
        x[:, 1, 1, :12] += 3
        p = inference(x, True, 199)
        self.assertTrue((p[1, 1, :12] < 0.05).all())
