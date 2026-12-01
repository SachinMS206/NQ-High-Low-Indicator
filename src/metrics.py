import numpy as np
import pandas as pd


def pinball(z, qpred, qs):
    """Mean pinball loss over the quantile grid (approximates CRPS / 2)."""
    tot = 0.0
    for q in qs:
        e = z - qpred[q]
        tot += np.mean(np.maximum(q * e, (q - 1) * e))
    return tot / len(qs)


def coverage(z, qpred, qs):
    return pd.Series({q: float(np.mean(z <= qpred[q])) for q in qs})


def block_bootstrap(x, stat, n=2000, block=21, seed=0):
    """Moving-block bootstrap CI for a statistic of a daily series."""
    x = np.asarray(x)
    r = np.random.default_rng(seed)
    nb = int(np.ceil(len(x) / block))
    out = np.empty(n)
    for i in range(n):
        idx = (r.integers(0, len(x) - block + 1, nb)[:, None] + np.arange(block)).ravel()[:len(x)]
        out[i] = stat(x[idx])
    return np.percentile(out, [2.5, 97.5])
