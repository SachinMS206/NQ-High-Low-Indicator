"""Minute-bar execution simulator and robustness statistics for v3.

Execution rules (identical for every strategy):
  * stop-order entries fill 1 tick beyond the level plus 1 tick slippage
  * stop exits pay 1 tick slippage; limit (target) exits fill at the level; close exits pay 1 tick
  * if stop and target are both inside one minute bar, the stop is assumed hit first
  * if both entry levels trade inside the same minute, the day is skipped (order unknowable)
  * commission $2.50 per side per contract; NQ = $20 a point
"""
from __future__ import annotations

import math
import numpy as np
import pandas as pd
from scipy.stats import norm, skew, kurtosis

TICK, PV, COMM = 0.25, 20.0, 2.50


def day_arrays(mins: pd.DataFrame):
    """{session: (t, high, low, close)} with t = minutes after 09:30."""
    out = {}
    for d, g in mins.groupby("sess"):
        out[d] = (g.mins.values - 570, g.high.values, g.low.values, g.close.values)
    return out


def breakout_day(t, h, l, c, up, dn, stop_up, stop_dn, tgt_up, tgt_dn, t0, t_last, slip=1):
    """One day. up/dn: entry levels (None disables a side). Returns (pts, risk_pts, side) or None."""
    k = (t >= t0)
    if not k.any():
        return None
    t, h, l, c = t[k], h[k], l[k], c[k]
    hit_u = (h >= up + TICK) & (t <= t_last) if up is not None else np.zeros(len(t), bool)
    hit_d = (l <= dn - TICK) & (t <= t_last) if dn is not None else np.zeros(len(t), bool)
    iu = np.argmax(hit_u) if hit_u.any() else 10**9
    idn = np.argmax(hit_d) if hit_d.any() else 10**9
    if iu == idn == 10**9:
        return None
    if iu == idn:
        return None                                   # both sides in one bar: skip
    if iu < idn:
        i, sgn, entry, stop, tgt = iu, 1, up + TICK + slip * TICK, stop_up, tgt_up
    else:
        i, sgn, entry, stop, tgt = idn, -1, dn - TICK - slip * TICK, stop_dn, tgt_dn
    hh, ll = h[i + 1:], l[i + 1:]
    s_hit = (ll <= stop) if sgn > 0 else (hh >= stop)
    g_hit = ((hh >= tgt) if sgn > 0 else (ll <= tgt)) if tgt is not None else np.zeros(len(hh), bool)
    js = np.argmax(s_hit) if s_hit.any() else 10**9
    jg = np.argmax(g_hit) if g_hit.any() else 10**9
    if js <= jg and js < 10**9:
        px = stop - sgn * slip * TICK
    elif jg < 10**9:
        px = tgt
    else:
        px = c[-1] - sgn * slip * TICK
    return sgn * (px - entry), abs(entry - stop), sgn


def to_usd(pts):
    return pts * PV - 2 * COMM


# ---------------------------------------------------------------- statistics
def sharpe(x, per_year=252):
    x = np.asarray(x, float)
    return x.mean() / x.std(ddof=1) * math.sqrt(per_year) if len(x) > 2 and x.std() > 0 else 0.0


def stats(daily: pd.Series, n_trials=1, sr_var=None):
    """daily: P&L in $ per session (0 on no-trade days)."""
    x = daily.values.astype(float)
    n = len(x)
    sr_d = x.mean() / x.std(ddof=1) if x.std() > 0 else 0.0
    out = {"days": n, "trades": int((x != 0).sum()), "total_usd": x.sum(), "mean_usd": x.mean(),
           "sharpe": sr_d * math.sqrt(252), "t": sr_d * math.sqrt(n)}
    eq = np.cumsum(x)
    out["max_dd_usd"] = float((eq - np.maximum.accumulate(eq)).min())
    out["hit"] = float((x[x != 0] > 0).mean()) if (x != 0).any() else float("nan")
    # deflated Sharpe ratio (Bailey & Lopez de Prado 2014); sr in per-period units
    g = 0.5772156649
    v = sr_var if sr_var is not None else 1.0 / n
    emax = math.sqrt(v) * ((1 - g) * norm.ppf(1 - 1 / max(n_trials, 2)) + g * norm.ppf(1 - 1 / (max(n_trials, 2) * math.e))) if n_trials > 1 else 0.0
    sk, ku = skew(x), kurtosis(x, fisher=False)
    den = math.sqrt(max(1e-12, 1 - sk * sr_d + (ku - 1) / 4 * sr_d ** 2))
    out["dsr"] = float(norm.cdf((sr_d - emax) * math.sqrt(n - 1) / den))
    out["psr0"] = float(norm.cdf(sr_d * math.sqrt(n - 1) / den))     # probability true Sharpe > 0
    return out


def stationary_bootstrap(x, stat, n=2000, mean_block=20, seed=0):
    """Politis-Romano stationary bootstrap of a statistic of a daily series."""
    x = np.asarray(x, float)
    r = np.random.default_rng(seed)
    T, p = len(x), 1.0 / mean_block
    out = np.empty(n)
    for b in range(n):
        idx = np.empty(T, int)
        idx[0] = r.integers(T)
        jump = r.random(T) < p
        starts = r.integers(T, size=T)
        for i in range(1, T):
            idx[i] = starts[i] if jump[i] else (idx[i - 1] + 1) % T
        out[b] = stat(x[idx])
    return out


def pbo(M: np.ndarray, S: int = 16):
    """Probability of backtest overfitting by combinatorially symmetric cross-validation
    (Bailey, Borwein, Lopez de Prado & Zhu 2017). M: T x N matrix of daily returns, one column per
    strategy variant. Returns (pbo, logits, perf degradation pairs)."""
    from itertools import combinations
    T, N = M.shape
    blocks = np.array_split(np.arange(T), S)
    logits, pairs = [], []
    for IS in combinations(range(S), S // 2):
        is_idx = np.concatenate([blocks[i] for i in IS])
        os_idx = np.concatenate([blocks[i] for i in range(S) if i not in IS])
        sr = lambda X: X.mean(0) / (X.std(0, ddof=1) + 1e-12)
        s_is, s_os = sr(M[is_idx]), sr(M[os_idx])
        best = int(np.argmax(s_is))
        rank = (s_os < s_os[best]).sum() + 0.5 * ((s_os == s_os[best]).sum() - 1)
        w = (rank + 0.5) / N
        logits.append(math.log(w / (1 - w)))
        pairs.append((s_is[best], s_os[best]))
    logits = np.array(logits)
    return float((logits <= 0).mean()), logits, np.array(pairs)
