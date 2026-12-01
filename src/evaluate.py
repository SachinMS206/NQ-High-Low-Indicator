"""Evaluation: probabilistic accuracy, catch rate vs baselines, confluence, trading simulation.

    python3 src/evaluate.py dev    # 2012-2019, used for design decisions
    python3 src/evaluate.py test   # 2020-01-01 -> 2026-11-24, run once after pre-registration
"""
import json, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from model import WalkForward, QS, features, levels, PIVOT_Q, EXTREME_Q, STOP_Q
from metrics import pinball, coverage, block_bootstrap

PERIODS = {'dev': ('2012-01-01', '2019-12-31'), 'test': ('2020-01-01', '2026-12-31')}
TOL = 0.10            # catch window, fraction of ATR14 (RTH), same for every method
POINT_VALUE = 20.0    # $ per NQ point
TICK = 0.25
COMMISSION = 2.50     # $ per side per contract
CONF_WIN = 0.05       # a reference level within 0.05 x forecast range counts as confluence
LAST_ENTRY_MIN = 330  # no new trades after 15:00 ET (minutes after 09:30)


def atr_rth(s):
    pc = s.c.shift()
    tr = pd.concat([s.h - s.l, (s.h - pc).abs(), (s.l - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(14).mean().shift()


# ---------------------------------------------------------------- probabilistic
def atr_quantile_model(s, f, first_year=2012):
    """Benchmark: excursions scaled by ATR14, quantiles from all earlier years."""
    a = atr_rth(s) / s.o
    zu, zd = f.u / a, f.d / a
    out = []
    for yr in range(first_year, s.index.year.max() + 1):
        tr = s.usable & (s.index < f'{yr}-01-01') & a.notna()
        idx = s.index[s.index.year == yr]
        r = pd.DataFrame({'rhat': a.reindex(idx)}, index=idx)
        for q in QS:
            r[f'up_{q:.2f}'] = np.quantile(zu[tr], q)
            r[f'dn_{q:.2f}'] = np.quantile(zd[tr], q)
        out.append(r)
    return pd.concat(out)


def prob_scores(s, f, preds, idx):
    rows = []
    for name, p in preds.items():
        p = p.reindex(idx)
        for side, col in (('up', 'u'), ('dn', 'd')):
            z = (f[col] / p.rhat).reindex(idx).values
            qp = {q: p[f'{side}_{q:.2f}'].values for q in QS}
            # score in units of the realised range so models with different scales compare fairly
            scale = (p.rhat / np.log(s.h / s.l).reindex(idx).rolling(250, min_periods=50).mean()).values
            loss = pinball(z * p.rhat.values, {q: qp[q] * p.rhat.values for q in QS}, QS) * 1e4
            cov = coverage(z, qp, [.10, .50, .85, .97])
            rows.append(dict(model=name, side=side, pinball_bp=loss,
                             **{f'cov_{k:.2f}': v for k, v in cov.items()}))
    return pd.DataFrame(rows)


def daily_pinball(s, f, p, idx, side):
    col = 'u' if side == 'up' else 'd'
    p = p.reindex(idx)
    x = f[col].reindex(idx).values
    tot = np.zeros(len(idx))
    for q in QS:
        e = x - p[f'{side}_{q:.2f}'].values * p.rhat.values
        tot += np.maximum(q * e, (q - 1) * e)
    return tot / len(QS) * 1e4


def prob_diff(s, f, a, b, idx):
    rows = []
    for side in ('up', 'dn'):
        d = daily_pinball(s, f, a, idx, side) - daily_pinball(s, f, b, idx, side)
        base = daily_pinball(s, f, b, idx, side).mean()
        lo, hi = block_bootstrap(d, np.mean)
        rows.append(dict(side=side, diff_bp=d.mean(), ci_lo=lo, ci_hi=hi, skill=-d.mean() / base))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- catch rate
def baseline_levels(s):
    a = atr_rth(s)
    ph, pl, pc = s.h.shift(), s.l.shift(), s.c.shift()
    p = (ph + pl + pc) / 3
    return {
        "yesterday's high/low": ([ph, ph + .5 * a], [pl, pl - .5 * a]),
        'floor pivots': ([2 * p - pl, p + (ph - pl)], [2 * p - ph, p - (ph - pl)]),
        'open +/- 0.5, 1.0 ATR': ([s.o + .5 * a, s.o + a], [s.o - .5 * a, s.o - a]),
        'overnight high/low': ([s.on_h, s.on_h + .5 * a], [s.on_l, s.on_l - .5 * a]),
    }


def catch(s, up, dn, idx, tol):
    allv = [x.reindex(idx) for x in up + dn]
    h, l, t = s.h.reindex(idx), s.l.reindex(idx), tol.reindex(idx)
    hh = np.min([(v - h).abs() for v in allv], axis=0) <= t
    ll = np.min([(v - l).abs() for v in allv], axis=0) <= t
    return pd.DataFrame({'hod': hh, 'lod': ll, 'either': hh | ll}, index=idx)


def random_catch(s, idx, tol, n=4, seed=0):
    a = atr_rth(s).reindex(idx)
    r = np.random.default_rng(seed).uniform(-1.5, 1.5, (len(idx), n)) * a.values[:, None] + s.o.reindex(idx).values[:, None]
    up = [pd.Series(r[:, i], index=idx) for i in range(n)]
    return catch(s, up, [], idx, tol)


# ---------------------------------------------------------------- confluence
def confluence(s, L, idx):
    """Count structural reference levels near each model level."""
    refs = {'prev_high': s.h.shift(), 'prev_low': s.l.shift(), 'prev_close': s.c.shift(),
            'on_high': s.on_h, 'on_low': s.on_l}
    L = L.reindex(idx)
    win = CONF_WIN * L.rhat_pts
    out = pd.DataFrame(index=idx)
    for lv in ('pivot_up', 'extreme_up', 'pivot_dn', 'extreme_dn'):
        out[lv] = sum(((r.reindex(idx) - L[lv]).abs() <= win).astype(int) for r in refs.values())
    return out


# ---------------------------------------------------------------- trading
def simulate(mins, s, entry_up, entry_dn, stop_up, stop_dn, tgt_up, tgt_dn, idx):
    """Fade the first touch of an entry level. Limit entry needs a 1-tick trade-through.
    Stop or target, whichever is hit first (same-minute = stop); otherwise exit at the close.
    Stops and close exits pay 1 tick slippage; commission both sides."""
    trades = []
    lv = pd.DataFrame({'eu': entry_up, 'ed': entry_dn, 'su': stop_up, 'sd': stop_dn,
                       'tu': tgt_up, 'td': tgt_dn}).reindex(idx)
    for d, g in mins[mins.sess.isin(idx)].groupby('sess'):
        r = lv.loc[d]
        if r.isna().any():
            continue
        h, l, c, m = g.high.values, g.low.values, g.close.values, g.mins.values - 570
        for side in ('short', 'long'):
            if side == 'short':
                hit = np.nonzero((h >= r.eu + TICK) & (m <= LAST_ENTRY_MIN))[0]
            else:
                hit = np.nonzero((l <= r.ed - TICK) & (m <= LAST_ENTRY_MIN))[0]
            if not len(hit):
                continue
            i = hit[0]
            if side == 'short':
                entry, stop, tgt, sign = r.eu, r.su, r.tu, -1
                stop_hit = np.nonzero(h[i:] >= stop)[0]
                tgt_hit = np.nonzero(l[i + 1:] <= tgt)[0] + 1
            else:
                entry, stop, tgt, sign = r.ed, r.sd, r.td, 1
                stop_hit = np.nonzero(l[i:] <= stop)[0]
                tgt_hit = np.nonzero(h[i + 1:] >= tgt)[0] + 1
            js = stop_hit[0] if len(stop_hit) else 10**9
            jt = tgt_hit[0] if len(tgt_hit) else 10**9
            if js <= jt and js < 10**9:
                exit_px, how = stop - sign * TICK, 'stop'
            elif jt < 10**9:
                exit_px, how = tgt, 'target'
            else:
                exit_px, how = c[-1] - sign * TICK, 'close'
            pts = sign * (exit_px - entry)
            risk = abs(stop - entry)
            usd = pts * POINT_VALUE - 2 * COMMISSION
            trades.append(dict(date=d, side=side, entry=entry, exit=exit_px, how=how,
                               pts=pts, usd=usd, r=usd / (risk * POINT_VALUE)))
    return pd.DataFrame(trades)


def trade_stats(t, n_trials):
    if t.empty:
        return {}
    daily = t.groupby('date').usd.sum()
    days = pd.Series(0.0, index=pd.Index(sorted(set(t.date)), name='date'))
    sr_t = daily.mean() / daily.std(ddof=1) * np.sqrt(len(daily))
    from scipy.stats import norm, skew, kurtosis
    # Sharpe per trade-day, annualised by trade-days per year
    per_year = len(daily) / max(1, (daily.index.max() - daily.index.min()).days / 365.25)
    sr = daily.mean() / daily.std(ddof=1)
    # deflated Sharpe (Bailey & Lopez de Prado), expected max of n_trials null Sharpes
    g = 0.5772156649
    emax = ((1 - g) * norm.ppf(1 - 1 / n_trials) + g * norm.ppf(1 - 1 / (n_trials * np.e))) / np.sqrt(len(daily)) if n_trials > 1 else 0
    sk, ku = skew(daily), kurtosis(daily, fisher=False)
    dsr = norm.cdf((sr - emax) * np.sqrt(len(daily) - 1) / np.sqrt(1 - sk * sr + (ku - 1) / 4 * sr ** 2))
    eq = daily.cumsum()
    lo, hi = block_bootstrap(daily.values, np.mean)
    return dict(trades=len(t), win_rate=(t.usd > 0).mean(), avg_pts=t.pts.mean(), avg_usd=t.usd.mean(),
                avg_r=t.r.mean(), total_usd=t.usd.sum(), sharpe_ann=sr * np.sqrt(per_year), t_stat=sr_t,
                mean_day_ci_lo=lo, mean_day_ci_hi=hi, max_dd_usd=(eq - eq.cummax()).min(),
                deflated_sharpe_p=dsr, stops=(t.how == 'stop').mean(), targets=(t.how == 'target').mean())


# ---------------------------------------------------------------- main
def run(period, out_dir='results'):
    a, b = PERIODS[period]
    s = pd.read_csv('data/sessions.csv', index_col=0, parse_dates=True)
    mins = pd.read_parquet('data/rth_minutes.parquet')
    f = features(s)
    full, coefs = WalkForward(s).run()
    vol_only, _ = WalkForward(s, shape=False).run()
    atrq = atr_quantile_model(s, f)
    idx = full.index[(full.index >= a) & (full.index <= b)]
    idx = idx[s.usable.reindex(idx).values & atr_rth(s).reindex(idx).notna().values]
    out = {}

    out['prob'] = prob_scores(s, f, {'v2 (HAR-X vol + conditional shape)': full,
                                     'v2 without shape model': vol_only,
                                     'ATR14 x historical quantiles': atrq}, idx)

    out['prob_diff'] = prob_diff(s, f, full, atrq, idx)
    L = levels(s, full)
    tol = TOL * atr_rth(s)
    rows = []
    v2 = catch(s, [L.pivot_up, L.extreme_up], [L.pivot_dn, L.extreme_dn], idx, tol)
    rows.append(dict(method='v2 levels', **v2.mean().to_dict()))
    for name, (up, dn) in baseline_levels(s).items():
        rows.append(dict(method=name, **catch(s, up, dn, idx, tol).mean().to_dict()))
    rows.append(dict(method='4 random levels (avg of 20 draws)',
                     **pd.concat([random_catch(s, idx, tol, seed=k).mean() for k in range(20)], axis=1).mean(axis=1).to_dict()))
    out['catch'] = pd.DataFrame(rows)
    best = max((r for r in rows if r['method'] != 'v2 levels'), key=lambda r: r['either'])
    bl = baseline_levels(s)[best['method']] if best['method'] in baseline_levels(s) else None
    if bl:
        diff = (v2.either.astype(float) - catch(s, *bl, idx, tol).either.astype(float)).values
        out['catch_diff_ci'] = dict(vs=best['method'], diff=float(diff.mean()),
                                    ci=list(block_bootstrap(diff, np.mean)))

    # confluence: does a reference level nearby make the model level more likely to hold?
    cf = confluence(s, L, idx)
    t = tol.reindex(idx)
    rows = []
    for lv, ext, sign in (('extreme_up', 'h', 1), ('pivot_up', 'h', 1), ('extreme_dn', 'l', -1), ('pivot_dn', 'l', -1)):
        px = L[lv].reindex(idx)
        touched = (s.h.reindex(idx) >= px) if sign > 0 else (s.l.reindex(idx) <= px)
        held = ((s[ext].reindex(idx) - px).abs() <= t) & touched
        for k, g in cf[lv][touched].groupby(lambda i: min(cf.loc[i, lv], 2)):
            rows.append(dict(level=lv, confluence='2+' if k >= 2 else str(k), touched=int(len(g)),
                             held=float(held[g.index].mean())))
    out['confluence'] = pd.DataFrame(rows)

    # every variant tried during development is reported, and counted in the deflated Sharpe
    a14 = atr_rth(s)
    ph, pl = s.h.shift(), s.l.shift()
    far_up, far_dn = s.o * 10, s.o * 0          # 'no target': hold to the close
    trials = {
        'PRIMARY breakout of extreme (q85), stop pivot, target q97':
            simulate_breakout(mins, s, L.extreme_up, L.extreme_dn, L.pivot_up, L.pivot_dn, L.stop_up, L.stop_dn, idx),
        'breakout of extreme, stop pivot, hold to close':
            simulate_breakout(mins, s, L.extreme_up, L.extreme_dn, L.pivot_up, L.pivot_dn, far_up, far_dn, idx),
        'breakout of pivot, stop at open, hold to close':
            simulate_breakout(mins, s, L.pivot_up, L.pivot_dn, s.o, s.o, far_up, far_dn, idx),
        'breakout of overnight high/low, stop at open, hold to close':
            simulate_breakout(mins, s, s.on_h, s.on_l, s.o, s.o, far_up, far_dn, idx),
        'fade extreme (q85), stop q97, target pivot':
            simulate(mins, s, L.extreme_up, L.extreme_dn, L.stop_up, L.stop_dn, L.pivot_up, L.pivot_dn, idx),
        "fade yesterday's high/low":
            simulate(mins, s, ph, pl, ph + .3 * a14, pl - .3 * a14, ph - .3 * a14, pl + .3 * a14, idx),
        'fade open +/- 1 ATR':
            simulate(mins, s, s.o + a14, s.o - a14, s.o + 1.3 * a14, s.o - 1.3 * a14, s.o + .7 * a14, s.o - .7 * a14, idx),
    }
    out['trading'] = pd.DataFrame({k: trade_stats(v, n_trials=len(trials)) for k, v in trials.items()}).T

    # by year (catch + calibration of the extreme level)
    zu = (f.u / full.rhat).reindex(idx); zd = (f.d / full.rhat).reindex(idx)
    yr = pd.DataFrame({'either': v2.either, 'hod': v2.hod, 'lod': v2.lod,
                       'high_below_extreme': zu <= full['up_0.85'].reindex(idx),
                       'low_above_extreme': zd <= full['dn_0.85'].reindex(idx)})
    out['by_year'] = yr.groupby(yr.index.year).mean()
    out['coefs'] = coefs
    out['days'] = len(idx)

    os.makedirs(out_dir, exist_ok=True)
    for k in ('prob', 'prob_diff', 'catch', 'confluence', 'trading', 'by_year', 'coefs'):
        out[k].to_csv(f'{out_dir}/{period}_{k}.csv', float_format='%.4f')
    for i, (k, v) in enumerate(trials.items()):
        v.to_csv(f'{out_dir}/{period}_trades_{i}.csv', index=False, float_format='%.2f')
    out['trades'] = trials
    with open(f'{out_dir}/{period}_summary.json', 'w') as fh:
        json.dump({'days': out['days'], 'catch_diff_ci': out.get('catch_diff_ci')}, fh, indent=1, default=float)
    return out


def simulate_breakout(mins, s, trig_up, trig_dn, stop_up, stop_dn, tgt_up, tgt_dn, idx):
    """Trade with the break: buy 1 tick above trig_up (stop order, +1 tick slippage), sell 1 tick
    below trig_dn. Stop / target as given (same-minute = stop); else exit at the close."""
    trades = []
    lv = pd.DataFrame({'tu': trig_up, 'tdn': trig_dn, 'su': stop_up, 'sd': stop_dn,
                       'gu': tgt_up, 'gd': tgt_dn}).reindex(idx)
    for d, g in mins[mins.sess.isin(idx)].groupby('sess'):
        r = lv.loc[d]
        if r.isna().any():
            continue
        h, l, c, m = g.high.values, g.low.values, g.close.values, g.mins.values - 570
        for side in ('long', 'short'):
            if side == 'long':
                hit = np.nonzero((h >= r.tu + TICK) & (m <= LAST_ENTRY_MIN) & (m > 0))[0]
            else:
                hit = np.nonzero((l <= r.tdn - TICK) & (m <= LAST_ENTRY_MIN) & (m > 0))[0]
            if not len(hit):
                continue
            i = hit[0]
            if side == 'long':
                entry, stop, tgt, sign = r.tu + 2 * TICK, r.su, r.gu, 1
                stop_hit = np.nonzero(l[i + 1:] <= stop)[0] + 1
                tgt_hit = np.nonzero(h[i + 1:] >= tgt)[0] + 1
            else:
                entry, stop, tgt, sign = r.tdn - 2 * TICK, r.sd, r.gd, -1
                stop_hit = np.nonzero(h[i + 1:] >= stop)[0] + 1
                tgt_hit = np.nonzero(l[i + 1:] <= tgt)[0] + 1
            js = stop_hit[0] if len(stop_hit) else 10**9
            jt = tgt_hit[0] if len(tgt_hit) else 10**9
            if js <= jt and js < 10**9:
                exit_px, how = stop - sign * TICK, 'stop'
            elif jt < 10**9:
                exit_px, how = tgt, 'target'
            else:
                exit_px, how = c[-1] - sign * TICK, 'close'
            pts = sign * (exit_px - entry)
            usd = pts * POINT_VALUE - 2 * COMMISSION
            trades.append(dict(date=d, side=side, entry=entry, exit=exit_px, how=how, pts=pts, usd=usd,
                               r=usd / (abs(entry - stop) * POINT_VALUE) if entry != stop else np.nan))
    return pd.DataFrame(trades)


if __name__ == '__main__':
    period = sys.argv[1]
    o = run(period)
    pd.set_option('display.width', 200, 'display.max_columns', 30)
    for k in ('prob', 'prob_diff', 'catch', 'confluence', 'trading', 'by_year'):
        print(f'\n== {k}\n', o[k].round(4))
    print('\ndays', o['days'], o.get('catch_diff_ci'))

