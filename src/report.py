"""Charts for the README (run after evaluate.py dev and test)."""
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from model import WalkForward, features, levels, QS
from evaluate import atr_quantile_model, daily_pinball

BLUE, ORANGE, AQUA, YELLOW = '#257de0', '#f47230', '#00b894', '#f2a600'
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.edgecolor': INK2,
                     'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                     'grid.color': GRID, 'grid.linewidth': .8, 'axes.axisbelow': True})
TEST0 = pd.Timestamp('2020-01-01')


def save(fig, name):
    fig.tight_layout()
    fig.savefig(f'charts/{name}.png', dpi=160, facecolor='white')
    plt.close(fig)


def main():
    os.makedirs('charts', exist_ok=True)
    s = pd.read_csv('data/sessions.csv', index_col=0, parse_dates=True)
    f = features(s)
    full, _ = WalkForward(s).run()
    atrq = atr_quantile_model(s, f)
    ok = s.usable.reindex(full.index).values
    test = full.index[(full.index >= TEST0) & ok]

    # 1 calibration (test period)
    fig, ax = plt.subplots(figsize=(5.6, 5))
    ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls='--')
    for side, col, c, lab in (('up', 'u', BLUE, 'High (upside levels)'), ('dn', 'd', ORANGE, 'Low (downside levels)')):
        z = (f[col] / full.rhat).reindex(test)
        cov = [np.mean(z <= full[f'{side}_{q:.2f}'].reindex(test)) for q in QS]
        ax.plot(QS, cov, color=c, lw=2, marker='o', ms=4, label=lab)
    ax.set_xlabel('Forecast probability that the extreme stays inside the level')
    ax.set_ylabel('Share of test days it did (2020-2026)')
    ax.set_title('Calibration, out of sample', loc='left', color=INK)
    ax.legend(frameon=False, loc='upper left')
    save(fig, 'calibration_test')

    # 2 skill by year vs ATR benchmark
    idx = full.index[(full.index >= '2012-01-01') & ok]
    idx = idx[atrq.rhat.reindex(idx).notna().values]
    rows = {}
    for side in ('up', 'dn'):
        a = pd.Series(daily_pinball(s, f, full, idx, side), index=idx)
        b = pd.Series(daily_pinball(s, f, atrq, idx, side), index=idx)
        rows[side] = 1 - a.groupby(a.index.year).mean() / b.groupby(b.index.year).mean()
    sk = pd.DataFrame(rows) * 100
    fig, ax = plt.subplots(figsize=(8, 3.6))
    x = np.arange(len(sk)); w = .38
    ax.bar(x - w / 2 - .01, sk.up, w, color=BLUE, label='High')
    ax.bar(x + w / 2 + .01, sk.dn, w, color=ORANGE, label='Low')
    ax.axhline(0, color=INK2, lw=1)
    ax.axvline(list(sk.index).index(2020) - .5, color=INK, lw=1, ls='--')
    ax.text(list(sk.index).index(2020) - .4, sk.values.max(), 'test period →', color=INK, va='top')
    ax.set_xticks(x, sk.index)
    ax.set_ylabel('Lower pinball loss vs ATR model (%)')
    ax.set_title('Forecast skill over the ATR14 benchmark, by year', loc='left', color=INK)
    ax.legend(frameon=False, loc='lower left', ncol=2)
    save(fig, 'skill_by_year')

    # 3 equity curves in R (primary breakout and its mirror fade)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for i, c, lab in ((0, BLUE, 'Breakout of extreme (pre-registered rule)'), (4, ORANGE, 'Fade of extreme (mirror)')):
        t = pd.concat([pd.read_csv(f'results/{p}_trades_{i}.csv', parse_dates=['date']) for p in ('dev', 'test')])
        eq = t.groupby('date').r.sum().cumsum()
        ax.plot(eq.index, eq.values, color=c, lw=2, label=lab)
    ax.axvline(TEST0, color=INK, lw=1, ls='--')
    ax.text(TEST0, ax.get_ylim()[1], '  test period', color=INK, va='top')
    ax.axhline(0, color=INK2, lw=1)
    ax.set_ylabel('Cumulative R (after costs)')
    ax.set_title('Trading the levels: breaks carry on, fades lose', loc='left', color=INK)
    ax.legend(frameon=False, loc='lower left')
    save(fig, 'equity_r')

    # 4 catch rate vs benchmarks (test)
    c = pd.read_csv('results/test_catch.csv', index_col=0).set_index('method').either.sort_values() * 100
    fig, ax = plt.subplots(figsize=(8, 3.4))
    cols = [BLUE if m == 'v2 levels' else '#9c9c9c' for m in c.index]
    ax.barh(c.index, c.values, color=cols, height=.6)
    for y, v in enumerate(c.values):
        ax.text(v + .5, y, f'{v:.1f}%', va='center', color=INK)
    ax.set_xlim(0, 70); ax.grid(axis='y', visible=False)
    ax.set_xlabel('Days a level was within 0.1 ATR of the high or low (test, 2020-2026)')
    ax.set_title('Catch rate (v1-style metric): v2 is mid-pack', loc='left', color=INK)
    save(fig, 'catch_rate_test')

    # 5 an example day
    mins = pd.read_parquet('data/rth_minutes.parquet')
    L = levels(s, full)
    d = pd.Timestamp('2025-11-20')
    if d not in L.index or not s.usable.get(d, False):
        d = L.index[-5]
    g = mins[mins.sess == d]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(g.ts, g.close, color=INK, lw=1.2)
    for k, c, ls in (('stop', ORANGE, ':'), ('extreme', ORANGE, '--'), ('pivot', BLUE, '--')):
        for side in ('up', 'dn'):
            v = L.loc[d, f'{k}_{side}']
            ax.axhline(v, color=c, lw=1.2, ls=ls)
            ax.text(g.ts.iloc[-1], v, f' {k} {"+" if side == "up" else "-"}', color=INK, va='center', fontsize=8)
    ax.axhline(s.loc[d, 'o'], color=INK2, lw=1)
    ax.set_title(f'Levels set at 09:30 on {d.date()} and the session that followed', loc='left', color=INK)
    ax.set_ylabel('NQ price')
    import matplotlib.dates as mdates
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
    save(fig, 'example_day')
    print('example day', d.date())


if __name__ == '__main__':
    main()
