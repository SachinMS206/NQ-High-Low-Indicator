"""Independent check of the High/Low of Day indicator backtest.

Inputs : results/indicator_outcomes.csv  (the indicator's own daily caught/missed flags)
         data/nq_daily_{calendar,session}.csv  (built by build_daily.py from public 1-minute NQ bars)
Outputs: results/*.csv and charts/*.png
"""
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from baselines import table, random_n, TOLS, atr

START, END = '2010-06-07', '2025-08-04'
BLUE, ORANGE, AQUA, YELLOW = '#257de0', '#f47230', '#00b894', '#f2a600'
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.edgecolor': INK2,
                     'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': .8, 'axes.axisbelow': True})


def rates(df):
    return pd.Series({'days': len(df), 'hod': df.caught_hod.mean(), 'lod': df.caught_lod.mean(),
                      'either': df.caught_either.mean()})


def main(root='.'):
    R = lambda p: os.path.join(root, p)
    out = pd.read_csv(R('results/indicator_outcomes.csv'), parse_dates=['date'])
    cal = pd.read_csv(R('data/nq_daily_calendar.csv'), index_col=0, parse_dates=True)
    ses = pd.read_csv(R('data/nq_daily_session.csv'), index_col=0, parse_dates=True)
    cal = cal[(cal.index >= START) & (cal.index <= END)]
    ses = ses[(ses.index >= START) & (ses.index <= END)]
    dated = out.dropna(subset=['date']).set_index('date')

    # 1. which day definition did the backtest use?
    d_set = set(dated.index)
    align = pd.DataFrame([
        dict(definition='calendar day (00:00-24:00 ET)', days_in_data=len(cal),
             matched=len(d_set & set(cal.index)), backtest_only=len(d_set - set(cal.index))),
        dict(definition='CME session (18:00 ET open)', days_in_data=len(ses),
             matched=len(d_set & set(ses.index)), backtest_only=len(d_set - set(ses.index))),
    ])
    align.to_csv(R('results/day_definition.csv'), index=False)

    # 2. headline numbers re-scored
    wk = dated[dated.index.weekday < 5]
    head = pd.DataFrame({
        'all rows (as on CV)': rates(out),
        'rows with a date': rates(dated),
        'weekday rows only (Mon-Fri)': rates(wk),
        'Sunday-evening rows only': rates(dated[dated.index.weekday == 6]),
        'last 90 dated rows': rates(dated.tail(90)),
    }).T
    head.to_csv(R('results/headline.csv'), float_format='%.4f')

    by_year = dated.groupby(dated.index.year).apply(rates)
    by_year.to_csv(R('results/by_year.csv'), float_format='%.4f')

    # 3. what kind of day gets caught? (move size from the open, same calendar days)
    x = dated.join(cal, how='inner')
    x['up_move'] = (x.high - x.open) / x.open
    x['down_move'] = (x.open - x.low) / x.open
    q = lambda s: pd.qcut(s, 5, labels=['smallest', '2', '3', '4', 'largest'])
    mv = pd.DataFrame({
        'hod_caught_by_up_move': x.groupby(q(x.up_move), observed=True).caught_hod.mean(),
        'lod_caught_by_down_move': x.groupby(q(x.down_move), observed=True).caught_lod.mean(),
        'median_up_move_pct': x.groupby(q(x.up_move), observed=True).up_move.median() * 100,
        'median_down_move_pct': x.groupby(q(x.down_move), observed=True).down_move.median() * 100,
    })
    mv.index.name = 'move_quintile'
    mv.to_csv(R('results/by_move_size.csv'), float_format='%.4f')
    updown = x.groupby(np.where(x.close > x.open, 'up day', 'down day'))[['caught_hod', 'caught_lod', 'caught_either']].mean()
    updown.to_csv(R('results/by_day_direction.csv'), float_format='%.4f')

    # 4. baselines
    bc, bs = table(cal), table(ses)
    bc.to_csv(R('results/baselines_calendar_days.csv'), index=False)
    bs.to_csv(R('results/baselines_sessions.csv'), index=False)
    a = atr(cal)
    atr_pts = a.groupby(a.index.year).median().round(0)
    atr_pts.rename('median_atr14_points').to_csv(R('results/atr_points_by_year.csv'))
    rn = pd.DataFrame([dict(levels=n, tol_atr=t, **random_n(cal, n, t).round(4).to_dict())
                       for t in (0.02, 0.05, 0.10) for n in (4, 8, 12, 16, 24, 32, 48, 64)])
    rn.to_csv(R('results/random_levels.csv'), index=False)

    charts(R, by_year, bc, rn, mv, head)
    return head, align, bc, rn, mv, updown


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor='white')
    plt.close(fig)


def charts(R, by_year, bc, rn, mv, head):
    target = head.loc['all rows (as on CV)', 'either']

    fig, ax = plt.subplots(figsize=(8, 3.8))
    yrs = by_year.index.astype(int)
    for col, c, lab in (('either', BLUE, 'Either side'), ('lod', ORANGE, 'Low of day'), ('hod', AQUA, 'High of day')):
        ax.plot(yrs, by_year[col] * 100, color=c, lw=2, marker='o', ms=4, label=lab)
    ax.set_ylim(30, 100); ax.set_ylabel('Days caught (%)')
    ax.set_title('Indicator hit rate by year (2010 and 2025 are part-years)', loc='left', color=INK)
    ax.legend(frameon=False, ncol=3, loc='lower left')
    save(fig, R('charts/hit_rate_by_year.png'))

    fig, ax = plt.subplots(figsize=(8, 4))
    names = {'prior_day': "Yesterday's high/low", 'floor_pivots': 'Floor pivots (R1, R2, S1, S2)',
             'atr_bands': 'Open ± 0.5 / 1.0 ATR', 'random': '4 random levels'}
    for (m, lab), c in zip(names.items(), (BLUE, ORANGE, AQUA, YELLOW)):
        s = bc[bc.method == m]
        ax.plot(s.tol_atr, s.either * 100, color=c, lw=2, marker='o', ms=4, label=lab)
    ax.axhline(target * 100, color=INK, lw=1, ls='--')
    ax.text(0.021, target * 100 + 1.5, f'Indicator: {target:.1%}', color=INK)
    ax.set_xlabel('How close a level must be to the day\'s high/low to count (fraction of ATR14)')
    ax.set_ylabel('Days caught, either side (%)'); ax.set_ylim(0, 100)
    ax.set_title('Four simple levels need a ~0.3 ATR catch window to match 91.7%', loc='left', color=INK)
    ax.legend(frameon=False, loc='lower right')
    save(fig, R('charts/baselines_vs_tolerance.png'))

    fig, ax = plt.subplots(figsize=(8, 4))
    for t, c in zip((0.02, 0.05, 0.10), (BLUE, ORANGE, AQUA)):
        s = rn[rn.tol_atr == t]
        ax.plot(s.levels, s.either * 100, color=c, lw=2, marker='o', ms=4, label=f'window ±{t:.2f} ATR')
    ax.axhline(target * 100, color=INK, lw=1, ls='--')
    ax.text(4, target * 100 + 1.5, f'Indicator: {target:.1%}', color=INK)
    ax.set_xlabel('Number of random levels per day (spread over open ± 1.5 ATR)')
    ax.set_ylabel('Days caught, either side (%)'); ax.set_ylim(0, 102)
    ax.set_title('How many random "boxes" luck needs to reach the same hit rate', loc='left', color=INK)
    ax.legend(frameon=False, loc='lower right')
    save(fig, R('charts/random_levels.png'))

    fig, ax = plt.subplots(figsize=(8, 3.8))
    xs = np.arange(5); w = .38
    ax.bar(xs - w / 2 - .01, mv.hod_caught_by_up_move * 100, w, color=AQUA, label='High caught, by size of the rally from the open')
    ax.bar(xs + w / 2 + .01, mv.lod_caught_by_down_move * 100, w, color=ORANGE, label='Low caught, by size of the sell-off from the open')
    ax.set_xticks(xs, ['Smallest', '2', '3', '4', 'Largest']); ax.set_xlabel('Move-size quintile')
    ax.set_ylabel('Days caught (%)'); ax.set_ylim(0, 100)
    ax.set_title('Big sell-offs get caught; big rallies mostly do not', loc='left', color=INK)
    ax.legend(frameon=False, loc='upper left', fontsize=9)
    save(fig, R('charts/move_size_asymmetry.png'))


if __name__ == '__main__':
    root = sys.argv[1] if len(sys.argv) > 1 else '.'
    head, align, bc, rn, mv, updown = main(root)
    pd.set_option('display.width', 140)
    print(align, head, mv, updown, sep='\n\n')
