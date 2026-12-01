"""Build the per-session dataset for the v2 indicator.

One row per CME session (18:00 ET opens the next trading date). For each session:
  overnight (ON)   18:00 -> 09:29 ET : open, high, low, last
  regular (RTH)    09:30 -> 15:59 ET : open, high, low, close, minute of high / low
plus implied-vol closes from the *previous* day (VXN, VIX, VIX9D), and flags for
half days, missing data and contract-roll sessions.

Also writes the RTH 1-minute bars (for the trading simulation).
"""
import glob
import numpy as np
import pandas as pd

RAW, DATA = 'raw', 'data'
END = pd.Timestamp('2026-11-25')


def load_minutes():
    parts = []
    for f in sorted(glob.glob(f'{RAW}/nq_1min_20[0-9][0-9].parquet')):
        d = pd.read_parquet(f)
        d['ts'] = pd.to_datetime(d['Date'] + ' ' + d['Time'])
        parts.append(d.rename(columns=str.lower)[['ts', 'open', 'high', 'low', 'close', 'volume']])
    a = pd.concat(parts, ignore_index=True)
    bad = (a.ts >= '2012-02-05 18:00') & (a.ts <= '2012-02-10 16:14')        # documented x100 error
    a.loc[bad, ['open', 'high', 'low', 'close']] /= 100
    a['contract'] = ''
    cut = a.ts.max()
    b = pd.concat([pd.read_parquet(f'{RAW}/nq_1min_2020_2026_{s}.parquet') for s in ('dev', 'oot')])
    b['ts'] = b['ts'].dt.tz_localize(None)
    b = b[b.ts > cut][['ts', 'open', 'high', 'low', 'close', 'volume', 'contract']]
    m = pd.concat([a, b], ignore_index=True).sort_values('ts').drop_duplicates('ts')
    m = m[m.ts < END].reset_index(drop=True)
    m['sess'] = (m.ts + pd.Timedelta(hours=6)).dt.normalize()
    m['mins'] = m.ts.dt.hour * 60 + m.ts.dt.minute
    return m


def vol_index(name):
    v = pd.read_csv(f'{DATA}/{name}.csv', parse_dates=['date']).set_index('date')['close']
    return v[v > 0]


def build():
    m = load_minutes()
    on = m[(m.mins >= 18 * 60) | (m.mins < 9 * 60 + 30)]
    rth = m[(m.mins >= 9 * 60 + 30) & (m.mins < 16 * 60)].copy()
    g = rth.groupby('sess')
    s = g.agg(o=('open', 'first'), h=('high', 'max'), l=('low', 'min'), c=('close', 'last'),
              vol=('volume', 'sum'), bars=('open', 'size'), last_min=('mins', 'max'),
              contract=('contract', 'last'))
    s['hod_min'] = rth.loc[g.high.idxmax(), ['sess', 'mins']].set_index('sess').mins - 570
    s['lod_min'] = rth.loc[g.low.idxmin(), ['sess', 'mins']].set_index('sess').mins - 570
    go = on.groupby('sess')
    s = s.join(go.agg(on_o=('open', 'first'), on_h=('high', 'max'), on_l=('low', 'min'),
                      on_last=('close', 'last'), on_bars=('open', 'size')))
    s.index.name = 'date'

    # previous-day implied vol (closes at 16:15 ET, known before the next 09:30 open)
    for n in ('VXN', 'VIX', 'VIX9D'):
        v = vol_index(n)
        s[n.lower()] = v.reindex(s.index.union(v.index)).ffill().shift(1).reindex(s.index)
        # shift(1) on the union index = last close strictly before this date

    # flags
    s['half_day'] = s.last_min < 15 * 60 + 50
    s['thin'] = (s.bars < 300) | (s.on_bars.fillna(0) < 300)
    prev_c = s.c.shift()
    s['open_gap'] = np.log(s.on_o / prev_c)
    # quarterly roll weeks (CME rolls ~8 days before the 3rd-Friday expiry); prices are
    # unadjusted front month, so anything comparing across sessions is slightly off here
    s['roll_window'] = s.index.month.isin([3, 6, 9, 12]) & (s.index.day >= 6) & (s.index.day <= 18)
    s['usable'] = ~(s.half_day | s.thin)
    return s, rth[['ts', 'sess', 'mins', 'open', 'high', 'low', 'close']]


if __name__ == '__main__':
    s, rth = build()
    s.to_csv(f'{DATA}/sessions.csv', float_format='%.4f')
    rth.to_parquet(f'{DATA}/rth_minutes.parquet', index=False)
    print(len(s), s.index.min().date(), s.index.max().date(), 'usable', int(s.usable.sum()),
          'roll-window', int(s.roll_window.sum()), 'half', int(s.half_day.sum()), 'thin', int(s.thin.sum()))
    print(s[['o', 'h', 'l', 'c', 'vxn', 'vix9d']].describe().round(2))
