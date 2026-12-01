"""Build NQ 1-minute -> daily bars two ways (calendar day, and CME session with 18:00 ET anchor).

Sources (public, TamaraKGreen/nq-futures-stats-research):
  raw/nq_1min_YYYY.parquet           2010-06-06 -> 2025-03-14, New York time, unadjusted front month
  raw/nq_1min_2020_2026_{dev,oot}    2020-01-02 -> 2026-11-24, tz-aware ET, raw front month
"""
import glob, sys
import pandas as pd

RAW = sys.argv[1] if len(sys.argv) > 1 else 'raw'
OUT = sys.argv[2] if len(sys.argv) > 2 else 'data'
END = pd.Timestamp('2025-08-05')


def load():
    parts = []
    for f in sorted(glob.glob(f'{RAW}/nq_1min_20[0-9][0-9].parquet')):
        d = pd.read_parquet(f)
        d['ts'] = pd.to_datetime(d['Date'] + ' ' + d['Time'])
        parts.append(d.rename(columns=str.lower)[['ts', 'open', 'high', 'low', 'close', 'volume']])
    a = pd.concat(parts, ignore_index=True)
    # known error in the source: one week in Feb 2012 has every price x100
    bad = (a.ts >= '2012-02-05 18:00') & (a.ts <= '2012-02-10 16:14')
    a.loc[bad, ['open', 'high', 'low', 'close']] /= 100
    cut = a.ts.max()
    b = pd.concat([pd.read_parquet(f'{RAW}/nq_1min_2020_2026_{s}.parquet') for s in ('dev', 'oot')])
    b['ts'] = b['ts'].dt.tz_localize(None)
    b = b[(b.ts > cut)][['ts', 'open', 'high', 'low', 'close', 'volume']]
    m = pd.concat([a, b], ignore_index=True).sort_values('ts')
    m = m[m.ts < END].drop_duplicates('ts')
    assert m.ts.is_monotonic_increasing
    return m


def daily(m, key):
    g = m.groupby(key)
    d = g.agg(open=('open', 'first'), high=('high', 'max'), low=('low', 'min'),
              close=('close', 'last'), volume=('volume', 'sum'), bars=('open', 'size'))
    # time of the extremes (minutes since the day's first bar)
    hi_ts = m.loc[g['high'].idxmax(), ['ts']].set_index(d.index)['ts']
    lo_ts = m.loc[g['low'].idxmin(), ['ts']].set_index(d.index)['ts']
    first = g['ts'].first()
    d['hod_min'] = ((hi_ts - first).dt.total_seconds() // 60).astype(int)
    d['lod_min'] = ((lo_ts - first).dt.total_seconds() // 60).astype(int)
    d.index = pd.to_datetime(d.index)
    d.index.name = 'date'
    return d


if __name__ == '__main__':
    import os
    os.makedirs(OUT, exist_ok=True)
    m = load()
    print('1-min bars', len(m), m.ts.min(), m.ts.max())
    cal = daily(m, m.ts.dt.normalize())
    # CME session: 18:00 ET opens the next trading date (Sunday evening -> Monday)
    sess_key = (m.ts + pd.Timedelta(hours=6)).dt.normalize()
    ses = daily(m, sess_key)
    cal.to_csv(f'{OUT}/nq_daily_calendar.csv', float_format='%.2f')
    ses.to_csv(f'{OUT}/nq_daily_session.csv', float_format='%.2f')
    print('calendar days', len(cal), 'sessions', len(ses))
