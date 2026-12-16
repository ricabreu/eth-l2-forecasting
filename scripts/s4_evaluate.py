"""Evaluate rolling-origin forecasts: accuracy, DM-HLN, Clark-West, MCS, direction, trading value."""
import sys, json, warnings
import numpy as np, pandas as pd
from scipy import stats
from arch.bootstrap import MCS
warnings.filterwarnings('ignore')
D = sys.argv[1]
MODELS = ['HM', 'ARIMA', 'ARX', 'VAR', 'HYB-U', 'HYB-G', 'HYB-A', 'COMB']
COST = 0.001  # 10 bps per unit turnover

def dm_hln(e1, e2, h=1):
    """DM test of equal MSE with Harvey-Leybourne-Newbold correction. d = e1^2 - e2^2.
    Positive stat => model 2 more accurate. Two-sided p from t(T-1)."""
    d = e1 ** 2 - e2 ** 2; T = len(d); dbar = d.mean()
    g0 = ((d - dbar) ** 2).mean(); v = g0
    for k in range(1, h): v += 2 * ((d[k:] - dbar) * (d[:-k] - dbar)).mean()
    dm = dbar / np.sqrt(v / T)
    k = np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    s = dm * k
    return s, 2 * (1 - stats.t.cdf(abs(s), T - 1))

def clark_west(y, f_small, f_big):
    """CW (2007) MSPE-adjusted test; H0 equal MSPE, H1 bigger model better. One-sided p."""
    e1 = y - f_small; e2 = y - f_big
    fadj = e1 ** 2 - (e2 ** 2 - (f_small - f_big) ** 2)
    T = len(fadj); s = fadj.mean() / (fadj.std(ddof=1) / np.sqrt(T))
    return s, 1 - stats.norm.cdf(s)

def pt_test(y, f):
    """Pesaran-Timmermann (1992) directional accuracy test. One-sided p."""
    a = (y > 0).astype(float); b = (f > 0).astype(float); T = len(y)
    P = (a == b).mean(); pa, pb = a.mean(), b.mean()
    Ps = pa * pb + (1 - pa) * (1 - pb)
    vP = Ps * (1 - Ps) / T
    vPs = ((2 * pb - 1) ** 2 * pa * (1 - pa) + (2 * pa - 1) ** 2 * pb * (1 - pb)) / T + 4 * pa * pb * (1 - pa) * (1 - pb) / T ** 2
    if vP - vPs <= 0: return P, np.nan, np.nan
    s = (P - Ps) / np.sqrt(vP - vPs)
    return P, s, 1 - stats.norm.cdf(s)

def trade(y, f):
    pos = np.sign(f); simple = np.expm1(y)
    turn = np.abs(np.diff(np.concatenate([[0], pos])))
    net = pos * simple - COST * turn
    ann = net.mean() * 365; vol = net.std(ddof=1) * np.sqrt(365)
    return dict(ann_ret=ann, sharpe=ann / vol if vol > 0 else np.nan, turnover=turn.mean())

def evaluate(df, label):
    y = df['actual'].values; out = {'n': len(y)}
    mse_hm = ((y - df['HM'].values) ** 2).mean()
    acc = {}
    for m in MODELS + ['ZERO']:
        f = df[m].values; e = y - f
        acc[m] = dict(RMSE=np.sqrt((e ** 2).mean()), MAE=np.abs(e).mean(), R2OS=1 - (e ** 2).mean() / mse_hm)
        if m not in ('HM', 'ZERO'):
            acc[m]['DM_vs_HM'] = dm_hln(y - df['HM'].values, e)
            acc[m]['CW_vs_HM'] = clark_west(y, df['HM'].values, f)
            acc[m]['DM_vs_ARIMA'] = dm_hln(y - df['ARIMA'].values, e) if m != 'ARIMA' else None
        if m != 'ZERO':
            acc[m]['PT'] = pt_test(y, f)
            acc[m]['trade'] = trade(y, f)
    acc['ARX']['CW_vs_ARIMA'] = clark_west(y, df['ARIMA'].values, df['ARX'].values)
    acc['HYB-G']['DM_vs_HYB-U'] = dm_hln(y - df['HYB-U'].values, y - df['HYB-G'].values)
    acc['HYB-A']['DM_vs_HYB-G'] = dm_hln(y - df['HYB-G'].values, y - df['HYB-A'].values)
    acc['HYB-G']['DM_vs_ARX'] = dm_hln(y - df['ARX'].values, y - df['HYB-G'].values)
    bh = np.expm1(y); acc['BH'] = dict(ann_ret=bh.mean() * 365, sharpe=bh.mean() * 365 / (bh.std(ddof=1) * np.sqrt(365)))
    if len(y) >= 60:
        L = pd.DataFrame({m: (y - df[m].values) ** 2 for m in MODELS})
        L = L.T.drop_duplicates().T   # identical forecasts (e.g. HYB-G = HYB-A when all series are selected)
        try:
            mcs = MCS(L, size=0.10, reps=5000, block_size=7, method='R', seed=7); mcs.compute()
            out['MCS_included'] = list(mcs.included); out['MCS_pvalues'] = mcs.pvalues['Pvalue'].round(3).to_dict()
        except RuntimeError as ex:
            out['MCS_included'] = 'not computable'
    out['acc'] = acc
    return out

res = {}
for c in ['ETH', 'MATIC', 'OP']:
    df = pd.read_csv(f'{D}/fc_{c}.csv', index_col=0, parse_dates=True)
    df['COMB'] = df[['ARIMA', 'ARX', 'VAR', 'HYB-U', 'HYB-G', 'HYB-A']].mean(1)
    res[c] = {'full': evaluate(df, 'full'), 'last30': evaluate(df.iloc[-30:], 'last30')}
    half = len(df) // 2
    res[c]['h1'] = evaluate(df.iloc[:half], 'h1'); res[c]['h2'] = evaluate(df.iloc[half:], 'h2')
    res[c]['period'] = [str(df.index[0].date()), str(df.index[-1].date())]
json.dump(res, open(f'{D}/evaluation.json', 'w'), indent=1, default=float)

def fmt(v):
    return f'{v[0]:.2f} ({v[1]:.3f})' if isinstance(v, (tuple, list)) and v[0] is not None else ''
for c in res:
    print(f'\n===== {c} {res[c]["period"]}')
    for w in ['full', 'last30', 'h1', 'h2']:
        a = res[c][w]['acc']
        print(f'-- {w} n={res[c][w]["n"]}  MCS={res[c][w].get("MCS_included")}')
        for m in MODELS:
            x = a[m]
            print(f'{m:6s} RMSE={x["RMSE"]:.5f} MAE={x["MAE"]:.5f} R2OS={100*x["R2OS"]:6.2f}%  DMvHM={fmt(x.get("DM_vs_HM"))} CWvHM={fmt(x.get("CW_vs_HM"))} DMvAR={fmt(x.get("DM_vs_ARIMA"))} hit={x["PT"][0]:.3f} PTp={x["PT"][2] if x["PT"][2]==x["PT"][2] else float("nan"):.3f} SR={x["trade"]["sharpe"]:.2f} AR={x["trade"]["ann_ret"]:.2f}')
        print('ZERO R2OS', round(100 * a['ZERO']['R2OS'], 2), 'BH SR', round(a['BH']['sharpe'], 2), 'ARX CWvAR', fmt(a['ARX']['CW_vs_ARIMA']), 'G vs U', fmt(a['HYB-G']['DM_vs_HYB-U']), 'A vs G', fmt(a['HYB-A']['DM_vs_HYB-G']), 'G vs ARX', fmt(a['HYB-G']['DM_vs_ARX']))
