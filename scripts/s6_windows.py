"""Window-sensitivity diagnostic and Figure 4 (cumulative squared-error difference vs HM)."""
import sys, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
D = sys.argv[1]; FIG = sys.argv[2]; W = 30
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.linewidth': 0.6, 'legend.frameon': False, 'pdf.fonttype': 42})
res = {}
fig, axs = plt.subplots(3, 1, figsize=(7.2, 6.2), sharex=True)
cols = {'ARIMA': '#8C8C8C', 'VAR': '#2F4B7C', 'HYB-U': '#F28E2B', 'HYB-G': '#D45087', 'COMB': '#000000'}
for ax, c in zip(axs, ['ETH', 'MATIC', 'OP']):
    df = pd.read_csv(f'{D}/fc_{c}.csv', index_col=0, parse_dates=True)
    df['COMB'] = df[['ARIMA', 'ARX', 'VAR', 'HYB-U', 'HYB-G', 'HYB-A']].mean(1)
    se = {m: (df['actual'] - df[m]) ** 2 for m in ['HM', 'ARIMA', 'ARX', 'VAR', 'HYB-U', 'HYB-G', 'HYB-A', 'COMB']}
    for m, col in cols.items():
        ax.plot(df.index, (se['HM'] - se[m]).cumsum() * 1e4, color=col, lw=1.0 if m != 'COMB' else 1.3, label=m)
    ax.axhline(0, color='k', lw=0.4); ax.set_ylabel(f'{c}\nCSSED ×10⁴')
    ax.axvspan(df.index[-W], df.index[-1], color='#BBBBBB', alpha=0.35, lw=0)
    # rolling 30-day windows
    rw = {}
    for m in ['ARIMA', 'VAR', 'HYB-U', 'HYB-G', 'COMB']:
        r2 = []
        for s in range(0, len(df) - W + 1):
            sl = slice(s, s + W)
            r2.append(1 - se[m].iloc[sl].sum() / se['HM'].iloc[sl].sum())
        rw[m] = np.array(r2)
    g = rw['HYB-G']
    res[c] = dict(n_windows=len(g),
                  share_HYBG_beats_ARIMA=float(np.mean([(se['HYB-G'].iloc[s:s + W].sum() < se['ARIMA'].iloc[s:s + W].sum()) for s in range(len(g))])),
                  share_HYBG_beats_VAR=float(np.mean([(se['HYB-G'].iloc[s:s + W].sum() < se['VAR'].iloc[s:s + W].sum()) for s in range(len(g))])),
                  share_HYBG_beats_both=float(np.mean([(se['HYB-G'].iloc[s:s + W].sum() < min(se['VAR'].iloc[s:s + W].sum(), se['ARIMA'].iloc[s:s + W].sum())) for s in range(len(g))])),
                  r2_HYBG_p05=float(np.percentile(g, 5)) * 100, r2_HYBG_p50=float(np.median(g)) * 100, r2_HYBG_p95=float(np.percentile(g, 95)) * 100,
                  r2_HYBG_last=float(g[-1]) * 100, r2_HYBG_last_pctile=float((g < g[-1]).mean()) * 100,
                  share_HYBG_pos=float((g > 0).mean()))
axs[0].legend(ncol=5, loc='upper center', bbox_to_anchor=(0.5, 1.25), fontsize=8)
axs[-1].xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10])); axs[-1].xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
fig.savefig(f'{FIG}/Figure_4.pdf', bbox_inches='tight'); fig.savefig(f'{FIG}/Figure_4.png', dpi=300, bbox_inches='tight')
json.dump(res, open(f'{D}/windows.json', 'w'), indent=1)
print(json.dumps(res, indent=1))
