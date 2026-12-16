"""Figures for the IREF manuscript. Vector PDF (submission) + 300 dpi PNG (embedding)."""
import sys, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

OUT = sys.argv[1]; FIG = sys.argv[2]; os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6,
                     'ytick.major.width': 0.6, 'legend.frameon': False, 'pdf.fonttype': 42})
C = {'ETH': '#2F4B7C', 'MATIC': '#D45087', 'OP': '#F28E2B', 'grey': '#8C8C8C'}
r = pd.read_csv(f'{OUT}/returns.csv', index_col=0, parse_dates=True)
vol = r['ETH'].rolling(30).std(); stress = vol > vol.quantile(0.9)

def shade(ax, s=stress):
    on = False
    for d, v in s.items():
        if v and not on: start = d; on = True
        if not v and on: ax.axvspan(start, d, color='#BBBBBB', alpha=0.35, lw=0); on = False
    if on: ax.axvspan(start, s.index[-1], color='#BBBBBB', alpha=0.35, lw=0)

def save(fig, name):
    fig.savefig(f'{FIG}/{name}.pdf', bbox_inches='tight'); fig.savefig(f'{FIG}/{name}.png', dpi=300, bbox_inches='tight'); plt.close(fig)

def datefmt(ax):
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7])); ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))

# Figure 1: returns (three stacked panels sharing axes -> one comparison figure)
fig, axs = plt.subplots(3, 1, figsize=(7.2, 5.4), sharex=True, sharey=True)
for ax, c in zip(axs, ['ETH', 'MATIC', 'OP']):
    ax.plot(r.index, r[c], color=C[c], lw=0.6); ax.set_ylabel(c); ax.axhline(0, color='k', lw=0.4)
    ax.axvline(pd.Timestamp('2024-09-04'), color=C['grey'], lw=0.8, ls='--')
    ax.axvline(pd.Timestamp('2024-07-01'), color='k', lw=0.8, ls=':')
datefmt(axs[-1]); axs[0].set_ylim(-0.35, 0.35)
axs[0].text(pd.Timestamp('2024-09-10'), 0.27, 'MATIC→POL migration', fontsize=7, color=C['grey'])
axs[0].text(pd.Timestamp('2024-03-01'), -0.32, 'OOS start', fontsize=7)
save(fig, 'Figure_1')

# Figure 2: DCC correlations
dcc = pd.read_csv(f'{OUT}/dcc_series.csv', index_col=0, parse_dates=True)
fig, ax = plt.subplots(figsize=(7.2, 3.0)); shade(ax)
ax.plot(dcc.index, dcc['ETH-MATIC'], color=C['MATIC'], lw=0.9, label='ETH–MATIC')
ax.plot(dcc.index, dcc['ETH-OP'], color=C['OP'], lw=0.9, label='ETH–OP')
ax.set_ylabel('Conditional correlation'); ax.legend(loc='lower right', ncol=2); datefmt(ax); ax.set_ylim(0.4, 0.9)
save(fig, 'Figure_2')

# Figure 3: rolling connectedness (total) and ETH net
roll = pd.read_csv(f'{OUT}/rolling_connectedness.csv', index_col=0, parse_dates=True)
fig, ax = plt.subplots(figsize=(7.2, 3.0)); shade(ax, stress.reindex(roll.index))
ax.plot(roll.index, roll['total'], color=C['ETH'], lw=1.0, label='Total connectedness, returns (%)')
ax.plot(roll.index, roll['total_abs'], color=C['grey'], lw=1.0, ls='--', label='Total connectedness, absolute returns (%)')
ax.set_ylabel('Total connectedness (%)'); datefmt(ax); ax.set_ylim(20, 65)
ax2 = ax.twinx(); ax2.spines['right'].set_visible(True)
ax2.plot(roll.index, roll['net_ETH'], color=C['MATIC'], lw=0.9, label='ETH net directional, returns (pp, right axis)')
ax2.axhline(0, color=C['MATIC'], lw=0.4, ls=':'); ax2.set_ylabel('ETH net (pp)'); ax2.set_ylim(-4, 8)
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=7)
save(fig, 'Figure_3')
print('ok')
