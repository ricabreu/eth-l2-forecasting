"""Graphical abstract for RIBAF (>=1328 px wide, readable at 13 cm)."""
import json, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
OUT = sys.argv[1]
e = json.load(open('out/oos365/evaluation.json')); cn = json.load(open('out/connectedness.json'))
full = [100 * e[c]['full']['acc']['HYB-G']['R2OS'] for c in ['ETH', 'MATIC', 'OP']]
last = [100 * e[c]['last30']['acc']['HYB-G']['R2OS'] for c in ['ETH', 'MATIC', 'OP']]
tot = cn['static_returns']['total']; neteth = cn['static_returns']['net']['ETH']
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9})
C = {'ETH': '#2F4B7C', 'MATIC': '#D45087', 'OP': '#F28E2B', 'grey': '#6E6E6E'}
fig = plt.figure(figsize=(10, 4.2))
# Panel 1: technology
ax = fig.add_axes([0.01, 0.05, 0.30, 0.82]); ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis('off')
ax.set_title('Technology: a hierarchy', fontsize=11, fontweight='bold', loc='left')
def box(x, y, w, h, txt, col):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.15', fc=col, ec='none', alpha=0.95))
    ax.text(x + w / 2, y + h / 2, txt, ha='center', va='center', color='white', fontsize=9.5, fontweight='bold')
box(0.4, 6.3, 4.0, 1.9, 'MATIC/POL\nsidechain', C['MATIC']); box(5.4, 6.3, 4.0, 1.9, 'OP\noptimistic rollup', C['OP'])
box(1.5, 1.2, 7.0, 1.9, 'ETH — Layer-1 base chain', C['ETH'])
for x in [2.4, 7.4]:
    ax.add_patch(FancyArrowPatch((x, 6.15), (x, 3.3), arrowstyle='-|>', mutation_scale=14, color=C['grey'], lw=1.4))
ax.text(5, 4.7, 'settle on / secured by', ha='center', va='center', fontsize=8.5, color=C['grey'], style='italic')
ax.text(5, 0.2, 'Daily prices, Jul 2022 – Jun 2025', ha='center', fontsize=8, color=C['grey'])
# Panel 2: prices
ax = fig.add_axes([0.34, 0.05, 0.31, 0.82]); ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis('off')
ax.set_title('Prices: integrated, not hierarchical', fontsize=11, fontweight='bold', loc='left')
items = [(f'{tot:.0f}%', 'return connectedness:\nhalf of each token\'s risk comes\nfrom the others'),
         (f'+{neteth:.1f} pp', 'ETH net spillover:\nleadership is small'),
         ('flips', 'Granger causality between ETH\nand each Layer-2 token reverses\naround MATIC→POL migration')]
for i, (big, small) in enumerate(items):
    y = 8.0 - i * 3.0
    ax.text(0.0, y, big, fontsize=16, fontweight='bold', color=C['ETH'], va='center')
    ax.text(3.9, y, small, fontsize=8, va='center', color='#222222')
# Panel 3: forecasts
ax = fig.add_axes([0.765, 0.17, 0.225, 0.62])
fig.text(0.69, 0.905, 'Forecasts: no exploitable edge', fontsize=11, fontweight='bold')
import numpy as np
x = np.arange(3); w = 0.36
ax.bar(x - w / 2, last, w, color='#BBBBBB', label='Final 30 days')
ax.bar(x + w / 2, full, w, color=C['ETH'], label='Full year (365 days)')
ax.axhline(0, color='k', lw=0.6); ax.set_xticks(x); ax.set_xticklabels(['ETH', 'MATIC', 'OP'])
ax.set_ylabel('Out-of-sample R² vs\nhistorical mean (%)', fontsize=8.5)
for s in ['top', 'right']: ax.spines[s].set_visible(False)
ax.set_ylim(-2.6, 2.0); ax.set_yticks([-2, -1, 0, 1]); ax.legend(frameon=False, fontsize=7.5, loc='upper center', ncol=2, handlelength=1.2, columnspacing=0.8)
ax.set_title('Granger-guided ARIMA–LSTM hybrid', fontsize=8.5, color=C['grey'], loc='left')
fig.text(0.69, 0.02, 'A favourable 30-day window looks like skill;\nover the full year no model beats the historical mean.', fontsize=8, color='#222222')
fig.savefig(f'{OUT}/Graphical_abstract.pdf'); fig.savefig(f'{OUT}/Graphical_abstract.png', dpi=220)
from PIL import Image; print(Image.open(f'{OUT}/Graphical_abstract.png').size)
