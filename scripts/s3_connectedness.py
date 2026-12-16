"""Diebold-Yilmaz (2012) generalized-FEVD connectedness (static + rolling) and
pre/post MATIC->POL migration subsample robustness."""
import sys, json, warnings
import numpy as np, pandas as pd
from statsmodels.tsa.api import VAR
from arch import arch_model
warnings.filterwarnings('ignore')
RET = sys.argv[1]; OUT = sys.argv[2]
r = pd.read_csv(RET, index_col=0, parse_dates=True)[['ETH', 'MATIC', 'OP']]
names = list(r.columns); N = 3; Hh = 10; W = 200

def gfevd_table(data, p=1, H=Hh):
    f = VAR(data).fit(p)
    S = f.sigma_u.values; A = f.ma_rep(H - 1)  # (H, N, N)
    num = np.zeros((N, N)); den = np.zeros(N)
    for h in range(H):
        AS = A[h] @ S
        num += AS ** 2 / np.diag(S)[None, :]
        den += np.diag(A[h] @ S @ A[h].T)
    th = num / den[:, None]
    th = th / th.sum(1, keepdims=True)   # row i: share of i's FEV due to shocks in j
    return th

def summarise(th):
    off = th.copy(); np.fill_diagonal(off, 0)
    frm = off.sum(1) * 100; to = off.sum(0) * 100
    return dict(table=(th * 100).round(2).tolist(), total=off.sum() / N * 100,
                to=dict(zip(names, to.round(2))), frm=dict(zip(names, frm.round(2))),
                net=dict(zip(names, (to - frm).round(2))),
                pair_net={f'{names[i]}->{names[j]}': round(100 * (th[j, i] - th[i, j]), 2)
                          for i in range(N) for j in range(N) if i < j})

out = {}
absr = r.abs()
out['static_returns'] = summarise(gfevd_table(r))
out['static_absret'] = summarise(gfevd_table(absr))
# lag robustness and horizon robustness
out['robust_total'] = {f'p{p}_H{H}': summarise(gfevd_table(r, p, H))['total'] for p in [1, 2] for H in [5, 10, 20]}

roll = []
for e in range(W, len(r) + 1):
    th = gfevd_table(r.iloc[e - W:e]); s = summarise(th)
    tha = gfevd_table(absr.iloc[e - W:e]); sa = summarise(tha)
    roll.append(dict(date=r.index[e - 1], total=s['total'], total_abs=sa['total'],
                     net_ETH=s['net']['ETH'], net_MATIC=s['net']['MATIC'], net_OP=s['net']['OP'],
                     pn_ETH_MATIC=s['pair_net']['ETH->MATIC'], pn_ETH_OP=s['pair_net']['ETH->OP'],
                     net_ETH_abs=sa['net']['ETH']))
roll = pd.DataFrame(roll).set_index('date'); roll.to_csv(f'{OUT}/rolling_connectedness.csv')
out['rolling_summary'] = roll.describe().round(2).to_dict()
out['rolling_share_ETH_net_positive'] = float((roll.net_ETH > 0).mean())
out['rolling_share_ETH_net_positive_abs'] = float((roll.net_ETH_abs > 0).mean())

# Subsample robustness around the MATIC->POL migration (4 Sep 2024)
cut = '2024-09-04'
sub = {'pre': r.loc[:'2024-09-03'], 'post': r.loc[cut:]}
out['subsample'] = {}
for k, d in sub.items():
    o = dict(n=len(d), corr=d.corr().round(3).to_dict())
    for l2 in ['MATIC', 'OP']:
        f = VAR(d[['ETH', l2]]).fit(1)
        o[f'G_ETH_to_{l2}'] = [round(f.test_causality(l2, ['ETH'], kind='f').test_statistic, 3), round(f.test_causality(l2, ['ETH'], kind='f').pvalue, 4)]
        o[f'G_{l2}_to_ETH'] = [round(f.test_causality('ETH', [l2], kind='f').test_statistic, 3), round(f.test_causality('ETH', [l2], kind='f').pvalue, 4)]
    o['connect'] = summarise(gfevd_table(d))
    out['subsample'][k] = o

json.dump(out, open(f'{OUT}/connectedness.json', 'w'), indent=1, default=float)
print(json.dumps({k: v for k, v in out.items() if k != 'rolling_summary'}, indent=1, default=float))
print(roll.describe().round(2))
