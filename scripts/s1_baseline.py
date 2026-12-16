"""Baseline reproduction: descriptives, ADF, Johansen, VAR(1), Granger, FEVD, GARCH, DCC."""
import sys, json
import numpy as np, pandas as pd
from scipy import optimize, stats
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.vector_ar.vecm import coint_johansen
from statsmodels.tsa.api import VAR
from statsmodels.stats.diagnostic import het_arch
from arch import arch_model

DATA = sys.argv[1]; OUT = sys.argv[2]
d = pd.read_excel(DATA).set_index('Date')
d = d.rename(columns={'ETH_price': 'ETH', 'Matic_price': 'MATIC', 'OP_price': 'OP'})[['ETH', 'MATIC', 'OP']]
lp = np.log(d)
r = lp.diff().dropna()
res = {}

# Descriptives
desc = r.describe(percentiles=[.25, .5, .75]).T
desc['skew'] = r.skew(); desc['kurt_excess'] = r.kurt()
desc['JB'] = [stats.jarque_bera(r[c]).statistic for c in r]
res['desc'] = desc.round(4).to_dict()
res['corr'] = r.corr().round(3).to_dict()

# ADF
res['adf'] = {f'{c}_ret': adfuller(r[c], autolag='AIC')[:2] for c in r}
res['adf'].update({f'{c}_lp': adfuller(lp[c], autolag='AIC')[:2] for c in lp})

# Johansen bivariate on log prices (det_order=0, k_ar_diff=1)
res['johansen'] = {}
for l2 in ['MATIC', 'OP']:
    j = coint_johansen(lp[['ETH', l2]].values, det_order=0, k_ar_diff=1)
    res['johansen'][f'ETH-{l2}'] = dict(trace=j.lr1.tolist(), cv95=j.cvt[:, 1].tolist(),
                                       maxeig=j.lr2.tolist(), cvm95=j.cvm[:, 1].tolist())

# VAR(1) bivariate
res['var'] = {}
for l2 in ['MATIC', 'OP']:
    m = VAR(r[['ETH', l2]])
    sel = m.select_order(maxlags=10)
    f = m.fit(1)
    g1 = f.test_causality(l2, ['ETH'], kind='f')
    g2 = f.test_causality('ETH', [l2], kind='f')
    fe = f.fevd(15).decomp  # (neqs, steps, neqs)
    res['var'][f'ETH-{l2}'] = dict(
        aic_bic=dict(aic=sel.selected_orders['aic'], bic=sel.selected_orders['bic'], hqic=sel.selected_orders['hqic']),
        A1=f.coefs[0].round(3).tolist(), pvals=f.pvalues.round(4).values.tolist(),
        granger_ETH_to_L2=[g1.test_statistic, g1.pvalue], granger_L2_to_ETH=[g2.test_statistic, g2.pvalue],
        fevd_L2_from_ETH_h15=float(fe[1, -1, 0]), fevd_ETH_from_L2_h15=float(fe[0, -1, 1]))
    resid = f.resid
    # ARCH-LM
    res['var'][f'ETH-{l2}']['archlm'] = {c: het_arch(resid[c], nlags=10)[:2] for c in resid}

# DCC(1,1) two-step on VAR(1) residuals with GARCH(1,1) margins (zero mean, normal)
def dcc_fit(z):
    T = len(z); Qbar = np.cov(z.T, bias=True)
    def nll(p):
        a, b = p
        if a < 0 or b < 0 or a + b >= 0.999: return 1e10
        Q = Qbar.copy(); ll = 0.0
        for t in range(T):
            if t > 0:
                e = z[t - 1][:, None]
                Q = (1 - a - b) * Qbar + a * (e @ e.T) + b * Q
            dq = np.sqrt(np.diag(Q)); R = Q / np.outer(dq, dq)
            ll += np.log(np.linalg.det(R)) + z[t] @ np.linalg.solve(R, z[t]) - z[t] @ z[t]
        return 0.5 * ll
    o = optimize.minimize(nll, [0.05, 0.9], method='Nelder-Mead', options=dict(xatol=1e-6, fatol=1e-6))
    a, b = o.x
    Q = Qbar.copy(); rho = []
    for t in range(T):
        if t > 0:
            e = z[t - 1][:, None]; Q = (1 - a - b) * Qbar + a * (e @ e.T) + b * Q
        dq = np.sqrt(np.diag(Q)); rho.append(Q[0, 1] / (dq[0] * dq[1]))
    return a, b, np.array(rho)

res['garch'] = {}; dcc_series = {}
for l2 in ['MATIC', 'OP']:
    f = VAR(r[['ETH', l2]]).fit(1); resid = f.resid * 100
    zs = []; pers = {}
    for c in resid:
        g = arch_model(resid[c], mean='Zero', vol='GARCH', p=1, q=1, dist='normal').fit(disp='off')
        pers[c] = dict(omega=g.params['omega'], alpha=g.params['alpha[1]'], beta=g.params['beta[1]'],
                       persistence=g.params['alpha[1]'] + g.params['beta[1]'])
        zs.append(g.std_resid.values)
    z = np.column_stack(zs)
    a, b, rho = dcc_fit(z)
    res['garch'][f'ETH-{l2}'] = dict(margins=pers, dcc_a=a, dcc_b=b, dcc_sum=a + b,
                                    rho_min=rho.min(), rho_max=rho.max(), rho_mean=rho.mean(),
                                    rho_p05=np.percentile(rho, 5), rho_p95=np.percentile(rho, 95))
    dcc_series[f'ETH-{l2}'] = pd.Series(rho, index=resid.index)

pd.DataFrame(dcc_series).to_csv(f'{OUT}/dcc_series.csv')
r.to_csv(f'{OUT}/returns.csv')
json.dump(res, open(f'{OUT}/baseline.json', 'w'), indent=1, default=float)
print(json.dumps(res, indent=1, default=lambda x: round(float(x), 4)))
