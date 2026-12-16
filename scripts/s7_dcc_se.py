"""Numerical-Hessian standard errors for second-stage DCC(1,1) parameters (conditional on first stage)."""
import sys, json, numpy as np, pandas as pd, warnings
from scipy import optimize
from statsmodels.tsa.api import VAR
from arch import arch_model
warnings.filterwarnings('ignore')
r = pd.read_csv(sys.argv[1], index_col=0, parse_dates=True)
out = {}
for l2 in ['MATIC', 'OP']:
    f = VAR(r[['ETH', l2]]).fit(1); resid = f.resid * 100
    z = np.column_stack([arch_model(resid[c], mean='Zero', vol='GARCH', p=1, q=1).fit(disp='off').std_resid.values for c in resid])
    T = len(z); Qbar = np.cov(z.T, bias=True)
    def nll(p):
        a, b = p
        if a < 0 or b < 0 or a + b >= 0.999: return 1e10
        Q = Qbar.copy(); ll = 0.0
        for t in range(T):
            if t > 0:
                e = z[t - 1][:, None]; Q = (1 - a - b) * Qbar + a * (e @ e.T) + b * Q
            dq = np.sqrt(np.diag(Q)); R = Q / np.outer(dq, dq)
            ll += np.log(np.linalg.det(R)) + z[t] @ np.linalg.solve(R, z[t]) - z[t] @ z[t]
        return 0.5 * ll
    o = optimize.minimize(nll, [0.05, 0.9], method='Nelder-Mead', options=dict(xatol=1e-7, fatol=1e-7))
    x = o.x; h = 1e-4; H = np.zeros((2, 2))
    for i in range(2):
        for j in range(2):
            ei = np.eye(2)[i] * h; ej = np.eye(2)[j] * h
            H[i, j] = (nll(x + ei + ej) - nll(x + ei - ej) - nll(x - ei + ej) + nll(x - ei - ej)) / (4 * h * h)
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    out[l2] = dict(a=x[0], b=x[1], se_a=se[0], se_b=se[1])
    # GARCH params with SEs
    for c in resid:
        g = arch_model(resid[c], mean='Zero', vol='GARCH', p=1, q=1).fit(disp='off')
        out[f'{l2}_garch_{c}'] = dict(params=g.params.round(4).to_dict(), se=g.std_err.round(4).to_dict())
print(json.dumps(out, indent=1, default=float))
json.dump(out, open('out/dcc_se.json', 'w'), indent=1, default=float)
