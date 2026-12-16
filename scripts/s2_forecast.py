"""Rolling-origin one-step-ahead forecasting experiment.

Out-of-sample: last OOS days. Parameters re-estimated every BLOCK days on an expanding window;
within a block, forecasts are one-step-ahead using all information up to t-1 with fixed parameters.
Models: ZERO, HM, ARIMA (auto, AIC), ARX (ARIMA + lagged Granger-selected returns), VAR (trivariate),
HYB-U (ARIMA + attention-LSTM on residual features), HYB-G (+ Granger-selected lagged returns),
HYB-A (+ all other lagged returns).
"""
import sys, json, warnings, time
import numpy as np, pandas as pd
import pmdarima as pm
import torch, torch.nn as nn
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.api import VAR
warnings.filterwarnings('ignore')
torch.set_num_threads(2)

RET = sys.argv[1]; OUT = sys.argv[2]
OOS = int(sys.argv[3]) if len(sys.argv) > 3 else 365
BLOCK = 30; L = 10; H = 32; SEEDS = [11, 22, 33]; ALPHA_G = 0.05
r = pd.read_csv(RET, index_col=0, parse_dates=True)[['ETH', 'MATIC', 'OP']]
n = len(r); T0 = n - OOS
names = list(r.columns)
log = open(f'{OUT}/forecast_log.txt', 'w')

def granger_select(train, target):
    """Bivariate VAR(1) Wald F-tests: which other series Granger-cause target at 5%."""
    sel = []
    for c in names:
        if c == target: continue
        f = VAR(train[[target, c]]).fit(1)
        if f.test_causality(target, [c], kind='f').pvalue < ALPHA_G: sel.append(c)
    return sel

class AttnLSTM(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.lstm = nn.LSTM(k, H, batch_first=True)
        self.score = nn.Linear(H, 1)
        self.drop = nn.Dropout(0.2)
        self.out = nn.Linear(H, 1)
    def forward(self, x):
        h, _ = self.lstm(x)                       # (B, L, H)
        a = torch.softmax(self.score(torch.tanh(h)), dim=1)  # (B, L, 1)
        c = (a * h).sum(1)
        return self.out(self.drop(c)).squeeze(-1)

def make_seq(F, y, idx):
    """Sequences of features F[t-L:t] to predict y[t] for t in idx."""
    X = np.stack([F[t - L:t] for t in idx]); return X, y[idx]

def train_predict(F, y, train_end, pred_idx):
    """F: (n,k) features aligned so that F[t] uses info at t; target y[t]. Train on t< train_end."""
    valid = np.where(~np.isnan(F).any(1) & ~np.isnan(y))[0]
    tr_idx = np.array([t for t in range(L, train_end) if all(~np.isnan(F[t - L:t]).any(1)) and not np.isnan(y[t])])
    mu, sd = np.nanmean(F[:train_end], 0), np.nanstd(F[:train_end], 0)
    ymu, ysd = np.nanmean(y[:train_end]), np.nanstd(y[:train_end])
    Fs = (F - mu) / sd; ys = (y - ymu) / ysd
    X, Y = make_seq(Fs, ys, tr_idx)
    nv = int(0.2 * len(X)); Xt, Yt, Xv, Yv = X[:-nv], Y[:-nv], X[-nv:], Y[-nv:]
    Xt, Yt, Xv, Yv = map(lambda a: torch.tensor(a, dtype=torch.float32), (Xt, Yt, Xv, Yv))
    Xp = torch.tensor(np.stack([Fs[t - L:t] for t in pred_idx]), dtype=torch.float32)
    preds = []
    for s in SEEDS:
        torch.manual_seed(s); np.random.seed(s)
        m = AttnLSTM(F.shape[1]); opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-5)
        best, bst, wait = np.inf, None, 0
        for ep in range(150):
            m.train(); perm = torch.randperm(len(Xt))
            for i in range(0, len(Xt), 64):
                b = perm[i:i + 64]; opt.zero_grad()
                loss = ((m(Xt[b]) - Yt[b]) ** 2).mean(); loss.backward(); opt.step()
            m.eval()
            with torch.no_grad(): vl = ((m(Xv) - Yv) ** 2).mean().item()
            if vl < best - 1e-6: best, bst, wait = vl, {k: v.clone() for k, v in m.state_dict().items()}, 0
            else:
                wait += 1
                if wait >= 15: break
        m.load_state_dict(bst); m.eval()
        with torch.no_grad(): preds.append(m(Xp).numpy() * ysd + ymu)
    return np.mean(preds, 0)

fc = {c: {k: np.full(n, np.nan) for k in ['ZERO', 'HM', 'ARIMA', 'ARX', 'VAR', 'HYB-U', 'HYB-G', 'HYB-A']} for c in names}
meta = {c: [] for c in names}
t_start = time.time()
blocks = list(range(T0, n, BLOCK))
for bi, s in enumerate(blocks):
    e = min(s + BLOCK, n); idx = np.arange(s, e)
    train = r.iloc[:s]
    # VAR trivariate, lag by AIC (max 5)
    vsel = VAR(train).select_order(5).selected_orders['aic']; p = max(1, int(vsel))
    vf = VAR(train).fit(p)
    for t in idx:
        lagv = r.values[t - p:t]
        fcv = vf.forecast(lagv, 1)[0]
        for j, c in enumerate(names): fc[c]['VAR'][t] = fcv[j]
    for c in names:
        y = r[c].values
        for t in idx:
            fc[c]['ZERO'][t] = 0.0; fc[c]['HM'][t] = y[:t].mean()
        am = pm.auto_arima(train[c], d=0, start_p=0, start_q=0, max_p=3, max_q=3, seasonal=False,
                           information_criterion='aic', stepwise=True, suppress_warnings=True, error_action='ignore',
                           with_intercept=True)
        order = am.order
        res = ARIMA(train[c].values, order=order, trend='c').fit()
        full = res.apply(y[:e])                               # fixed params, filter through block
        pred_in = full.predict(start=0, end=e - 1)            # one-step-ahead predictions
        fc[c]['ARIMA'][idx] = pred_in[idx]
        resid = y[:e] - pred_in                               # residuals (in-sample + OOS with fixed params)
        # Granger selection inside training window
        gsel = granger_select(train, c)
        others = [o for o in names if o != c]
        # ARX: ARIMA with lagged Granger-selected returns as exog (fallback ARIMA if none)
        if gsel:
            ex = r[gsel].shift(1).values[:e].copy()
            ex[0] = 0.0
            rx = ARIMA(y[:s], exog=ex[:s], order=order, trend='c').fit()
            fx = rx.apply(y[:e], exog=ex).predict(start=0, end=e - 1)
            fc[c]['ARX'][idx] = fx[idx]
        else:
            fc[c]['ARX'][idx] = pred_in[idx]
        # Hybrid features: F[t] = info available at time t (resid_t, vol7_t, other returns_t); target resid[t]
        vol7 = pd.Series(resid).rolling(7).std().values
        base = np.column_stack([resid, vol7])
        tgt = resid.copy()
        variants = {'HYB-U': base,
                    'HYB-G': np.column_stack([base] + [r[o].values[:e] for o in gsel]) if gsel else base,
                    'HYB-A': np.column_stack([base] + [r[o].values[:e] for o in others])}
        # skip first 20 obs (burn-in for ARIMA residuals)
        for k, F in variants.items():
            F = F.copy(); F[:20] = np.nan
            if k == 'HYB-G' and not gsel:
                fc[c][k][idx] = fc[c]['HYB-U'][idx]; continue
            rp = train_predict(F, tgt, s, idx)
            fc[c][k][idx] = pred_in[idx] + rp
        meta[c].append(dict(block=bi, start=str(r.index[s].date()), order=list(order), granger=gsel, var_p=p))
    print(f'block {bi + 1}/{len(blocks)} done {time.time() - t_start:.0f}s', meta['ETH'][-1], meta['MATIC'][-1]['granger'], meta['OP'][-1]['granger'], file=log, flush=True)

rows = []
for c in names:
    df = pd.DataFrame({k: v[T0:] for k, v in fc[c].items()}, index=r.index[T0:]); df['actual'] = r[c].values[T0:]
    df.to_csv(f'{OUT}/fc_{c}.csv')
json.dump(meta, open(f'{OUT}/fc_meta.json', 'w'), indent=1)
print('done', time.time() - t_start, file=log, flush=True)
