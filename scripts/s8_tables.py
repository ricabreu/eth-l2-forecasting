"""Emit pipe tables (markdown) for the manuscript from result JSONs."""
import json, sys
O = 'out'
b = json.load(open(f'{O}/baseline.json')); cn = json.load(open(f'{O}/connectedness.json'))
se = json.load(open(f'{O}/dcc_se.json'))
e1 = json.load(open(f'{O}/oos365/evaluation.json')); e2 = json.load(open(f'{O}/oos730/evaluation.json'))
w = json.load(open(f'{O}/oos365/windows.json'))
T = []
def star(p): return '\\*\\*\\*' if p < 0.01 else '\\*\\*' if p < 0.05 else '\\*' if p < 0.10 else ''
names = ['ETH', 'MATIC', 'OP']

# Table 1 descriptives
d = b['desc']; a = b['adf']
t = ['| | ETH | MATIC | OP |', '|:------------------------------|---------------:|---------------:|---------------:|']
for lab, k, f in [('Mean', 'mean', '{:.4f}'), ('Std. dev.', 'std', '{:.4f}'), ('Minimum', 'min', '{:.4f}'), ('Median', '50%', '{:.4f}'),
                  ('Maximum', 'max', '{:.4f}'), ('Skewness', 'skew', '{:.2f}'), ('Excess kurtosis', 'kurt_excess', '{:.2f}'), ('Jarque–Bera', 'JB', '{:.1f}\\*\\*\\*')]:
    t.append(f'| {lab} | ' + ' | '.join(f.format(d[k][c]).replace('-', '−') for c in names) + ' |')
t.append('| ADF, log returns | ' + ' | '.join(f'{a[c+"_ret"][0]:.2f}\\*\\*\\*'.replace('-', '−') for c in names) + ' |')
t.append('| ADF, log prices | ' + ' | '.join(f'{a[c+"_lp"][0]:.2f}'.replace('-', '−') + f' ({a[c+"_lp"][1]:.2f})' for c in names) + ' |')
cr = b['corr']
t.append(f'| Correlation with ETH | 1 | {cr["ETH"]["MATIC"]:.3f} | {cr["ETH"]["OP"]:.3f} |')
T.append(('T1', t))

# Table 2: Johansen + Granger full and subsamples
t = ['| | ETH–MATIC | ETH–OP |', '|:--------------------------------------------------|-------------------------:|-------------------------:|']
j = b['johansen']
t.append('| *Panel A: Johansen trace test, log prices (5% c.v. 15.49 / 3.84)* | | |')
t.append(f'| r = 0 | {j["ETH-MATIC"]["trace"][0]:.2f} | {j["ETH-OP"]["trace"][0]:.2f} |')
t.append(f'| r ≤ 1 | {j["ETH-MATIC"]["trace"][1]:.2f} | {j["ETH-OP"]["trace"][1]:.2f} |')
t.append('| *Panel B: Granger causality, bivariate VAR(1), F-statistic (p-value)* | | |')
v = b['var']; ss = cn['subsample']
for lab, key, kl2 in [('Full sample (n = 1095)', None, None), (f'Pre-migration, to 3 Sep 2024 (n = {ss["pre"]["n"]})', 'pre', None), (f'Post-migration, from 4 Sep 2024 (n = {ss["post"]["n"]})', 'post', None)]:
    t.append(f'| {lab} | | |')
    for dirn in ['ETH → L2', 'L2 → ETH']:
        cells = []
        for l2 in ['MATIC', 'OP']:
            if key is None:
                F, p = v[f'ETH-{l2}']['granger_ETH_to_L2'] if dirn == 'ETH → L2' else v[f'ETH-{l2}']['granger_L2_to_ETH']
            else:
                F, p = ss[key][f'G_ETH_to_{l2}'] if dirn == 'ETH → L2' else ss[key][f'G_{l2}_to_ETH']
            cells.append(f'{F:.2f}{star(p)} ({p:.3f})')
        t.append(f'|  {dirn} | ' + ' | '.join(cells) + ' |')
T.append(('T2', t))

# Table 3 GARCH / DCC
t = ['| | ETH–MATIC system | ETH–OP system |', '|:----------------------------------------|------------------------------:|------------------------------:|']
for c, lab in [('ETH', 'ETH'), ('L2', 'L2 token')]:
    for prm, pl in [('alpha[1]', 'α'), ('beta[1]', 'β')]:
        cells = []
        for l2 in ['MATIC', 'OP']:
            g = se[f'{l2}_garch_{"ETH" if c == "ETH" else l2}']
            cells.append(f'{g["params"][prm]:.3f} ({g["se"][prm]:.3f})')
        t.append(f'| {lab}: GARCH {pl} | ' + ' | '.join(cells) + ' |')
for prm, pl in [('a', 'DCC a'), ('b', 'DCC b')]:
    t.append(f'| {pl} | ' + ' | '.join(f'{se[l2][prm]:.3f} ({se[l2]["se_"+prm]:.3f})' for l2 in ['MATIC', 'OP']) + ' |')
g = b['garch']
t.append('| DCC persistence a + b | ' + ' | '.join(f'{g["ETH-"+l2]["dcc_sum"]:.3f}' for l2 in ['MATIC', 'OP']) + ' |')
t.append('| Mean conditional correlation | ' + ' | '.join(f'{g["ETH-"+l2]["rho_mean"]:.3f}' for l2 in ['MATIC', 'OP']) + ' |')
t.append('| 5th–95th percentile | ' + ' | '.join(f'{g["ETH-"+l2]["rho_p05"]:.2f}–{g["ETH-"+l2]["rho_p95"]:.2f}' for l2 in ['MATIC', 'OP']) + ' |')
al = [v['ETH-MATIC']['archlm']['ETH'][0], v['ETH-MATIC']['archlm']['MATIC'][0], v['ETH-OP']['archlm']['OP'][0]]
t.append(f'| ARCH-LM(10), VAR residuals | ETH {al[0]:.1f}\\*\\*\\*; MATIC {al[1]:.1f}\\*\\*\\* | OP {al[2]:.1f}\\*\\*\\* |')
T.append(('T3', t))

# Table 4 connectedness
def ctab(s, title):
    rows = [f'| *{title}* | | | | |']
    for i, c in enumerate(names):
        rows.append(f'| {c} | ' + ' | '.join(f'{x:.1f}' for x in s['table'][i]) + f' | {s["frm"][c]:.1f} |')
    rows.append('| TO others | ' + ' | '.join(f'{s["to"][c]:.1f}' for c in names) + f' | Total: {s["total"]:.1f} |')
    rows.append('| NET | ' + ' | '.join(f'{s["net"][c]:+.2f}'.replace('-', '−') for c in names) + ' | |')
    return rows
t = ['| | ETH | MATIC | OP | FROM others |', '|:----------------------------------------|---------------:|---------------:|---------------:|---------------:|']
t += ctab(cn['static_returns'], 'Panel A: Return connectedness (%)')
t += ctab(cn['static_absret'], 'Panel B: Absolute-return (volatility) connectedness (%)')
pre, post = ss['pre']['connect'], ss['post']['connect']
t.append('| *Panel C: Subsamples, returns* | Total | NET ETH | NET MATIC | NET OP |')
for lab, s in [('Pre-migration', pre), ('Post-migration', post)]:
    t.append(f'| {lab} | {s["total"]:.1f} | ' + ' | '.join(f'{s["net"][c]:+.2f}'.replace('-', '−') for c in names) + ' |')
T.append(('T4', t))

# Table 5 forecast accuracy, full OOS year (panels by token)
M = ['ARIMA', 'ARX', 'VAR', 'HYB-U', 'HYB-G', 'HYB-A', 'COMB']
t = ['| Model | RMSE | R²~OS~ (%) | DM vs HM | CW vs HM |', '|:------------------------------|---------------:|---------------:|---------------:|---------------:|']
for pi, c in zip('ABC', names):
    t.append(f'| *Panel {pi}: {c}* | | | | |')
    t.append(f'| HM | {e1[c]["full"]["acc"]["HM"]["RMSE"]:.5f} | – | – | – |')
    for m in M:
        x = e1[c]['full']['acc'][m]; dm, dp = x['DM_vs_HM']; cw, cp = x['CW_vs_HM']
        t.append(f'| {m} | {x["RMSE"]:.5f} | ' + f'{100*x["R2OS"]:.2f} | {dm:.2f}{star(dp)} | {cw:.2f}{star(cp) if cw > 0 else ""}'.replace('-', '−') + ' |')
    z = 100*e1[c]['full']['acc']['ZERO']['R2OS']; z = 0.0 if abs(z) < 0.005 else z
    t.append(f'| ZERO | {e1[c]["full"]["acc"]["ZERO"]["RMSE"]:.5f} | ' + f'{z:.2f}'.replace('-', '−') + ' | – | – |')
T.append(('T5', t))

# Table 6 window sensitivity
t = ['| | ETH | MATIC | OP |', '|:--------------------------------------------------|----------------:|----------------:|----------------:|']
t.append('| *Panel A: R²~OS~ of HYB-G (%) by evaluation window* | | | |')
for lab, k, src in [('Final 30 days (1–30 Jun 2025)', 'last30', e1), ('First half (Jul–Dec 2024)', 'h1', e1), ('Second half (Jan–Jun 2025)', 'h2', e1), ('Full year (Jul 2024–Jun 2025)', 'full', e1), ('Two years (Jul 2023–Jun 2025)', 'full', e2)]:
    t.append(f'| {lab} | ' + ' | '.join(f'{100*src[c][k]["acc"]["HYB-G"]["R2OS"]:.2f}'.replace('-', '−') for c in names) + ' |')
t.append('| *Panel B: R²~OS~ of COMB (%)* | | | |')
for lab, k, src in [('Final 30 days', 'last30', e1), ('First half', 'h1', e1), ('Second half', 'h2', e1), ('Full year', 'full', e1), ('Two years', 'full', e2)]:
    cells = []
    for c in names:
        x = src[c][k]['acc']['COMB']; cp = x['CW_vs_HM'][1]
        cells.append(f'{100*x["R2OS"]:.2f}{star(cp) if x["CW_vs_HM"][0] > 0 else ""}'.replace('-', '−'))
    t.append(f'| {lab} | ' + ' | '.join(cells) + ' |')
t.append('| *Panel C: All 336 rolling 30-day windows in the OOS year* | | | |')
for lab, k in [('HYB-G R²~OS~, 5th percentile (%)', 'r2_HYBG_p05'), ('HYB-G R²~OS~, median (%)', 'r2_HYBG_p50'), ('HYB-G R²~OS~, 95th percentile (%)', 'r2_HYBG_p95')]:
    t.append(f'| {lab} | ' + ' | '.join(f'{w[c][k]:.2f}'.replace('-', '−') for c in names) + ' |')
t.append('| Percentile rank of final window | ' + ' | '.join(f'{w[c]["r2_HYBG_last_pctile"]:.0f}' for c in names) + ' |')
t.append('| Share of windows: HYB-G beats ARIMA and VAR | ' + ' | '.join(f'{100*w[c]["share_HYBG_beats_both"]:.0f}%' for c in names) + ' |')
T.append(('T6', t))

# Table 7 directional and trading
t = ['| Model | ETH hit | SR | MATIC hit | SR | OP hit | SR |', '|:--------------------|-------------:|-------------:|-------------:|-------------:|-------------:|-------------:|']
for m in ['HM', 'ARIMA', 'ARX', 'VAR', 'HYB-U', 'HYB-G', 'HYB-A', 'COMB']:
    cells = []
    for c in names:
        x = e1[c]['full']['acc'][m]; P, s, p = x['PT']
        cells += [f'{100*P:.1f}{star(p) if p == p else ""}', f'{x["trade"]["sharpe"]:.2f}'.replace('-', '−')]
    t.append(f'| {m} | ' + ' | '.join(cells) + ' |')
t.append('| Buy-and-hold | – | ' + ' | – | '.join(f'{e1[c]["full"]["acc"]["BH"]["sharpe"]:.2f}'.replace('-', '−') for c in names) + ' |')
T.append(('T7', t))

with open(f'{O}/tables.md', 'w') as f:
    for k, rows in T:
        f.write(f'<!--{k}-->\n' + '\n'.join(rows) + '\n\n')
print(open(f'{O}/tables.md').read())
