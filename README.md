# Replication package

Reproduces every table and figure in "Closely linked, yet unpredictable: the dynamics of Layer 1 and Layer 2 tokens and the limitations of hybrid forecasting using deep learning in the Ethereum ecosystem".

## Data

`data/Price_ETH_MATIC_OP.xlsx`: daily USD closing prices of ETH, MATIC/POL and OP from CoinGecko, 30 June 2022 – 30 June 2025.

## Requirements

Python 3.11 or later with numpy, pandas, scipy, statsmodels (0.15), arch (9.0), pmdarima (2.1), torch (2.x), matplotlib and openpyxl.

## Run order

Run from the folder that contains `data/`, `scripts/` and an empty `out/` folder:

```
python scripts/s1_baseline.py data/Price_ETH_MATIC_OP.xlsx out        # Tables 1–3, DCC series, returns.csv
python scripts/s3_connectedness.py out/returns.csv out                 # Table 4, rolling connectedness
python scripts/s7_dcc_se.py out/returns.csv                            # standard errors for Table 3
mkdir -p out/oos365 out/oos730
python scripts/s2_forecast.py out/returns.csv out/oos365 365           # main forecasting experiment (~10 min on 2 CPU cores)
python scripts/s2_forecast.py out/returns.csv out/oos730 730           # two-year robustness (~10 min)
python scripts/s4_evaluate.py out/oos365                               # Tables 5 and 7
python scripts/s4_evaluate.py out/oos730
python scripts/s6_windows.py out/oos365 figs                           # Table 6 Panel C, Figure 4
python scripts/s5_figures.py out figs                                  # Figures 1–3
python scripts/s8_tables.py                                            # writes out/tables.md
```

Run `s2_forecast.py` jobs one at a time: running them in parallel oversubscribes CPU threads and slows them sharply. Network training uses fixed seeds (11, 22, 33), but PyTorch results can differ slightly across hardware and library versions; differences in the third decimal of R²(OS) do not affect any conclusion.
