# Does Policy Uncertainty Move Renewable Generation?

**Dashboard:** https://mhere2001.github.io/Forecasting-Project/

Final project for ECON 5371, Time Series Analysis and Forecasting (UTEP). Author: Mechelle Hernandez.

## 1. What this project does

Renewable electricity generation in the four U.S. states that border Mexico (Texas, New Mexico, Arizona, and California) has grown a great deal since 2001. This project asks a simple question: **do policy uncertainty and state regulatory changes help explain or predict the monthly generation of renewable electricity (REC) in these four states?**

For each state, the project estimates a vector autoregression with exogenous regulatory dummies (VARX). The model links national economic policy uncertainty (EPU), oil prices (WTI), the state coincident index, and REC. The analysis uses Granger causality tests, impulse responses, variance decompositions, a cointegration check, GARCH errors, and an out-of-sample forecast comparison. The main result is mostly null: there is little evidence that uncertainty predicts renewable generation, with a weak and small exception in Arizona. The full explanation is in `paper/paper.pdf`.

## 2. Data sources

All series are monthly. The sample runs from January 2001 to April 2026. The original files are saved unmodified in `data/raw/`. A log with the date of each download is in `data/raw/_access_log.csv`. The FRED series (state coincident indexes, CPI, and industrial production) are downloaded by Step 1 and added directly to `data/clean/`; the dates of these downloads are in `output/fred_access_log.csv`.

| Series | Source | How to access |
|---|---|---|
| Renewable net generation by state and fuel (hydro, wind, solar, geothermal, biomass) | U.S. Energy Information Administration (EIA), Electric Power Monthly, API v2 | https://www.eia.gov/opendata/ (free API key) |
| Retail electricity price by state | EIA, Form EIA-861M, API v2 | https://www.eia.gov/opendata/ |
| WTI crude oil price and Henry Hub natural gas price | EIA, API v2 | https://www.eia.gov/opendata/ |
| Economic Policy Uncertainty (EPU) index | Baker, Bloom and Davis (2016) | https://www.policyuncertainty.com/media/US_Policy_Uncertainty_Data.xlsx |
| Climate Policy Uncertainty (CPU) index | Gavriilidis, Känzig, Raghavan and Stock (2026) | https://github.com/dkaenzig/Climate-Policy-Uncertainty-Index/raw/refs/heads/main/cpu_2026-05.xlsx |
| Geopolitical Risk (GPR) index | Caldara and Iacoviello (2022) | https://www.matteoiacoviello.com/gpr_files/data_gpr_export.xls |
| State coincident indexes (TXPHCI, NMPHCI, AZPHCI, CAPHCI) | Federal Reserve Bank of Philadelphia, through FRED | https://fred.stlouisfed.org/ (no key needed) |
| Consumer price index (CPIAUCSL) and industrial production (INDPRO) | U.S. BLS and Federal Reserve Board, through FRED | https://fred.stlouisfed.org/ (no key needed) |
| Regulatory events (state RPS laws and rules) | Hand-collected from state laws and commission orders, with the source of each event | `data/clean/regulatory_events.csv` |

## 3. Software requirements

The results were produced with **Python 3.14.6** (Anaconda) and the following libraries:

| Library | Version |
|---|---|
| pandas | 3.0.3 |
| numpy | 2.4.6 |
| scipy | 1.18.0 |
| statsmodels | 0.14.6 |
| arch | 8.0.0 |
| matplotlib | 3.11.0 |
| requests | 2.34.2 |
| openpyxl | 3.1.5 |
| xlrd | 2.0.2 |
| plotly | 6.7.0 |
| jupyter | 1.1.1 |
| ipykernel | 7.4.0 |
| pyyaml | 6.0.3 |
| nbformat | 5.10.4 |
| nbclient | 0.11.0 |

**Quarto** (version 1.10.18) is needed only to render the dashboard, not to run the Python scripts. It is not a Python library, so `pip` does not install it. Download and install it separately from https://quarto.org/docs/get-started/. To check the installation, run `quarto --version` in a terminal.

To install the libraries:

```
pip install pandas==3.0.3 numpy==2.4.6 scipy==1.18.0 statsmodels==0.14.6 arch==8.0.0 matplotlib==3.11.0 requests==2.34.2 openpyxl==3.1.5 xlrd==2.0.2 plotly==6.7.0 jupyter==1.1.1 ipykernel==7.4.0 pyyaml==6.0.3 nbformat==5.10.4 nbclient==0.11.0
```

Alternatively, run this command from the main folder of the repository. It installs the same versions from the file `requirements.txt`:

```
pip install -r requirements.txt
```

## 4. Step-by-step replication

**Before you start:** open a terminal in the main folder of the repository. Every script finds the project folder by itself, so no path needs to be edited. Run the scripts in the order below. Each script reads files created by the earlier ones.

**Which steps do you need?** The files created by Steps 0a and 1 are already saved in the repository, in `data/raw/` and `data/clean/`. Therefore, to reproduce the results of the paper, **start at Step 2 and run Steps 2 to 9 in order. You do not need an EIA API key or an internet connection for these steps.** Steps 0a and 1 are only needed if you want to download the data again from the original sources. In that case, follow this order: (1) get a free EIA API key at https://www.eia.gov/opendata/register.php, (2) run Step 0a, (3) run Step 1, and (4) continue with Step 2. Note that data downloaded again can differ from the data used in the paper, because the sources revise past values and add new months. For an exact match with the paper, use the files already saved in the repository. Step 0b (summary statistics from the data memo) is independent and can be run at any time.

| Step | Command | What it does | Main outputs |
|---|---|---|---|
| 0a | `python code/script_00a_download_and_clean.py` | **Optional.** Downloads the raw series again from the original sources and rebuilds the clean monthly files. It needs a free EIA API key (see above). Before running it, set the key in the terminal: `$env:EIA_API_KEY = "your_key"` (Windows PowerShell) or `export EIA_API_KEY="your_key"` (Mac and Linux). Add `--skip-download` to rebuild the clean files from the raw files already in the repository, without downloading anything. | `data/raw/*`, `data/clean/state_monthly.csv`, `data/clean/national_monthly.csv` |
| 0b | `python code/script_00b_summary_stats_figure.py` | Summary statistics of the main REC series (data memo version) | `output/table1_rec_summary.csv`, `output/table1b_rec_nonhydro.csv`, `output/figure1_rec_raw.png` |
| 1 | `python code/script_01b_add_pending_series.py` | **Optional.** Adds the state coincident index and the real electricity price. Already included in the repository; run it only after Step 0a. It needs an internet connection (FRED, no key). | Updates `data/clean/state_monthly.csv` |
| 2 | `python code/script_01c_regulatory_dummies.py` | Builds the regulatory event dummies | `data/clean/regulatory_dummies.csv`, `output/table5_regulatory_events.csv`, `output/figures/fig11_events_on_rec.png` |
| 3 | `python code/script_02_descriptives_unit_roots.py` | Descriptive statistics and ADF and KPSS unit root tests | `output/table2_summary_stats.csv`, `output/table3_unit_root_tests.csv` |
| 4 | `python code/script_03_visual_inspection_seasonality.py` | STL decomposition, seasonality screen, ACF and PACF | `output/table4_seasonality_screen.csv`, `output/figures/fig01` to `fig10` |
| 5 | `python code/script_04_structural_breaks.py` | QLR, recursive Bai-Perron, Chow, and Zivot-Andrews tests | `output/table6` to `table8`, `data/clean/break_dates.csv`, `output/figures/fig12_growth_breaks.png` |
| 6 | `python code/script_05_varx_granger_irf.py` | First VARX (3 lags): Granger tests, impulse responses, variance decomposition, Johansen test | `output/table9` to `table12`, `output/figures/fig13` and `fig14`, `output/var_summary_*.txt` |
| 7 | `python code/script_06_forecast_evaluation.py` | Out-of-sample forecasts, RMSE and MAE, Diebold-Mariano tests | `output/table13`, `output/table14`, `output/figures/fig15_forecast_rmse.png` |
| 8 | `python code/script_07_diagnosis_corrections.py` | Residual diagnosis and corrections (lag robustness, ADL check, Newey-West tests, ordering) | `output/table15` to `table20`, `output/figures/fig16` to `fig18` |
| 9 | `python code/script_08_final_models.py` | Final models: VARX at 5 lags, VECM, GARCH, and forecast intervals | `output/table21` to `table28`, `output/figures/fig19` to `fig21` |

Steps 2 to 9 take about two minutes in total. If you run Step 0a, it rebuilds `data/clean/state_monthly.csv` without the coincident index and the real price, so you must then run Step 1 before Step 2.

**Where the results are saved.** Every script writes its results inside the repository, with the paths below (relative to the main folder):

| What | Where it is saved |
|---|---|
| Tables (csv) and model summaries (txt) | `output/` |
| Figures (png) | `output/figures/` |
| Clean data and intermediate data | `data/clean/` |
| Raw downloads and the download log | `data/raw/` |
| Rendered dashboard | `docs/index.html` (with its support files in `docs/index_files/`) |

**Dashboard (optional).** The published dashboard is already in `docs/`, so this step is only needed to rebuild it. It requires Quarto (see Section 3) and the Python libraries installed above. After Step 9, run the following two commands one after the other, pressing Enter after each one.

First, move into the dashboard folder:

```
cd dashboard
```

Then, render the dashboard:

```
quarto render
```

When the command finishes, the dashboard has been created at this path (inside the main folder of the repository):

```
docs/index.html
```

To see the reproduced dashboard, open that file in a web browser (for example, double-click it). The source of the dashboard is `dashboard/index.qmd`, and the setting `output-dir: ../docs` in `dashboard/_quarto.yml` is what sends the result to `docs/`. GitHub Pages publishes the same file online at the address at the top of this file. To preview it locally, run `quarto preview` instead of `quarto render`. If Quarto does not find Python or the libraries, tell it which Python to use before rendering: `$env:QUARTO_PYTHON = "path\to\python.exe"` (Windows PowerShell) or `export QUARTO_PYTHON=/path/to/python` (Mac and Linux).

### Which file produces each table and figure of the paper

The numbering in the paper is different from the numbering of the files in `output/`, because the paper was reorganized after the scripts were written.

| In the paper | File in `output/` |
|---|---|
| Table 2 (summary statistics) | `table2_summary_stats.csv` |
| Table 3 (seasonality screen) | `table4_seasonality_screen.csv` |
| Table 4 (regulatory events) | `table5_regulatory_events.csv` |
| Table 5 (QLR and recursive breaks) | `table6_structural_breaks.csv` |
| Table 6 (Chow tests) | `table7_chow_events.csv` |
| Table 7 (Zivot-Andrews) | `table8_zivot_andrews.csv` |
| Table 8 (lag choice and diagnostics) | `table15_lag_robustness.csv`, `table21_var5_diagnostics.csv` |
| Table 9 (Granger causality, five lags) | `table22_var5_granger.csv` |
| Table 10 (IRF and variance decomposition) | `table23_var5_irf_fevd.csv` |
| Table 11 (Johansen and VECM) | `table12_johansen.csv`, `table24_vecm.csv` |
| Table 12 (GARCH) | `table25_garch.csv` |
| Table 13 (RMSE) | `table13_forecast_accuracy.csv` |
| Table 14 (Diebold-Mariano) | `table14_diebold_mariano.csv` |
| Table 15 (prediction intervals) | `table26_forecast_intervals.csv`, `table27_interval_coverage.csv` |
| Table A2 (ADL check) | `table16_adl_selection.csv` |
| Figure 1 (REC by state) | `figures/fig01_rec_levels.png` |
| Figure 2 (source shares) | `figures/fig10_composition.png` |
| Figure 3 (STL, Arizona) | `figures/fig03_stl_AZ.png` |
| Figure 4 (seasonal profile) | `figures/fig04_seasonal_profile.png` |
| Figure 5 (IRF, five lags) | `figures/fig19_irf_rec_to_epu_5lags.png` |
| Figure 6 (RMSE relative to the mean) | `figures/fig15_forecast_rmse.png` |
| Figure 7 (forecast intervals) | `figures/fig21_forecast_intervals.png` |
| Figure A1 (ACF and PACF) | `figures/fig06_acf_pacf_*.png` |
| Figure A2 (ACF after removing monthly means) | `figures/fig07_acf_after_dummies.png` |
| Figure A3 (residuals, REC equation) | `figures/fig16_residuals_rec_equation.png` |
| Figure A4 (residuals, EPU equation) | `figures/fig17_residuals_epu_equation.png` |
| Figure A5 (correlations) | Values in `table19_correlations.csv` |

Tables 1 and A1 of the paper are written by hand (variable definitions and a summary of the treatment of each pattern), so they have no output file.

### A note on exact numbers

Most tables are reproduced exactly. A few values can change slightly with the version of the libraries or from run to run: the confidence bands of the impulse responses (Monte Carlo simulation with 500 replications), the GARCH estimates, and the p-values of the New Mexico excluding-hydro specification, whose system is close to singular. The conclusions in the paper do not depend on these small differences. Using the library versions in Section 3 gives the results closest to the paper.

## 5. Folder structure

```
Forecasting-Project/
├── README.md            This file
├── code/                Python scripts (run in the order of Section 4) and functions.py (shared helpers)
├── data/
│   ├── raw/             Original files exactly as downloaded, with an access log
│   └── clean/           Processed monthly data used in the estimation
├── output/              Tables (csv) and figures (png) created by the scripts
│   └── figures/
├── paper/               Final paper (paper.pdf)
├── dashboard/           Quarto dashboard source (index.qmd, _quarto.yml, theme)
└── docs/                Rendered dashboard, published with GitHub Pages
```
