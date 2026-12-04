"""
Script 07: Diagnosis and Corrections of the VARX
=================================================

Follows the workflow of the course: estimate a first model, read its
residuals, name the symptoms, correct them one at a time, and check
whether the conclusion changes. The first model is the main VARX of
script 05 (EPU -> WTI -> state index -> REC, own-state regulatory
dummies and the COVID and Uri pulses as exogenous variables). Table 10
of script 05 shows four symptoms; this script treats each one.

    Symptom                                   Correction run here
    ----------------------------------------  ---------------------------------
    Autocorrelated residuals (EPU equation    Lag grid 1-12 (AIC, BIC, Ljung-Box,
    in three states, REC equation in Texas)   Granger p-values at every lag)
    ARCH effects in the REC equation          Newey-West (HAC) standard errors
                                              for the Granger tests
    REC Granger-causes EPU (Arizona, Texas)   Cholesky order reversed (REC first)
    Which lags of EPU belong in the model?    ADL(p, q) grid and heatmap of BIC
    Collinearity among the four variables     Correlation matrix

Inputs:   data/clean/national_monthly.csv, state_monthly.csv,
          regulatory_events.csv, regulatory_dummies.csv and
          output/table4_seasonality_screen.csv (scripts 01b, 01c, 02, 03).
Outputs:  output/table15_lag_robustness.csv
          output/table16_adl_selection.csv
          output/table17_hac_granger.csv
          output/table18_ordering.csv
          output/table19_correlations.csv
          output/table20_residual_checks.csv
          output/figures/fig16_residuals_rec_equation.png
          output/figures/fig17_residuals_epu_equation.png
          output/figures/fig18_adl_bic_heatmap.png

Series are seasonally adjusted on the full sample, exactly as in script 05
(this script is about inference, not forecasting).

Run this script section by section in Positron (the '# %%' markers),
or top to bottom as one script.
"""

# %% Setup

import os
from pathlib import Path
import sys
import time
import warnings

# The project folder is found automatically from the location of this file
# (code/ sits one level below it), so nothing needs to be edited. This also
# lets Python find functions.py.
PROJECT_FOLDER = str(Path(__file__).resolve().parent.parent)
for folder in (os.path.join(PROJECT_FOLDER, "code"), PROJECT_FOLDER):
    if folder not in sys.path:
        sys.path.insert(0, folder)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.api import VAR
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.stats.stattools import durbin_watson
from statsmodels.graphics.tsaplots import plot_acf

from functions import load_project_data, save_figure

warnings.simplefilter("ignore")
pd.set_option("display.precision", 3)
pd.set_option("display.width", 220)
script_start = time.time()


# %% CONFIG -- everything you might want to change lives here

CONFIG = {
    # EDIT: where the project folder lives on your machine.
    "project_folder": PROJECT_FOLDER,
    "national_file": os.path.join("data", "clean", "national_monthly.csv"),
    "state_file": os.path.join("data", "clean", "state_monthly.csv"),
    "events_file": os.path.join("data", "clean", "regulatory_events.csv"),
    "dummies_file": os.path.join("data", "clean", "regulatory_dummies.csv"),
    "table4_file": os.path.join("output", "table4_seasonality_screen.csv"),
    "figure_folder": os.path.join("output", "figures"),
    "output_folder": "output",

    "sample_start": "2001-01-01",
    "sample_end": "2026-04-01",
    "seasonal_period": 12,

    # First model: the main VARX of script 05.
    "uncertainty": "EPU",
    "rec": "REC (incl. hydro)",
    "max_lags": 6,
    "min_lags": 1,
    "lag_criterion": "aic",

    # Corrections.
    "lag_grid_max": 12,              # VARX lag grid 1..12 (12 covers the annual cycle)
    "adl_max_p": 6,                  # ADL grid: own lags 1..6 ...
    "adl_max_q": 6,                  # ... and EPU lags 0..6 (as in the class heatmap)
    "hac_maxlags": 12,               # Newey-West: 12 monthly autocovariances
    "ljung_box_lags": [6, 12],
    "arch_lags": 12,
    "irf_periods": 12,
    "irf_mc_reps": 500,
    "irf_signif": 0.05,
    "seed": 123,
    "alpha": 0.05,

    "state_vars": {
        "REC (incl. hydro)": "rec_total_kmwh",
        "Coincident index": "coincident_index",
    },
    "national_vars": {
        "WTI (real)": "wti_real_usd_bbl",
        "EPU": "epu",
    },
    "component_vars": {
        "Hydro": "hydro_kmwh", "Wind": "wind_kmwh",
        "Solar (utility)": "solar_utility_kmwh",
        "Geothermal": "geothermal_kmwh", "Biomass": "biomass_kmwh",
    },
    "fill_missing_components_with_zero": True,
}

os.chdir(CONFIG["project_folder"])
os.makedirs(CONFIG["output_folder"], exist_ok=True)

CHOLESKY_ORDER = ["EPU", "WTI", "Index", "REC"]      # as in script 05
REVERSED_ORDER = ["REC", "Index", "WTI", "EPU"]      # the correction


# %% Helper functions

def trim_after_last_nonpositive(s):
    """Keep only the months after the last zero or negative value."""
    bad = s[s <= 0]
    return s[s.index > bad.index.max()] if len(bad) else s


def needs_adjustment(table4, label, state):
    """True if Table 4 reads anything other than 'No seasonality'."""
    row = table4[(table4["Variable"] == label) & (table4["State"] == state)]
    if row.empty:
        return False
    return not row["Reading"].iloc[0].startswith("No seasonality")


def prepare_series(raw, label, state, table4):
    """Log the series and STL-adjust it if Table 4 found seasonality."""
    s = trim_after_last_nonpositive(raw.dropna())
    y = np.log(s)
    if needs_adjustment(table4, label, state):
        y = y - STL(y, period=CONFIG["seasonal_period"], robust=True).fit().seasonal
    return y


def lowest_ljung_box(series):
    """Lowest Ljung-Box p-value over the lags in CONFIG (H0: no autocorrelation)."""
    return acorr_ljungbox(series, lags=CONFIG["ljung_box_lags"],
                          return_df=True)["lb_pvalue"].min()


def zero_crossings(series):
    """Number of times a series changes sign (white noise: about (n - 1) / 2)."""
    return int(np.sum(np.diff(np.sign(np.asarray(series))) != 0))


def joint_zero_test(result, names):
    """p-value of the F-test that every coefficient in `names` is zero.

    Uses the covariance estimator the result was fitted with, so the same
    function gives the ordinary and the Newey-West (HAC) p-value.
    """
    text = ", ".join(f"{n} = 0" for n in names)
    return float(np.squeeze(result.f_test(text).pvalue))


def fit_ols(y, X, hac=False):
    """OLS, optionally with Newey-West (HAC) standard errors."""
    if hac:
        return sm.OLS(y, X).fit(cov_type="HAC",
                                cov_kwds={"maxlags": CONFIG["hac_maxlags"]})
    return sm.OLS(y, X).fit()


def equation_design(data, exog, p, dependent):
    """Design of one VARX equation: p lags of every variable, exog and constant.

    Reproduces by OLS the equation the VAR estimates for `dependent`, so that
    Newey-West errors can be attached to it.
    """
    lags = {f"{c}_L{i}": data[c].shift(i) for c in data.columns for i in range(1, p + 1)}
    X = pd.concat([pd.concat(lags, axis=1), exog], axis=1)
    X = sm.add_constant(X, has_constant="add").dropna()
    return data[dependent].loc[X.index], X


def monte_carlo_band(irf):
    """95% Monte Carlo band for the orthogonalized IRF (as in script 05).

    A fixed integer seed is not passed to statsmodels because some versions
    reuse it in every replication and the band collapses to one line.
    """
    np.random.seed(CONFIG["seed"])
    try:
        band = irf.errband_mc(orth=True, repl=CONFIG["irf_mc_reps"],
                              signif=CONFIG["irf_signif"],
                              rng=np.random.default_rng(CONFIG["seed"]))
    except TypeError:          # older statsmodels: no rng argument
        band = irf.errband_mc(orth=True, repl=CONFIG["irf_mc_reps"],
                              signif=CONFIG["irf_signif"])
    return band[0], band[1]


# %% 1. Load the Data and Build the Main System (as in script 05)

national, state_tables, states = load_project_data(CONFIG)

for key in ["table4_file", "events_file", "dummies_file"]:
    if not os.path.exists(CONFIG[key]):
        raise FileNotFoundError(
            f"{CONFIG[key]} not found. Run scripts 01c and 03 first.")

table4 = pd.read_csv(CONFIG["table4_file"])
events = pd.read_csv(CONFIG["events_file"], parse_dates=["date"])
dummies = pd.read_csv(CONFIG["dummies_file"], parse_dates=["date"])

levels = {}
for state in states:
    for label, column in CONFIG["state_vars"].items():
        levels[(label, state)] = prepare_series(
            state_tables[state][column], label, state, table4)
for label, column in CONFIG["national_vars"].items():
    levels[(label, "US")] = prepare_series(national[column], label, "US", table4)


def build_system(state):
    """EPU (log level), then WTI, the index and REC in growth rates (x 100)."""
    parts = {
        "EPU": 100 * levels[("EPU", "US")],
        "WTI": 100 * levels[("WTI (real)", "US")].diff(),
        "Index": 100 * levels[("Coincident index", state)].diff(),
        "REC": 100 * levels[(CONFIG["rec"], state)].diff(),
    }
    return pd.concat(parts, axis=1).dropna().asfreq("MS")


def build_exog(state, index):
    """Own-state main-event step dummies plus the COVID and Uri pulses."""
    own = events[(events["role"] == "main") & (events["state"] == state)]
    wanted = [f"d_{e}" for e in own["event_id"]] + ["p_covid", "p_uri"]
    table = dummies[dummies["state"] == state].set_index("date")
    table = table.reindex(index)[[c for c in wanted if c in table.columns]]
    constant = [c for c in table.columns if table[c].nunique() < 2]
    return table.drop(columns=constant)


systems, exogs, base_lag, base_fit = {}, {}, {}, {}
for state in states:
    data = build_system(state)
    exog = build_exog(state, data.index)
    model = VAR(data, exog=exog)
    selection = model.select_order(maxlags=CONFIG["max_lags"])
    lag = max(CONFIG["min_lags"], selection.selected_orders[CONFIG["lag_criterion"]])
    systems[state], exogs[state], base_lag[state] = data, exog, lag
    base_fit[state] = model.fit(lag)
    print(f"{state}: {len(data)} months, {exog.shape[1]} dummies, "
          f"{CONFIG['lag_criterion'].upper()} lag order {lag}")


# %% 2. Diagnosis: Residuals of the First Model (Table 20, Figures 16-17)

# Read the residuals before reading any test: a plot, the autocorrelation
# function, and the number of zero crossings (white noise crosses zero in
# about half of the months).
check_rows = []
for state in states:
    fit = base_fit[state]
    for column in fit.resid.columns:
        resid = fit.resid[column]
        check_rows.append({
            "State": state, "Equation": column, "N": len(resid), "Lags": base_lag[state],
            "Zero crossings": zero_crossings(resid),
            "Expected if white noise": round((len(resid) - 1) / 2),
            "Durbin-Watson": durbin_watson(resid),
            "Ljung-Box lowest p": lowest_ljung_box(resid),
            "ARCH-LM p": het_arch(resid, nlags=CONFIG["arch_lags"])[1],
        })
table20 = pd.DataFrame(check_rows)
table20.round(4).to_csv(os.path.join(CONFIG["output_folder"],
                                     "table20_residual_checks.csv"), index=False)
print("\n" + "=" * 65)
print("Table 20 -- Residual checks of the main VARX, every equation")
print("=" * 65)
print(table20.round(4).to_string(index=False))


def residual_figure(equation, number, title):
    """Residuals (top) and their ACF (bottom) of one equation, by state."""
    fig, axes = plt.subplots(2, len(states), figsize=(13, 6))
    for col, state in enumerate(states):
        resid = base_fit[state].resid[equation]
        axes[0, col].plot(resid.index, resid.values, linewidth=0.8)
        axes[0, col].axhline(0, color="gray", linewidth=0.8, linestyle="--")
        axes[0, col].set_title(state)
        plot_acf(resid, lags=24, ax=axes[1, col], title="")
        axes[1, col].set_xlabel("Lag (months)")
    axes[0, 0].set_ylabel("Residual")
    axes[1, 0].set_ylabel("ACF")
    fig.suptitle(f"Figure {number}. {title}")
    plt.tight_layout()
    return fig


fig = residual_figure("REC", 16, "Residuals of the REC equation and their autocorrelation")
save_figure(fig, "fig16_residuals_rec_equation", CONFIG["figure_folder"])
plt.show()
fig = residual_figure("EPU", 17, "Residuals of the EPU equation and their autocorrelation")
save_figure(fig, "fig17_residuals_epu_equation", CONFIG["figure_folder"])
plt.show()


# %% 3. Correction 1: Lag Grid (Table 15)

# Symptom: autocorrelated residuals. Correction: more lags. For every lag
# length from 1 to 12 the table gives the information criteria (computed on
# one common sample by select_order), the lowest Ljung-Box p-value in every
# equation, ARCH-LM on REC, the Granger p-values in both directions, and the
# share of the 12-month forecast error variance of REC due to EPU.
grid_rows = []
for state in states:
    data, exog = systems[state], exogs[state]
    names = list(data.columns)
    rec_idx = names.index("REC")
    model = VAR(data, exog=exog)
    ics = model.select_order(maxlags=CONFIG["lag_grid_max"]).ics
    for p in range(1, CONFIG["lag_grid_max"] + 1):
        fit = model.fit(p)
        lb = {c: lowest_ljung_box(fit.resid[c]) for c in names}
        grid_rows.append({
            "State": state, "Lags": p,
            "AIC": ics["aic"][p], "BIC": ics["bic"][p], "HQIC": ics["hqic"][p],
            "Stable": "yes" if np.abs(fit.roots).min() > 1 else "NO",
            "LB p (EPU eq)": lb["EPU"], "LB p (REC eq)": lb["REC"],
            "LB p (lowest, any eq)": min(lb.values()),
            "ARCH-LM p (REC)": het_arch(fit.resid["REC"], nlags=CONFIG["arch_lags"])[1],
            "p: EPU -> REC": fit.test_causality("REC", ["EPU"], kind="f").pvalue,
            "p: REC -> EPU": fit.test_causality("EPU", ["REC"], kind="f").pvalue,
            "FEVD: EPU share of REC, h=12 (%)": 100 * fit.fevd(CONFIG["irf_periods"]).decomp[rec_idx][11, 0],
        })
table15 = pd.DataFrame(grid_rows)
table15.round(4).to_csv(os.path.join(CONFIG["output_folder"],
                                     "table15_lag_robustness.csv"), index=False)

print("\n" + "=" * 65)
print("Table 15 -- Lag grid for the main VARX")
print("=" * 65)
print(table15.round(3).to_string(index=False))

print("\nLag choices and the first lag with clean residuals:")
for state in states:
    sub = table15[table15["State"] == state].set_index("Lags")
    first_clean = sub.index[sub["LB p (lowest, any eq)"] >= CONFIG["alpha"]]
    clean_text = f"{first_clean[0]}" if len(first_clean) else "none up to 12"
    first_clean_rec = sub.index[sub["LB p (REC eq)"] >= CONFIG["alpha"]]
    clean_rec_text = f"{first_clean_rec[0]}" if len(first_clean_rec) else "none up to 12"
    print(f"  {state}: AIC picks {int(sub['AIC'].idxmin())}, BIC picks "
          f"{int(sub['BIC'].idxmin())}; used in script 05: {base_lag[state]}; "
          f"first lag with every equation clean: {clean_text} "
          f"(REC equation alone: {clean_rec_text})")


# %% 4. Correction 2: ADL(p, q) Grid and Heatmap (Table 16, Figure 18)

# The class heatmap applied to the question of the project. REC growth is
# regressed on p of its own lags and on q lags of EPU (q = 0 is the same
# month), with the same exogenous dummies as the VARX. All (p, q) are
# estimated on one common sample, so the criteria are comparable.
def adl_design(data, exog, p, q, index):
    """y and X of the ADL(p, q) for REC growth on `index` (a common sample)."""
    y = data["REC"].loc[index]
    cols = {f"REC_L{i}": data["REC"].shift(i).loc[index] for i in range(1, p + 1)}
    cols.update({f"EPU_L{j}": data["EPU"].shift(j).loc[index] for j in range(0, q + 1)})
    X = pd.concat([pd.concat(cols, axis=1), exog.loc[index]], axis=1)
    return y, sm.add_constant(X, has_constant="add")


adl_rows = []
bic_grids = {}
for state in states:
    data = systems[state]
    start = max(CONFIG["adl_max_p"], CONFIG["adl_max_q"])
    index = data.index[start:]
    exog = exogs[state].loc[index]
    exog = exog.drop(columns=[c for c in exog.columns if exog[c].nunique() < 2])

    p_values = range(1, CONFIG["adl_max_p"] + 1)
    q_values = range(0, CONFIG["adl_max_q"] + 1)
    bic = pd.DataFrame(index=p_values, columns=q_values, dtype=float)
    aic = bic.copy()
    for p in p_values:
        for q in q_values:
            y, X = adl_design(data, exog, p, q, index)
            res = fit_ols(y, X)
            bic.loc[p, q], aic.loc[p, q] = res.bic, res.aic
    bic_grids[state] = bic - bic.min().min()

    def best(grid):
        """Return the (p, q) pair with the lowest value in the BIC or AIC grid."""
        p_best, q_best = np.unravel_index(np.argmin(grid.values), grid.shape)
        return list(p_values)[p_best], list(q_values)[q_best]

    best_bic, best_aic = best(bic), best(aic)
    candidates = {
        "BIC-selected": best_bic,
        "AIC-selected": best_aic,
        f"Generous: BIC p, q = {CONFIG['adl_max_q']}": (best_bic[0], CONFIG["adl_max_q"]),
    }
    for label, (p, q) in candidates.items():
        y, X = adl_design(data, exog, p, q, index)
        plain, robust = fit_ols(y, X), fit_ols(y, X, hac=True)
        epu_names = [f"EPU_L{j}" for j in range(0, q + 1)]
        own = sum(plain.params[f"REC_L{i}"] for i in range(1, p + 1))
        total = sum(plain.params[n] for n in epu_names)
        adl_rows.append({
            "State": state, "Choice": label, "p": p, "q": q, "N": len(y),
            "R2": plain.rsquared, "Durbin-Watson": durbin_watson(plain.resid),
            "Ljung-Box lowest p": lowest_ljung_box(plain.resid),
            "Sum of EPU coefficients": total,
            "Long-run effect of EPU": total / (1 - own) if abs(1 - own) > 1e-6 else np.nan,
            "p: EPU lags jointly zero (OLS)": joint_zero_test(plain, epu_names),
            "p: EPU lags jointly zero (Newey-West)": joint_zero_test(robust, epu_names),
        })
table16 = pd.DataFrame(adl_rows)
table16.round(4).to_csv(os.path.join(CONFIG["output_folder"],
                                     "table16_adl_selection.csv"), index=False)
print("\n" + "=" * 65)
print("Table 16 -- ADL(p, q): lag selection and test of the EPU lags")
print("=" * 65)
print(table16.round(4).to_string(index=False))

# Figure 18: BIC relative to the best model (0 = best; darker is better).
fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
for ax, state in zip(axes.flat, states):
    grid = bic_grids[state]
    image = ax.imshow(grid.values, cmap="Blues_r", vmin=0,
                      vmax=max(60, np.nanpercentile(grid.values, 60)), aspect="auto")
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            ax.text(j, i, f"{grid.values[i, j]:.0f}", ha="center", va="center", fontsize=7,
                    color="white" if grid.values[i, j] < 25 else "black")
    ax.set_xticks(range(grid.shape[1]))
    ax.set_xticklabels(grid.columns)
    ax.set_yticks(range(grid.shape[0]))
    ax.set_yticklabels(grid.index)
    ax.set_title(state)
    ax.set_xlabel("q (lags of EPU)")
    ax.set_ylabel("p (lags of REC growth)")
fig.suptitle("Figure 18. BIC of ADL(p, q) for REC growth, relative to the best model (0 = best)")
plt.tight_layout()
save_figure(fig, "fig18_adl_bic_heatmap", CONFIG["figure_folder"])
plt.show()


# %% 5. Correction 3: Newey-West Errors on the VARX Equations (Table 17)

# Symptom: ARCH effects and autocorrelated residuals make the ordinary
# standard errors unreliable. A VAR equation is an OLS regression, so the
# Granger test can be repeated with Newey-West (HAC) errors. The
# coefficients do not change; only the inference does.
hac_rows = []
for state in states:
    data, exog, p = systems[state], exogs[state], base_lag[state]
    tests = [("EPU -> REC", "REC", "EPU"), ("REC -> EPU", "EPU", "REC")]
    for label, dependent, cause in tests:
        y, X = equation_design(data, exog, p, dependent)
        plain, robust = fit_ols(y, X), fit_ols(y, X, hac=True)
        lag_names = [f"{cause}_L{i}" for i in range(1, p + 1)]
        hac_rows.append({
            "State": state, "Test": label, "Lags": p, "N": len(y),
            "p (OLS)": joint_zero_test(plain, lag_names),
            "p (Newey-West)": joint_zero_test(robust, lag_names),
            "p (VAR Granger, script 05)": base_fit[state].test_causality(
                dependent, [cause], kind="f").pvalue,
        })
table17 = pd.DataFrame(hac_rows)
table17.round(4).to_csv(os.path.join(CONFIG["output_folder"],
                                     "table17_hac_granger.csv"), index=False)
print("\n" + "=" * 65)
print("Table 17 -- Granger tests with ordinary and Newey-West errors")
print("=" * 65)
print(table17.round(4).to_string(index=False))


# %% 6. Correction 4: Reverse the Cholesky Order (Table 18)

# Symptom: REC Granger-causes EPU in some states, so the order that puts EPU
# first (EPU can move REC within the month, not the reverse) is doubtful.
# Correction: put REC first and EPU last, and compare the response of REC
# to an EPU shock and the variance decomposition under both orders. With
# EPU last its shock cannot move REC in month 0 by construction.
order_rows = []
for state in states:
    data, exog, p = systems[state], exogs[state], base_lag[state]
    for label, columns in [("EPU first (script 05)", CHOLESKY_ORDER),
                           ("REC first (reversed)", REVERSED_ORDER)]:
        fit = VAR(data[columns], exog=exog).fit(p)
        resp, shock = columns.index("REC"), columns.index("EPU")
        irf = fit.irf(CONFIG["irf_periods"])
        response = irf.orth_irfs[:, resp, shock]
        lower, upper = monte_carlo_band(irf)
        lo, hi = lower[:, resp, shock], upper[:, resp, shock]
        excluded = [h for h in range(len(response)) if lo[h] > 0 or hi[h] < 0]
        fevd = fit.fevd(CONFIG["irf_periods"]).decomp[resp]
        order_rows.append({
            "State": state, "Order": label, "Lags": p,
            "Response in month 0 (pp)": response[0],
            "Cumulative months 1-12 (pp)": response[1:].sum(),
            "Peak |response| (pp)": np.abs(response).max(),
            "Months with 95% band excluding zero": ", ".join(map(str, excluded)) or "none",
            "FEVD: EPU share of REC, h=12 (%)": 100 * fevd[11, shock],
        })
table18 = pd.DataFrame(order_rows)
table18.round(4).to_csv(os.path.join(CONFIG["output_folder"],
                                     "table18_ordering.csv"), index=False)
print("\n" + "=" * 65)
print("Table 18 -- Response of REC to an EPU shock under two Cholesky orders")
print("=" * 65)
print(table18.round(3).to_string(index=False))


# %% 7. Collinearity Check (Table 19)

# The lags of a VAR are correlated by construction and the joint Granger
# test is not affected by that. What can matter is a high correlation among
# the four variables themselves, so the matrix is reported.
corr_rows = []
for state in states:
    corr = systems[state].corr()
    names = list(corr.columns)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            corr_rows.append({"State": state, "Variable 1": names[i],
                              "Variable 2": names[j], "Correlation": corr.iloc[i, j]})
table19 = pd.DataFrame(corr_rows)
table19.round(4).to_csv(os.path.join(CONFIG["output_folder"],
                                     "table19_correlations.csv"), index=False)
print("\n" + "=" * 65)
print("Table 19 -- Correlations among EPU, WTI, index and REC")
print("=" * 65)
print(table19.pivot_table(index=["Variable 1", "Variable 2"], columns="State",
                          values="Correlation").round(3).to_string())
print(f"\nLargest absolute correlation in any state: "
      f"{table19['Correlation'].abs().max():.3f}")


# %% 8. Summary

print("\n" + "=" * 65)
print("SCRIPT 07 SUMMARY -- DIAGNOSIS AND CORRECTIONS")
print("=" * 65)

print("\nGranger EPU -> REC across the lag grid (p-values below 0.05):")
for state in states:
    sub = table15[table15["State"] == state]
    flagged = sub[sub["p: EPU -> REC"] < CONFIG["alpha"]]["Lags"].tolist()
    print(f"  {state}: smallest p = {sub['p: EPU -> REC'].min():.4f} "
          f"(lag {int(sub.loc[sub['p: EPU -> REC'].idxmin(), 'Lags'])}); "
          f"significant at lags: {flagged if flagged else 'none'}")

print("\nGranger with Newey-West errors (p, script-05 lag order):")
for _, row in table17.iterrows():
    print(f"  {row['State']} {row['Test']}: OLS {row['p (OLS)']:.4f} -> "
          f"Newey-West {row['p (Newey-West)']:.4f}")

print("\nADL: EPU lags jointly zero, Newey-West p (BIC-selected / generous):")
for state in states:
    sub = table16[table16["State"] == state]
    bic_row = sub[sub["Choice"] == "BIC-selected"].iloc[0]
    gen_row = sub[sub["Choice"].str.startswith("Generous")].iloc[0]
    print(f"  {state}: BIC picks ADL({int(bic_row['p'])}, {int(bic_row['q'])}), "
          f"p = {bic_row['p: EPU lags jointly zero (Newey-West)']:.4f}; "
          f"generous ADL({int(gen_row['p'])}, {int(gen_row['q'])}), "
          f"p = {gen_row['p: EPU lags jointly zero (Newey-West)']:.4f}")

print("\nResponse of REC to EPU, cumulative months 1-12 (pp), by order:")
for state in states:
    sub = table18[table18["State"] == state].set_index("Order")
    print(f"  {state}: EPU first {sub.loc['EPU first (script 05)', 'Cumulative months 1-12 (pp)']:+.2f}, "
          f"REC first {sub.loc['REC first (reversed)', 'Cumulative months 1-12 (pp)']:+.2f}")

any_sig = (table15["p: EPU -> REC"] < CONFIG["alpha"]).any() or \
          (table17[table17["Test"] == "EPU -> REC"]["p (Newey-West)"] < CONFIG["alpha"]).any() or \
          (table16["p: EPU lags jointly zero (Newey-West)"] < CONFIG["alpha"]).any()
print("\nAny test in this script finds EPU Granger-causing REC at 5%: "
      f"{'YES (read the tables before the paper text)' if any_sig else 'no'}")
print(f"Total script runtime: {time.time() - script_start:.1f} sec")

print("\n" + "=" * 65)
print("BEFORE YOU LEAVE:")
print("  1. Save this script")
print('  2. git add . / git commit -m "Script 07: diagnosis and corrections" / git push')
print("  3. Update README.md if you added new files or changed structure")
print("=" * 65)
