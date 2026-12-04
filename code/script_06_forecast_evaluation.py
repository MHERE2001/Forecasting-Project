"""
Script 06: Out-of-Sample Forecast Evaluation
=============================================

Follows Lab 2 (RMSE and MAE) and the forecast evaluation chapter
(Diebold-Mariano). It asks the question of the project directly: does
adding economic policy uncertainty improve the forecast of REC growth?

Seasonal adjustment is done in real time. At every forecast origin the STL
seasonal component is re-estimated with only the data available up to
that month, and the months being forecast are adjusted with the seasonal
factors of the same calendar months in the last 12 months of the window.
No forecast or target uses information from after its origin. (Script 05
adjusts on the full sample, which is fine for inference but would leak
future information into a forecast test.) The decision of WHICH series
need adjustment still comes from the full-sample screen in Table 4.

Four models forecast the monthly growth of REC (seasonally adjusted in
real time), re-estimated every month on an expanding window:

    Mean         average growth so far (a random walk with drift in logs)
    ARIMA        univariate ARIMA(p,0,q) on growth, order chosen by AIC on
                 the first training window (the benchmark)
    VARX         the four-variable model of script 05 (EPU, WTI, index, REC)
                 with the own-state regulatory dummies and the pulses
    VARX no EPU  the same model without EPU

The target at horizon h is the cumulative growth over the next h months
(the change in log REC). Errors are compared with RMSE and MAE, and the
models are compared in pairs with the Diebold-Mariano test (squared-error
loss, Newey-West variance with h-1 lags, Harvey-Leybourne-Newbold
correction).

Inputs:  the same files as script 05.
Outputs: output/table13_forecast_accuracy.csv, table14_diebold_mariano.csv and
         output/figures/fig15_forecast_rmse.png (the previous versions are kept with
         the suffix _fullsample_stl).

Needs scripts 01c, 02 and 03 to have been run (the same inputs as script 05).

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
from scipy import stats
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.api import VAR
from statsmodels.tsa.arima.model import ARIMA

from functions import load_project_data, save_figure

warnings.simplefilter("ignore")
pd.set_option("display.precision", 3)
pd.set_option("display.width", 220)
script_start = time.time()


# %% CONFIG -- everything you might want to change lives here

CONFIG = {
    # EDIT: where the project folder lives on your machine.
    "project_folder": str(Path(__file__).resolve().parent.parent),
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

    # Forecast design.
    "train_months": 180,             # first training window (Feb 2001 - Jan 2016)
    "horizons": [1, 6, 12],          # months ahead
    "var_max_lags": 4,
    "var_lag_criterion": "bic",      # BIC: parsimonious, better for forecasting
    "min_dummy_months": 24,          # a step dummy needs this many 0s and 1s
    "arima_max_p": 3,
    "arima_max_q": 3,

    "uncertainty": "EPU",
    "rec": "REC (incl. hydro)",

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

MODELS = ["Mean", "ARIMA", "VARX", "VARX no EPU"]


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


def log_series(raw):
    """Natural log of a series, starting after its last zero or negative value."""
    return np.log(trim_after_last_nonpositive(raw.dropna()))


_adjusted_cache = {}


def adjusted_upto(key, end):
    """Log series STL-adjusted with only the data up to month `end`.

    Parameters
    ----------
    key : tuple
        (label, state or "US"), a key of raw_logs and adjust_flag
        (both are built in section 1).
    end : pd.Timestamp
        Last month the adjustment may use.

    Returns
    -------
    tuple of pd.Series
        The adjusted log series up to `end`, and its seasonal component
        (all zeros when Table 4 found no seasonality). Results are cached
        because several states share the national series.
    """
    if (key, end) not in _adjusted_cache:
        y = raw_logs[key].loc[:end]
        if adjust_flag[key]:
            seasonal = STL(y, period=CONFIG["seasonal_period"], robust=True).fit().seasonal
        else:
            seasonal = pd.Series(0.0, index=y.index)
        _adjusted_cache[(key, end)] = (y - seasonal, seasonal)
    return _adjusted_cache[(key, end)]


def diebold_mariano(error_1, error_2, h):
    """Diebold-Mariano test with squared-error loss.

    H0: both forecasts are equally accurate. A negative statistic means
    the first model has the smaller squared error. The variance of the
    loss differential uses h-1 autocovariances (the errors overlap when
    h > 1), and the small-sample correction of Harvey, Leybourne and
    Newbold is applied, with Student-t critical values.
    """
    d = np.asarray(error_1) ** 2 - np.asarray(error_2) ** 2
    n = len(d)
    d_mean = d.mean()
    centered = d - d_mean
    variance = np.sum(centered ** 2) / n
    for k in range(1, h):
        variance += 2 * np.sum(centered[k:] * centered[:-k]) / n
    variance = max(variance, 1e-12)
    dm = d_mean / np.sqrt(variance / n)
    correction = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    dm_adjusted = dm * correction
    p_value = 2 * (1 - stats.t.cdf(abs(dm_adjusted), df=n - 1))
    return dm_adjusted, p_value


# %% 1. Load the Data and Build the System

national, state_tables, states = load_project_data(CONFIG)

for key in ["table4_file", "events_file", "dummies_file"]:
    if not os.path.exists(CONFIG[key]):
        raise FileNotFoundError(
            f"{CONFIG[key]} not found. Run scripts 01c and 03 first.")

table4 = pd.read_csv(CONFIG["table4_file"])
events = pd.read_csv(CONFIG["events_file"], parse_dates=["date"])
dummies = pd.read_csv(CONFIG["dummies_file"], parse_dates=["date"])

# Raw log series and the Table 4 decision on whether each one is adjusted.
raw_logs, adjust_flag = {}, {}
for state in states:
    for label, column in CONFIG["state_vars"].items():
        raw_logs[(label, state)] = log_series(state_tables[state][column])
        adjust_flag[(label, state)] = needs_adjustment(table4, label, state)
for label, column in CONFIG["national_vars"].items():
    raw_logs[(label, "US")] = log_series(national[column])
    adjust_flag[(label, "US")] = needs_adjustment(table4, label, "US")


def build_system(state, end=None):
    """EPU, WTI, index and REC, in the Cholesky order of script 05.

    With end=None the full sample is used (only needed for the dates and
    the forecast origins). With end set, every series is seasonally
    adjusted with the data up to that month only, which is what a
    forecaster would have had at that time.
    """
    def adjusted(label, scope):
        """Return the series for `label` and `scope`, seasonally adjusted with data only up to the forecast origin."""
        stop = end if end is not None else raw_logs[(label, scope)].index[-1]
        return adjusted_upto((label, scope), stop)[0]

    unc = CONFIG["uncertainty"]
    parts = {
        unc: 100 * adjusted(unc, "US"),
        "WTI": 100 * adjusted("WTI (real)", "US").diff(),
        "Index": 100 * adjusted("Coincident index", state).diff(),
        "REC": 100 * adjusted(CONFIG["rec"], state).diff(),
    }
    return pd.concat(parts, axis=1).dropna().asfreq("MS")


def build_exog(state, index):
    """Own-state main-event step dummies plus the COVID and Uri pulses."""
    own = events[(events["role"] == "main") & (events["state"] == state)]
    wanted = [f"d_{e}" for e in own["event_id"]] + ["p_covid", "p_uri"]
    table = dummies[dummies["state"] == state].set_index("date")
    return table.reindex(index)[[c for c in wanted if c in table.columns]]


def usable_exog(exog_train):
    """Exogenous columns that the training window can identify.

    A step dummy needs at least CONFIG["min_dummy_months"] months with
    the law in force and as many without it; a dummy that switches on
    a few months before the end of the window only fits noise. A pulse
    needs at least one month on.
    """
    keep = []
    for column in exog_train.columns:
        ones = int(exog_train[column].sum())
        zeros = len(exog_train) - ones
        if column.startswith("p_"):
            if ones >= 1:
                keep.append(column)
        elif min(ones, zeros) >= CONFIG["min_dummy_months"]:
            keep.append(column)
    return exog_train[keep]


def var_forecast(train, exog_train, lag, steps):
    """Recursive VARX forecast of the REC column.

    The recursion is written out from the estimated coefficients
    (constant, exogenous terms and lag matrices) instead of calling
    fit.forecast(), whose handling of exogenous variables differs
    between statsmodels versions. Step dummies stay at their last
    value and pulses are zero in the forecast months.
    """
    exog_used = usable_exog(exog_train)
    exog_cols = list(exog_used.columns)
    fit = VAR(train, exog=exog_used if exog_cols else None).fit(lag)
    if np.abs(fit.roots).min() <= 1:
        raise ValueError("unstable VAR in this window")

    names = list(train.columns)
    k = len(names)
    params = fit.params
    constant = params.loc["const"].values
    loadings = params.loc[exog_cols].values if exog_cols else np.zeros((0, k))
    lag_matrices = [np.array([params.loc[f"L{i}.{n}"].values for n in names]).T
                    for i in range(1, lag + 1)]

    x_future = np.array([0.0 if c.startswith("p_") else float(exog_used[c].iloc[-1])
                         for c in exog_cols])
    history = list(train.values[-lag:])
    path = []
    for _ in range(steps):
        y_next = constant + (x_future @ loadings if exog_cols else 0.0)
        for i in range(1, lag + 1):
            y_next = y_next + lag_matrices[i - 1] @ history[-i]
        history.append(y_next)
        path.append(y_next)
    rec = np.array(path)[:, names.index("REC")]
    if not np.all(np.isfinite(rec)) or np.abs(rec).max() > 500:
        raise ValueError("explosive forecast in this window")
    return rec


def select_var_lag(train, exog_train):
    """Lag order chosen once, on the first training window."""
    exog_used = usable_exog(exog_train)
    selection = VAR(train, exog=exog_used if exog_used.shape[1] else None).select_order(
        maxlags=CONFIG["var_max_lags"])
    return max(1, selection.selected_orders[CONFIG["var_lag_criterion"]])


def select_arima_order(series):
    """(p, q) with the lowest AIC on the first training window."""
    best, best_aic = (0, 0), np.inf
    for p in range(CONFIG["arima_max_p"] + 1):
        for q in range(CONFIG["arima_max_q"] + 1):
            try:
                aic = ARIMA(series, order=(p, 0, q), trend="c").fit().aic
            except Exception:
                continue
            if aic < best_aic:
                best, best_aic = (p, q), aic
    return best


# %% 2. Expanding-Window Forecasts

h_max = max(CONFIG["horizons"])
errors = {}          # (state, model, h) -> array of forecast errors
settings = {}

for state in states:
    index = build_system(state).index      # dates only; values are rebuilt at each origin
    exog = build_exog(state, index)
    n = len(index)
    first, last = CONFIG["train_months"], n - h_max
    origins = list(range(first, last + 1))
    rec_key = (CONFIG["rec"], state)

    first_train = build_system(state, end=index[first - 1])
    lag_full = select_var_lag(first_train, exog.iloc[:first])
    lag_small = select_var_lag(first_train[["WTI", "Index", "REC"]], exog.iloc[:first])
    order = select_arima_order(first_train["REC"].values)
    settings[state] = {"VARX lags": lag_full, "VARX no EPU lags": lag_small,
                       "ARIMA (p,q)": order, "Origins": len(origins)}
    print(f"\n{state}: {len(origins)} forecast origins "
          f"({index[first]:%Y-%m} to {index[last]:%Y-%m}); "
          f"VARX lags {lag_full}, no-EPU lags {lag_small}, ARIMA{order}")

    collected = {(m, h): [] for m in MODELS for h in CONFIG["horizons"]}
    actuals = {h: [] for h in CONFIG["horizons"]}

    for n_train in origins:
        end = index[n_train - 1]                     # last month known at this origin
        train = build_system(state, end=end)         # adjusted with data up to `end`
        if len(train) != n_train or train.index[-1] != end:
            raise ValueError(f"{state}: training window at {end:%Y-%m} has "
                             f"{len(train)} rows, expected {n_train}")
        exog_train = exog.iloc[:n_train]

        # Target: cumulative growth of adjusted REC over the next h months.
        # The future months are adjusted with the seasonal factors of the
        # same calendar months in the last 12 months of the window, so the
        # target uses nothing that was unknown at the origin.
        level_now, seasonal = adjusted_upto(rec_key, end)
        seasonal_future = np.resize(seasonal.values[-12:], h_max)
        raw_future = raw_logs[rec_key].reindex(index[n_train:n_train + h_max]).values
        target = 100 * (raw_future - seasonal_future - level_now.iloc[-1])
        if not np.all(np.isfinite(target)):
            raise ValueError(f"{state}: missing REC values after {end:%Y-%m}")

        paths = {}
        paths["Mean"] = np.repeat(train["REC"].mean(), h_max)
        try:
            arima_fit = ARIMA(train["REC"].values, order=(order[0], 0, order[1]),
                              trend="c").fit()
            paths["ARIMA"] = np.asarray(arima_fit.forecast(steps=h_max))
        except Exception:
            paths["ARIMA"] = np.full(h_max, np.nan)
        try:
            paths["VARX"] = var_forecast(train, exog_train, lag_full, h_max)
        except Exception:
            paths["VARX"] = np.full(h_max, np.nan)
        try:
            paths["VARX no EPU"] = var_forecast(train[["WTI", "Index", "REC"]],
                                                exog_train, lag_small, h_max)
        except Exception:
            paths["VARX no EPU"] = np.full(h_max, np.nan)

        for h in CONFIG["horizons"]:
            actuals[h].append(target[h - 1])
            for model in MODELS:
                collected[(model, h)].append(paths[model][:h].sum())

    # Origins where any model gave no usable forecast are dropped for ALL
    # models, so every model is judged on the same months.
    valid = np.ones(len(origins), dtype=bool)
    for h in CONFIG["horizons"]:
        for model in MODELS:
            forecasts = np.array(collected[(model, h)])
            bad = ~np.isfinite(forecasts)
            if bad.any():
                print(f"  WARNING: {model} failed at {int(bad.sum())} origin(s), h = {h}")
            valid &= ~bad
    if not valid.all():
        print(f"  {int((~valid).sum())} of {len(origins)} origins dropped "
              f"for every model in {state}")
    settings[state]["Origins used"] = int(valid.sum())

    for h in CONFIG["horizons"]:
        actual = np.array(actuals[h])[valid]
        for model in MODELS:
            errors[(state, model, h)] = actual - np.array(collected[(model, h)])[valid]


# %% 3. Table 13: Forecast Accuracy

rows = []
for state in states:
    for h in CONFIG["horizons"]:
        rmse_mean = np.sqrt(np.mean(errors[(state, "Mean", h)] ** 2))
        for model in MODELS:
            e = errors[(state, model, h)]
            rmse = np.sqrt(np.mean(e ** 2))
            rows.append({"State": state, "Horizon": h, "Model": model,
                         "Origins": len(e), "RMSE": rmse,
                         "MAE": np.mean(np.abs(e)),
                         "RMSE / Mean": rmse / rmse_mean})

table13 = pd.DataFrame(rows)
path13 = os.path.join(CONFIG["output_folder"], "table13_forecast_accuracy.csv")
old13 = path13.replace(".csv", "_fullsample_stl.csv")
if os.path.exists(path13) and not os.path.exists(old13):
    # First run of this version: keep the earlier (full-sample STL) results
    # so the two can be compared in section 4b.
    os.replace(path13, old13)
table13.round(4).to_csv(path13, index=False)
print("\n" + "=" * 65)
print("Table 13 -- Forecast accuracy (cumulative growth, percentage points)")
print("=" * 65)
for h in CONFIG["horizons"]:
    print(f"\nHorizon {h} month(s):")
    wide = table13[table13["Horizon"] == h].pivot(index="State", columns="Model",
                                                  values="RMSE")[MODELS]
    print(wide.round(3).to_string())


# %% 4. Table 14: Diebold-Mariano Tests

pairs = [("VARX", "VARX no EPU", "Does EPU improve the VARX?"),
         ("VARX", "ARIMA", "VARX against the ARIMA benchmark"),
         ("ARIMA", "Mean", "ARIMA against the mean"),
         ("VARX", "Mean", "VARX against the mean")]

dm_rows = []
for state in states:
    for h in CONFIG["horizons"]:
        for first_model, second_model, question in pairs:
            stat, p_value = diebold_mariano(errors[(state, first_model, h)],
                                            errors[(state, second_model, h)], h)
            if p_value < 0.05:
                verdict = f"{first_model} more accurate" if stat < 0 \
                    else f"{second_model} more accurate"
            else:
                verdict = "no significant difference"
            dm_rows.append({"State": state, "Horizon": h, "Question": question,
                            "Model 1": first_model, "Model 2": second_model,
                            "DM stat": stat, "p-value": p_value, "Reading": verdict})

table14 = pd.DataFrame(dm_rows)
path14 = os.path.join(CONFIG["output_folder"], "table14_diebold_mariano.csv")
old14 = path14.replace(".csv", "_fullsample_stl.csv")
if os.path.exists(path14) and not os.path.exists(old14):
    os.replace(path14, old14)
table14.round(4).to_csv(path14, index=False)
print("\n" + "=" * 65)
print("Table 14 -- Diebold-Mariano tests (negative statistic: model 1 better)")
print("=" * 65)
print(table14.drop(columns=["Question"]).round(4).to_string(index=False))


# %% 4b. What Changed Against the Full-Sample STL Results

# The earlier version adjusted the seasonal component on the full sample.
# This block shows how much the real-time adjustment moves the RMSEs and
# whether it changes which model is best (the paper text must follow).
if os.path.exists(old13):
    previous = pd.read_csv(old13)
    merged = table13.merge(previous, on=["State", "Horizon", "Model"],
                           suffixes=(" new", " old"))
    merged["RMSE change (%)"] = 100 * (merged["RMSE new"] / merged["RMSE old"] - 1)
    print("\n" + "=" * 65)
    print("Real-time STL against full-sample STL (RMSE change, %)")
    print("=" * 65)
    print(merged.pivot_table(index=["State", "Horizon"], columns="Model",
                             values="RMSE change (%)")[MODELS].round(1).to_string())

    def best_model(table):
        """Return the model with the lowest RMSE for each state and horizon."""
        pick = table.loc[table.groupby(["State", "Horizon"])["RMSE"].idxmin()]
        return pick.set_index(["State", "Horizon"])["Model"]

    changed = pd.concat({"old": best_model(previous), "new": best_model(table13)},
                        axis=1)
    changed = changed[changed["old"] != changed["new"]]
    print(f"\nState-horizon pairs where the best model changed: {len(changed)} of "
          f"{len(states) * len(CONFIG['horizons'])}")
    if len(changed):
        print(changed.to_string())
else:
    print("\nNo earlier table13 found: nothing to compare with.")


# %% 5. Figure 15: RMSE Relative to the Mean Forecast

fig, axes = plt.subplots(1, len(CONFIG["horizons"]), figsize=(13, 4), sharey=True)
width = 0.2
for ax, h in zip(axes, CONFIG["horizons"]):
    sub = table13[table13["Horizon"] == h]
    for i, model in enumerate(MODELS):
        values = [sub[(sub["State"] == s) & (sub["Model"] == model)]["RMSE / Mean"].iloc[0]
                  for s in states]
        ax.bar(np.arange(len(states)) + (i - 1.5) * width, values, width, label=model)
    ax.axhline(1, color="gray", linestyle="--", linewidth=0.8)
    ax.set_xticks(np.arange(len(states)))
    ax.set_xticklabels(states)
    ax.set_title(f"h = {h} month(s)")
axes[0].set_ylabel("RMSE / RMSE of the mean forecast")
axes[0].legend(fontsize=8)
fig.suptitle("Figure 15. Out-of-sample RMSE relative to the mean forecast (below 1 is better)")
plt.tight_layout()
save_figure(fig, "fig15_forecast_rmse", CONFIG["figure_folder"])
plt.show()


# %% 6. Summary

print("\n" + "=" * 65)
print("SCRIPT 06 SUMMARY -- OUT-OF-SAMPLE EVALUATION")
print("=" * 65)

epu = table14[table14["Question"] == "Does EPU improve the VARX?"]
better = epu[epu["Reading"] == "VARX more accurate"]
worse = epu[epu["Reading"] == "VARX no EPU more accurate"]
print(f"\nVARX with EPU significantly better than without: {len(better)} of {len(epu)} comparisons")
print(f"VARX without EPU significantly better: {len(worse)} of {len(epu)} comparisons")

for h in CONFIG["horizons"]:
    sub = table13[table13["Horizon"] == h]
    winners = sub.loc[sub.groupby("State")["RMSE"].idxmin()]
    text = ", ".join(f"{r['State']}: {r['Model']}" for _, r in winners.iterrows())
    print(f"Lowest RMSE at h = {h}: {text}")

print(f"\nTotal script runtime: {time.time() - script_start:.1f} sec")

print("\n" + "=" * 65)
print("BEFORE YOU LEAVE:")
print("  1. Save this script")
print('  2. git add . / git commit -m "Script 06: forecast evaluation" / git push')
print("  3. Update README.md if you added new files or changed structure")
print("=" * 65)
