"""
Project Script 03: Visual Inspection, STL, and Seasonality
===========================================================

Looks at the data before any model is fitted. Every figure answers one
question, and each answer feeds a decision made in a later script:

  Figures 1-2   Is there a trend, and does its slope change?   -> breaks (script 04)
  Figures 3-4   How strong is the seasonality, and is it stable? -> dummies or seasonal difference
  Figures 5-6   Do growth rates look stationary, and what do the ACF/PACF show? -> orders
  Figure 7      Do monthly dummies absorb the seasonality?
  Figures 8-9   What do the controls and the shocks look like?
  Figure 10     How does the mix of renewable sources change? (composition question)

Inputs:  data/clean/national_monthly.csv and data/clean/state_monthly.csv.
Outputs: output/table4_seasonality_screen.csv and output/figures/fig01 to fig10.

Also builds Table 4, a seasonality screen for every series, with a
decision rule that is printed next to each result.

Follows the structure of Labs 1, 2, 4 and 5: a CONFIG block at the top,
shared helpers in functions.py (same folder), f-string output, and a
closing summary.

Run this script section by section (recommended: in Positron, run cell
by cell using the '# %%' markers), or top to bottom as a single script.
"""

# %%
# ============================================================================
# Environment activation
#
# 1. Activate it (needed every time you start a new terminal session):
#    conda activate econ5371
#
# 2. Install required packages/dependencies
#    pip install -r requirements.txt
#
# ============================================================================

import os
from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import acf
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

warnings.simplefilter("ignore", FutureWarning)
pd.set_option('display.precision', 3)
script_start = time.time()

tab10 = plt.get_cmap("tab10")


# %% CONFIG -- everything you might want to change lives here

CONFIG = {
    # EDIT: where the project folder lives on your machine.
    "project_folder": str(Path(__file__).resolve().parent.parent),
    "national_file": os.path.join("data", "clean", "national_monthly.csv"),
    "state_file": os.path.join("data", "clean", "state_monthly.csv"),
    "figure_folder": os.path.join("output", "figures"),
    "output_folder": "output",

    "sample_start": "2001-01-01",
    "sample_end": "2026-04-01",
    "seasonal_period": 12,
    "acf_lags": 36,          # three seasonal cycles, as in Lab 1's marked lags
    "alpha": 0.05,

    "rec_total": "rec_total_kmwh",
    "rec_nonhydro": "rec_nonhydro_kmwh",

    "state_vars": {
        "REC (incl. hydro)": "rec_total_kmwh",
        "REC (excl. hydro)": "rec_nonhydro_kmwh",
        "Retail price (real)": "retail_price_real",
        "Coincident index": "coincident_index",
    },
    "national_vars": {
        "WTI (real)": "wti_real_usd_bbl",
        "Henry Hub (real)": "henry_hub_real_usd_mmbtu",
        "EPU": "epu",
        "CPU": "cpu",
        "GPR": "gpr",
        "Industrial production": "industrial_production",
    },
    "component_vars": {
        "Hydro": "hydro_kmwh",
        "Wind": "wind_kmwh",
        "Solar (utility)": "solar_utility_kmwh",
        "Geothermal": "geothermal_kmwh",
        "Biomass": "biomass_kmwh",
    },
    "fill_missing_components_with_zero": True,
}

os.chdir(CONFIG["project_folder"])
os.makedirs(CONFIG["figure_folder"], exist_ok=True)

from functions import load_project_data, save_figure

COLORS = {"TX": tab10(0), "NM": tab10(1), "AZ": tab10(2), "CA": tab10(3)}
SEASONAL_LAGS = [12, 24, 36]


# %% Functions (each is called more than once below)

def log_growth(s):
    """Return the monthly log difference of a strictly positive series.

    Parameters
    ----------
    s : pd.Series
        A series with no zero or negative values.

    Returns
    -------
    pd.Series
        100 * (log s_t - log s_{t-1}): the growth rate in percent.
    """
    return 100 * np.log(s).diff().dropna()


def trim_after_last_nonpositive(s):
    """Keep only the months after the last zero or negative value."""
    bad = s[s <= 0]
    return s[s.index > bad.index.max()] if len(bad) else s


def mark_seasonal_lags(ax):
    """Draw dotted vertical lines at the seasonal lags, as in Lab 1."""
    for lag in SEASONAL_LAGS:
        ax.axvline(lag, color="gray", linestyle=":", linewidth=1)


def seasonality_screen(x, label, state):
    """Screen one growth series for seasonality and apply the decision rule.

    Steps: (1) autocorrelation of the growth series at the seasonal lags
    12 and 24, compared with the 95% band; (2) OLS of the growth series
    on 11 monthly dummies and an F-test that all dummies are zero;
    (3) autocorrelation of the residuals of that regression at lags 12
    and 24. Reading the ACF at the seasonal lags is what Lab 1 does with
    its dotted lines.

    Parameters
    ----------
    x : pd.Series
        Monthly growth rate (log difference), no missing values.
    label, state : str
        Names used in the output table.

    Returns
    -------
    dict
        One row of Table 4, including the reading of the decision rule.
    """
    n = len(x)
    band = 1.96 / np.sqrt(n)
    rho = acf(x, nlags=24, fft=False)

    month = pd.get_dummies(x.index.month, prefix="m", drop_first=True, dtype=float)
    month.index = x.index
    fit = sm.OLS(x, sm.add_constant(month)).fit()
    restrictions = np.hstack([np.zeros((11, 1)), np.eye(11)])
    f_p = float(fit.f_test(restrictions).pvalue)
    rho_res = acf(fit.resid, nlags=24, fft=False)

    dummies_matter = f_p < CONFIG["alpha"]
    spike_after_dummies = max(abs(rho_res[12]), abs(rho_res[24])) > band
    if spike_after_dummies:
        reading = "Stochastic or changing: seasonal difference / SARIMA"
    elif dummies_matter:
        reading = "Deterministic: monthly dummies"
    else:
        reading = "No seasonality: no adjustment"

    return {"Variable": label, "State": state, "N": n, "95% band": band,
            "ACF 12": rho[12], "ACF 24": rho[24],
            "Dummies F-test p": f_p,
            "ACF 12 after dummies": rho_res[12], "ACF 24 after dummies": rho_res[24],
            "Reading": reading}


# %% 1. Load the Data

national, state_tables, states = load_project_data(CONFIG)
saved = []


# %% 2. Figure 1: REC in Levels
#
# What to look for: the overall shape (flat, then take-off), the size of
# the seasonal swings relative to the level, and the gap between the
# line with hydro and the line without it. Seasonal swings that grow
# with the level, and an exponential shape, are the two signs that
# logs will be needed.

fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
for ax, state in zip(axes.flat, states):
    t = state_tables[state]
    ax.plot(t.index, t[CONFIG["rec_total"]], color=tab10(0), linewidth=1.2,
            label="All renewables (incl. hydro)")
    ax.plot(t.index, t[CONFIG["rec_nonhydro"]], color=tab10(1), linewidth=1.0,
            linestyle="--", label="Excluding hydro")
    ax.set_title(state)
    ax.set_ylabel("Thousand MWh")
axes.flat[0].legend(fontsize=8)
fig.suptitle("Figure 1. Monthly renewable net generation, levels")
fig.tight_layout()
saved.append(save_figure(fig, "fig01_rec_levels", CONFIG["figure_folder"]))
plt.show()

# Discussion: Is the series flat at the start and does it take off later?
# That is a change in the slope of the trend, the signature of a
# structural break -- it is tested formally in script 04.


# %% 3. Figure 2: Log REC and a Linear Trend
#
# What to look for: an exponential series becomes a straight line in
# logs. If the data bend away from the dashed straight line, the slope
# of the trend changed. The bends are the candidate break dates.

fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
for ax, state in zip(axes.flat, states):
    y = np.log(state_tables[state][CONFIG["rec_total"]])
    trend = np.arange(len(y))
    line = np.poly1d(np.polyfit(trend, y.values, 1))(trend)
    ax.plot(y.index, y, color=tab10(0), linewidth=1.2, label="log REC")
    ax.plot(y.index, line, color="gray", linestyle="--", linewidth=1.2,
            label="Linear trend")
    ax.set_title(state)
axes.flat[0].legend(fontsize=8)
fig.suptitle("Figure 2. Log of renewable generation and a single linear trend")
fig.tight_layout()
saved.append(save_figure(fig, "fig02_log_rec_trend", CONFIG["figure_folder"]))
plt.show()


# %% 4. Figure 3: STL Decomposition, One Figure per State
#
# What to look for: the trend panel shows where the slope changes; the
# seasonal panel shows whether the monthly pattern keeps its size and
# shape (stable: dummies) or changes (stochastic: seasonal difference);
# the remainder shows outliers (COVID in March 2020, Winter Storm Uri in
# February 2021).

stl_results = {}
for state in states:
    y = np.log(state_tables[state][CONFIG["rec_total"]])
    result = STL(y, period=CONFIG["seasonal_period"], robust=True).fit()
    stl_results[state] = result
    fig = result.plot()
    fig.set_size_inches(10, 7)
    fig.suptitle(f"Figure 3. STL decomposition of log REC, {state}")
    fig.tight_layout()
    saved.append(save_figure(fig, f"fig03_stl_{state}", CONFIG["figure_folder"]))
    plt.show()


# %% 5. Figure 4: Is the Seasonal Pattern Stable?
#
# The STL seasonal component, averaged by calendar month, for the first
# half and the second half of the sample. Two lines that overlap mean a
# stable pattern (monthly dummies are enough). Lines that separate mean
# the pattern changed, as when hydro gives way to solar in Arizona and
# California.

midpoint = pd.Timestamp(CONFIG["sample_start"]) + (
    pd.Timestamp(CONFIG["sample_end"]) - pd.Timestamp(CONFIG["sample_start"])) / 2
fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey=True)
for ax, state in zip(axes.flat, states):
    seasonal = stl_results[state].seasonal
    early = seasonal[seasonal.index < midpoint].groupby(seasonal[seasonal.index < midpoint].index.month).mean()
    late = seasonal[seasonal.index >= midpoint].groupby(seasonal[seasonal.index >= midpoint].index.month).mean()
    ax.plot(early.index, early.values, marker="o", color=tab10(0),
            label=f"{CONFIG['sample_start'][:4]}-{midpoint.year}")
    ax.plot(late.index, late.values, marker="o", color=tab10(1),
            label=f"{midpoint.year + 1}-{CONFIG['sample_end'][:4]}")
    ax.axhline(0, color="gray", linewidth=0.8, linestyle="--")
    ax.set_title(state)
    ax.set_xticks(range(1, 13))
axes.flat[0].legend(fontsize=8)
fig.suptitle("Figure 4. Average STL seasonal component by calendar month, two halves of the sample")
fig.tight_layout()
saved.append(save_figure(fig, "fig04_seasonal_profile", CONFIG["figure_folder"]))
plt.show()


# %% 6. Figure 5: Growth Rate of REC
#
# What to look for: after one difference the trend should be gone and
# the series should fluctuate around a stable mean. Spikes mark COVID
# and Uri; a mean that shifts marks a break in the growth rate (the
# class example applies Bai-Perron to exactly this kind of series).

growth = {state: log_growth(state_tables[state][CONFIG["rec_total"]]) for state in states}
fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
for ax, state in zip(axes.flat, states):
    ax.plot(growth[state].index, growth[state], color=tab10(0), linewidth=1.0)
    ax.axhline(0, color="gray", linewidth=0.8, linestyle="--")
    ax.set_title(state)
    ax.set_ylabel("Monthly growth (%)")
fig.suptitle("Figure 5. Monthly growth rate of REC (log difference x 100)")
fig.tight_layout()
saved.append(save_figure(fig, "fig05_rec_growth", CONFIG["figure_folder"]))
plt.show()


# %% 7. Figure 6: ACF and PACF of REC Growth
#
# Dotted lines mark lags 12, 24 and 36. Spikes that repeat at those
# lags are seasonality that one regular difference did not remove.
# Reading rule from the book: an ACF that cuts off at the seasonal lags
# with a PACF that decays points to a seasonal MA term; the reverse
# points to a seasonal AR term.

for state in states:
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    plot_acf(growth[state], lags=CONFIG["acf_lags"], ax=axes[0])
    plot_pacf(growth[state], lags=CONFIG["acf_lags"], ax=axes[1], method="ywm")
    for ax in axes:
        mark_seasonal_lags(ax)
    axes[0].set_title(f"ACF of REC growth, {state}")
    axes[1].set_title(f"PACF of REC growth, {state}")
    fig.tight_layout()
    saved.append(save_figure(fig, f"fig06_acf_pacf_{state}", CONFIG["figure_folder"]))
    plt.show()


# %% 8. Table 4 and Figure 7: Seasonality Screen
#
# Decision rule, applied to the monthly growth of every series:
#   spike at lag 12 or 24 remains after the monthly dummies
#                              -> stochastic or changing: seasonal
#                                 difference / SARIMA
#   no spike, dummies jointly significant (F-test)
#                              -> deterministic: monthly dummies
#   neither                    -> no seasonal adjustment needed

def trimmed_or_none(s):
    """Return the series after its last non-positive month, or None if
    fewer than 120 months remain."""
    s = trim_after_last_nonpositive(s)
    return s if (s > 0).all() and len(s) >= 120 else None

rows = []
for label, column in CONFIG["national_vars"].items():
    s = trimmed_or_none(national[column])
    if s is not None:
        rows.append(seasonality_screen(log_growth(s), label, "US"))
for state in states:
    for label, column in CONFIG["state_vars"].items():
        s = trimmed_or_none(state_tables[state][column])
        if s is not None:
            rows.append(seasonality_screen(log_growth(s), label, state))

table4 = pd.DataFrame(rows)
table4.round(3).to_csv(os.path.join(CONFIG["output_folder"],
                                    "table4_seasonality_screen.csv"), index=False)
print(table4.round(3).to_string(index=False))

fig, axes = plt.subplots(2, 2, figsize=(11, 6), sharex=True, sharey=True)
for ax, state in zip(axes.flat, states):
    x = growth[state]
    month = pd.get_dummies(x.index.month, prefix="m", drop_first=True, dtype=float)
    month.index = x.index
    resid = sm.OLS(x, sm.add_constant(month)).fit().resid
    plot_acf(resid, lags=CONFIG["acf_lags"], ax=ax)
    mark_seasonal_lags(ax)
    ax.set_title(f"{state}")
fig.suptitle("Figure 7. ACF of REC growth after removing monthly means (monthly dummies)")
fig.tight_layout()
saved.append(save_figure(fig, "fig07_acf_after_dummies", CONFIG["figure_folder"]))
plt.show()

# Discussion: If the spikes at lags 12, 24 and 36 disappear after the
# dummies, seasonality is deterministic and the dummies are enough. If
# they remain, the seasonal pattern moves over time and a seasonal
# difference is needed.


# %% 9. Figures 8 and 9: Controls and Shocks
#
# What to look for: trends (log needed? differenced?), outliers, and
# episodes: 2008-09, COVID, Uri, the 2014-15 and 2022 oil swings. These
# are the shocks the dummies and pulses must cover.

fig, axes = plt.subplots(3, 2, figsize=(11, 8), sharex=True)
for ax, (label, column) in zip(axes.flat, CONFIG["national_vars"].items()):
    ax.plot(national.index, national[column], color=tab10(0), linewidth=1.1)
    ax.set_title(label)
fig.suptitle("Figure 8. National series: real prices, uncertainty indexes, industrial production")
fig.tight_layout()
saved.append(save_figure(fig, "fig08_national_series", CONFIG["figure_folder"]))
plt.show()

for label in ["Coincident index", "Retail price (real)"]:
    column = CONFIG["state_vars"][label]
    fig, ax = plt.subplots(figsize=(10, 4))
    for state in states:
        ax.plot(state_tables[state].index, state_tables[state][column],
                color=COLORS[state], linewidth=1.1, label=state)
    ax.legend(ncol=4, fontsize=8)
    ax.set_title(f"Figure 9. {label} by state")
    fig.tight_layout()
    saved.append(save_figure(fig, f"fig09_{column}", CONFIG["figure_folder"]))
    plt.show()


# %% 10. Figure 10: Composition of Renewable Generation
#
# Shares of each source in total REC. This is the visual answer to the
# composition question: when does one source overtake another, and do
# the changes line up with policy dates? Negative values (hydro in New
# Mexico) are set to zero for the plot only.

fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey=True)
for ax, state in zip(axes.flat, states):
    t = state_tables[state]
    shares = pd.DataFrame({label: t[col] / t[CONFIG["rec_total"]]
                           for label, col in CONFIG["component_vars"].items()}).clip(lower=0)
    ax.stackplot(shares.index, shares.T.values, labels=shares.columns)
    ax.set_title(state)
    ax.set_ylim(0, 1)
axes.flat[0].legend(fontsize=7, loc="lower left")
fig.suptitle("Figure 10. Share of each source in renewable generation")
fig.tight_layout()
saved.append(save_figure(fig, "fig10_composition", CONFIG["figure_folder"]))
plt.show()


# %% Script Complete -- Summary

print("\n" + "=" * 65)
print("SCRIPT 03 SUMMARY -- VISUAL INSPECTION AND SEASONALITY")
print("=" * 65)
print("Seasonality reading by series (Table 4):")
for reading, group in table4.groupby("Reading"):
    names = ", ".join(f"{v}-{st}" for v, st in zip(group["Variable"], group["State"]))
    print(f"  {reading}:\n    {names}")
print(f"\nFigures saved: {len(saved)} in {CONFIG['figure_folder']}")
print(f"Total script runtime: {time.time() - script_start:.1f} sec")
print("=" * 65)
print("BEFORE YOU LEAVE:")
print("  1. Save this script")
print("  2. git add . / git commit -m \"Script 03: visual inspection and seasonality\" / git push")
print("  3. Update README.md if you added new files or changed structure")
print("=" * 65)
