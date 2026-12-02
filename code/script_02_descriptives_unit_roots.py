"""
Project Script 02: Descriptive Statistics and Unit Root Tests
==============================================================

Loads the national and state monthly tables, checks the REC columns
against each other, checks which series can be logged, builds the full
summary-statistics table (Table 2), and runs ADF and KPSS on log
levels, first differences, and seasonal differences, with and without
an STL seasonal adjustment, for every state and variable.

Follows the structure of Labs 1, 2, 4 and 5: a CONFIG block at the
top, functions with docstrings for anything called more than once,
f-string output, and a closing summary.

Run this script section by section (recommended: in Positron, run cell
by cell using the '# %%' markers), or top to bottom as a single script.
Inputs:  data/clean/national_monthly.csv, data/clean/state_monthly.csv
Outputs: output/table2_summary_stats.csv, output/table3_unit_root_tests.csv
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
import time
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.tsa.seasonal import STL
from statsmodels.tools.sm_exceptions import InterpolationWarning

warnings.simplefilter("ignore", InterpolationWarning)  # KPSS p-value table bounds
warnings.simplefilter("ignore", FutureWarning)         # statsmodels return-type notices
pd.set_option('display.precision', 2)
script_start = time.time()


# %% CONFIG -- everything you might want to change lives here

CONFIG = {
    # EDIT: where the project folder lives on your machine.
    "project_folder": r"C:\Users\meche\Documents\Python_Project",

    # EDIT: the two clean tables.
    "national_file": os.path.join("data", "clean", "national_monthly.csv"),
    "state_file": os.path.join("data", "clean", "state_monthly.csv"),

    # Common sample (memo: January 2001 to April 2026, 304 months).
    "sample_start": "2001-01-01",
    "sample_end": "2026-04-01",

    # Label shown in the tables -> column name in the CSV.
    "national_vars": {
        "WTI": "wti_usd_bbl",
        "Henry Hub": "henry_hub_usd_mmbtu",
        "EPU": "epu",
        "CPU": "cpu",
        "GPR": "gpr",
    },
    "state_vars": {
        "REC (incl. hydro)": "rec_total_kmwh",
        "REC (excl. hydro)": "rec_nonhydro_kmwh",
        "Retail price (real)": "retail_price_real",
        "Coincident index": "coincident_index",
    },
    "component_vars": {
        "Hydro": "hydro_kmwh",
        "Wind": "wind_kmwh",
        "Solar (utility)": "solar_utility_kmwh",
        "Geothermal": "geothermal_kmwh",
        "Biomass": "biomass_kmwh",
    },

    "seasonal_period": 12,
    "output_folder": "output",
}

os.chdir(CONFIG["project_folder"])
os.makedirs(CONFIG["output_folder"], exist_ok=True)


# %% Functions (each is called more than once below)

def seasonally_adjust(y, period):
    """Remove the STL seasonal component from a series (in logs)."""
    return y - STL(y, period=period, robust=True).fit().seasonal


def joint_conclusion(adf_rejects, kpss_rejects):
    """Read ADF and KPSS together, following the course table."""
    if adf_rejects and not kpss_rejects:
        return "Stationary (both agree)"
    if not adf_rejects and kpss_rejects:
        return "Unit root (both agree)"
    if adf_rejects and kpss_rejects:
        return "Contradictory: near-integrated or break"
    return "Contradictory: insufficient information"


def run_unit_root_tests(x, regression):
    """Run ADF (H0: unit root) and KPSS (H0: stationary) on one series.

    Parameters
    ----------
    x : pd.Series
        The series to test.
    regression : str
        "ct" (constant + trend) or "c" (constant only), used in both tests.

    Returns
    -------
    dict
        ADF statistic, lags and 5% critical value; KPSS statistic at the
        automatic bandwidth and at half and double that bandwidth; the
        KPSS 5% critical value; and the joint reading of both tests.
    """
    x = x.dropna()
    adf_stat, _, adf_lags, _, adf_crit, _ = adfuller(
        x, regression=regression, autolag="AIC")
    kpss_stat, _, kpss_lags, kpss_crit = kpss(
        x, regression=regression, nlags="auto")
    kpss_half = kpss(x, regression=regression, nlags=max(1, kpss_lags // 2))[0]
    kpss_double = kpss(x, regression=regression,
                       nlags=min(kpss_lags * 2, len(x) - 1))[0]

    return {
        "ADF stat": adf_stat, "ADF lags": adf_lags, "ADF cv 5%": adf_crit["5%"],
        "KPSS auto": kpss_stat, "KPSS x0.5": kpss_half, "KPSS x2": kpss_double,
        "KPSS cv 5%": kpss_crit["5%"],
        "Joint reading": joint_conclusion(adf_stat < adf_crit["5%"],
                                          kpss_stat > kpss_crit["5%"]),
    }


def load_table(path, label):
    """Read a clean CSV with a 'date' column, with a helpful error."""
    try:
        table = pd.read_csv(path, parse_dates=["date"])
    except Exception as error:
        print(f"Could not load the {label} table from {path}.")
        print("Check CONFIG['project_folder'], the file path, and that the")
        print("file has a column named 'date'.")
        print(f"\nOriginal error: {error}")
        raise
    print(f"Loaded {len(table)} rows from {path}")
    return table


# %% 1. Load the Data

national = load_table(CONFIG["national_file"], "national")
state_long = load_table(CONFIG["state_file"], "state")

start, end = CONFIG["sample_start"], CONFIG["sample_end"]
national = national.set_index("date").loc[start:end]
national.index.freq = "MS"

states = sorted(state_long["state"].unique())
state_tables = {}
for state in states:
    table = state_long[state_long["state"] == state].set_index("date").loc[start:end]
    table = table.drop(columns="state")
    table.index.freq = "MS"
    state_tables[state] = table

expected = len(pd.date_range(start, end, freq="MS"))
print(f"\n{'='*58}")
print(f"{'Expected months:':<24}{expected:>10}")
print(f"{'National rows:':<24}{len(national):>10}")
for state in states:
    flag = "" if len(state_tables[state]) == expected else "  <-- CHECK"
    print(f"{'Rows, ' + str(state) + ':':<24}{len(state_tables[state]):>10}{flag}")
print(f"{'='*58}")


# %% 2. Which REC Column Is the Memo's REC?
#
# The state table has two REC totals (rec_thousand_mwh, rec_total_kmwh)
# and an estimate of small-scale solar. The memo defines REC as hydro +
# wind + utility-scale solar + geothermal + biomass. This section checks
# which column matches that definition.

components = ["hydro_kmwh", "wind_kmwh", "solar_utility_kmwh",
              "geothermal_kmwh", "biomass_kmwh"]
nonhydro = [c for c in components if c != "hydro_kmwh"]

print(f"\n{'-'*72}")
print("Largest absolute gap between columns (thousand MWh), by state")
print(f"{'-'*72}")
print(f"{'State':<8}{'rec_thousand - sum':>20}{'rec_total - sum':>18}"
      f"{'nonhydro - sum':>18}")
for state in states:
    t = state_tables[state]
    gap_thousand = (t["rec_thousand_mwh"] - t[components].sum(axis=1)).abs().max()
    gap_total = (t["rec_total_kmwh"] - t[components].sum(axis=1)).abs().max()
    gap_nonhydro = (t["rec_nonhydro_kmwh"] - t[nonhydro].sum(axis=1)).abs().max()
    print(f"{state:<8}{gap_thousand:>20.3f}{gap_total:>18.3f}{gap_nonhydro:>18.3f}")
print(f"{'-'*72}")
print("A gap near 0 means that column equals the sum of the memo's components.")
print("If rec_total differs from rec_thousand by about solar_small_est_kmwh,")
print("rec_total includes small-scale solar and is NOT the memo's REC.")


# %% 3. Which Series Can Be Logged?
#
# A series with any zero or negative value cannot be log-transformed.
# Those series are listed here and skipped in Section 5.

def collect_series():
    """Return a list of (group, variable, state, series), U.S. variables once."""
    items = []
    for label, column in CONFIG["national_vars"].items():
        items.append(("National", label, "US", national[column]))
    for state in states:
        for group, variables in [("State", CONFIG["state_vars"]),
                                 ("Component", CONFIG["component_vars"])]:
            for label, column in variables.items():
                items.append((group, label, state, state_tables[state][column]))
    return items


try:
    items = collect_series()
except KeyError as error:
    print(f"Column not found: {error}")
    print("Edit the column names in CONFIG to match your CSV files.")
    raise

print(f"\n{'-'*64}")
print("Series with zero or negative values (cannot be logged)")
print(f"{'-'*64}")
non_positive = []
for group, label, state, s in items:
    n_bad = int((s <= 0).sum())
    if n_bad > 0:
        non_positive.append((label, state))
        print(f"{label:<22}{state:<6}{n_bad:>4} months, "
              f"{s[s <= 0].index.min():%Y-%m} to {s[s <= 0].index.max():%Y-%m}")
if not non_positive:
    print("None: every series is strictly positive.")
print(f"{'-'*64}")


# %% 4. Table 2: Summary Statistics, All Variables

rows = []
for group, label, state, s in items:
    s = s.dropna()
    rows.append({"Group": group, "Variable": label, "State": state, "N": len(s),
                 "Mean": s.mean(), "Median": s.median(),
                 "Std. dev.": s.std(), "Min": s.min(), "Max": s.max()})
table2 = pd.DataFrame(rows)
table2.round(2).to_csv(os.path.join(CONFIG["output_folder"],
                                    "table2_summary_stats.csv"), index=False)
print(f"\nTable 2 -- Summary statistics, {pd.Timestamp(start):%B %Y} "
      f"to {pd.Timestamp(end):%B %Y}")
print(table2.to_string(index=False, float_format=lambda v: f"{v:,.2f}"))


# %% 5. Table 3: Unit Root Tests
#
# Log levels use constant + trend (the series trend); differences use
# a constant only. Each series is tested raw and after an STL seasonal
# adjustment, because strong seasonality can distort ADF and KPSS.

test_start = time.time()
rows = []
skipped = []
for group, label, state, s in items:
    if (s <= 0).any():
        skipped.append((label, state))
        continue
    y = np.log(s)
    y_sa = seasonally_adjust(y, CONFIG["seasonal_period"])
    versions = [
        ("log level", "ct", y),
        ("log level, STL-adjusted", "ct", y_sa),
        ("first difference", "c", y.diff()),
        ("first difference, STL-adjusted", "c", y_sa.diff()),
        (f"seasonal difference ({CONFIG['seasonal_period']})", "c",
         y.diff(CONFIG["seasonal_period"])),
    ]
    for transformation, spec, x in versions:
        base = {"Variable": label, "State": state,
                "Transformation": transformation, "Spec": spec}
        if np.isclose(x.dropna().std(), 0):
            rows.append({**base, "Joint reading": "Constant series: not tested"})
            continue
        try:
            rows.append({**base, **run_unit_root_tests(x, spec)})
        except Exception as error:
            rows.append({**base, "Joint reading": f"Test failed: {error}"})
test_elapsed = time.time() - test_start

table3 = pd.DataFrame(rows)
table3.round(3).to_csv(os.path.join(CONFIG["output_folder"],
                                    "table3_unit_root_tests.csv"), index=False)
print(table3.round(3).to_string(index=False))
print(f"\nUnit root battery took {test_elapsed:.1f} seconds.")
print(f"Skipped (not strictly positive): {skipped if skipped else 'none'}")

# Discussion: For log levels, which series show "Unit root (both agree)"
# and which show "Contradictory"? The contradictory ones are the ones
# where a structural break is the suspect -- they go to Zivot-Andrews
# and Bai-Perron next.


# %% Script Complete -- Summary

print("\n" + "=" * 65)
print("SCRIPT 02 SUMMARY -- DESCRIPTIVES AND UNIT ROOT TESTS")
print("=" * 65)
levels = table3[table3["Transformation"] == "log level"]
for reading, group in levels.groupby("Joint reading"):
    names = ", ".join(f"{v}-{st}" for v, st in zip(group["Variable"], group["State"]))
    print(f"{reading}:\n  {names}")
print(f"\nSeries that could not be logged: {len(skipped)}")
print(f"Total script runtime: {time.time() - script_start:.1f} sec")
print("=" * 65)
print("BEFORE YOU LEAVE:")
print("  1. Save this script")
print("  2. git add . / git commit -m \"Script 02: descriptives and unit roots\" / git push")
print("  3. Update README.md if you added new files or changed structure")
print("=" * 65)

# %% Script Complete -- test

for state in states:
    t = state_tables[state]
    print(state, (t["rec_thousand_mwh"] - t["rec_nonhydro_kmwh"]).abs().max())