"""
Script 04: Structural Breaks in Renewable Generation
=====================================================

Follows Lab 3. It uses the course's own functions (run_chow_test,
run_qlr_test and detect_multiple_breaks, now inside functions.py) on
the monthly growth rate of REC in each state, and the Zivot-Andrews
test on the series where the unit root tests left a doubt.

What runs, and why (nothing is run "just in case"):

  1. QLR and recursive Bai-Perron on the seasonally adjusted growth of
     REC, one series per state. These look for changes in the mean
     growth rate, which are changes in the slope of log REC (the kinks
     seen in Figures 2 and 3). Series flagged as seasonal in Table 4
     are STL-adjusted first; the rest are used as they are.
  2. Chow tests at the regulatory dates that the models use (Table 5),
     in the own state. This asks whether mean growth really changed on
     the date of the law.
  3. Zivot-Andrews on the series that satisfy at least one condition:
     Table 3 reads "Contradictory" for the log level, or Figures 2-3
     show a slope change (REC, by state).

Inputs:  data/clean/national_monthly.csv, state_monthly.csv and regulatory_events.csv,
         output/table3_unit_root_tests.csv and output/table4_seasonality_screen.csv.
Outputs: output/table6_structural_breaks.csv, table7_chow_events.csv,
         table8_zivot_andrews.csv, data/clean/break_dates.csv and
         output/figures/fig12_growth_breaks.png.

Needs script_02 (Table 3), script_03 (Table 4) and script_01c
(data/clean/regulatory_events.csv) to have been run.

Run this script section by section in Positron (the '# %%' markers),
or top to bottom as one script.
"""

# %% Setup

import os
from pathlib import Path
import io
import time
import contextlib
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import zivot_andrews

from functions import (load_project_data, save_figure, run_chow_test,
                       run_qlr_test, detect_multiple_breaks)

warnings.simplefilter("ignore", FutureWarning)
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
    "table3_file": os.path.join("output", "table3_unit_root_tests.csv"),
    "table4_file": os.path.join("output", "table4_seasonality_screen.csv"),
    "figure_folder": os.path.join("output", "figures"),
    "output_folder": "output",

    "sample_start": "2001-01-01",
    "sample_end": "2026-04-01",
    "seasonal_period": 12,

    # Lab 3 settings: QLR trimming, and the recursive search's minimum
    # segment size and Bonferroni-style alpha (the course defaults).
    "qlr_trim": 0.15,
    "min_size": 12,
    "alpha_breaks": 0.0005,

    # Chow tests need this many monthly observations on each side.
    "min_months_each_side": 12,
    # A detected break within this many months of a law is "near" it.
    "near_event_months": 12,

    # Zivot-Andrews: break in intercept and trend, lags chosen by AIC.
    "za_regression": "ct",
    "za_maxlag": 12,
    "za_trim": 0.15,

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
    # The series whose growth is searched for breaks (Section 2).
    "break_series": ["REC (incl. hydro)", "REC (excl. hydro)"],
    # The series that Figures 2-3 show with a slope change (Section 4).
    "visual_break_series": ["REC (incl. hydro)"],

    # Needed by load_project_data(); the components are not used here.
    "component_vars": {
        "Hydro": "hydro_kmwh", "Wind": "wind_kmwh",
        "Solar (utility)": "solar_utility_kmwh",
        "Geothermal": "geothermal_kmwh", "Biomass": "biomass_kmwh",
    },
    "fill_missing_components_with_zero": True,
}

os.chdir(CONFIG["project_folder"])
os.makedirs(CONFIG["output_folder"], exist_ok=True)


# %% Helper functions

def silent(function, *args, **kwargs):
    """Run a Lab 3 test without its printed block; return its result."""
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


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
    adjusted = needs_adjustment(table4, label, state)
    if adjusted:
        y = y - STL(y, period=CONFIG["seasonal_period"], robust=True).fit().seasonal
    return y, adjusted


# %% 1. Load the Data and Build the Series

national, state_tables, states = load_project_data(CONFIG)

for key in ["table3_file", "table4_file", "events_file"]:
    if not os.path.exists(CONFIG[key]):
        raise FileNotFoundError(
            f"{CONFIG[key]} not found. Run scripts 01c, 02 and 03 first.")

table3 = pd.read_csv(CONFIG["table3_file"])
table4 = pd.read_csv(CONFIG["table4_file"])
events = pd.read_csv(CONFIG["events_file"], parse_dates=["date"])

# Log levels (adjusted when Table 4 says so), one per series and state.
levels = {}
for state in states:
    for label, column in CONFIG["state_vars"].items():
        y, adjusted = prepare_series(state_tables[state][column], label, state, table4)
        levels[(label, state)] = (y, adjusted)
for label, column in CONFIG["national_vars"].items():
    y, adjusted = prepare_series(national[column], label, "US", table4)
    levels[(label, "US")] = (y, adjusted)

adjusted_list = [f"{label}-{state}" for (label, state), (_, adj) in levels.items() if adj]
print(f"\nSeries STL-adjusted because Table 4 found seasonality: {len(adjusted_list)}")
print(f"Series used as they are (no seasonality): {len(levels) - len(adjusted_list)}")


# %% 2. QLR and Recursive Bai-Perron on REC Growth

print("\n" + "=" * 65)
print("Table 6 -- Breaks in mean REC growth (% per month)")
print("=" * 65)

growth = {}
break_rows = []
break_dates = {}

for label in CONFIG["break_series"]:
    for state in states:
        y, adjusted = levels[(label, state)]
        g = (100 * y.diff()).dropna()
        growth[(label, state)] = g

        qlr = silent(run_qlr_test, g.values, CONFIG["qlr_trim"])
        breaks = silent(detect_multiple_breaks, g.values,
                        CONFIG["min_size"], CONFIG["qlr_trim"],
                        CONFIG["alpha_breaks"])
        dates = [g.index[b] for b in breaks]
        break_dates[(label, state)] = dates

        bounds = [0] + breaks + [len(g)]
        segments = []
        for i in range(len(bounds) - 1):
            part = g.iloc[bounds[i]:bounds[i + 1]]
            segments.append(f"{part.index[0]:%Y-%m} to {part.index[-1]:%Y-%m}: "
                            f"{part.mean():.2f}")

        break_rows.append({
            "Series": label, "State": state, "N": len(g), "Adjusted": "STL" if adjusted else "no",
            "QLR break": f"{g.index[qlr['break_index']]:%Y-%m}",
            "QLR F": qlr["f_stat"], "QLR p": qlr["p_value"],
            "Breaks found": len(breaks),
            "Break dates": ", ".join(f"{d:%Y-%m}" for d in dates) or "none",
            "Mean growth by segment": " | ".join(segments),
        })

table6 = pd.DataFrame(break_rows)
table6.round(4).to_csv(os.path.join(CONFIG["output_folder"],
                                    "table6_structural_breaks.csv"), index=False)
print(table6.drop(columns=["Mean growth by segment"]).round(4).to_string(index=False))
print("\nMean growth by segment (% per month):")
for _, r in table6.iterrows():
    print(f"  {r['Series']:<18}{r['State']}  {r['Mean growth by segment']}")
print("\nThe QLR p-value uses the F distribution, as in Lab 3, so it is only a")
print("guide (the Davies problem). The recursive search uses alpha = "
      f"{CONFIG['alpha_breaks']}.")

# The break dates of the main series, for the model script.
saved = [{"series": label, "state": state, "break_date": f"{d:%Y-%m-%d}"}
         for (label, state), dates in break_dates.items() for d in dates]
pd.DataFrame(saved, columns=["series", "state", "break_date"]).to_csv(
    os.path.join("data", "clean", "break_dates.csv"), index=False)


# %% 3. Chow Tests at the Regulatory Dates

print("\n" + "=" * 65)
print("Table 7 -- Chow tests of mean REC growth at the regulatory dates")
print("=" * 65)

used_events = events[events["role"].isin(["main", "robustness"])]
label = "REC (incl. hydro)"
chow_rows = []

for state in states:
    g = growth[(label, state)]
    own = used_events[used_events["state"].isin([state, "ALL"])]
    for _, e in own.iterrows():
        if e["date"] not in g.index:
            continue
        position = g.index.get_loc(e["date"])
        before, after = position, len(g) - position
        if min(before, after) < CONFIG["min_months_each_side"]:
            continue
        chow = silent(run_chow_test, g.values, position)
        nearest = [(abs((d.year - e["date"].year) * 12 + d.month - e["date"].month), d)
                   for d in break_dates[(label, state)]]
        nearest_text = "none"
        if nearest:
            gap, d = min(nearest, key=lambda pair: pair[0])
            nearest_text = f"{d:%Y-%m} ({gap} months away)"
        chow_rows.append({
            "Event": e["event_id"], "State": state, "Role": e["role"],
            "Month": f"{e['date']:%Y-%m}", "Month confidence": e["month_confidence"],
            "F": chow["f_stat"], "p": chow["p_value"],
            "Mean growth before": g.iloc[:position].mean(),
            "Mean growth after": g.iloc[position:].mean(),
            "Nearest detected break": nearest_text,
        })

table7 = pd.DataFrame(chow_rows)
n_tests = len(table7)
bonferroni = 0.05 / n_tests
table7["Significant at 5%"] = np.where(table7["p"] < 0.05, "yes", "no")
table7["Significant after Bonferroni"] = np.where(table7["p"] < bonferroni, "yes", "no")
table7.round(4).to_csv(os.path.join(CONFIG["output_folder"],
                                    "table7_chow_events.csv"), index=False)
print(table7.round(4).to_string(index=False))
print(f"\n{n_tests} Chow tests were run; the Bonferroni threshold is "
      f"{bonferroni:.4f}.")
print("A change in mean growth at a law's date shows timing, not cause: the")
print("law may follow the projects that were already under way (see NM 2003).")


# %% 4. Zivot-Andrews on the Series That Need It

print("\n" + "=" * 65)
print("Table 8 -- Zivot-Andrews test (unit root against a break in trend)")
print("=" * 65)

level_rows = table3[table3["Transformation"].isin(["log level", "log level, STL-adjusted"])]
contradictory = set(zip(
    level_rows.loc[level_rows["Joint reading"].str.startswith("Contradictory"), "Variable"],
    level_rows.loc[level_rows["Joint reading"].str.startswith("Contradictory"), "State"]))

candidates = {}
for (label, state) in levels:
    reasons = []
    if (label, state) in contradictory:
        reasons.append("ADF and KPSS disagree (Table 3)")
    if label in CONFIG["visual_break_series"] and state != "US":
        reasons.append("slope change in Figures 2-3")
    if reasons:
        candidates[(label, state)] = "; ".join(reasons)

print(f"Series selected: {len(candidates)}")
for (label, state), reason in candidates.items():
    print(f"  {label:<22}{state:<4}{reason}")

za_rows = []
for (label, state), reason in candidates.items():
    y, adjusted = levels[(label, state)]
    try:
        stat, p_value, critical, lags, bp = zivot_andrews(
            y.values, trim=CONFIG["za_trim"], maxlag=CONFIG["za_maxlag"],
            regression=CONFIG["za_regression"], autolag="AIC")
    except Exception as error:
        print(f"  Zivot-Andrews failed for {label}-{state}: {error}")
        continue
    rejects = stat < critical["5%"]
    za_rows.append({
        "Series": label, "State": state, "Reason": reason,
        "ZA stat": stat, "5% critical value": critical["5%"], "p-value": p_value,
        "Lags": lags, "Break date": f"{y.index[bp]:%Y-%m}",
        "Reading": ("Unit root rejected: trend-stationary with a break" if rejects
                    else "Unit root not rejected even with a break"),
    })

table8 = pd.DataFrame(za_rows)
table8.round(3).to_csv(os.path.join(CONFIG["output_folder"],
                                    "table8_zivot_andrews.csv"), index=False)
print()
print(table8.round(3).to_string(index=False))


# %% 5. Figure 12: Growth, Breaks and Laws

main_events = events[events["role"] == "main"]
label = "REC (incl. hydro)"

fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
for ax, state in zip(axes.flat, states):
    g = growth[(label, state)]
    ax.plot(g.index, g.values, color="tab:blue", linewidth=0.8, alpha=0.8)

    breaks = [g.index.get_loc(d) for d in break_dates[(label, state)]]
    bounds = [0] + breaks + [len(g)]
    for i in range(len(bounds) - 1):
        part = g.iloc[bounds[i]:bounds[i + 1]]
        ax.hlines(part.mean(), part.index[0], part.index[-1],
                  color="black", linewidth=1.8, zorder=4)
    for d in break_dates[(label, state)]:
        ax.axvline(d, color="firebrick", linestyle="--", linewidth=1.1)
    for _, e in main_events[main_events["state"] == state].iterrows():
        ax.axvline(e["date"], color="gray", linestyle=":", linewidth=1.1)
        ax.text(e["date"], ax.get_ylim()[1], f" {e['event_id'][3:]}",
                rotation=90, va="top", ha="left", fontsize=7, color="dimgray")
    ax.set_title(state)
    ax.set_ylabel("Growth (% per month)")

fig.suptitle("Figure 12. Mean growth of REC by segment (black), detected breaks "
             "(red) and laws (gray)")
plt.tight_layout()
save_figure(fig, "fig12_growth_breaks", CONFIG["figure_folder"])
plt.show()


# %% 6. Summary

print("\n" + "=" * 65)
print("SCRIPT 04 SUMMARY -- STRUCTURAL BREAKS")
print("=" * 65)

for state in states:
    dates = break_dates[("REC (incl. hydro)", state)]
    text = ", ".join(f"{d:%Y-%m}" for d in dates) or "none"
    print(f"\n{state}: breaks in REC (incl. hydro) growth: {text}")
    own = main_events[main_events["state"] == state]
    for d in dates:
        close = [(abs((d.year - e["date"].year) * 12 + d.month - e["date"].month), e["event_id"])
                 for _, e in own.iterrows()]
        if close:
            gap, name = min(close)
            note = f"near {name} ({gap} months)" if gap <= CONFIG["near_event_months"] \
                else f"no law within {CONFIG['near_event_months']} months (nearest {name}, {gap})"
            print(f"    {d:%Y-%m}: {note}")
    row = table8[(table8["Series"] == "REC (incl. hydro)") & (table8["State"] == state)]
    if not row.empty:
        print(f"    Zivot-Andrews: {row['Reading'].iloc[0]} (break {row['Break date'].iloc[0]})")

print(f"\nChow tests significant at 5%: {(table7['p'] < 0.05).sum()} of {n_tests}; "
      f"after Bonferroni: {(table7['p'] < bonferroni).sum()}")
print(f"Total script runtime: {time.time() - script_start:.1f} sec")

print("\n" + "=" * 65)
print("BEFORE YOU LEAVE:")
print("  1. Save this script")
print('  2. git add . / git commit -m "Script 04: structural breaks" / git push')
print("  3. Update README.md if you added new files or changed structure")
print("=" * 65)

# %% 7. test
import importlib
import functions
importlib.reload(functions)