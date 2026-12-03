"""
Project Script 01c: Regulatory Event Dummies
=============================================

Inputs:   data/clean/regulatory_events.csv  (dated events, with source and
          verification status), data/clean/state_monthly.csv
Outputs:  data/clean/regulatory_dummies.csv  (one row per state and month)
          output/table5_regulatory_events.csv (pre and post months, use in models)
          output/figures/fig11_events_on_rec.png

Builds the variables the project is about: dated indicators of state RPS
enactments, amendments and repeals, plus the federal credit events that
apply to every state, and one-month pulses for COVID and Winter Storm Uri.

  Step dummy  d_<event>  = 0 before the event month, 1 from that month on.
              In a model for monthly growth (log difference) a step dummy
              measures the change in mean growth after the event, which is
              the same object that Bai-Perron finds on the growth series.
  Pulse dummy p_<shock>  = 1 in the shock month only.

Each event has a role in regulatory_events.csv: "main" (state RPS creation,
tightening or repeal), "robustness" (a non-RPS reform or a federal credit
law, used only in robustness checks) or "context" (before the sample, or a
procedural step). An event enters the models only if it leaves enough
months on both sides (CONFIG["min_months_each_side"]); the rest stay in the
table and the figure as documented context.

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

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

pd.set_option('display.precision', 2)
tab10 = plt.get_cmap("tab10")


# %% CONFIG -- everything you might want to change lives here

CONFIG = {
    # EDIT: where the project folder lives on your machine.
    "project_folder": str(Path(__file__).resolve().parent.parent),
    "national_file": os.path.join("data", "clean", "national_monthly.csv"),
    "state_file": os.path.join("data", "clean", "state_monthly.csv"),
    "events_file": os.path.join("data", "clean", "regulatory_events.csv"),
    "dummies_file": os.path.join("data", "clean", "regulatory_dummies.csv"),
    "output_folder": "output",
    "figure_folder": os.path.join("output", "figures"),

    "sample_start": "2001-01-01",
    "sample_end": "2026-04-01",
    "rec_total": "rec_total_kmwh",

    # An event is used in the models only with at least this many months
    # before and after it inside the sample.
    "min_months_each_side": 12,

    # One-month shocks that are not regulatory but must be controlled for.
    "pulses": {"p_covid": "2020-03-01", "p_uri": "2021-02-01"},

    # Needed by functions.load_project_data(); not edited here.
    "component_vars": {
        "Hydro": "hydro_kmwh", "Wind": "wind_kmwh",
        "Solar (utility)": "solar_utility_kmwh",
        "Geothermal": "geothermal_kmwh", "Biomass": "biomass_kmwh",
    },
    "fill_missing_components_with_zero": True,
}

os.chdir(CONFIG["project_folder"])
os.makedirs(CONFIG["figure_folder"], exist_ok=True)

from functions import load_project_data, save_figure


# %% Functions (each is called more than once below)

def step_dummy(index, event_date):
    """Return a 0/1 step dummy that switches on at the event month.

    Parameters
    ----------
    index : pd.DatetimeIndex
        Monthly dates of the sample.
    event_date : str or pd.Timestamp
        First month in which the event is in force.

    Returns
    -------
    pd.Series
        0 before the event month, 1 from the event month on.
    """
    return pd.Series((index >= pd.Timestamp(event_date)).astype(int), index=index)


def months_each_side(index, event_date):
    """Return the sample months before and after an event month."""
    event = pd.Timestamp(event_date)
    return int((index < event).sum()), int((index >= event).sum())


# %% 1. Load the Events and the State Tables

try:
    events = pd.read_csv(CONFIG["events_file"], parse_dates=["date"])
except Exception as error:
    print(f"Could not load {CONFIG['events_file']}.")
    print("Copy regulatory_events.csv into data/clean/ and run this cell again.")
    print(f"\nOriginal error: {error}")
    raise

national, state_tables, states = load_project_data(CONFIG)
index = state_tables[states[0]].index

print(f"\n{len(events)} events loaded; sample {index.min():%Y-%m} to {index.max():%Y-%m}")


# %% 2. Table 5: Events, Months on Each Side, and Use in the Models

rows = []
for _, e in events.iterrows():
    before, after = months_each_side(index, e["date"])
    enough = min(before, after) >= CONFIG["min_months_each_side"]
    if e["role"] == "main" and enough:
        used = "main"
    elif e["role"] == "robustness" and enough:
        used = "robustness"
    else:
        used = "no"
    rows.append({
        "Event": e["event_id"], "State": e["state"], "Month": f"{e['date']:%Y-%m}",
        "Type": e["type"], "Direction": e["direction"],
        "Months before": before, "Months after": after,
        "Role": e["role"], "Used in models": used,
        "Month confidence": e["month_confidence"], "Source": e["source_1_url"],
    })
table5 = pd.DataFrame(rows)
table5.to_csv(os.path.join(CONFIG["output_folder"], "table5_regulatory_events.csv"),
              index=False)
print(table5.drop(columns=["Source"]).to_string(index=False))

# Discussion: Which events leave too few months after (the 2026 repeal
# in Arizona, the 2025 federal law)? They stay in the table and the
# figure, but a dummy estimated from a handful of months would only
# pick up noise.


# %% 3. Build the Dummies

panel = []
for state in states:
    table = pd.DataFrame(index=index)
    table["state"] = state
    used_ids = set(table5.loc[table5["Used in models"] != "no", "Event"])
    applicable = events[events["state"].isin([state, "ALL"])
                        & events["event_id"].isin(used_ids)]
    for _, e in applicable.iterrows():
        table[f"d_{e['event_id']}"] = step_dummy(index, e["date"])
    for name, month in CONFIG["pulses"].items():
        table[name] = (index == pd.Timestamp(month)).astype(int)
    panel.append(table.rename_axis("date").reset_index())

dummies = pd.concat(panel, ignore_index=True)
dummies = dummies.fillna(0)
event_columns = [c for c in dummies.columns if c.startswith(("d_", "p_"))]
dummies[event_columns] = dummies[event_columns].astype(int)
dummies.to_csv(CONFIG["dummies_file"], index=False)
print(f"\nSaved {len(dummies)} rows and {len(event_columns)} dummy columns "
      f"to {CONFIG['dummies_file']}")
print(dummies.groupby("state")[event_columns].sum().T.to_string())

# Discussion: The table above counts the months equal to 1. A step dummy
# should have many months on both sides of zero; a pulse should show 1.


# %% 4. Figure 11: Events on the Log of REC
#
# What to look for: whether the take-off of renewable generation comes
# before, with, or after the legislation. A rise that starts years after
# the law points to other drivers (prices, federal credits, transmission);
# a rise that follows the law is the visual case for a policy effect.

fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), sharex=True)
for ax, state in zip(axes.flat, states):
    y = np.log(state_tables[state][CONFIG["rec_total"]])
    ax.plot(y.index, y, color=tab10(0), linewidth=1.1)
    inside = events[events["state"].isin([state, "ALL"]) & (events["date"] >= index.min())]
    for _, e in inside.iterrows():
        own = e["state"] == state
        ax.axvline(e["date"], color=tab10(3) if own else "gray",
                   linestyle="--" if own else ":", linewidth=1.0)
        ax.text(e["date"], ax.get_ylim()[1], e["event_id"].replace("US_", ""),
                rotation=90, va="top", ha="right", fontsize=6,
                color=tab10(3) if own else "gray")
    ax.set_title(state)
    ax.set_ylabel("log REC")
fig.suptitle("Figure 11. Log of renewable generation and regulatory events "
             "(red: state; gray: federal)")
fig.tight_layout()
path = save_figure(fig, "fig11_events_on_rec", CONFIG["figure_folder"])
plt.show()


# %% Script Complete -- Summary

print("\n" + "=" * 65)
print("SCRIPT 01c SUMMARY -- REGULATORY DUMMIES")
print("=" * 65)
print(f"Events in the table:      {len(table5)}")
for level in ["main", "robustness"]:
    chosen = table5[table5["Used in models"] == level]
    print(f"\nUsed as {level} ({len(chosen)}):")
    for state in states + ["ALL"]:
        names = ", ".join(chosen.loc[chosen["State"] == state, "Event"])
        if names:
            print(f"  {state:<4}{names}")
unverified = table5[(table5["Used in models"] != "no")
                    & (table5["Month confidence"] != "High")]
print(f"\nEvents used whose month is not High confidence: {len(unverified)}")
for _, r in unverified.iterrows():
    print(f"  {r['Event']:<12}{r['Month']}  ({r['Month confidence']})")
print(f"\nDummies saved to: {CONFIG['dummies_file']}")
print(f"Figure saved to:  {path}")
print("=" * 65)
print("BEFORE YOU LEAVE:")
print("  1. Save this script")
print("  2. git add . / git commit -m \"Script 01c: regulatory dummies\" / git push")
print("  3. Update README.md if you added new files or changed structure")
print("=" * 65)
