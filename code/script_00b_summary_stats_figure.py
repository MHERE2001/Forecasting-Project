#!/usr/bin/env python3
"""
script_00b_summary_stats_figure.py  (simple data-memo version)
Reads data/clean/state_monthly.csv (from step 1) and writes to output/:
  table1_rec_summary.csv        summary statistics of the main REC series, by state
  table1b_rec_nonhydro.csv      same statistics for non-hydro renewables (robustness)
  figure1_rec_raw.png           raw monthly series by state
Run from the project folder, in the Terminal:
    python code/script_00b_summary_stats_figure.py
Settings you may change are in the block just below.
"""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ------------------------------------------------------------ settings
REC_COL = "rec_total_kmwh"          # main series: wind + solar + geothermal + biomass + hydro
ROBUST_COL = "rec_nonhydro_kmwh"    # robustness series: excludes conventional hydro
SAMPLE_START, SAMPLE_END = "2001-01", "2026-04"   # CPU index ends 2026-04, so all series are cut there
# ----------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output"; OUT.mkdir(exist_ok=True)
NAMES = {"TX": "Texas", "NM": "New Mexico", "AZ": "Arizona", "CA": "California"}

df = pd.read_csv(ROOT / "data" / "clean" / "state_monthly.csv", parse_dates=["date"])
df = df[(df["date"] >= pd.Timestamp(SAMPLE_START + "-01")) & (df["date"] <= pd.Timestamp(SAMPLE_END + "-01"))]
states = [s for s in NAMES if s in df["state"].unique()]


def summary(col):
    """Return observations, mean, median, standard deviation, minimum, maximum, and first and last month of column `col`, for each state."""
    rows = {}
    for s in states:
        x = df.loc[df["state"] == s, ["date", col]].dropna()
        v = x[col]
        rows[NAMES[s]] = {"Observations": v.size, "Mean": v.mean(), "Median": v.median(), "Std. dev.": v.std(),
                          "Minimum": v.min(), "Maximum": v.max(),
                          "First month": x["date"].min().strftime("%Y-%m"), "Last month": x["date"].max().strftime("%Y-%m")}
    return pd.DataFrame(rows).T


t1 = summary(REC_COL)
t1b = summary(ROBUST_COL)
for t, f in [(t1, "table1_rec_summary.csv"), (t1b, "table1b_rec_nonhydro.csv")]:
    t.round(1).to_csv(OUT / f)
print("Table 1. Main REC series (thousand MWh per month), column:", REC_COL)
print(t1.round(1).to_string()); print()
print("Table 1b. Robustness (non-hydro), column:", ROBUST_COL)
print(t1b.round(1).to_string()); print()

fig, axes = plt.subplots(2, 2, figsize=(10, 6.2), sharex=True)
for ax, s in zip(axes.ravel(), states):
    d = df[df["state"] == s]
    ax.plot(d["date"], d[REC_COL], linewidth=1.1, label="All renewables (incl. hydro)")
    ax.plot(d["date"], d[ROBUST_COL], linewidth=1.1, linestyle="--", label="Excluding hydro")
    ax.set_title(NAMES[s]); ax.set_ylabel("Thousand MWh per month"); ax.grid(alpha=0.3)
axes.ravel()[0].legend(fontsize=8, loc="upper left")
fig.suptitle("Figure 1. Monthly renewable net electricity generation by state (raw series)")
fig.text(0.5, 0.01, f"Source: U.S. Energy Information Administration, Electric Power Monthly (API v2), {SAMPLE_START} to {SAMPLE_END}. "
         "Vertical scales differ across panels.", ha="center", fontsize=8)
fig.tight_layout(rect=(0, 0.03, 1, 0.96))
fig.savefig(OUT / "figure1_rec_raw.png", dpi=300)
print("Saved tables and figure to", OUT)
