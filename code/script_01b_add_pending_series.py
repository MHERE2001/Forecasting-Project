"""
Project Script 01b: Complete the Two Pending State Series
==========================================================

Fills the two columns that were still empty in state_monthly.csv:

  coincident_index    Philadelphia Fed state coincident indexes, from
                      FRED (TXPHCI, NMPHCI, AZPHCI, CAPHCI).
  retail_price_real   retail_price_cents_kwh deflated by the CPI
                      (FRED series CPIAUCSL), expressed in dollars of
                      the base period chosen in CONFIG.

and adds three columns to the national table:

  wti_real_usd_bbl, henry_hub_real_usd_mmbtu   nominal prices deflated
                      by the same CPI, so every price in the project is real.
  industrial_production   Federal Reserve industrial production index
                      (FRED series INDPRO), the growth proxy used by Tao
                      et al. (2025) and Shafiullah et al. (2021).

The FRED downloads need an internet connection and no API key. The
script saves a dated backup of the original table, writes the
completed table, and records the access date of each source.

Run this script section by section (recommended: in Positron, run cell
by cell using the '# %%' markers), or top to bottom as a single script.
"""

# %%
import os
from pathlib import Path
import shutil

import pandas as pd


# %% CONFIG -- everything you might want to change lives here

CONFIG = {
    # EDIT: where the project folder lives on your machine.
    "project_folder": str(Path(__file__).resolve().parent.parent),
    "state_file": os.path.join("data", "clean", "state_monthly.csv"),
    "national_file": os.path.join("data", "clean", "national_monthly.csv"),
    "output_folder": "output",

    # Value of the 'state' column -> FRED coincident index series.
    "coincident_series": {"TX": "TXPHCI", "NM": "NMPHCI",
                          "AZ": "AZPHCI", "CA": "CAPHCI"},
    "cpi_series": "CPIAUCSL",
    "industrial_production_series": "INDPRO",

    # Real prices are expressed in dollars of this month (the memo must
    # say which base period was used).
    "cpi_base_period": "2001-01",

    "fred_url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}",
}

os.chdir(CONFIG["project_folder"])
os.makedirs(CONFIG["output_folder"], exist_ok=True)


# %% Functions (called more than once below)

def read_fred(series_id):
    """Download one monthly FRED series as a pd.Series indexed by month start.

    Parameters
    ----------
    series_id : str
        The FRED series code, for example "CPIAUCSL".

    Returns
    -------
    pd.Series
        The series, named after its code, with a month-start date index.
    """
    url = CONFIG["fred_url"].format(series=series_id)
    try:
        raw = pd.read_csv(url)
    except Exception as error:
        print(f"Could not download {series_id} from FRED.")
        print("Check your internet connection and that the series code is right.")
        print(f"\nOriginal error: {error}")
        raise
    date_col, value_col = raw.columns[0], raw.columns[1]
    out = pd.Series(pd.to_numeric(raw[value_col], errors="coerce").values,
                    index=pd.to_datetime(raw[date_col]), name=series_id)
    return out.asfreq("MS")


# %% 1. Load the State Table and Back It Up

state_path = CONFIG["state_file"]
state = pd.read_csv(state_path, parse_dates=["date"])
print(f"Loaded {len(state)} rows from {state_path}")

stamp = pd.Timestamp.today().strftime("%Y%m%d")
backup_path = state_path.replace(".csv", f"_backup_{stamp}.csv")
shutil.copy(state_path, backup_path)
print(f"Backup saved to {backup_path}")

unknown = set(state["state"].unique()) - set(CONFIG["coincident_series"])
if unknown:
    raise ValueError(f"States without a FRED series in CONFIG: {sorted(unknown)}. "
                     "Edit CONFIG['coincident_series'] to match the 'state' column.")

if state["retail_price_cents_kwh"].notna().sum() == 0:
    raise ValueError("retail_price_cents_kwh is empty: the nominal price must be "
                     "downloaded (EIA Form EIA-861M) before it can be deflated.")


# %% 2. Coincident Index

access_log = []
frames = []
for st, series_id in CONFIG["coincident_series"].items():
    index = read_fred(series_id)
    access_log.append((series_id, pd.Timestamp.today().date()))
    frame = index.rename("coincident_index").rename_axis("date").reset_index()
    frame["state"] = st
    frames.append(frame)
    print(f"{series_id}: {index.first_valid_index():%Y-%m} to "
          f"{index.last_valid_index():%Y-%m}, {index.notna().sum()} months")
coincident = pd.concat(frames)


# %% 3. CPI and Real Retail Price

cpi = read_fred(CONFIG["cpi_series"])
access_log.append((CONFIG["cpi_series"], pd.Timestamp.today().date()))

# A single missing CPI month (the BLS did not publish October 2025) would
# leave one empty month in every real series. Interior gaps of one month
# are filled by linear interpolation and recorded in the access log.
cpi_gaps = cpi[cpi.isna() & (cpi.index >= pd.Timestamp(CONFIG["cpi_base_period"]))]
cpi_gaps = cpi_gaps[cpi_gaps.index < cpi.last_valid_index()]
notes = {}
if len(cpi_gaps) > 0:
    gap_text = ", ".join(f"{d:%Y-%m}" for d in cpi_gaps.index)
    print(f"\nCPI has no value for {gap_text}: filled by linear interpolation.")
    cpi = cpi.interpolate(limit=1, limit_area="inside")
    notes[CONFIG["cpi_series"]] = f"missing month(s) interpolated linearly: {gap_text}"
base = cpi.loc[CONFIG["cpi_base_period"]].mean()
deflator = (base / cpi).rename("deflator").rename_axis("date").reset_index()
print(f"\nCPI base ({CONFIG['cpi_base_period']}) = {base:.3f}; "
      f"last CPI month: {cpi.last_valid_index():%Y-%m}")


# %% 4. Merge, Check, and Save

state = state.drop(columns=["coincident_index", "retail_price_real"], errors="ignore")
state = state.merge(coincident, on=["state", "date"], how="left")
state = state.merge(deflator, on="date", how="left")
state["retail_price_real"] = state["retail_price_cents_kwh"] * state["deflator"]
state = state.drop(columns="deflator")

print(f"\n{'-'*60}")
print("Non-missing months per state after the merge")
print(f"{'-'*60}")
print(state.groupby("state")[["retail_price_cents_kwh", "retail_price_real",
                              "coincident_index"]].count())
print(f"{'-'*60}")
missing = state[["retail_price_real", "coincident_index"]].isna().sum()
if missing.any():
    print("WARNING: months still missing (check the last FRED month against the sample end):")
    print(missing[missing > 0])

state.to_csv(state_path, index=False)
print(f"\nCompleted table saved to {state_path}")


# %% 5. National Table: Real Prices and Industrial Production

national_path = CONFIG["national_file"]
national = pd.read_csv(national_path, parse_dates=["date"])
shutil.copy(national_path, national_path.replace(".csv", f"_backup_{stamp}.csv"))
print(f"\nLoaded {len(national)} rows from {national_path} (backup saved)")

new_cols = ["wti_real_usd_bbl", "henry_hub_real_usd_mmbtu", "industrial_production"]
national = national.drop(columns=[c for c in new_cols if c in national.columns])
national = national.merge(deflator, on="date", how="left")
national["wti_real_usd_bbl"] = national["wti_usd_bbl"] * national["deflator"]
national["henry_hub_real_usd_mmbtu"] = national["henry_hub_usd_mmbtu"] * national["deflator"]
national = national.drop(columns="deflator")

indpro = read_fred(CONFIG["industrial_production_series"])
access_log.append((CONFIG["industrial_production_series"], pd.Timestamp.today().date()))
national = national.merge(
    indpro.rename("industrial_production").rename_axis("date").reset_index(),
    on="date", how="left")

print(national[new_cols].describe().round(2))
print("Missing months:", national[new_cols].isna().sum().to_dict())
national.to_csv(national_path, index=False)
print(f"Completed table saved to {national_path}")

log_path = os.path.join(CONFIG["output_folder"], "fred_access_log.csv")
log = pd.DataFrame(access_log, columns=["series", "access_date"])
log["note"] = log["series"].map(notes).fillna("")
log.to_csv(log_path, index=False)
print(f"Access dates saved to {log_path} (copy them into Table 1 of the memo)")

print("\n" + "=" * 65)
print("BEFORE YOU LEAVE:")
print("  1. Save this script")
print("  2. git add . / git commit -m \"Script 01b: coincident index and real price\" / git push")
print("  3. Update README.md if you added new files or changed structure")
print("=" * 65)
