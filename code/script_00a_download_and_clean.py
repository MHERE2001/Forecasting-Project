#!/usr/bin/env python3
"""
script_00a_download_and_clean.py
Data memo pipeline, step 1: download raw series, save them unmodified in data/raw/,
then build cleaned monthly files in data/clean/.

Folder layout expected (this file lives in code/):
    <project>/code/script_00a_download_and_clean.py
    <project>/data/raw/     <- files exactly as downloaded
    <project>/data/clean/   <- cleaned monthly datasets

Inputs:  EIA API (needs the EIA_API_KEY variable), FRED, EPU, CPU and GPR files; with
         --skip-download, the files already in data/raw/.
Outputs: data/raw/* (unmodified downloads and _access_log.csv),
         data/clean/state_monthly.csv and data/clean/national_monthly.csv.

Setup (once):
    pip install requests pandas openpyxl xlrd
    Get a free key at https://www.eia.gov/opendata/ and set it as an environment variable:
        Windows (PowerShell):  $env:EIA_API_KEY = "your_key"
        Mac/Linux:             export EIA_API_KEY="your_key"
    Never write the key inside this file or commit it to GitHub.

Usage:
    python code/script_00a_download_and_clean.py --list-fuels   # STEP 0a: list EIA fuel-type codes
    python code/script_00a_download_and_clean.py --check-fuels  # STEP 0b: compare codes to avoid double counting
    python code/script_00a_download_and_clean.py                # download + clean
    python code/script_00a_download_and_clean.py --skip-download  # re-clean from existing raw files

IMPORTANT: written without live access to the EIA API. Verify the items marked VERIFY.
"""
import argparse, json, os, sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
RAW, CLEAN = ROOT / "data" / "raw", ROOT / "data" / "clean"
EIA = "https://api.eia.gov/v2"

STATES = ["TX", "NM", "AZ", "CA"]
START = "2001-01"
# Verified with --check-fuels (Jul-2015 and Jul-2023, TX and CA): EIA's REN = HYC+WND+SUN+GEO+BIO,
# AOR = REN - HYC (non-hydro), BIO = WWW+WAS, SUN = SPV+STH, TSN = SUN+DPV. We download the
# non-overlapping components so either definition can be built without a new download.
RENEWABLE_FUELS = ["HYC", "WND", "SUN", "GEO", "BIO", "DPV"]  # DPV = estimated small-scale solar (modeled by EIA)
# Definition used for the main REC series (column rec_thousand_mwh):
#   "nonhydro": wind + utility-scale solar + geothermal + biomass (excludes hydro, as in Carley 2009)
#   "total":    the same plus conventional hydro (EIA's REN; closer to Hu et al. 2025)
# Small-scale solar (DPV) is kept in its own column and never added to either total.
REC_DEFINITION = "nonhydro"
CPI_BASE = "2001-01"  # real prices are expressed in constant January-2001 dollars

FRED_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}"
FRED_COINCIDENT = {s: f"{s}PHCI" for s in STATES}  # Philadelphia Fed state coincident index
# Best-effort file URLs; if one fails, download manually into data/raw/ with the same file name.
EPU_URL = "https://www.policyuncertainty.com/media/US_Policy_Uncertainty_Data.xlsx"
# Climate policy uncertainty: Gavriilidis, Kanzig, Raghavan & Stock (2026), NBER WP 34762. The file name
# carries the release month (cpu_YYYY-MM.xlsx); if this URL 404s, check the repository for a newer name.
CPU_URL = "https://github.com/dkaenzig/Climate-Policy-Uncertainty-Index/raw/refs/heads/main/cpu_2026-05.xlsx"
GPR_URL = "https://www.matteoiacoviello.com/gpr_files/data_gpr_export.xls"                 # VERIFY


def log_access(source, detail):
    """Append one row (UTC time, source, detail) to data/raw/_access_log.csv to record each download."""
    f = RAW / "_access_log.csv"
    new = not f.exists()
    with open(f, "a", encoding="utf-8") as fh:
        if new:
            fh.write("accessed_utc,source,detail\n")
        fh.write(f'{datetime.now(timezone.utc).isoformat(timespec="seconds")},{source},"{detail}"\n')


def month_start(s):
    """Convert date-like values to the first day of their month."""
    return pd.to_datetime(s).dt.to_period("M").dt.to_timestamp()


# ------------------------------------------------------------------ EIA download
def eia_rows(route, params, key):
    """Download every page of one EIA API v2 route (5,000 rows per request) and return all rows as a list of dicts."""
    rows, offset = [], 0
    while True:
        p = dict(params, api_key=key, offset=offset, length=5000)
        r = requests.get(f"{EIA}/{route}", params=p, timeout=90)
        r.raise_for_status()
        resp = r.json()["response"]
        rows += resp["data"]
        offset += 5000
        if offset >= int(resp.get("total", len(rows))):
            return rows


def save_json(rows, name):
    """Save EIA rows, unmodified, as a JSON file in data/raw/."""
    (RAW / name).write_text(json.dumps(rows), encoding="utf-8")


def list_fuels(key):
    """Print the EIA fuel-type codes and names (STEP 0a), to choose which codes to download."""
    r = requests.get(f"{EIA}/electricity/electric-power-operational-data/facet/fueltypeid",
                     params={"api_key": key}, timeout=60)
    r.raise_for_status()
    for f in r.json()["response"]["facets"]:
        print(f"{f.get('id'):6s} {f.get('name')}")


CHECK_IDS = ["REN", "AOR", "HYC", "WND", "SUN", "TSN", "SPV", "STH", "DPV", "GEO",
             "BIO", "OB2", "OBW", "WWW", "WAS", "ORW", "LFG", "MSB", "MLG"]


def check_fuels(key):
    """Prints generation (thousand MWh) for candidate fuel codes so we can see which codes are
    aggregates of others and avoid double counting. Nothing is saved."""
    frames = []
    for per in ["2015-07", "2023-07"]:
        p = {"frequency": "monthly", "start": per, "end": per, "data[0]": "generation",
             "facets[location][]": ["TX", "CA"], "facets[sectorid][]": ["99"],
             "facets[fueltypeid][]": CHECK_IDS}
        frames.append(pd.DataFrame(eia_rows("electricity/electric-power-operational-data/data", p, key)))
    df = pd.concat(frames)
    df["generation"] = pd.to_numeric(df["generation"], errors="coerce")
    t = df.pivot_table(index="fueltypeid", columns=["location", "period"], values="generation", aggfunc="sum")
    print(t.round(1).to_string())
    print()
    for label, parts in {"HYC+WND+SUN+GEO+BIO": ["HYC", "WND", "SUN", "GEO", "BIO"],
                         "HYC+WND+TSN+GEO+BIO": ["HYC", "WND", "TSN", "GEO", "BIO"]}.items():
        print(f"{label:22s}", t.loc[t.index.intersection(parts)].sum().round(1).to_dict())


def download_eia(key):
    """Download generation, retail price, WTI and Henry Hub from the EIA API into data/raw/ and log each access."""
    base = {"frequency": "monthly", "start": START,
            "sort[0][column]": "period", "sort[0][direction]": "asc"}
    # 1. Renewable net generation by state and fuel (thousand MWh), all sectors
    p = dict(base, **{"data[0]": "generation", "facets[location][]": STATES,
                      "facets[sectorid][]": ["99"], "facets[fueltypeid][]": RENEWABLE_FUELS})
    save_json(eia_rows("electricity/electric-power-operational-data/data", p, key), "eia_generation_raw.json")
    log_access("EIA API v2 electric-power-operational-data", f"states={STATES}; fuels={RENEWABLE_FUELS}; sector=99; start={START}")
    # 2. Average retail price by state, all sectors (cents per kWh)
    p = dict(base, **{"data[0]": "price", "facets[stateid][]": STATES, "facets[sectorid][]": ["ALL"]})
    save_json(eia_rows("electricity/retail-sales/data", p, key), "eia_retail_price_raw.json")
    log_access("EIA API v2 retail-sales", f"states={STATES}; sector=ALL; start={START}")
    # 3. WTI and Henry Hub monthly spot prices via legacy series IDs (VERIFY in the EIA API browser)
    for sid, fname in [("PET.RWTC.M", "eia_wti_raw.json"), ("NG.RNGWHHD.M", "eia_henryhub_raw.json")]:
        r = requests.get(f"{EIA}/seriesid/{sid}", params={"api_key": key}, timeout=60)
        r.raise_for_status()
        save_json(r.json()["response"]["data"], fname)
        log_access("EIA API v2 seriesid", sid)


def fetch_file(url, fname, tries=2, timeout=45):
    """Download one file from a URL into data/raw/, trying up to `tries` times; print a warning if it fails."""
    for k in range(tries):
        try:
            r = requests.get(url, timeout=timeout, headers={"User-Agent": "Mozilla/5.0"})
            r.raise_for_status()
            (RAW / fname).write_bytes(r.content)
            log_access(url, fname)
            return
        except Exception as e:
            err = e
    print(f"[WARN] could not download {fname}: {err}\n       Download it manually from the source site into data/raw/{fname}")


def download_other(only=None):
    """Download the FRED, EPU, CPU and GPR files into data/raw/ (all of them, or only those listed in `only`)."""
    todo = only or ["fred", "epu", "cpu", "gpr"]
    if "fred" in todo:
        for sid in ["CPIAUCSL"] + list(FRED_COINCIDENT.values()):
            fetch_file(FRED_CSV.format(sid), f"fred_{sid}.csv")
    if "epu" in todo:
        fetch_file(EPU_URL, "epu_raw.xlsx")
    if "cpu" in todo:
        fetch_file(CPU_URL, "cpu_raw.xlsx")
    if "gpr" in todo:
        fetch_file(GPR_URL, "gpr_raw.xls")


# ------------------------------------------------------------------ cleaning
def clean_state_eia(fname, value_col, out_col, id_col):
    """Read a raw EIA JSON file of state data and return one monthly value per state, named out_col."""
    df = pd.DataFrame(json.loads((RAW / fname).read_text(encoding="utf-8")))
    df[value_col] = pd.to_numeric(df[value_col], errors="coerce")
    df["date"] = month_start(df["period"])
    out = df.groupby([id_col, "date"], as_index=False)[value_col].sum(min_count=1)
    return out.rename(columns={id_col: "state", value_col: out_col})


def clean_generation():
    """Build monthly generation by state and fuel from the raw EIA file, and compute REC with and without hydro."""
    df = pd.DataFrame(json.loads((RAW / "eia_generation_raw.json").read_text(encoding="utf-8")))
    df["generation"] = pd.to_numeric(df["generation"], errors="coerce")
    df["date"] = month_start(df["period"])
    w = df.pivot_table(index=["location", "date"], columns="fueltypeid", values="generation", aggfunc="sum").reset_index()
    comps = [c for c in ["WND", "SUN", "GEO", "BIO"] if c in w]
    w["rec_nonhydro_kmwh"] = w[comps].sum(axis=1, min_count=1)
    w["rec_total_kmwh"] = w[comps + (["HYC"] if "HYC" in w else [])].sum(axis=1, min_count=1)
    w["rec_thousand_mwh"] = w["rec_nonhydro_kmwh" if REC_DEFINITION == "nonhydro" else "rec_total_kmwh"]
    names = {"location": "state", "HYC": "hydro_kmwh", "WND": "wind_kmwh", "SUN": "solar_utility_kmwh",
             "GEO": "geothermal_kmwh", "BIO": "biomass_kmwh", "DPV": "solar_small_est_kmwh"}
    return w.rename(columns=names)


def clean_eia_series(fname, out_col):
    """Read a raw EIA national series (WTI or Henry Hub) and return its date and value columns."""
    df = pd.DataFrame(json.loads((RAW / fname).read_text(encoding="utf-8")))
    df["date"] = month_start(df["period"])
    df[out_col] = pd.to_numeric(df["value"], errors="coerce")
    return df[["date", out_col]].sort_values("date")


def clean_fred(sid, out_col):
    """Read a raw FRED csv and return a monthly date column and one value column named out_col."""
    df = pd.read_csv(RAW / f"fred_{sid}.csv")
    df.columns = ["date", out_col]
    df["date"] = month_start(df["date"])
    df[out_col] = pd.to_numeric(df[out_col], errors="coerce")
    return df


def clean_index_file(fname, out_col, hints, date_cols=("Year", "Month"), sheet=0):
    """Read an Excel index file (EPU, CPU or GPR), find the column that matches `hints`, and return monthly dates and values (None if the file or column is missing)."""
    path = RAW / fname
    if not path.exists():
        print(f"[WARN] {fname} missing; skipping {out_col}")
        return None
    df = pd.read_excel(path, sheet_name=sheet)
    col = next((c for h in hints for c in df.columns if h.lower() in str(c).lower()), None)
    if col is None:
        print(f"[WARN] {fname}: no column matching {hints}. Columns found: {list(df.columns)}")
        return None
    if all(c in df.columns for c in date_cols):
        y, m = pd.to_numeric(df[date_cols[0]], errors="coerce"), pd.to_numeric(df[date_cols[1]], errors="coerce")
        ok = y.notna() & m.notna()
        out = pd.DataFrame({"date": pd.to_datetime(dict(year=y[ok].astype(int), month=m[ok].astype(int), day=1)),
                            out_col: pd.to_numeric(df.loc[ok, col], errors="coerce")})
    else:
        dcol = next((c for c in df.columns if str(c).lower() in ("month", "date")), df.columns[0])
        raw = df[dcol].astype(str)
        if raw.str.match(r"^\d{4}M\d{2}$").mean() > 0.9:  # e.g. 1985M01
            dates = pd.to_datetime(raw.str.replace("M", "-", regex=False), format="%Y-%m", errors="coerce")
        else:
            dates = month_start(df[dcol])
        out = pd.DataFrame({"date": dates, out_col: pd.to_numeric(df[col], errors="coerce")})
    return out.dropna()


def build():
    """Create data/clean/state_monthly.csv and data/clean/national_monthly.csv from the raw files."""
    rec = clean_generation()
    price = clean_state_eia("eia_retail_price_raw.json", "price", "retail_price_cents_kwh", "stateid")
    state = rec.merge(price, on=["state", "date"], how="left")
    if (RAW / "fred_CPIAUCSL.csv").exists():
        cpi = clean_fred("CPIAUCSL", "cpi")
        base = cpi.loc[cpi["date"] == pd.Timestamp(CPI_BASE), "cpi"].iloc[0]
        state = state.merge(cpi, on="date", how="left")
        state["retail_price_real"] = state["retail_price_cents_kwh"] * base / state["cpi"]
        state = state.drop(columns="cpi")
    else:
        print("[WARN] fred_CPIAUCSL.csv missing: retail_price_real left empty")
        state["retail_price_real"] = float("nan")
    cis = [clean_fred(sid, "coincident_index").assign(state=s) for s, sid in FRED_COINCIDENT.items()
           if (RAW / f"fred_{sid}.csv").exists()]
    if cis:
        state = state.merge(pd.concat(cis), on=["state", "date"], how="left")
    else:
        print("[WARN] FRED coincident-index files missing: coincident_index left empty")
        state["coincident_index"] = float("nan")
    state = state.sort_values(["state", "date"])
    state = state[state["date"] >= pd.Timestamp(START + "-01")]
    state.to_csv(CLEAN / "state_monthly.csv", index=False)

    nat = clean_eia_series("eia_wti_raw.json", "wti_usd_bbl").merge(
        clean_eia_series("eia_henryhub_raw.json", "henry_hub_usd_mmbtu"), on="date", how="outer")
    for fname, col, hints, kw in [("epu_raw.xlsx", "epu", ["News_Based", "Three_Component"], {}),
                                  ("cpu_raw.xlsx", "cpu", ["cpu_index_narrow"], {"sheet": "data"}),
                                  ("gpr_raw.xls", "gpr", ["GPR"], {})]:
        s_ = clean_index_file(fname, col, hints, **kw)
        if s_ is not None:
            nat = nat.merge(s_, on="date", how="outer")
    nat = nat.sort_values("date")
    nat[nat["date"] >= pd.Timestamp(START + "-01")].to_csv(CLEAN / "national_monthly.csv", index=False)
    print(f"state_monthly.csv: {len(state)} rows | national_monthly.csv written to {CLEAN}")
    print("Last month per state:\n", state.groupby("state")["date"].max().dt.strftime("%Y-%m"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--list-fuels", action="store_true")
    ap.add_argument("--check-fuels", action="store_true")
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--other-only", action="store_true", help="retry FRED/EPU/CPU/GPR downloads only, then rebuild")
    ap.add_argument("--only", nargs="+", choices=["fred", "epu", "cpu", "gpr"], help="download only these groups, then rebuild")
    a = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True); CLEAN.mkdir(parents=True, exist_ok=True)
    key = os.environ.get("EIA_API_KEY")
    if (a.list_fuels or a.check_fuels or not (a.skip_download or a.other_only or a.only)) and not key:
        sys.exit("Set the EIA_API_KEY environment variable first (see the header of this file).")
    if a.list_fuels:
        list_fuels(key); sys.exit(0)
    if a.check_fuels:
        check_fuels(key); sys.exit(0)
    if a.only:
        download_other(a.only)
    elif a.other_only:
        download_other()
    elif not a.skip_download:
        download_eia(key); download_other()
    build()
