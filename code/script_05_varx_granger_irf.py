"""
Script 05: VARX, Granger Causality, IRF and FEVD
=================================================

Follows Labs 4 and 5. For each state it estimates a VAR in four
variables, ordered for the Cholesky decomposition as

    uncertainty (EPU, or CPU)  ->  WTI  ->  state activity  ->  REC

where uncertainty enters in log levels (stationary in Table 3), and WTI,
the coincident index and REC enter as monthly growth rates (log
differences x 100), because Table 3 finds them I(1). The regulatory
step dummies of the own state (Table 5, role "main") and the COVID and
Winter Storm Uri pulses are exogenous (the "X" in VARX).

Series that Table 4 flags as seasonal are STL-adjusted first, exactly as
in script 04.

Three specifications run for every state:

    main        EPU, REC including hydro (full output)
    CPU         CPU in place of EPU (robustness)
    excl_hydro  EPU, REC excluding hydro (robustness)

The Johansen test (Lab 5) runs on the four I(1) series in log levels as
a check: rank 0 supports the VAR in differences used here.

Inputs:  data/clean/national_monthly.csv, state_monthly.csv, regulatory_dummies.csv,
         output/table3, table4 and table5.
Outputs: output/table9_granger.csv, table10_var_diagnostics.csv, table11_irf_fevd.csv,
         table12_johansen.csv, var_summary_*.txt and output/figures/fig13, fig14.

Needs scripts 01b, 01c, 02, 03 to have been run.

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
from statsmodels.tsa.api import VAR
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch

from functions import (load_project_data, save_figure,
                       run_granger_causality_grid, check_var_stability,
                       run_johansen_test)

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
    "dummies_file": os.path.join("data", "clean", "regulatory_dummies.csv"),
    "table4_file": os.path.join("output", "table4_seasonality_screen.csv"),
    "figure_folder": os.path.join("output", "figures"),
    "output_folder": "output",

    "sample_start": "2001-01-01",
    "sample_end": "2026-04-01",
    "seasonal_period": 12,

    # The three specifications (see the docstring).
    "specs": [
        {"name": "main", "uncertainty": "EPU", "rec": "REC (incl. hydro)", "detail": True},
        {"name": "CPU", "uncertainty": "CPU", "rec": "REC (incl. hydro)", "detail": False},
        {"name": "excl_hydro", "uncertainty": "EPU", "rec": "REC (excl. hydro)", "detail": False},
    ],

    # VAR settings.
    "max_lags": 6,
    "min_lags": 1,                   # raise to 6 as a robustness check
    "lag_criterion": "aic",          # aic, bic, hqic or fpe
    "irf_periods": 12,
    "irf_mc_reps": 500,
    "irf_signif": 0.05,
    "seed": 123,
    "ljung_box_lags": [6, 12],
    "arch_lags": 12,

    # Johansen check (Lab 5). det_order=1 allows a linear trend, because
    # the log levels of REC, the index and prices trend upward; Lab 5's
    # det_order=0 fits series with no trend of their own (two interest
    # rates). Three lagged differences.
    "johansen_det_order": 1,
    "johansen_k_ar_diff": 2,

    "state_vars": {
        "REC (incl. hydro)": "rec_total_kmwh",
        "REC (excl. hydro)": "rec_nonhydro_kmwh",
        "Retail price (real)": "retail_price_real",
        "Coincident index": "coincident_index",
    },
    "national_vars": {
        "WTI (real)": "wti_real_usd_bbl",
        "EPU": "epu",
        "CPU": "cpu",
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


# %% Helper functions

def silent(function, *args, **kwargs):
    """Run a function without its printed output; return its result."""
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


@contextlib.contextmanager
def hold_plots():
    """Stop plt.show() from opening windows, so a figure can be saved."""
    original_show = plt.show
    plt.show = lambda *args, **kwargs: None
    try:
        yield
    finally:
        plt.show = original_show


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


def monte_carlo_band(irf):
    """95% Monte Carlo band for the orthogonalized IRF.

    A fixed integer seed is NOT passed to statsmodels: some versions
    (0.14) reuse that integer in every replication, so all replications
    are identical and the band collapses to a single line. The seed is
    set once on the generator instead, which keeps the result
    reproducible.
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


# %% 1. Load the Data and Build the Series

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


def build_system(state, spec):
    """The four endogenous variables, in Cholesky order, for one state."""
    unc_name = spec["uncertainty"]
    parts = {
        unc_name: 100 * levels[(unc_name, "US")],
        "WTI": 100 * levels[("WTI (real)", "US")].diff(),
        "Index": 100 * levels[("Coincident index", state)].diff(),
        "REC": 100 * levels[(spec["rec"], state)].diff(),
    }
    data = pd.concat(parts, axis=1).dropna()
    return data.asfreq("MS")


def build_exog(state, index):
    """Own-state main-event step dummies plus the COVID and Uri pulses."""
    own = events[(events["role"] == "main") & (events["state"] == state)]
    wanted = [f"d_{e}" for e in own["event_id"]] + ["p_covid", "p_uri"]
    table = dummies[dummies["state"] == state].set_index("date")
    table = table.reindex(index)[[c for c in wanted if c in table.columns]]
    constant = [c for c in table.columns if table[c].nunique() < 2]
    if constant:
        print(f"  Dropped (no variation in this sample): {', '.join(constant)}")
    return table.drop(columns=constant)


# %% 2. Estimate the VARX for Every State and Specification

granger_rows, diagnostic_rows, irf_rows = [], [], []
irf_store = {}
summaries = {}

for spec in CONFIG["specs"]:
    detail = spec["detail"]
    print("\n" + "#" * 65)
    print(f"# Specification: {spec['name']}  "
          f"(uncertainty = {spec['uncertainty']}, {spec['rec']})")
    print("#" * 65)

    for state in states:
        data = build_system(state, spec)
        exog = build_exog(state, data.index)
        names = list(data.columns)
        unc_name, rec_idx = names[0], names.index("REC")

        print(f"\n--- {state}: {len(data)} months "
              f"({data.index[0]:%Y-%m} to {data.index[-1]:%Y-%m}), "
              f"{exog.shape[1]} exogenous dummies ---")

        model = VAR(data, exog=exog)
        selection = model.select_order(maxlags=CONFIG["max_lags"])
        if detail:
            print(selection.summary())
        lag = max(CONFIG["min_lags"], selection.selected_orders[CONFIG["lag_criterion"]])
        fit = model.fit(lag)
        print(f"Lag order chosen by {CONFIG['lag_criterion'].upper()}: {lag}")

        if detail:
            with open(os.path.join(CONFIG["output_folder"],
                                   f"var_summary_{state}.txt"), "w") as handle:
                handle.write(str(fit.summary()))

        # Stability (Lab 4): the class function prints the roots and draws
        # the circle; the figure is saved instead of shown.
        if detail:
            with hold_plots():
                stability = check_var_stability(fit.coefs)
                circle = plt.gcf()
            circle.suptitle(f"{state}: VAR roots against the unit circle")
            save_figure(circle, f"fig13_var_roots_{state}", CONFIG["figure_folder"])
            plt.close(circle)
            max_modulus, is_stable = stability["max_modulus"], stability["is_stable"]
        else:
            max_modulus = 1 / np.abs(fit.roots).min()
            is_stable = max_modulus < 1
            print(f"Largest root modulus: {max_modulus:.4f} "
                  f"({'stable' if is_stable else 'NOT stable'})")

        # Residual diagnostics: Ljung-Box in every equation, ARCH-LM in REC.
        lb_min = {}
        for col in names:
            lb = acorr_ljungbox(fit.resid[col], lags=CONFIG["ljung_box_lags"],
                                return_df=True)
            lb_min[col] = lb["lb_pvalue"].min()
        arch_p = het_arch(fit.resid["REC"], nlags=CONFIG["arch_lags"])[1]
        print("Ljung-Box, lowest p by equation: "
              + ", ".join(f"{c} {p:.3f}" for c, p in lb_min.items()))
        print(f"ARCH-LM on the REC equation: p = {arch_p:.4f} "
              f"({'ARCH effects' if arch_p < 0.05 else 'no ARCH effects'})")

        # Granger causality (Lab 4 grid).
        if detail:
            granger = run_granger_causality_grid(fit, names)
        else:
            granger = silent(run_granger_causality_grid, fit, names)
        for (cause, effect), result in granger.items():
            granger_rows.append({
                "Spec": spec["name"], "State": state, "Cause": cause,
                "Effect": effect, "F": result["F_stat"], "p": result["p_value"]})

        # Impulse responses (Cholesky, one-standard-deviation shocks).
        irf = fit.irf(CONFIG["irf_periods"])
        response = irf.orth_irfs[:, rec_idx, 0]
        lower, upper = monte_carlo_band(irf)
        lo, hi = lower[:, rec_idx, 0], upper[:, rec_idx, 0]
        if np.mean(hi - lo) < 1e-6:
            print("WARNING: the Monte Carlo band has zero width; do not read it.")
        excludes_zero = [h for h in range(1, len(response)) if lo[h] > 0 or hi[h] < 0]
        peak_h = int(np.argmax(np.abs(response)))
        irf_store[(spec["name"], state)] = (response, lo, hi)

        # Forecast error variance decomposition of REC.
        fevd = fit.fevd(CONFIG["irf_periods"])
        shares = fevd.decomp[rec_idx]            # (horizon, shock)
        share_unc = [100 * shares[h - 1, 0] for h in (1, 6, 12)]

        irf_rows.append({
            "Spec": spec["name"], "State": state,
            "Peak response of REC to uncertainty (pp)": response[peak_h],
            "Peak horizon (months)": peak_h,
            "Cumulative 12-month response (pp)": response.sum(),
            "Horizons with 95% band excluding zero": (
                ", ".join(map(str, excludes_zero)) or "none"),
            "FEVD: uncertainty share of REC, h=1 (%)": share_unc[0],
            "FEVD: uncertainty share of REC, h=6 (%)": share_unc[1],
            "FEVD: uncertainty share of REC, h=12 (%)": share_unc[2],
            "FEVD: own share of REC, h=12 (%)": 100 * shares[11, rec_idx],
        })

        p_u_to_r = granger[(unc_name, "REC")]["p_value"]
        p_r_to_u = granger[("REC", unc_name)]["p_value"]
        diagnostic_rows.append({
            "Spec": spec["name"], "State": state, "N": len(data), "Lags": lag,
            "Largest root": max_modulus, "Stable": "yes" if is_stable else "NO",
            "Ljung-Box lowest p (REC)": lb_min["REC"],
            "Ljung-Box lowest p (any equation)": min(lb_min.values()),
            "ARCH-LM p (REC)": arch_p,
            "p: uncertainty -> REC": p_u_to_r,
            "p: REC -> uncertainty": p_r_to_u,
        })
        print(f"Granger: {unc_name} -> REC p = {p_u_to_r:.4f};  "
              f"REC -> {unc_name} p = {p_r_to_u:.4f}")
        print(f"IRF of REC to a {unc_name} shock: peak {response[peak_h]:+.3f} pp "
              f"at month {peak_h}; 12-month cumulative {response.sum():+.3f} pp")

table9 = pd.DataFrame(granger_rows)
table10 = pd.DataFrame(diagnostic_rows)
table11 = pd.DataFrame(irf_rows)
table9.round(4).to_csv(os.path.join(CONFIG["output_folder"], "table9_granger.csv"), index=False)
table10.round(4).to_csv(os.path.join(CONFIG["output_folder"], "table10_var_diagnostics.csv"), index=False)
table11.round(4).to_csv(os.path.join(CONFIG["output_folder"], "table11_irf_fevd.csv"), index=False)


# %% 3. Tables 9-11

print("\n" + "=" * 65)
print("Table 10 -- Lags, stability, residual tests and Granger p-values")
print("=" * 65)
print(table10.round(4).to_string(index=False))

print("\n" + "=" * 65)
print("Table 11 -- Response of REC to an uncertainty shock, and FEVD")
print("=" * 65)
print(table11.round(3).to_string(index=False))

print("\n" + "=" * 65)
print("Table 9 -- Granger causality, main specification (p-values)")
print("=" * 65)
main_granger = table9[table9["Spec"] == "main"]
print(main_granger.pivot_table(index=["State", "Cause"], columns="Effect",
                               values="p").round(4).to_string())


# %% 4. Figure 14: Response of REC to an Uncertainty Shock

fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
for ax, state in zip(axes.flat, states):
    response, lo, hi = irf_store[("main", state)]
    horizon = np.arange(len(response))
    ax.fill_between(horizon, lo, hi, color="tab:blue", alpha=0.2)
    ax.plot(horizon, response, color="tab:blue", linewidth=1.6)
    ax.axhline(0, color="gray", linewidth=0.8, linestyle="--")
    ax.set_title(state)
    ax.set_ylabel("REC growth (pp)")
    ax.set_xlabel("Months after the shock")
fig.suptitle("Figure 14. Response of REC growth to a one-s.d. EPU shock "
             "(Cholesky, 95% band)")
plt.tight_layout()
save_figure(fig, "fig14_irf_rec_to_epu", CONFIG["figure_folder"])
plt.show()


# %% 5. Johansen Cointegration Check (Lab 5)

johansen_rows = []
for state in states:
    system = pd.concat({
        "REC": levels[("REC (incl. hydro)", state)],
        "WTI": levels[("WTI (real)", "US")],
        "Index": levels[("Coincident index", state)],
        "Price": levels[("Retail price (real)", state)],
    }, axis=1).dropna()
    johansen = run_johansen_test(system.values, list(system.columns),
                                 det_order=CONFIG["johansen_det_order"],
                                 k_ar_diff=CONFIG["johansen_k_ar_diff"])
    result = johansen["result"]
    johansen_rows.append({
        "State": state, "N": len(system),
        "Trace stat (r=0)": result.lr1[0], "95% critical value (r=0)": result.cvt[0, 1],
        "Trace stat (r<=1)": result.lr1[1], "95% critical value (r<=1)": result.cvt[1, 1],
        "Suggested rank": johansen["suggested_rank"],
    })

table12 = pd.DataFrame(johansen_rows)
table12.round(3).to_csv(os.path.join(CONFIG["output_folder"], "table12_johansen.csv"), index=False)
print("\nTable 12 -- Johansen test summary")
print(table12.round(3).to_string(index=False))


# %% 6. Summary

print("\n" + "=" * 65)
print("SCRIPT 05 SUMMARY -- VARX, GRANGER, IRF, FEVD")
print("=" * 65)

main = table10[table10["Spec"] == "main"].set_index("State")
imp = table11[table11["Spec"] == "main"].set_index("State")
coint = table12.set_index("State")

for state in states:
    print(f"\n{state}: {int(main.loc[state, 'Lags'])} lags, "
          f"stable = {main.loc[state, 'Stable']}, "
          f"largest root {main.loc[state, 'Largest root']:.3f}")
    print(f"   Granger EPU -> REC p = {main.loc[state, 'p: uncertainty -> REC']:.4f}; "
          f"REC -> EPU p = {main.loc[state, 'p: REC -> uncertainty']:.4f}")
    print(f"   IRF: 12-month cumulative response of REC = "
          f"{imp.loc[state, 'Cumulative 12-month response (pp)']:+.2f} pp; "
          f"band excludes zero at months "
          f"{imp.loc[state, 'Horizons with 95% band excluding zero']}")
    print(f"   FEVD: EPU explains "
          f"{imp.loc[state, 'FEVD: uncertainty share of REC, h=12 (%)']:.1f}% of REC "
          f"forecast error variance at 12 months")
    print(f"   Residuals: Ljung-Box lowest p (REC) = "
          f"{main.loc[state, 'Ljung-Box lowest p (REC)']:.3f}; "
          f"ARCH-LM p = {main.loc[state, 'ARCH-LM p (REC)']:.3f}")
    print(f"   Johansen: suggested rank {int(coint.loc[state, 'Suggested rank'])}")

unstable = table10[table10["Stable"] == "NO"]
arch_flag = table10[table10["ARCH-LM p (REC)"] < 0.05]
print(f"\nUnstable systems: {len(unstable)} of {len(table10)}")
print(f"Systems with ARCH effects in the REC equation: {len(arch_flag)} of {len(table10)} "
      f"(GARCH is estimated only where this is flagged)")
print(f"Total script runtime: {time.time() - script_start:.1f} sec")

print("\n" + "=" * 65)
print("BEFORE YOU LEAVE:")
print("  1. Save this script")
print('  2. git add . / git commit -m "Script 05: VARX, Granger, IRF, FEVD" / git push')
print("  3. Update README.md if you added new files or changed structure")
print("=" * 65)
