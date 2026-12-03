"""
Script 08: Final Models -- VARX at 5 Lags, VECM, GARCH and Forecast Intervals
==============================================================================

Script 07 diagnosed the VARX of script 05. Its residuals were clean in every
equation and every state only from 5 lags on, so this script re-estimates the
model at 5 lags and then treats what script 07 left open.

    Part A  VARX at 5 lags (main, CPU and excl.-hydro specifications):
            diagnostics, Granger tests with ordinary and Newey-West errors,
            impulse responses and variance decomposition under both
            Cholesky orders.                      -> replaces Tables 9-11
    Part B  VECM for the states where Johansen found cointegration (TX, NM):
            the long-run relation, the speed of adjustment of REC, and a
            test of whether EPU still matters once the error-correction
            term is in the REC equation.
    Part C  GARCH(1,1) errors in the REC equation (CA, NM, TX), the states
            where ARCH-LM found changing variance.
    Part D  Prediction intervals for the 12-month cumulative REC growth
            (residual bootstrap of the VARX) and a check of their coverage.

Inputs:   the same files as script 07 (data/clean/*.csv, regulatory
          events and dummies, output/table4_seasonality_screen.csv).
Outputs:  output/table21 ... table27 (csv) and figures 19 ... 21.

Needs the 'arch' package for Part C (pip install arch). If it is missing,
Part C is skipped with a message and everything else still runs.

Series are seasonally adjusted on the full sample, as in scripts 05 and 07
(this script is about inference and about the width of the intervals; the
real-time forecast comparison is script 06).

Run section by section in Positron (the '# %%' markers) or top to bottom.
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

import contextlib
import io

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy.stats import chi2
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.api import VAR
from statsmodels.tsa.vector_ar.vecm import VECM
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch

from functions import load_project_data, save_figure, run_johansen_test

try:
    from arch import arch_model
    HAVE_ARCH = True
except ImportError:
    HAVE_ARCH = False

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

    # Part A. 5 lags: the first length at which every equation of every
    # state passes Ljung-Box (Table 15 of script 07).
    "var_lags": 5,
    "specs": [
        {"name": "main", "uncertainty": "EPU", "rec": "REC (incl. hydro)"},
        {"name": "CPU", "uncertainty": "CPU", "rec": "REC (incl. hydro)"},
        {"name": "excl_hydro", "uncertainty": "EPU", "rec": "REC (excl. hydro)"},
    ],
    "hac_maxlags": 12,
    "ljung_box_lags": [6, 12],
    "arch_lags": 12,
    "irf_periods": 12,
    "irf_mc_reps": 500,
    "irf_signif": 0.05,
    "seed": 123,
    "alpha": 0.05,

    # Part B (as in script 05).
    "johansen_det_order": 1,
    "johansen_k_ar_diff": 2,
    "vecm_deterministic": "colo",     # constant in the relation, linear trend outside

    # Part C.
    "garch_states": ["CA", "NM", "TX"],
    "garch_distributions": ["normal", "t"],
    "winsor_sd": 3.0,

    # Part D.
    "forecast_steps": 12,
    "forecast_sims": 2000,
    "coverage_origins": 60,           # last 60 months used as forecast origins
    "coverage_sims": 500,
    "interval_levels": [0.80, 0.95],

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
P = CONFIG["var_lags"]


# %% Helper functions

def silent(function, *args, **kwargs):
    """Run a function without its printed output; return its result."""
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


def save_table(table, number, name, digits=4):
    """Round a table, write it to the output folder and return the path."""
    path = os.path.join(CONFIG["output_folder"], f"table{number}_{name}.csv")
    table.round(digits).to_csv(path, index=False)
    return path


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


def fit_ols(y, X, hac=False):
    """OLS, optionally with Newey-West (HAC) standard errors."""
    if hac:
        return sm.OLS(y, X).fit(cov_type="HAC",
                                cov_kwds={"maxlags": CONFIG["hac_maxlags"]})
    return sm.OLS(y, X).fit()


def joint_zero_test(result, names):
    """p-value of the F-test that every coefficient in `names` is zero."""
    text = ", ".join(f"{n} = 0" for n in names)
    return float(np.squeeze(result.f_test(text).pvalue))


def equation_design(data, exog, p, dependent):
    """Design of one VARX equation: p lags of every variable, exog, constant."""
    lags = {f"{c}_L{i}": data[c].shift(i) for c in data.columns for i in range(1, p + 1)}
    X = pd.concat([pd.concat(lags, axis=1), exog], axis=1)
    X = sm.add_constant(X, has_constant="add").dropna()
    return data[dependent].loc[X.index], X


def monte_carlo_band(irf):
    """95% Monte Carlo band for the orthogonalized IRF (see script 05)."""
    np.random.seed(CONFIG["seed"])
    try:
        band = irf.errband_mc(orth=True, repl=CONFIG["irf_mc_reps"],
                              signif=CONFIG["irf_signif"],
                              rng=np.random.default_rng(CONFIG["seed"]))
    except TypeError:          # older statsmodels: no rng argument
        band = irf.errband_mc(orth=True, repl=CONFIG["irf_mc_reps"],
                              signif=CONFIG["irf_signif"])
    return band[0], band[1]


def wald_p(params, cov, names):
    """Chi-square Wald p-value that the parameters in `names` are all zero."""
    idx = [list(params.index).index(n) for n in names]
    b = params.values[idx]
    V = cov.values[np.ix_(idx, idx)]
    return float(chi2.sf(b @ np.linalg.solve(V, b), len(idx)))


# %% 1. Load the Data and Build the Series

national, state_tables, states = load_project_data(CONFIG)

for key in ["table4_file", "events_file", "dummies_file"]:
    if not os.path.exists(CONFIG[key]):
        raise FileNotFoundError(f"{CONFIG[key]} not found. Run scripts 01c and 03 first.")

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
    """The four endogenous variables in Cholesky order (uncertainty first)."""
    unc = spec["uncertainty"]
    parts = {
        unc: 100 * levels[(unc, "US")],
        "WTI": 100 * levels[("WTI (real)", "US")].diff(),
        "Index": 100 * levels[("Coincident index", state)].diff(),
        "REC": 100 * levels[(spec["rec"], state)].diff(),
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


MAIN = CONFIG["specs"][0]
systems = {s: build_system(s, MAIN) for s in states}
exogs = {s: build_exog(s, systems[s].index) for s in states}
print(f"Main system: {len(systems[states[0]])} months per state; VARX lags = {P}")


# %% 2. Part A: VARX at 5 Lags (Tables 21-23, Figure 19)

diag_rows, granger_rows, irf_rows = [], [], []
irf_store = {}
path_rows = []   # month-by-month IRF and FEVD, used by the dashboard (Table 28)

for spec in CONFIG["specs"]:
    unc = spec["uncertainty"]
    for state in states:
        data = build_system(state, spec)
        exog = build_exog(state, data.index)
        names = list(data.columns)
        fit = VAR(data, exog=exog).fit(P)
        rec_i = names.index("REC")

        lb = {c: lowest_ljung_box(fit.resid[c]) for c in names}
        arch_p = het_arch(fit.resid["REC"], nlags=CONFIG["arch_lags"])[1]
        diag_rows.append({
            "Spec": spec["name"], "State": state, "N": len(data), "Lags": P,
            "Largest root modulus": 1 / np.abs(fit.roots).min(),
            "Ljung-Box lowest p (REC)": lb["REC"],
            "Ljung-Box lowest p (any equation)": min(lb.values()),
            "ARCH-LM p (REC)": arch_p,
        })

        for label, effect, cause in [(f"{unc} -> REC", "REC", unc),
                                     (f"REC -> {unc}", unc, "REC")]:
            y, X = equation_design(data, exog, P, effect)
            plain, robust = fit_ols(y, X), fit_ols(y, X, hac=True)
            lag_names = [f"{cause}_L{i}" for i in range(1, P + 1)]
            granger_rows.append({
                "Spec": spec["name"], "State": state, "Test": label,
                "p (VAR Granger F)": fit.test_causality(effect, [cause], kind="f").pvalue,
                "p (Newey-West)": joint_zero_test(robust, lag_names),
            })

        if spec["name"] != "main":
            continue
        for order_label, columns in [("EPU first", names),
                                     ("REC first", ["REC", "Index", "WTI", unc])]:
            ofit = VAR(data[columns], exog=exog).fit(P)
            resp, shock = columns.index("REC"), columns.index(unc)
            irf = ofit.irf(CONFIG["irf_periods"])
            response = irf.orth_irfs[:, resp, shock]
            lower, upper = monte_carlo_band(irf)
            lo, hi = lower[:, resp, shock], upper[:, resp, shock]
            excluded = [h for h in range(len(response)) if lo[h] > 0 or hi[h] < 0]
            fevd = ofit.fevd(CONFIG["irf_periods"]).decomp[resp]
            irf_store[(state, order_label)] = (response, lo, hi)
            for h in range(len(response)):
                row = {"State": state, "Order": order_label, "Month": h,
                       "IRF (pp)": response[h], "Lower 95%": lo[h], "Upper 95%": hi[h]}
                for k, col in enumerate(columns):      # FEVD of REC by shock, months 1-12
                    row[f"FEVD share {col} (%)"] = 100 * fevd[h - 1, k] if h >= 1 else np.nan
                path_rows.append(row)
            irf_rows.append({
                "State": state, "Order": order_label,
                "Response in month 0 (pp)": response[0],
                "Cumulative months 1-12 (pp)": response[1:].sum(),
                "Peak |response| (pp)": np.abs(response).max(),
                "Months with 95% band excluding zero": ", ".join(map(str, excluded)) or "none",
                "FEVD: EPU share of REC, h=1 (%)": 100 * fevd[0, shock],
                "FEVD: EPU share of REC, h=6 (%)": 100 * fevd[5, shock],
                "FEVD: EPU share of REC, h=12 (%)": 100 * fevd[11, shock],
            })

table21, table22, table23 = map(pd.DataFrame, (diag_rows, granger_rows, irf_rows))
save_table(table21, 21, "var5_diagnostics")
save_table(table22, 22, "var5_granger")
save_table(table23, 23, "var5_irf_fevd")
save_table(pd.DataFrame(path_rows), 28, "var5_irf_fevd_paths")

print("\n" + "=" * 65)
print(f"Table 21 -- VARX at {P} lags: stability and residual tests")
print("=" * 65)
print(table21.round(4).to_string(index=False))
print("\n" + "=" * 65)
print("Table 22 -- Granger tests, ordinary (VAR) and Newey-West")
print("=" * 65)
print(table22.round(4).to_string(index=False))
print("\n" + "=" * 65)
print("Table 23 -- Response of REC to an EPU shock under both orders")
print("=" * 65)
print(table23.round(3).to_string(index=False))

fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
for ax, state in zip(axes.flat, states):
    response, lo, hi = irf_store[(state, "EPU first")]
    reversed_response = irf_store[(state, "REC first")][0]
    horizon = np.arange(len(response))
    ax.fill_between(horizon, lo, hi, color="tab:blue", alpha=0.2, label="95% band (EPU first)")
    ax.plot(horizon, response, color="tab:blue", linewidth=1.6, label="EPU first")
    ax.plot(horizon, reversed_response, color="tab:orange", linewidth=1.4,
            linestyle="--", label="REC first")
    ax.axhline(0, color="gray", linewidth=0.8, linestyle="--")
    ax.set_title(state)
    ax.set_ylabel("REC growth (pp)")
    ax.set_xlabel("Months after the shock")
axes[0, 0].legend(fontsize=8)
fig.suptitle(f"Figure 19. Response of REC growth to a one-s.d. EPU shock "
             f"(VARX, {P} lags, Cholesky)")
plt.tight_layout()
save_figure(fig, "fig19_irf_rec_to_epu_5lags", CONFIG["figure_folder"])
plt.show()


# %% 3. Part B: VECM for the States with Cointegration (Table 24)

# The VARX uses growth rates. If REC, the index, WTI and the retail price
# are cointegrated, differencing throws away the long-run relation and the
# REC equation omits the error-correction term. The VECM puts it back. EPU
# is stationary, so it enters as an exogenous variable, not in the
# cointegrating relation.
vecm_rows = []
vecm_resid = {}
for state in states:
    Y = (100 * pd.concat({
        "REC": levels[("REC (incl. hydro)", state)],
        "WTI": levels[("WTI (real)", "US")],
        "Index": levels[("Coincident index", state)],
        "Price": levels[("Retail price (real)", state)],
    }, axis=1).dropna()).asfreq("MS")
    johansen = silent(run_johansen_test, Y.values, list(Y.columns),
                      det_order=CONFIG["johansen_det_order"],
                      k_ar_diff=CONFIG["johansen_k_ar_diff"])
    rank = johansen["suggested_rank"]
    print(f"{state}: Johansen suggested rank {rank}")
    if rank < 1:
        continue

    k = CONFIG["johansen_k_ar_diff"]
    epu = (100 * levels[("EPU", "US")]).rename("EPU").reindex(Y.index)
    exog = pd.concat([epu, build_exog(state, Y.index)], axis=1)
    vecm = VECM(Y, exog=exog, k_ar_diff=k, coint_rank=rank,
                deterministic=CONFIG["vecm_deterministic"]).fit()
    beta = vecm.beta[:, 0]
    alpha_rec, t_alpha_rec = vecm.alpha[0, 0], vecm.tvalues_alpha[0, 0]

    # The REC equation of the VECM by OLS, so Newey-West errors and a joint
    # test on the EPU terms are available. The error-correction term is the
    # first cointegrating vector applied to last month's levels.
    ec = pd.Series(Y.values @ beta, index=Y.index, name="EC_L1").shift(1)
    dY = Y.diff()
    cols = {"EC_L1": ec}
    for i in range(1, k + 1):
        for c in Y.columns:
            cols[f"d{c}_L{i}"] = dY[c].shift(i)
    cols["EPU_L0"] = epu
    for i in range(1, k + 1):
        cols[f"EPU_L{i}"] = epu.shift(i)
    X = pd.concat([pd.concat(cols, axis=1), exog.drop(columns="EPU")], axis=1)
    X["trend"] = np.arange(len(X))
    X = sm.add_constant(X, has_constant="add").dropna()
    y = dY["REC"].loc[X.index]
    epu_names = [f"EPU_L{i}" for i in range(0, k + 1)]

    with_ec = fit_ols(y, X, hac=True)
    without_ec = fit_ols(y, X.drop(columns="EC_L1"), hac=True)
    vecm_resid[state] = with_ec.resid

    row = {
        "State": state, "N": len(y), "Rank": rank,
        "Long-run: WTI": -beta[1] / beta[0], "Long-run: Index": -beta[2] / beta[0],
        "Long-run: Price": -beta[3] / beta[0],
        "Alpha REC (VECM)": alpha_rec, "t(alpha REC)": t_alpha_rec,
        "Alpha REC (OLS, Newey-West)": with_ec.params["EC_L1"],
        "p(alpha REC, Newey-West)": float(with_ec.pvalues["EC_L1"]),
        "p: EPU terms zero, with EC (Newey-West)": joint_zero_test(with_ec, epu_names),
        "p: EPU terms zero, without EC (Newey-West)": joint_zero_test(without_ec, epu_names),
        "Ljung-Box lowest p (REC eq)": lowest_ljung_box(with_ec.resid),
        "ARCH-LM p (REC eq)": het_arch(with_ec.resid, nlags=CONFIG["arch_lags"])[1],
    }
    vecm_rows.append(row)
    print(f"  long-run: REC = {row['Long-run: WTI']:+.2f} WTI {row['Long-run: Index']:+.2f} Index "
          f"{row['Long-run: Price']:+.2f} Price; alpha(REC) = {alpha_rec:+.3f} "
          f"(t = {t_alpha_rec:+.2f})")

table24 = pd.DataFrame(vecm_rows)
if len(table24):
    save_table(table24, 24, "vecm")
    print("\n" + "=" * 65)
    print("Table 24 -- VECM (levels of REC, WTI, index, price; EPU exogenous)")
    print("=" * 65)
    print(table24.round(4).T.to_string(header=False))
else:
    print("No state with cointegration rank >= 1: Table 24 not written.")


# %% 4. Part C: GARCH(1,1) in the REC Equation (Table 25, Figure 20)

# The REC equation of the VARX (5 lags, same regressors) is re-estimated by
# maximum likelihood with GARCH(1,1) errors. Two things are read: whether the
# ARCH effects are gone from the standardized residuals, and whether the EPU
# lags are still jointly zero. Standard errors are the robust (quasi-ML) ones.
# "Winsorized" reruns ARCH-LM after capping residuals at +/- 3 s.d.: if the
# p-value jumps up, the ARCH effect is a few outliers (NM 2003, TX 2008),
# not persistent volatility.
garch_rows = []
garch_vol = {}
if not HAVE_ARCH:
    print("The 'arch' package is not installed: run  pip install arch  and "
          "rerun this section. Part C skipped.")
else:
    for state in [s for s in CONFIG["garch_states"] if s in states]:
        data, exog = systems[state], exogs[state]
        y, X = equation_design(data, exog, P, "REC")
        Xno = X.drop(columns="const")
        ols = fit_ols(y, X, hac=True)
        lag_names = [f"EPU_L{i}" for i in range(1, P + 1)]
        resid = ols.resid
        capped = resid.clip(-CONFIG["winsor_sd"] * resid.std(), CONFIG["winsor_sd"] * resid.std())
        for dist in CONFIG["garch_distributions"]:
            model = arch_model(y, x=Xno, mean="LS", vol="GARCH", p=1, q=1,
                               dist=dist, rescale=False)
            # 2000 iterations: the default limit (100) stopped some fits early.
            res = model.fit(disp="off", update_freq=0, options={"maxiter": 2000})
            if res.convergence_flag != 0:
                print(f"  CHECK: {state} ({dist}) did not converge "
                      f"(flag {res.convergence_flag}); do not interpret alpha and beta.")
            std = res.std_resid.dropna()
            a, b = res.params["alpha[1]"], res.params["beta[1]"]
            garch_rows.append({
                "State": state, "Distribution": dist, "N": len(y),
                "alpha[1]": a, "beta[1]": b, "alpha+beta": a + b,
                "p(alpha[1])": float(res.pvalues["alpha[1]"]),
                "p(beta[1])": float(res.pvalues["beta[1]"]),
                "ARCH-LM p, OLS residuals": het_arch(resid, nlags=CONFIG["arch_lags"])[1],
                "ARCH-LM p, OLS residuals winsorized": het_arch(capped, nlags=CONFIG["arch_lags"])[1],
                "ARCH-LM p, GARCH std. residuals": het_arch(std, nlags=CONFIG["arch_lags"])[1],
                "Ljung-Box lowest p, std. residuals": lowest_ljung_box(std),
                "p: EPU lags zero (OLS Newey-West)": joint_zero_test(ols, lag_names),
                "p: EPU lags zero (GARCH, robust Wald)": wald_p(res.params, res.param_cov, lag_names),
                "Log-likelihood": res.loglikelihood,
            })
            if dist == CONFIG["garch_distributions"][0]:
                garch_vol[state] = res.conditional_volatility
    table25 = pd.DataFrame(garch_rows)
    save_table(table25, 25, "garch")
    print("\n" + "=" * 65)
    print("Table 25 -- GARCH(1,1) errors in the REC equation")
    print("=" * 65)
    print(table25.round(4).T.to_string(header=False))

    if garch_vol:
        fig, axes = plt.subplots(len(garch_vol), 1, figsize=(10, 2.6 * len(garch_vol)), sharex=True)
        axes = np.atleast_1d(axes)
        for ax, (state, vol) in zip(axes, garch_vol.items()):
            ax.plot(vol.index, vol.values, linewidth=1.0)
            ax.set_title(state)
            ax.set_ylabel("Conditional s.d. (pp)")
        fig.suptitle("Figure 20. Conditional volatility of the REC equation (GARCH(1,1))")
        plt.tight_layout()
        save_figure(fig, "fig20_garch_volatility", CONFIG["figure_folder"])
        plt.show()


# %% 5. Part D: Prediction Intervals (Tables 26-27, Figure 21)

# The 12-month cumulative growth of REC is the target of the forecast
# comparison (script 06). The VARX gives the point forecast; its intervals
# come from a residual bootstrap: future paths are generated with the
# estimated coefficients and residuals drawn (whole rows, so the
# cross-correlation is kept) from the sample, then summed over the months.
def var_parts(fit):
    """Coefficient matrix and the way each row of it is built, by name."""
    params = fit.params                      # rows: regressors, columns: equations
    endog = list(fit.names)
    plan = []
    for name in params.index:
        if name == "const":
            plan.append(("const", None, None))
        elif name.startswith("L") and "." in name and name.split(".")[0][1:].isdigit():
            lag, var = name.split(".", 1)
            plan.append(("lag", int(lag[1:]), endog.index(var)))
        else:
            plan.append(("exog", name, None))
    return params.values, plan, endog


def simulate_cumulative(fit, data, exog_last, steps, sims, rng):
    """Bootstrap paths of REC growth; returns (sims, steps) cumulative sums.

    exog_last holds the exogenous values used in every future month: the
    last observed step dummies and zero for the one-month pulses.
    """
    coefs, plan, endog = var_parts(fit)
    k, p = len(endog), fit.k_ar
    resid = fit.resid.values
    rec_i = endog.index("REC")
    hist = np.repeat(data.values[-p:][None, :, :], sims, axis=0)   # (sims, p, k)
    out = np.zeros((sims, steps))
    for s in range(steps):
        X = np.empty((sims, len(plan)))
        for j, (kind, a, b) in enumerate(plan):
            if kind == "const":
                X[:, j] = 1.0
            elif kind == "lag":
                X[:, j] = hist[:, -a, b]
            else:
                X[:, j] = exog_last[a]
        draw = resid[rng.integers(0, len(resid), size=sims)]
        new = X @ coefs + draw
        out[:, s] = new[:, rec_i]
        hist = np.concatenate([hist[:, 1:, :], new[:, None, :]], axis=1)
    return out.cumsum(axis=1)


def future_exog(exog):
    """Step dummies stay at their last value; pulses (p_*) are zero."""
    return {c: (0.0 if c.startswith("p_") else float(exog[c].iloc[-1])) for c in exog.columns}


def interval(paths, level):
    """Lower and upper quantile of the bootstrap paths."""
    a = (1 - level) / 2
    return np.quantile(paths, a, axis=0), np.quantile(paths, 1 - a, axis=0)


steps = CONFIG["forecast_steps"]
forecast_rows, fan = [], {}
for state in states:
    data, exog = systems[state], exogs[state]
    fit = VAR(data, exog=exog).fit(P)
    rng = np.random.default_rng(CONFIG["seed"])
    paths = simulate_cumulative(fit, data, future_exog(exog), steps,
                                CONFIG["forecast_sims"], rng)
    # Point forecast: the analytic VARX forecast, summed. Used as a check on
    # the bootstrap centre.
    exog_future = np.tile(list(future_exog(exog).values()), (steps, 1))
    point = fit.forecast(data.values[-P:], steps, exog_future=exog_future)[:, list(data.columns).index("REC")].cumsum()
    (lo80, hi80), (lo95, hi95) = [interval(paths, lv) for lv in CONFIG["interval_levels"]]
    fan[state] = (point, lo80, hi80, lo95, hi95)
    for h in range(steps):
        forecast_rows.append({
            "State": state, "Horizon": h + 1,
            "Forecast origin": f"{data.index[-1]:%Y-%m}",
            "Point forecast (cum. pp)": point[h], "Bootstrap median (cum. pp)": np.median(paths[:, h]),
            "Lower 80%": lo80[h], "Upper 80%": hi80[h], "Lower 95%": lo95[h], "Upper 95%": hi95[h],
        })
table26 = pd.DataFrame(forecast_rows)
save_table(table26, 26, "forecast_intervals")
print("\n" + "=" * 65)
print("Table 26 -- VARX forecast of cumulative REC growth (horizons 1, 6, 12)")
print("=" * 65)
print(table26[table26["Horizon"].isin([1, 6, 12])].round(2).to_string(index=False))

fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
for ax, state in zip(axes.flat, states):
    point, lo80, hi80, lo95, hi95 = fan[state]
    h = np.arange(1, steps + 1)
    ax.fill_between(h, lo95, hi95, color="tab:blue", alpha=0.15, label="95%")
    ax.fill_between(h, lo80, hi80, color="tab:blue", alpha=0.30, label="80%")
    ax.plot(h, point, color="tab:blue", linewidth=1.6, label="VARX forecast")
    ax.axhline(0, color="gray", linewidth=0.8, linestyle="--")
    ax.set_title(state)
    ax.set_ylabel("Cumulative REC growth (pp)")
    ax.set_xlabel("Months ahead")
axes[0, 0].legend(fontsize=8)
fig.suptitle(f"Figure 21. VARX forecast of cumulative REC growth from "
             f"{systems[states[0]].index[-1]:%B %Y}, with bootstrap intervals")
plt.tight_layout()
save_figure(fig, "fig21_forecast_intervals", CONFIG["figure_folder"])
plt.show()

# Coverage check: in each of the last 60 months, fit the VARX on the data up
# to that month, build the intervals, and see how often the realized
# cumulative growth falls inside. Nominal 80% should be close to 80%. This
# uses the fully adjusted series, so it checks the calibration of the
# intervals, not the accuracy of the forecasts (script 06 does that).
coverage_rows = []
for state in states:
    data, exog = systems[state], exogs[state]
    n = len(data)
    rec = data["REC"].values
    hits = {h: {lv: [] for lv in CONFIG["interval_levels"]} for h in (1, 6, 12)}
    widths = {h: [] for h in (1, 6, 12)}
    rng = np.random.default_rng(CONFIG["seed"])
    for origin in range(n - steps - CONFIG["coverage_origins"] + 1, n - steps + 1):
        train, ex_train = data.iloc[:origin], exog.iloc[:origin]
        ex_train = ex_train.loc[:, ex_train.nunique() > 1]
        fit = VAR(train, exog=ex_train).fit(P)
        paths = simulate_cumulative(fit, train, future_exog(ex_train), steps,
                                    CONFIG["coverage_sims"], rng)
        actual = rec[origin:origin + steps].cumsum()
        for lv in CONFIG["interval_levels"]:
            lo, hi = interval(paths, lv)
            for h in hits:
                hits[h][lv].append(lo[h - 1] <= actual[h - 1] <= hi[h - 1])
                if lv == CONFIG["interval_levels"][0]:
                    widths[h].append(hi[h - 1] - lo[h - 1])
    for h in hits:
        coverage_rows.append({
            "State": state, "Horizon": h, "Origins": len(widths[h]),
            "Coverage of 80% interval": np.mean(hits[h][0.80]),
            "Coverage of 95% interval": np.mean(hits[h][0.95]),
            "Mean width of 80% interval (pp)": np.mean(widths[h]),
        })
table27 = pd.DataFrame(coverage_rows)
save_table(table27, 27, "interval_coverage")
print("\n" + "=" * 65)
print("Table 27 -- Coverage of the bootstrap intervals (last 60 origins)")
print("=" * 65)
print(table27.round(3).to_string(index=False))


# %% 6. Summary

print("\n" + "=" * 65)
print("SCRIPT 08 SUMMARY -- FINAL MODELS")
print("=" * 65)

print(f"\nA. VARX at {P} lags, main spec -- lowest Ljung-Box p, any equation / EPU -> REC p (VAR, Newey-West):")
main_d = table21[table21["Spec"] == "main"].set_index("State")
main_g = table22[(table22["Spec"] == "main") & table22["Test"].str.startswith("EPU")].set_index("State")
for s in states:
    print(f"  {s}: Ljung-Box {main_d.loc[s, 'Ljung-Box lowest p (any equation)']:.3f}; "
          f"EPU -> REC {main_g.loc[s, 'p (VAR Granger F)']:.3f}, {main_g.loc[s, 'p (Newey-West)']:.3f}")
print("  Other specifications, EPU/CPU -> REC (VAR p):")
for spec in ("CPU", "excl_hydro"):
    sub = table22[(table22["Spec"] == spec) & table22["Test"].str.endswith("-> REC")]
    print(f"    {spec}: " + ", ".join(f"{r['State']} {r['p (VAR Granger F)']:.3f}" for _, r in sub.iterrows()))

if len(table24):
    print("\nB. VECM:")
    for _, r in table24.iterrows():
        print(f"  {r['State']}: alpha(REC) {r['Alpha REC (VECM)']:+.3f} (t {r['t(alpha REC)']:+.2f}); "
              f"EPU terms zero: p = {r['p: EPU terms zero, with EC (Newey-West)']:.3f} with EC, "
              f"{r['p: EPU terms zero, without EC (Newey-West)']:.3f} without")
if HAVE_ARCH and len(garch_rows):
    print("\nC. GARCH: ARCH-LM p on OLS / winsorized OLS / GARCH residuals (first distribution):")
    for _, r in table25[table25["Distribution"] == CONFIG["garch_distributions"][0]].iterrows():
        print(f"  {r['State']}: {r['ARCH-LM p, OLS residuals']:.4f} / "
              f"{r['ARCH-LM p, OLS residuals winsorized']:.4f} / {r['ARCH-LM p, GARCH std. residuals']:.4f}; "
              f"alpha+beta = {r['alpha+beta']:.3f}; EPU lags zero (robust Wald) p = "
              f"{r['p: EPU lags zero (GARCH, robust Wald)']:.3f}")
print("\nD. Interval coverage at h = 12 (80% / 95% nominal):")
for _, r in table27[table27["Horizon"] == 12].iterrows():
    print(f"  {r['State']}: {r['Coverage of 80% interval']:.2f} / {r['Coverage of 95% interval']:.2f}")
print(f"\nTotal script runtime: {time.time() - script_start:.1f} sec")

print("\n" + "=" * 65)
print("BEFORE YOU LEAVE:")
print("  1. Save this script")
print('  2. git add . / git commit -m "Script 08: final models" / git push')
print("  3. Update README.md (run order ... 06, 07, 08)")
print("=" * 65)
