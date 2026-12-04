"""
Shared helpers for the project scripts
=======================================

Functions used by more than one script live here, in the same
folder as the scripts, the way the labs keep run_granger_causality_grid()
and run_johansen_test() in functions.py.

  load_project_data()   reads the national and state tables, restricts
                        them to the common sample, and returns them.
  save_figure()         saves a Matplotlib figure into the figures folder.
  run_chow_test(), run_qlr_test(), detect_multiple_breaks()
                        the structural break tests from Lab 3 (script 04).
  run_granger_causality_grid(), check_var_stability()
                        the VAR tools from Lab 4 (script 05).
  run_johansen_test()   the Johansen test from Lab 5 (script 05).
"""

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.vector_ar.vecm import coint_johansen


def load_project_data(config):
    """Load the national table and one table per state.

    Parameters
    ----------
    config : dict
        The calling script's CONFIG. Uses national_file, state_file,
        sample_start, sample_end, component_vars (a dict of label ->
        column) and fill_missing_components_with_zero.

    Returns
    -------
    national : pd.DataFrame
        National monthly table, indexed by month start.
    state_tables : dict
        State code -> monthly table, indexed by month start. Blank
        component months are set to zero when the config asks for it.
    states : list of str
        The state codes found in the state table, sorted.
    """
    start, end = config["sample_start"], config["sample_end"]

    try:
        national = pd.read_csv(config["national_file"], parse_dates=["date"])
        state_long = pd.read_csv(config["state_file"], parse_dates=["date"])
    except Exception as error:
        print("Could not load the data. Check CONFIG['project_folder'] and the")
        print("file paths, and that both files have a column named 'date'.")
        print(f"\nOriginal error: {error}")
        raise

    national = national.set_index("date").loc[start:end]
    national.index.freq = "MS"

    states = sorted(state_long["state"].unique())
    state_tables = {}
    for state in states:
        table = state_long[state_long["state"] == state].set_index("date").loc[start:end]
        table = table.drop(columns="state")
        table.index.freq = "MS"
        if config["fill_missing_components_with_zero"]:
            columns = list(config["component_vars"].values())
            table[columns] = table[columns].fillna(0)
        state_tables[state] = table

    expected = len(pd.date_range(start, end, freq="MS"))
    print(f"Loaded {len(national)} national rows and {len(states)} states "
          f"({expected} months expected per table).")
    for state in states:
        if len(state_tables[state]) != expected:
            print(f"  CHECK: {state} has {len(state_tables[state])} rows")
    return national, state_tables, states


def save_figure(fig, name, folder):
    """Save a figure as a PNG in the figures folder and return its path.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        The figure to save.
    name : str
        File name without extension, e.g. "fig01_rec_levels".
    folder : str
        Folder for the figures; created if it does not exist.
    """
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{name}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return path


# ---------------------------------------------------------------------
# Structural break tests, copied from the professor's Lab 3 functions.py
# (run_chow_test, run_qlr_test, _qlr_on_segment, detect_multiple_breaks).
# They are unchanged, so the project uses exactly the course versions.
# ---------------------------------------------------------------------

import numpy as np
from scipy import stats


def run_chow_test(series, break_index, label=""):
    """Chow test for a break in the mean at a known point (Lab 3)."""
    series = np.asarray(series)
    n = len(series)
    k = 1  # one parameter (the mean) per subsample regression

    y1 = series[:break_index]
    y2 = series[break_index:]

    rss_pooled = np.sum((series - series.mean()) ** 2)
    rss1 = np.sum((y1 - y1.mean()) ** 2)
    rss2 = np.sum((y2 - y2.mean()) ** 2)
    rss_unpooled = rss1 + rss2

    f_stat = ((rss_pooled - rss_unpooled) / k) / (rss_unpooled / (n - 2 * k))
    p_value = 1 - stats.f.cdf(f_stat, k, n - 2 * k)
    reject_h0 = p_value < 0.05

    print(f"\n{'-'*50}")
    print(f"Chow Test{': ' + label if label else ''}")
    print(f"H0: no break -- the mean is the same in both subsamples")
    print(f"{'-'*50}")
    print(f"{'F-statistic:':<20}{f_stat:>10.4f}")
    print(f"{'p-value:':<20}{p_value:>10.4f}")
    print(f"{'-'*50}")
    verdict = "Reject H0 -- evidence of a break" if reject_h0 \
        else "Fail to reject H0 -- no evidence of a break"
    print(verdict)

    return {"f_stat": f_stat, "p_value": p_value, "reject_h0": reject_h0}


def run_qlr_test(series, trim=0.15):
    """QLR test for one break at an unknown point (Lab 3)."""
    series = np.asarray(series)
    n = len(series)

    lo = int(n * trim)
    hi = int(n * (1 - trim))

    best_F = -np.inf
    best_t = None

    for t in range(lo, hi):
        y1 = series[:t]
        y2 = series[t:]

        rss_pooled = np.sum((series - series.mean()) ** 2)
        rss1 = np.sum((y1 - y1.mean()) ** 2)
        rss2 = np.sum((y2 - y2.mean()) ** 2)
        rss_unpooled = rss1 + rss2

        k = 1
        F = ((rss_pooled - rss_unpooled) / k) / (rss_unpooled / (n - 2 * k))

        if F > best_F:
            best_F = F
            best_t = t

    p_value = 1 - stats.f.cdf(best_F, 1, n - 2)

    print(f"\n{'-'*50}")
    print(f"QLR Test (search window: trim={trim})")
    print(f"H0: no break anywhere in the search window")
    print(f"{'-'*50}")
    print(f"{'Best break index:':<20}{best_t:>10}")
    print(f"{'F-statistic:':<20}{best_F:>10.4f}")
    print(f"{'p-value:':<20}{p_value:>10.4f}")
    print(f"{'-'*50}")

    return {"break_index": best_t, "f_stat": best_F, "p_value": p_value}


def _qlr_on_segment(segment, trim=0.15):
    """Silent QLR search inside one segment (Lab 3 helper)."""
    n = len(segment)
    lo = int(n * trim)
    hi = int(n * (1 - trim))
    if hi - lo < 2:
        return None

    best_F = -np.inf
    best_t = None
    for t in range(lo, hi):
        y1 = segment[:t]
        y2 = segment[t:]
        rss_pooled = np.sum((segment - segment.mean()) ** 2)
        rss_unpooled = np.sum((y1 - y1.mean()) ** 2) + np.sum((y2 - y2.mean()) ** 2)
        F = ((rss_pooled - rss_unpooled) / 1) / (rss_unpooled / (n - 2))
        if F > best_F:
            best_F, best_t = F, t

    p_value = 1 - stats.f.cdf(best_F, 1, n - 2)
    return best_t, best_F, p_value


def detect_multiple_breaks(series, min_size=12, trim=0.15, alpha=0.0005):
    """Simplified Bai-Perron: recursive QLR segmentation (Lab 3).

    alpha=0.0005 is the course's Bonferroni-style threshold (roughly
    0.05 divided by the 100-150 candidate split points per search).
    """
    series = np.asarray(series)
    breaks = []

    def recurse(start, end):
        """Test one segment for a break with the QLR test; if one is significant, record it and search both sides of it in the same way."""
        segment = series[start:end]
        if end - start < 2 * min_size:
            return

        result = _qlr_on_segment(segment, trim=trim)
        if result is None:
            return

        local_t, f_stat, p_value = result
        global_break = start + local_t

        if local_t < min_size or (len(segment) - local_t) < min_size:
            return

        if p_value < alpha:
            breaks.append(global_break)
            recurse(start, global_break)
            recurse(global_break, end)

    recurse(0, len(series))
    return sorted(breaks)


# ---------------------------------------------------------------------
# VAR tools, copied unchanged from the professor's Lab 4 functions.py.
# ---------------------------------------------------------------------

def run_granger_causality_grid(fit, variables):
    """Run Granger causality tests for every ordered pair of variables.

    For each ordered pair (cause, effect), tests whether `cause`'s
    lags help predict `effect`, beyond what `effect`'s own lags
    already explain.

    Returns a dict keyed by (cause, effect) with "F_stat" and "p_value".
    """
    results = {}

    print(f"\n{'-'*60}")
    print(f"{'Cause':>12} -> {'Effect':<12}{'F-stat':>12}{'p-value':>12}  Result")
    print(f"{'-'*60}")

    for cause in variables:
        for effect in variables:
            if cause == effect:
                continue
            test = fit.test_causality(effect, [cause], kind="f")
            verdict = "CAUSES" if test.pvalue < 0.05 else "no evidence"
            print(f"{cause:>12} -> {effect:<12}{test.test_statistic:>12.4f}"
                  f"{test.pvalue:>12.4f}  {verdict}")
            results[(cause, effect)] = {
                "F_stat": test.test_statistic,
                "p_value": test.pvalue,
            }

    print(f"{'-'*60}")

    return results


def check_var_stability(coef_matrices):
    """Check VAR stability via the companion matrix's eigenvalues.

    A VAR is stable if every eigenvalue of its companion matrix has
    modulus strictly less than 1. Prints every eigenvalue and plots
    them against the unit circle.

    Returns a dict with "eigenvalues", "max_modulus" and "is_stable".
    """
    k = coef_matrices[0].shape[0]
    p = len(coef_matrices)

    companion = np.zeros((p * k, p * k))
    for i, A in enumerate(coef_matrices):
        companion[:k, i * k:(i + 1) * k] = A
    companion[k:, :(p - 1) * k] = np.eye((p - 1) * k)

    eigenvalues = np.linalg.eigvals(companion)
    moduli = np.abs(eigenvalues)
    max_modulus = np.max(moduli)
    is_stable = max_modulus < 1

    print(f"\n{'-'*50}")
    print(f"VAR Stability Check -- All Eigenvalues")
    print(f"{'-'*50}")
    print(f"{'#':<4}{'Real':>12}{'Imaginary':>12}{'Modulus':>12}")
    for i, (ev, mod) in enumerate(zip(eigenvalues, moduli), start=1):
        print(f"{i:<4}{ev.real:>12.4f}{ev.imag:>12.4f}{mod:>12.4f}")
    print(f"{'-'*50}")
    print(f"{'Largest modulus:':<28}{max_modulus:>10.4f}")
    print(f"{'Stable?':<28}{'Yes' if is_stable else 'No':>10}")
    print(f"{'-'*50}")
    if not is_stable:
        print("WARNING: at least one root lies on or outside the unit")
        print("circle. IRFs and FEVD below would not be reliable --")
        print("reconsider the lag order or check for unit roots in the")
        print("underlying variables before proceeding.")

    fig, ax = plt.subplots(figsize=(5, 5))
    theta = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.cos(theta), np.sin(theta), color="gray", linewidth=1, linestyle="--")
    ax.scatter(eigenvalues.real, eigenvalues.imag, color="firebrick", zorder=3)
    ax.axhline(0, color="lightgray", linewidth=0.8)
    ax.axvline(0, color="lightgray", linewidth=0.8)
    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-1.3, 1.3)
    ax.set_aspect("equal")
    ax.set_title("VAR Companion Matrix Roots vs. the Unit Circle")
    ax.set_xlabel("Real part")
    ax.set_ylabel("Imaginary part")
    fig.tight_layout()
    plt.show()

    return {"eigenvalues": eigenvalues, "max_modulus": max_modulus, "is_stable": is_stable}


# ---------------------------------------------------------------------
# Johansen test, copied unchanged from the professor's Lab 5 functions.py.
# ---------------------------------------------------------------------

def run_johansen_test(data, variable_names, det_order=0, k_ar_diff=1):
    """Run the Johansen cointegration test and print a formatted summary.

    Reports both the trace statistic and the maximum-eigenvalue
    statistic, each against critical values at 90%, 95%, and 99%
    confidence, for every candidate cointegrating rank from 0 up to
    k-1 (where k is the number of variables).

    Parameters
    ----------
    data : array-like, shape (n_obs, k)
        The variables to test, in levels (NOT differenced).
    variable_names : list of str
        Names of the variables, in the same column order as `data`,
        used only for labeling printed output.
    det_order : int, default 0
        Deterministic trend specification passed to coint_johansen.
        0 = a constant is restricted to the cointegrating relation
        (appropriate when the variables have no deterministic trend
        of their own, only a long-run equilibrium level -- the usual
        case for a pair like short and long interest rates).
    k_ar_diff : int, default 1
        Number of lagged differences to include -- one less than the
        VAR lag order you would otherwise choose (a VECM(1) here
        corresponds to a VAR(2) in levels).

    Returns
    -------
    dict
        Keys: "result" (the raw coint_johansen output object),
        "suggested_rank" (int, based on the trace test at 95%).
    """
    k = data.shape[1]
    result = coint_johansen(data, det_order=det_order, k_ar_diff=k_ar_diff)

    print(f"\n{'='*70}")
    print(f"Johansen Cointegration Test: {', '.join(variable_names)}")
    print(f"{'='*70}")

    print(f"\nTrace statistic (H0: cointegrating rank <= r)")
    print(f"{'-'*70}")
    print(f"{'r':<6}{'Trace stat':>14}{'90% CV':>14}{'95% CV':>14}{'99% CV':>14}")
    print(f"{'-'*70}")
    for r in range(k):
        print(f"{r:<6}{result.lr1[r]:>14.4f}{result.cvt[r,0]:>14.4f}"
              f"{result.cvt[r,1]:>14.4f}{result.cvt[r,2]:>14.4f}")
    print(f"{'-'*70}")

    print(f"\nMaximum eigenvalue statistic (H0: cointegrating rank = r)")
    print(f"{'-'*70}")
    print(f"{'r':<6}{'Max-eig stat':>14}{'90% CV':>14}{'95% CV':>14}{'99% CV':>14}")
    print(f"{'-'*70}")
    for r in range(k):
        print(f"{r:<6}{result.lr2[r]:>14.4f}{result.cvm[r,0]:>14.4f}"
              f"{result.cvm[r,1]:>14.4f}{result.cvm[r,2]:>14.4f}")
    print(f"{'-'*70}")

    # Suggest a rank from the trace test at the 95% level: find the
    # smallest r for which we FAIL to reject H0 (rank <= r). That is
    # the standard sequential decision rule -- test r=0 first; if
    # rejected, test r=1; stop at the first rank not rejected.
    suggested_rank = k  # default: reject every rank up to k-1
    for r in range(k):
        if result.lr1[r] <= result.cvt[r, 1]:  # 95% column
            suggested_rank = r
            break

    print(f"\nSuggested cointegrating rank (trace test, 95%): {suggested_rank}")
    print("This is a suggestion from a mechanical decision rule, not a")
    print("substitute for judgment -- confirm it makes economic sense")
    print("before using it below.")

    return {"result": result, "suggested_rank": suggested_rank}
