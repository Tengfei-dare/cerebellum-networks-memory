#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Signal detection theory (SDT) metrics for recognition memory tasks.

Computes d-prime (sensitivity) and criterion (response bias) from raw hit
and false-alarm counts using the log-linear correction.

References
----------
Snodgrass, J. G., & Corwin, J. (1988). Pragmatics of measuring recognition
    memory: applications to dementia and amnesia. Journal of Experimental
    Psychology: General, 117(1), 34-50.
Hautus, M. J. (1995). Corrections for extreme proportions and their biasing
    effects on estimated values of d'. Behavior Research Methods, Instruments,
    & Computers, 27(1), 46-51.
Macmillan, N. A., & Creelman, C. D. (2005). Detection theory: A user's guide
    (2nd ed.). Lawrence Erlbaum Associates.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm


# ==========================================
# Experiment parameters
# ==========================================
N_OLD = 18  # Total number of target (old) items in the recognition task
N_NEW = 18  # Total number of distractor (new) items in the recognition task


# ==========================================
# Metric definitions
# ==========================================
# Direction: 1 = higher value is better performance, -1 = lower value is better
METRIC_DIRECTION = {
    "en_ACC": 1,
    "en_RT": -1,
    "recall_ACC": 1,
    "recall_RT": -1,
    "recall_ACC_New": 1,
    "recall_RT_New": -1,
    "recall_ACC_R": 1,
    "recall_RT_R": -1,
    "recall_dprime": 1,
    "recall_criterion": -1,
}

METRIC_LIST = list(METRIC_DIRECTION.keys())

METRIC_DISPLAY_NAMES = {
    "en_ACC": "Encoding Accuracy",
    "en_RT": "Encoding Reaction Time",
    "recall_ACC": "Retrieval Accuracy",
    "recall_RT": "Retrieval Reaction Time",
    "recall_ACC_New": "New Item Accuracy",
    "recall_RT_New": "New Item Reaction Time",
    "recall_ACC_R": "Old Item Accuracy",
    "recall_RT_R": "Old Item Reaction Time",
    "recall_dprime": "Dprime",
    "recall_criterion": "Criterion",
}


def calculate_sdt_from_counts(hit_counts, fa_counts, n_old=N_OLD, n_new=N_NEW):
    """Calculate d-prime and criterion from raw hit and false-alarm counts.

    Applies the log-linear correction: adds 0.5 to each count and 1.0 to
    each denominator. This prevents hit rates or false-alarm rates of
    exactly 0 or 1, which would produce infinite z-scores.

    Parameters
    ----------
    hit_counts : array-like
        Number of hits (correctly recognized old items).
    fa_counts : array-like
        Number of false alarms (new items incorrectly called "old").
    n_old : int, optional
        Total number of old items. Default is N_OLD (18).
    n_new : int, optional
        Total number of new items. Default is N_NEW (18).

    Returns
    -------
    dprime : np.ndarray
        Sensitivity index (d'). Higher values indicate better discrimination.
    criterion : np.ndarray
        Response bias (c). Positive values indicate a conservative bias
        (tendency to say "new"); negative values indicate a liberal bias
        (tendency to say "old").
    """
    hit_counts = np.asarray(hit_counts, dtype=float)
    fa_counts = np.asarray(fa_counts, dtype=float)

    hit_rate = (hit_counts + 0.5) / (n_old + 1)
    fa_rate = (fa_counts + 0.5) / (n_new + 1)

    z_hit = norm.ppf(hit_rate)
    z_fa = norm.ppf(fa_rate)

    dprime = z_hit - z_fa
    criterion = -(z_hit + z_fa) / 2.0

    return dprime, criterion


def add_sdt_columns(df, hit_col="recall_HIT", fa_col="recall_FA",
                    dprime_col="recall_dprime", criterion_col="recall_criterion",
                    n_old=N_OLD, n_new=N_NEW):
    """Add d-prime and criterion columns to a DataFrame in place.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing hit and false-alarm count columns.
    hit_col : str
        Column name for hit counts.
    fa_col : str
        Column name for false-alarm counts.
    dprime_col : str
        Column name for the computed d-prime values.
    criterion_col : str
        Column name for the computed criterion values.
    n_old, n_new : int
        Total numbers of old and new items.

    Returns
    -------
    pd.DataFrame
        The same DataFrame with added columns (modified in place).
    """
    dprime, criterion = calculate_sdt_from_counts(
        df[hit_col], df[fa_col], n_old=n_old, n_new=n_new
    )
    df[dprime_col] = dprime
    df[criterion_col] = criterion
    return df


def format_mean_sd(series, metric_name, decimal_acc=2, decimal_rt=0):
    """Format a metric as 'mean (SD)' with appropriate decimal places.

    Accuracy, dprime, and criterion use two decimal places;
    reaction times use zero decimal places.

    Parameters
    ----------
    series : pd.Series
        Numeric data for a single metric.
    metric_name : str
        Name of the metric (used to decide formatting).
    decimal_acc : int
        Decimal places for accuracy-like metrics.
    decimal_rt : int
        Decimal places for reaction-time metrics.

    Returns
    -------
    str
        Formatted string, e.g. "0.85 (0.12)" or "1200 (250)".
    """
    m = series.mean()
    s = series.std()
    if "RT" in metric_name:
        return f"{m:.{decimal_rt}f} ({s:.{decimal_rt}f})"
    else:
        return f"{m:.{decimal_acc}f} ({s:.{decimal_acc}f})"


def format_p_value(p):
    """Format a p-value for display in tables.

    Parameters
    ----------
    p : float or None
        The p-value to format.

    Returns
    -------
    str
        "<0.001" if p < 0.001, otherwise p rounded to 3 decimals.
    """
    if p is None or np.isnan(p):
        return "-"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def format_statistic(stat):
    """Format a test statistic (F, chi2, t) for display.

    Parameters
    ----------
    stat : float or None
        The statistic value.

    Returns
    -------
    str
        Statistic rounded to 3 decimals, or "-" if missing.
    """
    if stat is None or np.isnan(stat):
        return "-"
    return f"{stat:.3f}"


# ==========================================
# Example usage
# ==========================================
if __name__ == "__main__":
    # --- Configuration ---
    input_file = Path("data.xlsx")

    # --- Load data ---
    print(f"Loading data from: {input_file}")
    df = pd.read_excel(input_file)

    # --- Validate required columns ---
    required_cols = ["recall_HIT", "recall_FA"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # --- Compute SDT metrics ---
    print(f"Calculating d-prime and criterion (N_OLD={N_OLD}, N_NEW={N_NEW})")
    add_sdt_columns(df)

    # --- Consistency check (if dprime column already existed) ---
    # The original file may contain pre-computed dprime values.
    # This block verifies the new calculation against them.
    # Remove this block if no pre-existing dprime column is expected.
    if "recall_dprime" in df.columns:
        print("\n--- Consistency Check ---")
        dprime_new, _ = calculate_sdt_from_counts(
            df["recall_HIT"], df["recall_FA"]
        )
        tolerance = 5e-2
        is_close = np.isclose(
            df["recall_dprime"], dprime_new, atol=tolerance, equal_nan=True
        )
        n_match = is_close.sum()
        n_total = len(df)
        print(f"Rows matching (tol={tolerance}): {n_match} / {n_total}")
        if n_match < n_total:
            print(f"WARNING: {n_total - n_match} mismatches found.")
            print("This usually indicates a different correction method was used.")
            print("The current script uses the standard log-linear (+0.5) rule.")

    # --- Save ---
    output_file = input_file.parent / (input_file.stem + "_with_criterion.xlsx")
    print(f"\nSaving to: {output_file}")
    df.to_excel(output_file, index=False)
    print("Done.")
