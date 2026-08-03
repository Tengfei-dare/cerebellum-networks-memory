#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Baseline (cross-sectional) group-comparison analysis of recognition memory
task performance.

Workflow:
  1. Load subject data and extract baseline: keep only the first session
     per subject.
  2. Run old-vs-new paired t-tests on retrieval accuracy and reaction time
     (overall and per performance group).
  3. Split subjects into High / Medium / Low groups by quartiles of a
     chosen performance metric (default: recall accuracy).
  4. Compare demographics (age, gender, education) across groups using
     one-way ANOVA and chi-square tests.
  5. Compare task performance across groups using ANCOVA (controlling for
     age, gender, and education).
  6. Build a formatted group-comparison summary table and save all outputs.
"""

from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import f_oneway, chi2_contingency, ttest_rel
import statsmodels.api as sm
from statsmodels.formula.api import ols


# ==========================================
# Configuration — edit these paths as needed
# ==========================================
INPUT_FILE = "subject_data_with_criterion.xlsx"
SPLIT_COLUMN = "recall_ACC"  # metric used for quartile-based group splitting
OUT_DIR = Path("./output_baseline")


# ==========================================
# Metric definitions
# ==========================================
DEMOGRAPHIC_COLS = ["Age", "Gender", "EDUTotal"]

BEHAVIOURAL_COLS = [
    "en_ACC", "en_RT",
    "recall_ACC", "recall_RT",
    "recall_ACC_New", "recall_RT_New",
    "recall_ACC_R", "recall_RT_R",
    "recall_dprime", "recall_criterion",
]

# For the summary table, organised by domain
ENCODING_METRICS = [
    ("Overall ACC", "en_ACC"),
    ("Mean RT, ms", "en_RT"),
]

RETRIEVAL_METRICS = [
    ("Old item ACC", "recall_ACC_R"),
    ("New item ACC", "recall_ACC_New"),
    ("Old item RT, ms", "recall_RT_R"),
    ("New item RT, ms", "recall_RT_New"),
    ("Overall ACC", "recall_ACC"),
    ("Mean RT, ms", "recall_RT"),
    ("D prime", "recall_dprime"),
    ("Criterion", "recall_criterion"),
]


# ==========================================
# Helper formatting functions
# ==========================================

def format_mean_sd(series, metric_name):
    """Format a metric as 'mean (SD)' with appropriate decimal places.

    Accuracy, dprime, and criterion: 2 decimal places.
    Age and education: 1 decimal place.
    Reaction times: 0 decimal places.
    """
    m = series.mean()
    s = series.std()
    if "ACC" in metric_name or "dprime" in metric_name or "criterion" in metric_name:
        return f"{m:.2f} ({s:.2f})"
    elif metric_name in ("Age", "EDUTotal", "Education"):
        return f"{m:.1f} ({s:.1f})"
    else:
        return f"{m:.0f} ({s:.0f})"


def format_p(p):
    """Format p-value: '<0.001' if below threshold, else 3 decimals."""
    if p is None or np.isnan(p):
        return "-"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def format_stat(stat):
    """Format test statistic to 3 decimal places."""
    if stat is None or np.isnan(stat):
        return "-"
    return f"{stat:.3f}"


def get_female_count_pct(series):
    """Return 'N (%)' string for female subjects.

    Assumes female is coded as 2 (with 1 = male).
    If 2 is absent, tries -1; otherwise uses the minority value.
    """
    vals = series.dropna().values
    if 2 in vals:
        female_val = 2
    elif -1 in vals:
        female_val = -1
    else:
        # Fallback: guess female is the minority code
        counts = pd.Series(vals).value_counts()
        female_val = counts.idxmin()
    count = (series == female_val).sum()
    pct = count / len(series) * 100
    return f"{count} ({pct:.1f})"


# ==========================================
# 1. Baseline extraction
# ==========================================

def extract_baseline(df, subject_col="subj_id", session_col="session_id"):
    """Keep only the first session for each subject (cross-sectional baseline).

    Parameters
    ----------
    df : pd.DataFrame
        Dataset, possibly with multiple sessions per subject.
    subject_col : str
        Column identifying subjects.
    session_col : str
        Column for chronological ordering (e.g., session number).

    Returns
    -------
    pd.DataFrame
        One row per subject (first session only).
    """
    df = df.sort_values(by=[subject_col, session_col])
    baseline = df.drop_duplicates(subset=[subject_col], keep="first")
    print(f"Baseline extraction: {df[subject_col].nunique()} unique subjects "
          f"-> {len(baseline)} rows (first session each)")
    return baseline


# ==========================================
# 2. Quartile-based group splitting
# ==========================================

def split_by_quartiles(df, column, group_labels=("Low", "Medium", "High")):
    """Split subjects into three groups by quartiles of a given column.

    Low:  <= 25th percentile
    Medium: > 25th and < 75th percentile
    High: >= 75th percentile

    Parameters
    ----------
    df : pd.DataFrame
        Baseline data.
    column : str
        Column to split on.
    group_labels : tuple of str
        Labels for the three groups (low, medium, high).

    Returns
    -------
    dict
        Keys are group labels; values are the corresponding DataFrames.
    """
    q25 = df[column].quantile(0.25)
    q75 = df[column].quantile(0.75)

    groups = {
        group_labels[0]: df[df[column] <= q25],
        group_labels[1]: df[(df[column] > q25) & (df[column] < q75)],
        group_labels[2]: df[df[column] >= q75],
    }

    for name, g in groups.items():
        print(f"  {name} group: n = {len(g)}")

    return groups


# ==========================================
# Old-vs-new paired comparisons within retrieval
# ==========================================
OLD_VS_NEW_PAIRS = [
    ("Old vs New Accuracy", "recall_ACC_R", "recall_ACC_New"),
    ("Old vs New RT", "recall_RT_R", "recall_RT_New"),
]


def run_old_vs_new_paired_ttest(df):
    """Run paired t-tests comparing old-item vs new-item retrieval performance.

    Parameters
    ----------
    df : pd.DataFrame
        Baseline data containing ``recall_ACC_R``, ``recall_ACC_New``,
        ``recall_RT_R``, and ``recall_RT_New`` columns.

    Returns
    -------
    list of dict
        Each dict contains: Variable, Old_mean_sd, New_mean_sd, t, p.
    """
    results = []
    for label, col_old, col_new in OLD_VS_NEW_PAIRS:
        if col_old not in df.columns or col_new not in df.columns:
            continue
        valid = df.dropna(subset=[col_old, col_new])
        if len(valid) < 2:
            continue
        t_stat, p_val = ttest_rel(valid[col_old], valid[col_new])
        results.append({
            "Variable": label,
            "Old Mean (SD)": format_mean_sd(valid[col_old], col_old),
            "New Mean (SD)": format_mean_sd(valid[col_new], col_new),
            "t": f"{t_stat:.3f}",
            "p": format_p(p_val),
        })
    return results


def build_old_vs_new_summary_table(df_bl, groups=None,
                                     group_order=("High", "Medium", "Low")):
    """Build a table summarising old-vs-new paired t-tests, overall and per group.

    Parameters
    ----------
    df_bl : pd.DataFrame
        Full baseline data.
    groups : dict or None
        {group_label: DataFrame} as returned by ``split_by_quartiles``.
        If None, only the overall column is produced.
    group_order : tuple of str
        Column order for per-group columns.

    Returns
    -------
    pd.DataFrame
    """
    rows = []

    # --- Overall ---
    overall_results = run_old_vs_new_paired_ttest(df_bl)
    for r in overall_results:
        row = {"Variable": r["Variable"],
               "Overall Old": r["Old Mean (SD)"],
               "Overall New": r["New Mean (SD)"],
               "Overall t": r["t"],
               "Overall p": r["p"]}
        rows.append(row)

    # --- Per group (if provided) ---
    if groups is not None:
        for label in group_order:
            g = groups[label]
            g_results = run_old_vs_new_paired_ttest(g)
            # Build a lookup keyed by variable name
            lookup = {r["Variable"]: r for r in g_results}
            for row in rows:
                var = row["Variable"]
                if var in lookup:
                    row[f"{label} Old"] = lookup[var]["Old Mean (SD)"]
                    row[f"{label} New"] = lookup[var]["New Mean (SD)"]
                    row[f"{label} t"] = lookup[var]["t"]
                    row[f"{label} p"] = lookup[var]["p"]
                else:
                    row[f"{label} Old"] = "-"
                    row[f"{label} New"] = "-"
                    row[f"{label} t"] = "-"
                    row[f"{label} p"] = "-"

    return pd.DataFrame(rows)


# ==========================================
# 3. Statistical tests (group comparison)
# ==========================================

def run_anova(df, target, group_col="Group"):
    """One-way ANOVA for a continuous variable across groups.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain ``target`` and ``group_col`` columns.
    target : str
        Dependent variable column name.
    group_col : str
        Grouping column.

    Returns
    -------
    (F, p) : tuple of float
    """
    tmp = df[[target, group_col]].dropna()
    group_vals = [g[target].values for _, g in tmp.groupby(group_col)]
    if len(group_vals) == 3:
        f_val, p_val = f_oneway(*group_vals)
        return f_val, p_val
    return np.nan, np.nan


def run_chi2(df, target, group_col="Group"):
    """Chi-square test of independence for a categorical variable across groups.

    Parameters
    ----------
    df : pd.DataFrame
    target : str
        Categorical variable column name.
    group_col : str
        Grouping column.

    Returns
    -------
    (chi2, p) : tuple of float
    """
    tmp = df[[target, group_col]].dropna()
    contingency = pd.crosstab(tmp[group_col], tmp[target])
    chi2, p_val, _, _ = chi2_contingency(contingency)
    return chi2, p_val


def run_ancova(df, target, group_col="Group",
               covariates=None):
    """ANCOVA for a task variable across groups, controlling for covariates.

    Uses Type II sum of squares via statsmodels.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain ``target``, ``group_col``, and covariate columns.
    target : str
        Dependent variable.
    group_col : str
        Grouping column (categorical).
    covariates : list of str
        Covariate column names. Default: Age, Gender, EDUTotal.

    Returns
    -------
    (F, p) : tuple of float
        F and p for the group effect.
    """
    if covariates is None:
        covariates = ["Age", "Gender", "EDUTotal"]

    tmp = df[[target, group_col] + covariates].dropna()
    if len(tmp) == 0:
        return np.nan, np.nan

    formula = f"{target} ~ C({group_col}) + Age + C(Gender) + EDUTotal"
    try:
        model = ols(formula, data=tmp).fit()
        aov = sm.stats.anova_lm(model, typ=2)
        f_val = aov.loc[f"C({group_col})", "F"]
        p_val = aov.loc[f"C({group_col})", "PR(>F)"]
        return f_val, p_val
    except Exception as e:
        print(f"  ANCOVA error for {target}: {e}")
        return np.nan, np.nan


# ==========================================
# 4. Build group-comparison summary table
# ==========================================

def build_baseline_comparison_table(groups, group_order=("High", "Medium", "Low")):
    """Build a formatted summary table comparing demographics and task
    performance across baseline groups.

    Parameters
    ----------
    groups : dict
        {group_label: DataFrame} as returned by ``split_by_quartiles``.
    group_order : tuple of str
        Column order for the output table.

    Returns
    -------
    pd.DataFrame
        Columns: Variable, High, Medium, Low, F/X2, p.
    """
    # Combine groups into a single DataFrame with a "Group" column
    for label in group_order:
        groups[label]["Group"] = label
    df_all = pd.concat([groups[label] for label in group_order], ignore_index=True)

    rows = []

    # --- Row: N ---
    rows.append({
        "Variable": "n",
        **{label: len(groups[label]) for label in group_order},
        "F / X2": "-", "p": "-",
    })

    # --- Row: Age (ANOVA) ---
    f_stat, p_stat = run_anova(df_all, "Age")
    rows.append({
        "Variable": "Age, years",
        **{label: format_mean_sd(groups[label]["Age"], "Age") for label in group_order},
        "F / X2": format_stat(f_stat), "p": format_p(p_stat),
    })

    # --- Row: Gender (Chi-square) ---
    chi2_stat, p_stat = run_chi2(df_all, "Gender")
    rows.append({
        "Variable": "Female, n (%)",
        **{label: get_female_count_pct(groups[label]["Gender"]) for label in group_order},
        "F / X2": format_stat(chi2_stat), "p": format_p(p_stat),
    })

    # --- Row: Education (ANOVA) ---
    f_stat, p_stat = run_anova(df_all, "EDUTotal")
    rows.append({
        "Variable": "Education, years",
        **{label: format_mean_sd(groups[label]["EDUTotal"], "EDUTotal") for label in group_order},
        "F / X2": format_stat(f_stat), "p": format_p(p_stat),
    })

    # --- Section: Encoding ---
    rows.append({"Variable": "Encoding", **{label: "" for label in group_order},
                 "F / X2": "", "p": ""})
    for label, col in ENCODING_METRICS:
        f_stat, p_stat = run_ancova(df_all, col)
        rows.append({
            "Variable": f"    {label}",
            **{g: format_mean_sd(groups[g][col], col) for g in group_order},
            "F / X2": format_stat(f_stat), "p": format_p(p_stat),
        })

    # --- Section: Retrieval ---
    rows.append({"Variable": "Retrieval", **{label: "" for label in group_order},
                 "F / X2": "", "p": ""})
    for label, col in RETRIEVAL_METRICS:
        f_stat, p_stat = run_ancova(df_all, col)
        rows.append({
            "Variable": f"    {label}",
            **{g: format_mean_sd(groups[g][col], col) for g in group_order},
            "F / X2": format_stat(f_stat), "p": format_p(p_stat),
        })

    return pd.DataFrame(rows)


# ==========================================
# 5. Print per-group descriptive statistics
# ==========================================

def print_group_descriptives(groups, group_order=("High", "Medium", "Low")):
    """Print mean (SD) for every behavioural column, per group.

    Parameters
    ----------
    groups : dict
        {group_label: DataFrame}.
    group_order : tuple of str
        Display order.
    """
    for label in group_order:
        g = groups[label]
        print(f"\n--- {label} Group (n={len(g)}) ---")
        for col in DEMOGRAPHIC_COLS + BEHAVIOURAL_COLS:
            if col not in g.columns:
                continue
            print(f"  {col}: {format_mean_sd(g[col], col)}")


# ==========================================
# Main pipeline
# ==========================================

if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # --- 1. Load data ---
    input_path = Path(INPUT_FILE)
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    df = pd.read_excel(input_path)
    print(f"Data loaded: {df.shape}")

    # --- 2. Extract baseline ---
    df_bl = extract_baseline(df)
    n_subjects = len(df_bl)
    print(f"Baseline subjects: {n_subjects}")

    # --- 3. Old-vs-new paired t-tests (overall baseline) ---
    print("\n" + "=" * 60)
    print("Old-vs-new paired t-tests during retrieval (overall baseline):")
    old_vs_new_overall = pd.DataFrame(run_old_vs_new_paired_ttest(df_bl))
    print(old_vs_new_overall.to_string(index=False))

    old_vs_new_path = OUT_DIR / "old_vs_new_paired_ttest_overall.xlsx"
    old_vs_new_overall.to_excel(old_vs_new_path, index=False)
    print(f"Saved to: {old_vs_new_path}")

    # --- 4. Split into groups ---
    print(f"\nSplitting by quartiles of '{SPLIT_COLUMN}':")
    groups = split_by_quartiles(df_bl, SPLIT_COLUMN)

    # --- 5. Print per-group descriptives ---
    print_group_descriptives(groups)

    # --- 6. Build and save group-comparison table ---
    print("\n" + "=" * 60)
    print("Building group-comparison summary table...")
    table = build_baseline_comparison_table(groups)
    print(table.to_string(index=False))

    table_path = OUT_DIR / f"baseline_group_comparison_split_{SPLIT_COLUMN}.xlsx"
    table.to_excel(table_path, index=False)
    print(f"\nComparison table saved to: {table_path}")

    # --- 7. Old-vs-new paired t-tests per group ---
    print("\n" + "=" * 60)
    print("Old-vs-new paired t-tests by performance group:")
    old_vs_new_group = build_old_vs_new_summary_table(df_bl, groups)
    print(old_vs_new_group.to_string(index=False))

    old_vs_new_group_path = OUT_DIR / "old_vs_new_paired_ttest_by_group.xlsx"
    old_vs_new_group.to_excel(old_vs_new_group_path, index=False)
    print(f"\nSaved to: {old_vs_new_group_path}")

    # --- 8. Save per-group data ---
    for label, g in groups.items():
        g_out = g.drop(columns=["Group"], errors="ignore")
        group_path = OUT_DIR / f"baseline_{label.lower()}_n{len(g)}.xlsx"
        g_out.to_excel(group_path, index=False)
        print(f"  {label} group data saved to: {group_path}")

    # --- 9. Save full baseline ---
    baseline_path = OUT_DIR / f"baseline_all_n{n_subjects}.xlsx"
    df_bl.to_excel(baseline_path, index=False)
    print(f"Full baseline data saved to: {baseline_path}")

    print("\n" + "=" * 50)
    print("Baseline analysis complete.")
    print(f"Outputs saved to: {OUT_DIR.resolve()}")
    print("=" * 50)
