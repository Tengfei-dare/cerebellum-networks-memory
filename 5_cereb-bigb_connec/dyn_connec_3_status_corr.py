# %%
"""
Correlation analysis between K-means state frequency and behavioral performance (GLM version)

Goals:
1) Within-subject occurrence percentage of state1/state2 in the encoding / retrieval / overall phases
2) Regression analysis against task behavioral performance
3) Include covariates (Gender, Age, EDUTotal)
4) Save statistical results, figures and summary report

Notes:
- Only percentage is used as the x metric, absolute count is not used
- Figures are plotted using raw values
- Statistical analysis uses OLS/GLM including covariates
- Legend for RT-related variables goes to the top-left, others to the bottom-right
"""

from pathlib import Path
import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns
import statsmodels.api as sm

# --------------------------------------------------
# Check working directory
if Path.cwd().parent.name == "code_py":
    os.chdir(Path.cwd().parent)

# ==============================================================================
# 0. Parameter settings
# ==============================================================================

brain_atlas_name = "schaefer_2018_400Parcels_17Networks"
window_size = 12
step_size = 1

# k value to analyze
SELECTED_K = 2

IMG_FOLDER_IN_cereb = Path(
    "../DATA_cereb_bigbrain_dyn_connec_DictLearn_comp50_spars55_fitted_Cerebellum_statMap_epoch50_batch20_seed42/"
)

result_folder = (
    IMG_FOLDER_IN_cereb
    / f"{brain_atlas_name}_corr_LedoitWolf_win{window_size}_step{step_size}_cluster_analysis"
)

# Selected k value to analyze
selected_k = SELECTED_K

# Input files
labels_file = result_folder / f"cluster_labels_k{selected_k}.csv"
state_seq_file = result_folder / f"state_sequences_k{selected_k}.json"
meta_file = result_folder / f"metadata_k{selected_k}.json"

# Behavior table
behavior_file = "../psydata_batteries/final_subj_EM_all_1212_complete_info_update20251016_merged_preproc_paired_py_Old50_dataNum821_with_criterion.xlsx"

# Output directory
stats_out_folder = result_folder / f"state_behavior_glm_k{selected_k}"
stats_out_folder.mkdir(parents=True, exist_ok=True)

print(f"\nOutput directory: {stats_out_folder}")

# ==============================================================================
# 1. Global style
# ==============================================================================

plt.style.use("default")
mpl.rcParams.update(
    {
        "font.family": "Arial",
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "axes.linewidth": 1.0,
        "lines.linewidth": 2.0,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.1,
    }
)

STATE_COLORS = {
    1: "#2166ac",  # state1
    2: "#ca0020",  # state2
}

# ==============================================================================
# 2. Load data
# ==============================================================================

print(f"\nLoading k={selected_k} results...")

if not labels_file.exists():
    raise FileNotFoundError(f"File not found: {labels_file}")

if not state_seq_file.exists():
    raise FileNotFoundError(f"File not found: {state_seq_file}")

if not meta_file.exists():
    raise FileNotFoundError(f"File not found: {meta_file}")

if not Path(behavior_file).exists():
    raise FileNotFoundError(f"Behavior file not found: {behavior_file}")

results_df = pd.read_csv(labels_file)

with open(state_seq_file, "r") as f:
    state_sequences = json.load(f)

with open(meta_file, "r") as f:
    metadata_k = json.load(f)

behav_pd = pd.read_excel(behavior_file)

# Subject info: take the first row per subj_id to avoid duplicated covariates across sessions
behav_unique = behav_pd.drop_duplicates(subset=["subj_id"], keep="first").reset_index(
    drop=True
)

covar_list = ["Gender", "Age", "EDUTotal"]

behavior_vars = [
    "recall_ACC",
    "recall_ACC_R",
    "recall_ACC_New",
    "recall_FA",
    "recall_dprime",
    "recall_criterion",
    "recall_RT",
    "recall_RT_R",
    "recall_RT_New",
]

need_cols = ["subj_id", "session_id"] + covar_list + behavior_vars
missing_cols = [c for c in need_cols if c not in behav_unique.columns]

if missing_cols:
    raise ValueError(f"Behavior table is missing the following columns: {missing_cols}")

behav_unique = behav_unique[need_cols].copy()

# Convert Gender to 1/-1
behav_unique["Gender"] = behav_unique["Gender"].replace({1: 1, 2: -1})

print(f"Behavior table sample size (unique subj): {len(behav_unique)}")
print(f"State label sample size: {len(results_df)}")

# ==============================================================================
# 3. Define state percentage extraction
# ==============================================================================

STATE_MAP = {
    "state1": 1,
    "state2": 2,
}


def compute_state_percentage_for_subj(results_df, subj_id, phase="overall"):
    """
    Compute the occurrence percentage of state1/state2 within the given phase for a subject

    phase:
        encoding / retrieval / overall

    Output:
        state1_pct
        state2_pct

    Absolute count is not output as an analysis metric.
    """
    subj_df = results_df[results_df["subj_id"] == subj_id].copy()

    if subj_df.empty:
        return None

    if phase == "encoding":
        subj_df = subj_df[subj_df["time_point"] <= 144 - 12]
    elif phase == "retrieval":
        subj_df = subj_df[subj_df["time_point"] >= 150]
    elif phase == "overall":
        pass
    else:
        raise ValueError("phase must be encoding/retrieval/overall")

    if subj_df.empty:
        return None

    n_total = len(subj_df)

    out = {
        "subj_id": subj_id,
        "phase": phase,
        "n_total": n_total,
    }

    for state_name, state_label in STATE_MAP.items():
        n_state = np.sum(subj_df["cluster_label"].values == state_label)
        out[f"{state_name}_pct"] = float(n_state / n_total * 100)

    return out


# ==============================================================================
# 4. Build subject-phase state percentage table
# ==============================================================================

print("\nBuilding state percentage statistics table...")

subj_list = sorted(results_df["subj_id"].unique())
phase_list = ["encoding", "retrieval", "overall"]

freq_records = []

for subj_id in subj_list:
    for phase in phase_list:
        rec = compute_state_percentage_for_subj(
            results_df=results_df,
            subj_id=subj_id,
            phase=phase,
        )
        if rec is not None:
            freq_records.append(rec)

freq_df = pd.DataFrame(freq_records)

# Merge behavior and covariates
freq_df = pd.merge(freq_df, behav_unique, on="subj_id", how="left")
freq_df = freq_df.dropna(subset=covar_list + behavior_vars).reset_index(drop=True)

print(f"State percentage table shape: {freq_df.shape}")
print(freq_df.head())

freq_table_file = (
    stats_out_folder / f"state_percentage_by_subject_phase_k{selected_k}.csv"
)
freq_df.to_csv(freq_table_file, index=False)

print(f"State percentage table saved: {freq_table_file}")

# ==============================================================================
# 5. GLM regression function
# ==============================================================================


def glm_with_covariates(df, x_col, y_col, covars):
    """
    y ~ x + covars

    Returns:
        slope, p_value, r2, r2_adj, intercept, n, model, data_used
    """
    d = df[[x_col, y_col] + covars].dropna().copy()

    if len(d) < 5:
        return None

    # Avoid model errors caused by no variation in x or y
    if d[x_col].nunique() < 2 or d[y_col].nunique() < 2:
        return None

    X = d[[x_col] + covars].astype(float)
    X = sm.add_constant(X)
    y = d[y_col].astype(float)

    model = sm.OLS(y, X).fit()

    return {
        "n": len(d),
        "slope": float(model.params[x_col]),
        "p_value": float(model.pvalues[x_col]),
        "r2": float(model.rsquared),
        "r2_adj": float(model.rsquared_adj),
        "intercept": float(model.params["const"]),
        "model": model,
        "data_used": d,
    }


# ==============================================================================
# 6. GLM analysis: state percentage vs behavioral performance
# ==============================================================================

print("\nStarting GLM analysis (including covariates, using percentage metric only)...")

analysis_rows = []

# Keep only percentage as the x metric
state_measures = [
    "state1_pct",
    "state2_pct",
]

for phase in phase_list:
    phase_df = freq_df[freq_df["phase"] == phase].copy()

    if phase_df.empty:
        continue

    for x_col in state_measures:
        for y_col in behavior_vars:
            res = glm_with_covariates(
                phase_df,
                x_col=x_col,
                y_col=y_col,
                covars=covar_list,
            )

            if res is None:
                continue

            analysis_rows.append(
                {
                    "phase": phase,
                    "x_var": x_col,
                    "y_var": y_col,
                    "n": res["n"],
                    "slope": res["slope"],
                    "p_value": res["p_value"],
                    "r2": res["r2"],
                    "r2_adj": res["r2_adj"],
                    "intercept": res["intercept"],
                }
            )

analysis_df = pd.DataFrame(analysis_rows)

if not analysis_df.empty:
    analysis_df["p_bonf"] = analysis_df["p_value"] * len(analysis_df)
    analysis_df["p_bonf"] = analysis_df["p_bonf"].clip(upper=1.0)
    analysis_df["sig_bonf"] = analysis_df["p_bonf"] < 0.05
    analysis_df["sig_raw"] = analysis_df["p_value"] < 0.05

analysis_out_file = (
    stats_out_folder / f"state_percentage_behavior_glm_results_k{selected_k}.csv"
)
analysis_df.to_csv(analysis_out_file, index=False)

print(f"GLM results saved: {analysis_out_file}")

# ==============================================================================
# 7. Result plotting (raw values + GLM statistics)
# ==============================================================================

print("\nPlotting scatter plots...")

for _, row in analysis_df.iterrows():
    phase = row["phase"]
    x_col = row["x_var"]
    y_col = row["y_var"]

    phase_df = freq_df[freq_df["phase"] == phase].copy()

    if phase_df.empty:
        continue

    d = phase_df[[x_col, y_col] + covar_list].dropna().copy()

    if d.empty:
        continue

    fig, ax = plt.subplots(figsize=(3.8, 3.4), dpi=300)

    # Raw-value scatter plot + regression line
    sns.regplot(
        data=d,
        x=x_col,
        y=y_col,
        ax=ax,
        color=STATE_COLORS[1] if "state1" in x_col else STATE_COLORS[2],
        scatter_kws={
            "s": 45,
            "alpha": 0.7,
            "edgecolor": "white",
        },
        line_kws={
            "linewidth": 2.2,
            "alpha": 0.9,
            "color": "black",
        },
        ci=95,
    )

    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col)
    ax.set_title(f"{phase}: {x_col} vs {y_col}", fontweight="bold", fontsize=12)

    # In-figure statistics: GLM results
    stats_text = (
        f"beta = {row['slope']:.3f}\n"
        f"p = {row['p_value']:.3g}\n"
        f"R2 = {row['r2']:.3f}"
    )

    ax.text(
        0.7,
        0.8,
        stats_text,
        transform=ax.transAxes,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.85),
    )

    sns.despine(ax=ax)
    plt.tight_layout()

    out_fig = (
        stats_out_folder / f"scatter_{phase}_{x_col}_vs_{y_col}_glm_k{selected_k}.png"
    )
    plt.savefig(out_fig, dpi=300, bbox_inches="tight")
    plt.close()

print("Scatter plots saved")

# ==============================================================================
# 8. Generate summary table
# ==============================================================================

summary_rows = []

if not analysis_df.empty:
    for phase in phase_list:
        tmp = analysis_df[analysis_df["phase"] == phase].copy()

        if tmp.empty:
            continue

        for state_key in ["state1", "state2"]:
            x_name = f"{state_key}_pct"

            sub = tmp[tmp["x_var"] == x_name].copy()

            if sub.empty:
                continue

            best_idx = sub["p_value"].idxmin()
            best_row = sub.loc[best_idx]

            summary_rows.append(
                {
                    "phase": phase,
                    "state": state_key,
                    "measure": "percentage",
                    "x_var": x_name,
                    "best_behavior": best_row["y_var"],
                    "slope": best_row["slope"],
                    "p_value": best_row["p_value"],
                    "r2": best_row["r2"],
                    "r2_adj": best_row["r2_adj"],
                    "p_bonf": best_row["p_bonf"],
                    "sig_raw": best_row["sig_raw"],
                    "sig_bonf": best_row["sig_bonf"],
                    "n": best_row["n"],
                }
            )

summary_df = pd.DataFrame(summary_rows)

summary_file = (
    stats_out_folder / f"state_percentage_behavior_glm_summary_k{selected_k}.csv"
)
summary_df.to_csv(summary_file, index=False)

print(f"Summary table saved: {summary_file}")

# ==============================================================================
# 9. Generate text report
# ==============================================================================

report_lines = []

report_lines.append(f"# State percentage behavior correlation report (k={selected_k})\n")

report_lines.append("## Analysis goals")
report_lines.append(
    "- Test whether the within-subject occurrence percentage of state1/state2 in the encoding / retrieval / overall phases correlates with behavioral performance"
)
report_lines.append("- Only percentage metric is used, absolute count is not used")
report_lines.append(f"- Covariates: {', '.join(covar_list)}")
report_lines.append("")

report_lines.append("## GLM model")
report_lines.append("Each model has the form:")
report_lines.append("")
report_lines.append("behavior ~ state_percentage + Gender + Age + EDUTotal")
report_lines.append("")

report_lines.append("## Data overview")
report_lines.append(f"- Number of subjects: {freq_df['subj_id'].nunique()}")
report_lines.append(f"- Number of phases: {freq_df['phase'].nunique()}")
report_lines.append(f"- State percentage table sample size: {len(freq_df)}")
report_lines.append(f"- Number of behavior variables: {len(behavior_vars)}")
report_lines.append("")

report_lines.append("## Significant results (after Bonferroni correction)")

if not analysis_df.empty and (analysis_df["p_bonf"] < 0.05).any():
    for _, r in (
        analysis_df[analysis_df["p_bonf"] < 0.05].sort_values("p_bonf").iterrows()
    ):
        report_lines.append(
            f"- {r['phase']} | {r['x_var']} vs {r['y_var']}: "
            f"beta={r['slope']:.3f}, "
            f"p={r['p_value']:.4g}, "
            f"p_bonf={r['p_bonf']:.4g}, "
            f"R2={r['r2']:.3f}, "
            f"n={int(r['n'])}"
        )
else:
    report_lines.append("- No significant results after Bonferroni correction")

report_lines.append("")
report_lines.append("## Summary files")
report_lines.append(f"- {analysis_out_file.name}")
report_lines.append(f"- {summary_file.name}")
report_lines.append(f"- {freq_table_file.name}")

report_file = (
    stats_out_folder / f"state_percentage_behavior_glm_report_k{selected_k}.txt"
)

with open(report_file, "w", encoding="utf-8") as f:
    f.write("\n".join(report_lines))

print(f"Report saved: {report_file}")
print("\n".join(report_lines))

# ==============================================================================
# 10. Result overview output
# ==============================================================================

print("\n" + "=" * 70)
print("State percentage - behavior GLM analysis complete")
print("=" * 70)
print(f"Output directory: {stats_out_folder}")
print(f"State percentage table: {freq_table_file.name}")
print(f"GLM result table: {analysis_out_file.name}")
print(f"Summary table: {summary_file.name}")
print(f"Report: {report_file.name}")
print("=" * 70)
