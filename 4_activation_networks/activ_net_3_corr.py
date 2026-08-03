# %%
from pathlib import Path
import os
from tqdm import tqdm
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib as mpl
import matplotlib.pyplot as plt
import statsmodels.api as sm

from viz import pcolors

# --------------------------------------------------
# Check cwd, if code_py/xxxx/here, cd to code_py/here
if Path.cwd().parent.name == "code_py":
    os.chdir(Path.cwd().parent)


# ==============================================================================
# 0. Global Configuration & Styling (Colors & Mappings)
# ==============================================================================

# --- Nature Style Colors ---
COLOR_BLUE = "#2166ac"  # Retrieval (Blue)
COLOR_RED = "#ca0020"  # Discrimination (Red)
COLOR_ORANGE = "#e66101"  # Hand (Orange)
COLOR_DEFAULT = "#555555"  # Gray

# IC to Color Mapping (Auto-select color based on network)
IC_INFO_MAP = {
    "IC_26": {"color": COLOR_RED, "name": "Net 26"},
    "IC_37": {"color": COLOR_BLUE, "name": "Net 37"},
    "IC_15": {"color": COLOR_ORANGE, "name": "Net 15"},
}

# Y-Axis Labels: Map variable names to plot titles (used in specific plotting)
Y_VAR_LABELS = {
    "recall_ACC": "Retrieval Acc",
    "recall_ACC_R": "Old Item Acc",
    "recall_ACC_New": "New Item Acc",
    "recall_dprime": "Dprime",
    "recall_criterion": "Criterion",
    "recall_RT": "Retrieval RT",
    "recall_RT_R": "Old Item RT",
    "recall_RT_New": "New Item RT",
}


def get_x_axis_label(contrast_name):
    """Returns a descriptive label for the X-axis based on contrast."""
    if "encoding" in contrast_name.lower():
        return "Encoding"
    elif "recognition" in contrast_name.lower():
        return "Retrieval"
    elif "retrieval_old-fix" in contrast_name.lower():
        return "Old item"
    elif "retrieval_new-fix" in contrast_name.lower():
        return "New item"
    elif "old-vs-new" in contrast_name.lower():
        return "Old vs. New"
    elif "hand" in contrast_name.lower():
        return "Motor"
    return "Activation"


# --- Matplotlib Style Setup for Targeted Plots ---
plt.style.use("default")
mpl.rcParams.update(
    {
        "font.family": "Arial",
        "font.size": 16,
        "axes.labelsize": 16,
        "axes.titlesize": 16,
        "xtick.labelsize": 16,
        "ytick.labelsize": 16,
        "legend.fontsize": 16,
        "figure.dpi": 300,
        "axes.linewidth": 1.2,
    }
)


# ==============================================================================
# 1. Input & Parameters
# ==============================================================================
# %% [markdown]
# ### Data Reading

# %%
# 1. Directly specify the unique behavioral info file
subject_info_file = "../psydata_batteries/final_subj_EM_all_1212_complete_info_update20251016_merged_preproc_paired_py_Old50_dataNum913_with_criterion.xlsx"

# 2. Separately specify the end_fix of the 1st level activation result file
activ_file_endfix = "Old50_dataNum914"

# Read subject info
subj_info_pd_full = pd.read_excel(subject_info_file)

# If there are multiple sessions, extract only the unique subj_id
subj_info_pd = subj_info_pd_full.drop_duplicates(
    subset=["subj_id"], keep="first"
).reset_index(drop=True)

# --------------------------------------------------
covar_list = ["Gender", "Age", "EDUTotal"]
y_var_list = [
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
merge_on = ["subj_id", "session_id"]

# Extract sub-table for merging
covar_pd = subj_info_pd[merge_on + covar_list + y_var_list]

# --------------------------------------------------
mask_region = "Cerebellum_statMap"
N_images_DL = 914
n_comp = 50
spars_alpha = 55
random_state = 42
n_epochs = 50
n_batches = 20

DL_folder = Path(
    f"../DATA_DictLearn_model_fitted_{mask_region}_epoch{n_epochs}_batch{n_batches}_seed{random_state}/"
)
DictLearn_obj_name = f"DictLearn_comp{n_comp}_spars{spars_alpha}_numImg{N_images_DL}"
IC_num = n_comp

IMG_FOLDER_IN = Path(
    f"../DATA_activ_voxel_1stLevel_{DictLearn_obj_name}_{DL_folder.name.split('DictLearn_model_')[-1]}/"
)
RES_FOLDER_OUT = Path(
    f"../DATA_activ_voxel_2ndLevel_{DictLearn_obj_name}_{DL_folder.name.split('DictLearn_model_')[-1]}/glm_covar_{'_'.join(covar_list)}/"
)

print(f"Results output folder: {RES_FOLDER_OUT}")
RES_FOLDER_OUT.mkdir(parents=True, exist_ok=True)


# ==============================================================================
# 2. Main Processing Loop (All Contrasts & ICs)
# ==============================================================================
# %% [markdown]
# ### Iterate through all networks, contrasts, and y_vars; plot scatters and fit models

# %%
results_excel_out = RES_FOLDER_OUT / f"correlation_results_allContrasts.xlsx"

sig_con_list, sig_ic_list, sig_xvar_list = [], [], []
sig_slope_list, sig_pval_list = [], []
sig_r2_list, sig_r2_adj_list, sig_intercept_list = [], [], []
sig_pval_bonf_corrected_list = []

results_contrast_names_list = [
    "encoding-fix_encod",
    "recognition-fix_recog",
    "encoding-fix_encod-vs-recognition-fix_recog",
    "Retrieval_Old-fix",
    "Retrieval_New-fix",
    "Retrieval_Old-vs-New",
    # "HandMove_Left1-fix",
    # "HandMove_Right4-fix",
    # "HandMove_Left1-vs-Right4",
]

IC_names_full = [f"IC_{ic+1}" for ic in range(IC_num)]
# delect IC predefined as motor related
IC_exclude_overlap = ["IC_49", "IC_38", "IC_44", "IC_13", "IC_25"]
IC_exclude_brainstem = ["IC_11", "IC_14", "IC_46"]
IC_names = [
    ic
    for ic in IC_names_full
    if ic not in IC_exclude_overlap and ic not in IC_exclude_brainstem
]

for contrast in results_contrast_names_list:
    print(f"{pcolors.OkBlue}\nProcessing contrast{pcolors.EndC}: {contrast}")

    # Load 1st-level activation data directly using activ_file_endfix
    acti_source = Path(IMG_FOLDER_IN / f"results_{contrast}_{activ_file_endfix}.csv")
    try:
        acti_pd = pd.read_csv(acti_source)
    except FileNotFoundError:
        print(f"  Warning: File not found {acti_source}, skipping...")
        continue

    # Merge with subject info to add covariates
    acti_pd = pd.merge(acti_pd, covar_pd, on=merge_on, how="left")
    acti_pd = acti_pd.dropna()

    # Set Gender values as 1/-1
    acti_pd["Gender"] = acti_pd["Gender"].replace({1: 1, 2: -1})

    if acti_pd.empty:
        print("  Data empty after merge and dropna. Skipping.")
        continue

    # --------------------------------------------------
    for ic_name in tqdm(IC_names):
        # Determine Color and Name based on IC map, default to Gray & original name if unknown
        ic_info = IC_INFO_MAP.get(ic_name, {"color": COLOR_DEFAULT, "name": ic_name})
        current_color = ic_info["color"]
        current_net_name = ic_info["name"]

        for y_var_name in y_var_list:
            x_name = ic_name
            y_name = y_var_name

            # Doing glm regression with covariates
            X = acti_pd[[x_name] + covar_list]
            X = sm.add_constant(X)
            y = acti_pd[y_name]
            model = sm.OLS(y, X).fit()

            p_value_glm = model.pvalues[x_name]
            r_squared_glm = model.rsquared
            r_squared_glm_adj = model.rsquared_adj
            slope_glm = model.params[x_name]
            intercept_glm = model.params["const"]

            # Calculate Bonferroni corrected p-value
            p_value_glm_corrected = p_value_glm * IC_num

            # --------------------------------------------------
            if p_value_glm_corrected < 0.05:
                print(
                    f"{pcolors.OkGreen}\n>>>>>> Significant result found! <<<<<<{pcolors.EndC}"
                )
                print(f"    GLM results for {x_name} vs {y_name} with covariates:")
                print(f"      Slope: {slope_glm}")
                print(f"      R-squared: {r_squared_glm}")
                print(f"      P-value: {p_value_glm}")
                print(f"      Corrected P-value: {p_value_glm_corrected}")

                # Save model summary to text file
                summary_out = (
                    RES_FOLDER_OUT / f"GLM_summary_{contrast}_{x_name}_vs_{y_name}.txt"
                )
                with open(summary_out, "w") as f:
                    f.write(model.summary().as_text())

                # Record significant results
                sig_con_list.append(contrast)
                sig_ic_list.append(y_name)
                sig_xvar_list.append(x_name)
                sig_pval_list.append(p_value_glm)
                sig_r2_list.append(r_squared_glm)
                sig_r2_adj_list.append(r_squared_glm_adj)
                sig_slope_list.append(slope_glm)
                sig_intercept_list.append(intercept_glm)
                sig_pval_bonf_corrected_list.append(p_value_glm_corrected)

                # --------------------------------------------------
                # Plot high-quality specific Nature style regplot
                fig, ax = plt.subplots(figsize=(3.2, 3.2), dpi=300)

                # Combine network name and activation description for X-axis label
                xlabel_str = f"{get_x_axis_label(contrast)}"
                ylabel_str = Y_VAR_LABELS.get(y_name, y_name.replace("_", " "))

                # Plot Regression with CI
                sns.regplot(
                    data=acti_pd,
                    x=x_name,
                    y=y_name,
                    color=current_color,
                    ax=ax,
                    scatter_kws={"s": 40, "alpha": 0.6, "edgecolor": "white"},
                    line_kws={"linewidth": 2.5, "alpha": 0.9, "color": "black"},
                    ci=95,
                )

                ax.set_xlabel(xlabel_str)
                ax.set_ylabel(ylabel_str)

                stats_text = (
                    f"R$^2$ = {r_squared_glm:.3f}\np < 0.001"
                    if p_value_glm_corrected < 0.001
                    else f"R$^2$ = {r_squared_glm:.3f}\np = {p_value_glm_corrected:.3f}"
                )
                if "RT" in y_name:
                    text_x = 0.15
                    text_y = 0.9
                else:
                    text_x = 0.15
                    text_y = 0.3
                ax.text(
                    text_x,
                    text_y,
                    stats_text,
                    transform=ax.transAxes,
                    verticalalignment="top",
                    bbox=dict(
                        boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.8
                    ),
                )

                # ax.set_title(f"{current_net_name}", color="black")

                sns.despine(ax=ax, trim=False)
                plt.tight_layout()

                file_name_clean = (
                    f"scatter_glm_{contrast}_{x_name}_vs_{y_name}_Nature.png"
                )
                fig_out = RES_FOLDER_OUT / file_name_clean
                plt.savefig(fig_out, dpi=300)

                # plt.show() # Uncomment if running in interactive environments
                plt.close()

# Save all significant results to Excel
results_summary_pd = pd.DataFrame(
    {
        "Contrast": sig_con_list,
        "IC": sig_ic_list,
        "X_variable": sig_xvar_list,
        "Slope": sig_slope_list,
        "P_value": sig_pval_list,
        "R_squared": sig_r2_list,
        "R_squared_adj": sig_r2_adj_list,
        "Intercept": sig_intercept_list,
        "P_value_bonf_corrected": sig_pval_bonf_corrected_list,
    }
)
results_summary_pd.to_excel(results_excel_out, index=False)

print(f"\nAll significant results saved to: {RES_FOLDER_OUT}")
