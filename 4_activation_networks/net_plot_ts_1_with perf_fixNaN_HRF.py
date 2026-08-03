#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Script:
    HRF-informed time-resolved brain-behavior modulation analysis
    as a follow-up to group-level activation-behavior association analysis.

Main idea:
    For each subject, IC, and task phase, fit a first-level GLM to the IC time course:

        IC(t) ~ Task_HRF(t) + ACC_HRF(t) + RT_HRF(t) + drift + intercept

    where:
        - Task_HRF is the HRF-convolved task regressor.
        - ACC_HRF is the HRF-convolved trial-level accuracy parametric modulator.
        - RT_HRF is the HRF-convolved trial-level zRT parametric modulator.
        - ACC and RT modulators are mean-centered within subject and phase.
        - ACC and RT enter the same model.
        - A simple AR(1) prewhitening procedure is used.

Outputs:
    1. Subject-level HRF-informed beta table.
    2. Group-level one-sample tests against zero.
    3. Group-comparison Welch tests.
    4. FDR-corrected statistics.
    5. Bar plots for HRF-informed beta mean and SEM (one-sample).

Author:
    Revised for rigorous follow-up analysis of previous activation-behavior associations.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm
from scipy import stats
from scipy.stats import gamma

import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.colors as mcolors
import seaborn as sns

from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, LinearLocator

# ==============================================================================
# 1. USER CONFIGURATION
# ==============================================================================

TR = 2.0
CUT_BEGIN = 6
CUT_END = 3

# Trial and block structure
N_BLOCKS = 6
N_TRIALS_PER_BLOCK = 6
TRIAL_DUR_TR = 2
TRIAL_DUR_SEC = TRIAL_DUR_TR * TR
BLOCK_LEN_TR = 24

# Phase definition after CUT_BEGIN/CUT_END trimming
PHASES_CFG = {
    "Encoding": {
        "slice": slice(0, 144),
        "start_tr": 0,
        "p_key": "en",
    },
    "Retrieval": {
        "slice": slice(150, 294),
        "start_tr": 150,
        "p_key": "re",
    },
}

# Target ICs from previous activation-behavior analysis
IC_ORDER = [26, 37, 15]

COLOR_BLUE = "#4da1d5"
COLOR_RED = "#ff5a5a"
COLOR_ORANGE = "#fd995f"

IC_INFO_MAP = {
    26: {"color": COLOR_RED, "name": "Net 26"},
    37: {"color": COLOR_BLUE, "name": "Net 37"},
    15: {"color": COLOR_ORANGE, "name": "Net 15"},
}

GROUP_NAMES = ["High", "Moderate", "Low"]
GROUP_ORDER = ["High", "Moderate", "Low"]
GROUP_SHORT = {"High": "H", "Moderate": "M", "Low": "L"}

GROUP_PAIRS = [
    ("High", "Moderate"),
    ("High", "Low"),
    ("Moderate", "Low"),
]

MODULATOR_ORDER = ["Task", "ACC", "RT"]
PHASE_ORDER = ["Encoding", "Retrieval"]

# Covariates can be added at group-level if available in subject table.
# The current follow-up analysis primarily estimates within-subject beta values.
GROUP_LEVEL_COVARS = []

# Design settings
HRF_OVERSAMPLING = 16
HIGH_PASS_SEC = 128.0
USE_AR1_PREWHITENING = True
STANDARDIZE_Y = True
STANDARDIZE_REGRESSORS = True

# Multiple comparison correction
FDR_ALPHA = 0.05

# Plot setting
plt.style.use("default")
mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 12,
        "axes.labelsize": 12,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
        "figure.dpi": 300,
        "axes.linewidth": 1.0,
        "lines.linewidth": 2.0,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.1,
    }
)
sns.set_style("ticks")


# ==============================================================================
# 2. PATHS AND DATA SOURCES
# ==============================================================================

if Path.cwd().parent.name == "code_py":
    os.chdir(Path.cwd().parent)

subjects_list_source_list = [
    "../psydata_batteries/final_subj_EM_all_1212_complete_info_update20251016_merged_preproc_paired_py_Old50_dataNum821_with_criterion_split_recall_ACC_high_Num299.xlsx",
    "../psydata_batteries/final_subj_EM_all_1212_complete_info_update20251016_merged_preproc_paired_py_Old50_dataNum821_with_criterion_split_recall_ACC_moderate_Num271.xlsx",
    "../psydata_batteries/final_subj_EM_all_1212_complete_info_update20251016_merged_preproc_paired_py_Old50_dataNum821_with_criterion_split_recall_ACC_low_Num251.xlsx",
]

subjects_list_exclude = "./afterPrep_check_log_merge.xlsx"

if os.path.exists(subjects_list_exclude):
    subj_exclude = pd.read_excel(subjects_list_exclude)
else:
    subj_exclude = pd.DataFrame(columns=["subj_id", "session_id"])

mask_region = "Cerebellum_statMap"
N_images_DL = 914
n_comp = 50
spars_alpha = 55
random_state = 42
n_epochs = 50
n_batches = 20

DL_folder = Path(
    f"../DATA_DictLearn_model_fitted_{mask_region}_"
    f"epoch{n_epochs}_batch{n_batches}_seed{random_state}/"
)

DictLearn_obj_name = f"DictLearn_comp{n_comp}_spars{spars_alpha}_numImg{N_images_DL}"

suffix = DL_folder.name.split("DictLearn_model_")[-1]

IMG_FOLDER_IN = Path(f"../DATA_time_series_{DictLearn_obj_name}_{suffix}/")

OUTPUT_FOLDER = Path(
    f"./results_4_net_HRF_dynamic_brain_behavior_modulation_{DictLearn_obj_name}"
)
OUTPUT_FOLDER.mkdir(exist_ok=True, parents=True)


# ==============================================================================
# 3. BASIC UTILITY FUNCTIONS
# ==============================================================================


def zscore_safe(x):
    x = np.asarray(x, dtype=float)
    m = np.nanmean(x)
    s = np.nanstd(x)
    if not np.isfinite(s) or s <= 1e-12:
        return np.zeros_like(x, dtype=float)
    return (x - m) / s


def finite_or_nan(x):
    try:
        x = float(x)
        if np.isfinite(x):
            return x
        return np.nan
    except Exception:
        return np.nan


def get_significance_stars(p):
    if pd.isna(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def get_group_colors(base_hex):
    """Generate three color shades: High / Moderate / Low, desaturated and slightly brighter overall."""
    rgb = np.array(mcolors.to_rgb(base_hex))
    # Desaturate first: blend 12% toward gray
    gray = np.mean(rgb)
    rgb = rgb + (gray - rgb) * 0.12
    high = mcolors.to_hex(rgb * 0.55)
    mod = mcolors.to_hex(rgb * 0.78)
    # Low: slightly brighter than base color, avoids overlap with dark shades
    low = mcolors.to_hex(1 - (1 - rgb) / 1.10)
    return [high, mod, low]


def fdr_correct_table(df, p_col, out_p_col, out_sig_col, alpha=0.05):
    df = df.copy()
    df[out_p_col] = np.nan
    df[out_sig_col] = False

    if df.empty or p_col not in df.columns:
        return df

    pvals = pd.to_numeric(df[p_col], errors="coerce").values
    mask = np.isfinite(pvals)

    if mask.sum() == 0:
        return df

    reject, p_fdr, _, _ = multipletests(pvals[mask], alpha=alpha, method="fdr_bh")
    df.loc[mask, out_p_col] = p_fdr
    df.loc[mask, out_sig_col] = reject

    return df


# ==============================================================================
# 4. HRF AND DESIGN MATRIX FUNCTIONS
# ==============================================================================


def spm_hrf(tr, oversampling=16, time_length=32.0, onset=0.0):
    """
    Approximate SPM canonical HRF using a double-gamma function.

    Parameters
    ----------
    tr : float
        Repetition time in seconds.
    oversampling : int
        Temporal oversampling factor.
    time_length : float
        HRF duration in seconds.
    onset : float
        HRF onset in seconds.

    Returns
    -------
    hrf : ndarray
        HRF sampled at tr / oversampling.
    """
    dt = tr / oversampling
    time_stamps = np.arange(0, time_length, dt)
    time_stamps = time_stamps - onset

    peak = gamma.pdf(time_stamps, 6)
    undershoot = gamma.pdf(time_stamps, 16)
    hrf = peak - undershoot / 6.0

    hrf = hrf / np.sum(hrf)
    return hrf


def convolve_hrf(neural, tr=2.0, oversampling=16):
    """
    Convolve a TR-level neural regressor with the canonical HRF.

    The neural regressor is upsampled, convolved, and downsampled back to TR.
    """
    neural = np.asarray(neural, dtype=float)
    n_tr = len(neural)

    neural_up = np.repeat(neural, oversampling)
    hrf = spm_hrf(tr, oversampling=oversampling)

    conv_up = np.convolve(neural_up, hrf)[: len(neural_up)]
    conv = conv_up[::oversampling][:n_tr]

    return conv


def make_cosine_drift(n_scans, tr=2.0, high_pass=128.0):
    """
    Build discrete cosine drift regressors similar to fMRI first-level GLM.

    Returns a matrix with shape n_scans x n_drift.
    """
    frame_times = np.arange(n_scans) * tr
    duration = n_scans * tr

    if high_pass is None or high_pass <= 0:
        return np.empty((n_scans, 0))

    n_cycles = int(np.floor(2 * duration / high_pass))

    if n_cycles < 1:
        return np.empty((n_scans, 0))

    drift_cols = []
    for k in range(1, n_cycles + 1):
        drift_cols.append(np.cos((np.pi / duration) * (frame_times + tr / 2.0) * k))

    return np.column_stack(drift_cols)


def add_boxcar_event(arr, onset_tr, dur_tr, amplitude):
    """
    Add boxcar event to TR-level array.
    """
    n = len(arr)
    onset_tr = int(onset_tr)
    dur_tr = int(dur_tr)

    if onset_tr >= n:
        return

    end_tr = min(onset_tr + dur_tr, n)
    if end_tr <= onset_tr:
        return

    arr[onset_tr:end_tr] += amplitude


def center_parametric_values(values):
    """
    Mean-center a parametric modulator using finite values only.
    Missing values remain NaN.
    """
    values = np.asarray(values, dtype=float)
    out = values.copy()
    mask = np.isfinite(out)

    if mask.sum() < 2:
        return out

    out[mask] = out[mask] - np.nanmean(out[mask])
    return out


def build_phase_design_matrix(trial_df, n_scans, tr=2.0):
    """
    Build HRF-convolved design matrix for one subject and one phase.

    Columns:
        const
        Task
        ACC
        RT
        drift_*
    """
    task_neural = np.zeros(n_scans, dtype=float)
    acc_neural = np.zeros(n_scans, dtype=float)
    rt_neural = np.zeros(n_scans, dtype=float)

    if trial_df.empty:
        return None

    trial_df = trial_df.copy()

    acc_vals = center_parametric_values(trial_df["acc"].values)
    rt_vals = center_parametric_values(trial_df["rt_z"].values)

    for i, row in trial_df.iterrows():
        onset_tr = int(row["onset_tr"])

        # Task main effect: all task trials
        add_boxcar_event(
            task_neural,
            onset_tr=onset_tr,
            dur_tr=TRIAL_DUR_TR,
            amplitude=1.0,
        )

        # ACC parametric modulator
        acc_amp = acc_vals[i]
        if np.isfinite(acc_amp):
            add_boxcar_event(
                acc_neural,
                onset_tr=onset_tr,
                dur_tr=TRIAL_DUR_TR,
                amplitude=acc_amp,
            )

        # RT parametric modulator
        rt_amp = rt_vals[i]
        if np.isfinite(rt_amp):
            add_boxcar_event(
                rt_neural,
                onset_tr=onset_tr,
                dur_tr=TRIAL_DUR_TR,
                amplitude=rt_amp,
            )

    task_hrf = convolve_hrf(task_neural, tr=tr, oversampling=HRF_OVERSAMPLING)
    acc_hrf = convolve_hrf(acc_neural, tr=tr, oversampling=HRF_OVERSAMPLING)
    rt_hrf = convolve_hrf(rt_neural, tr=tr, oversampling=HRF_OVERSAMPLING)

    regressors = {
        "Task": task_hrf,
        "ACC": acc_hrf,
        "RT": rt_hrf,
    }

    X_cols = []
    X_names = []

    for name, vec in regressors.items():
        vec = np.asarray(vec, dtype=float)

        if STANDARDIZE_REGRESSORS:
            sd = np.nanstd(vec)
            if np.isfinite(sd) and sd > 1e-12:
                vec = (vec - np.nanmean(vec)) / sd
            else:
                vec = np.zeros_like(vec)
        else:
            vec = vec - np.nanmean(vec)

        X_cols.append(vec)
        X_names.append(name)

    drift = make_cosine_drift(n_scans, tr=tr, high_pass=HIGH_PASS_SEC)

    if drift.shape[1] > 0:
        for k in range(drift.shape[1]):
            d = drift[:, k]
            if STANDARDIZE_REGRESSORS:
                d = zscore_safe(d)
            X_cols.append(d)
            X_names.append(f"drift_{k + 1}")

    X = np.column_stack(X_cols)
    X = sm.add_constant(X, has_constant="add")
    X_names = ["const"] + X_names

    # Remove columns that are all zero except const
    keep = []
    keep_names = []
    for j, name in enumerate(X_names):
        col = X[:, j]
        if name == "const":
            keep.append(j)
            keep_names.append(name)
        else:
            if np.nanstd(col) > 1e-12:
                keep.append(j)
                keep_names.append(name)

    X = X[:, keep]

    return pd.DataFrame(X, columns=keep_names)


# ==============================================================================
# 5. FIRST-LEVEL GLM WITH OPTIONAL AR(1) PREWHITENING
# ==============================================================================


def estimate_ar1_from_residuals(resid):
    resid = np.asarray(resid, dtype=float)

    if len(resid) < 3:
        return 0.0

    e0 = resid[:-1]
    e1 = resid[1:]

    denom = np.sum(e0**2)

    if denom <= 1e-12:
        return 0.0

    rho = np.sum(e0 * e1) / denom
    rho = float(np.clip(rho, -0.8, 0.8))

    if not np.isfinite(rho):
        return 0.0

    return rho


def fit_glm_ar1(y, X_df):
    """
    Fit GLM with approximate AR(1) prewhitening.

    Steps:
        1. OLS.
        2. Estimate AR(1) coefficient from residuals.
        3. Transform y and X:
                y_t' = y_t - rho * y_{t-1}
                X_t' = X_t - rho * X_{t-1}
        4. OLS on transformed data.

    Returns:
        model, rho
    """
    y = np.asarray(y, dtype=float)
    X = np.asarray(X_df.values, dtype=float)

    valid = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    y = y[valid]
    X = X[valid, :]

    if len(y) <= X.shape[1] + 3:
        return None, np.nan

    if STANDARDIZE_Y:
        y = zscore_safe(y)

    ols1 = sm.OLS(y, X).fit()
    rho = estimate_ar1_from_residuals(ols1.resid)

    if not USE_AR1_PREWHITENING:
        return ols1, 0.0

    y_pw = y[1:] - rho * y[:-1]
    X_pw = X[1:, :] - rho * X[:-1, :]

    if len(y_pw) <= X_pw.shape[1] + 3:
        return ols1, rho

    ols2 = sm.OLS(y_pw, X_pw).fit()

    return ols2, rho


def extract_glm_results(model, rho, X_columns, target_terms=("Task", "ACC", "RT")):
    """
    Extract beta, t, p for target terms.
    """
    rows = []

    if model is None:
        for term in target_terms:
            rows.append(
                {
                    "Modulator": term,
                    "Beta": np.nan,
                    "T_value": np.nan,
                    "P_value": np.nan,
                    "AR1_rho": rho,
                    "N_timepoints_model": np.nan,
                    "R_squared": np.nan,
                    "R_squared_adj": np.nan,
                }
            )
        return rows

    params = pd.Series(model.params, index=X_columns)
    tvals = pd.Series(model.tvalues, index=X_columns)
    pvals = pd.Series(model.pvalues, index=X_columns)

    for term in target_terms:
        if term in X_columns:
            beta = params[term]
            tval = tvals[term]
            pval = pvals[term]
        else:
            beta = np.nan
            tval = np.nan
            pval = np.nan

        rows.append(
            {
                "Modulator": term,
                "Beta": beta,
                "T_value": tval,
                "P_value": pval,
                "AR1_rho": rho,
                "N_timepoints_model": int(model.nobs),
                "R_squared": model.rsquared,
                "R_squared_adj": model.rsquared_adj,
            }
        )

    return rows


# ==============================================================================
# 6. BEHAVIOR LOADING AND TRIAL TABLE CREATION
# ==============================================================================


def get_trial_onset_tr(idx):
    """
    Map trial index to phase-local TR onset.

    Each phase:
        6 blocks x 6 trials.
        Each block = 24 TR.
        Each trial occupies 2 TR.
    """
    block_i = idx // N_TRIALS_PER_BLOCK
    trial_j = idx % N_TRIALS_PER_BLOCK
    onset_tr = block_i * BLOCK_LEN_TR + trial_j * TRIAL_DUR_TR
    return onset_tr


def prepare_behavior_trial_tables(img_id):
    """
    Read E-prime behavior file and return trial-level tables for Encoding and Retrieval.

    Encoding ACC:
        subsequent_hit, i.e. whether an encoded stimulus is later correctly recognized.

    Retrieval ACC:
        recall1.ACC.

    RT:
        z-scored within subject across encoding and retrieval trials.
    """
    behav_file = Path(
        f"../psydata_fmri_exp/EM_A_stim_cond/EM_A_img-{img_id}_taskCondList_py.xlsx"
    )

    if not behav_file.exists():
        return None

    df_eprime = pd.read_excel(behav_file)

    en_phase = (
        df_eprime[df_eprime["Procedure"] == "trialpro"].copy().reset_index(drop=True)
    )

    recall_phase = (
        df_eprime[df_eprime["Procedure"] == "recallpro"].copy().reset_index(drop=True)
    )

    if len(en_phase) != 36 or len(recall_phase) != 36:
        return None

    # RT cleaning
    en_phase["en1.RT"] = en_phase["en1.RT"].replace(0, 4000)
    recall_phase["recall1.RT"] = recall_phase["recall1.RT"].replace(0, 4000)

    # Response recoding
    en_phase["en1.RESP"] = en_phase["en1.RESP"].replace({2: 1, 3: 4})
    recall_phase["recall1.RESP"] = recall_phase["recall1.RESP"].replace({2: 1, 3: 4})

    # Accuracy
    en_phase["en1.ACC"] = np.where(
        en_phase["en1.RESP"] == en_phase["en1.CRESP"],
        1.0,
        0.0,
    )

    recall_phase["recall1.ACC"] = np.where(
        recall_phase["recall1.RESP"] == recall_phase["recall1.CRESP"],
        1.0,
        0.0,
    )

    # zRT within subject across both phases
    all_rts = pd.concat(
        [en_phase["en1.RT"], recall_phase["recall1.RT"]],
        ignore_index=True,
    )

    if all_rts.std() > 0:
        all_zrt = (all_rts - all_rts.mean()) / all_rts.std()
    else:
        all_zrt = pd.Series(np.zeros(len(all_rts)))

    en_zrt = all_zrt.iloc[:36].values
    re_zrt = all_zrt.iloc[36:].values

    # Encoding subsequent memory
    subsequent_hit = []

    for idx in range(len(en_phase)):
        en_stim = en_phase.iloc[idx]["stimulus"]

        recall_match = recall_phase[
            (recall_phase["stimulus"] == en_stim) & (recall_phase["condition"] == "R")
        ]

        if len(recall_match) > 0:
            hit_value = recall_match.iloc[0]["recall1.ACC"]
            subsequent_hit.append(float(hit_value))
        else:
            subsequent_hit.append(np.nan)

    en_phase["subsequent_hit"] = subsequent_hit

    enc_rows = []
    rec_rows = []

    for i in range(36):
        enc_rows.append(
            {
                "trial_index": i,
                "block_index": i // N_TRIALS_PER_BLOCK,
                "trial_in_block": i % N_TRIALS_PER_BLOCK,
                "onset_tr": get_trial_onset_tr(i),
                "onset_sec": get_trial_onset_tr(i) * TR,
                "duration_sec": TRIAL_DUR_SEC,
                "acc": finite_or_nan(en_phase.loc[i, "subsequent_hit"]),
                "rt_z": finite_or_nan(en_zrt[i]),
                "raw_rt": finite_or_nan(en_phase.loc[i, "en1.RT"]),
                "stimulus": en_phase.loc[i, "stimulus"],
            }
        )

        rec_rows.append(
            {
                "trial_index": i,
                "block_index": i // N_TRIALS_PER_BLOCK,
                "trial_in_block": i % N_TRIALS_PER_BLOCK,
                "onset_tr": get_trial_onset_tr(i),
                "onset_sec": get_trial_onset_tr(i) * TR,
                "duration_sec": TRIAL_DUR_SEC,
                "acc": finite_or_nan(recall_phase.loc[i, "recall1.ACC"]),
                "rt_z": finite_or_nan(re_zrt[i]),
                "raw_rt": finite_or_nan(recall_phase.loc[i, "recall1.RT"]),
                "stimulus": recall_phase.loc[i, "stimulus"],
                "condition": recall_phase.loc[i, "condition"],
            }
        )

    return {
        "Encoding": pd.DataFrame(enc_rows),
        "Retrieval": pd.DataFrame(rec_rows),
    }


# ==============================================================================
# 7. DATA LOADING
# ==============================================================================


def load_group_data_dict(subj_excel_path, group_name):
    """
    Load fMRI time series and behavior trial tables for each subject.
    """
    if not os.path.exists(subj_excel_path):
        print(f"Subject list not found: {subj_excel_path}")
        return {}

    subj_info_pd = pd.read_excel(subj_excel_path)
    group_data = {}

    for row in tqdm(
        subj_info_pd.itertuples(),
        total=len(subj_info_pd),
        desc=f"Loading {group_name}",
    ):
        subj_id = row.subj_id
        session_id = row.session_id

        img_id = int(float(row.img_id))

        # Exclusion list
        if subj_id in subj_exclude.subj_id.values:
            excluded_sessions = subj_exclude[
                subj_exclude.subj_id == subj_id
            ].session_id.values

            if session_id in excluded_sessions:
                continue

        subj_folder = f"sub-{subj_id}"

        img_fnames = list(
            IMG_FOLDER_IN.glob(f"{subj_folder}/{subj_folder}_ses-{session_id}.csv")
        )

        if not img_fnames:
            continue

        # fMRI loading
        ts = pd.read_csv(img_fnames[0])

        if CUT_BEGIN > 0:
            ts = ts.iloc[CUT_BEGIN:, :]

        if CUT_END > 0:
            ts = ts.iloc[:-CUT_END, :]

        fmri_data = ts.reset_index(drop=True).T.to_numpy()

        # Behavior loading
        trial_tables = prepare_behavior_trial_tables(img_id)
        if trial_tables is None:
            continue

        group_data[subj_id] = {
            "subj_id": subj_id,
            "session_id": session_id,
            "img_id": img_id,
            "ts": fmri_data,
            "trial_tables": trial_tables,
            "group": group_name,
        }

    return group_data


# ==============================================================================
# 8. SUBJECT-LEVEL HRF-INFORMED GLM
# ==============================================================================


def run_subject_phase_ic_glm(subj_id, subj_data, group_name, ic_target, phase_name):
    """
    Fit HRF-informed GLM for one subject, one IC, one phase.
    """
    ic_idx = ic_target - 1

    fmri_data = subj_data["ts"]

    if ic_idx >= fmri_data.shape[0]:
        return []

    raw_ts = fmri_data[ic_idx, :]

    p_info = PHASES_CFG[phase_name]
    phase_slice = p_info["slice"]

    if len(raw_ts) <= phase_slice.start:
        return []

    end_idx = min(phase_slice.stop, len(raw_ts))

    y_phase = raw_ts[phase_slice.start : end_idx]
    n_scans = len(y_phase)

    if n_scans < 30:
        return []

    trial_df = subj_data["trial_tables"][phase_name].copy()

    # Keep only trials with onset inside this phase-length window
    trial_df = trial_df[trial_df["onset_tr"] < n_scans].reset_index(drop=True)

    if trial_df.empty:
        return []

    X_df = build_phase_design_matrix(
        trial_df=trial_df,
        n_scans=n_scans,
        tr=TR,
    )

    if X_df is None or X_df.shape[0] != n_scans:
        return []

    model, rho = fit_glm_ar1(y_phase, X_df)

    glm_rows = extract_glm_results(
        model=model,
        rho=rho,
        X_columns=list(X_df.columns),
        target_terms=MODULATOR_ORDER,
    )

    out_rows = []

    n_acc_valid = int(np.isfinite(trial_df["acc"].values).sum())
    n_rt_valid = int(np.isfinite(trial_df["rt_z"].values).sum())

    for row in glm_rows:
        out = {
            "subj_id": subj_id,
            "session_id": subj_data["session_id"],
            "img_id": subj_data["img_id"],
            "Group": group_name,
            "IC_Target": ic_target,
            "IC_Name": IC_INFO_MAP.get(ic_target, {"name": f"Net {ic_target}"})["name"],
            "Phase": phase_name,
            "N_timepoints_phase": n_scans,
            "N_trials_total": len(trial_df),
            "N_trials_ACC_valid": n_acc_valid,
            "N_trials_RT_valid": n_rt_valid,
        }
        out.update(row)
        out_rows.append(out)

    return out_rows


# ==============================================================================
# 9. GROUP-LEVEL STATISTICS
# ==============================================================================


def one_sample_tests(df_subject):
    """
    Test whether subject-level beta differs from zero within each group.
    """
    rows = []

    for ic in IC_ORDER:
        for phase in PHASE_ORDER:
            for mod in MODULATOR_ORDER:
                for group in GROUP_ORDER:
                    d = df_subject[
                        (df_subject["IC_Target"] == ic)
                        & (df_subject["Phase"] == phase)
                        & (df_subject["Modulator"] == mod)
                        & (df_subject["Group"] == group)
                    ]

                    vals = pd.to_numeric(d["Beta"], errors="coerce").dropna().values

                    if len(vals) < 2 or np.nanstd(vals) <= 1e-12:
                        t_val, p_val = np.nan, np.nan
                    else:
                        t_val, p_val = stats.ttest_1samp(vals, popmean=0.0)

                    rows.append(
                        {
                            "IC_Target": ic,
                            "IC_Name": IC_INFO_MAP.get(ic, {"name": f"Net {ic}"})[
                                "name"
                            ],
                            "Phase": phase,
                            "Modulator": mod,
                            "Group": group,
                            "N": len(vals),
                            "Mean_Beta": np.nanmean(vals) if len(vals) else np.nan,
                            "SEM_Beta": stats.sem(vals) if len(vals) >= 2 else np.nan,
                            "T_vs_0": t_val,
                            "P_vs_0": p_val,
                        }
                    )

    df = pd.DataFrame(rows)
    df = fdr_correct_table(
        df,
        p_col="P_vs_0",
        out_p_col="P_vs_0_FDR",
        out_sig_col="Significant_vs_0_FDR",
        alpha=FDR_ALPHA,
    )

    return df


def anova_and_welch_group_comparisons(df_subject):
    """
    Compare subject-level beta between High, Moderate, and Low groups.
    First performs a one-way ANOVA. If significant (p < 0.05), performs pairwise Welch tests.
    """
    rows = []
    anova_rows = []

    for ic in IC_ORDER:
        for phase in PHASE_ORDER:
            for mod in MODULATOR_ORDER:
                d_high = df_subject[
                    (df_subject["IC_Target"] == ic)
                    & (df_subject["Phase"] == phase)
                    & (df_subject["Modulator"] == mod)
                    & (df_subject["Group"] == "High")
                ]
                d_mod = df_subject[
                    (df_subject["IC_Target"] == ic)
                    & (df_subject["Phase"] == phase)
                    & (df_subject["Modulator"] == mod)
                    & (df_subject["Group"] == "Moderate")
                ]
                d_low = df_subject[
                    (df_subject["IC_Target"] == ic)
                    & (df_subject["Phase"] == phase)
                    & (df_subject["Modulator"] == mod)
                    & (df_subject["Group"] == "Low")
                ]

                x_high = pd.to_numeric(d_high["Beta"], errors="coerce").dropna().values
                x_mod = pd.to_numeric(d_mod["Beta"], errors="coerce").dropna().values
                x_low = pd.to_numeric(d_low["Beta"], errors="coerce").dropna().values

                if len(x_high) < 2 or len(x_mod) < 2 or len(x_low) < 2:
                    f_val, p_anova = np.nan, np.nan
                else:
                    f_val, p_anova = stats.f_oneway(x_high, x_mod, x_low)

                anova_rows.append(
                    {
                        "IC_Target": ic,
                        "Phase": phase,
                        "Modulator": mod,
                        "F_ANOVA": f_val,
                        "P_ANOVA": p_anova,
                    }
                )

                anova_sig = not np.isnan(p_anova) and p_anova < 0.05

                for g1, g2 in GROUP_PAIRS:
                    d1 = df_subject[
                        (df_subject["IC_Target"] == ic)
                        & (df_subject["Phase"] == phase)
                        & (df_subject["Modulator"] == mod)
                        & (df_subject["Group"] == g1)
                    ]

                    d2 = df_subject[
                        (df_subject["IC_Target"] == ic)
                        & (df_subject["Phase"] == phase)
                        & (df_subject["Modulator"] == mod)
                        & (df_subject["Group"] == g2)
                    ]

                    x = pd.to_numeric(d1["Beta"], errors="coerce").dropna().values
                    y = pd.to_numeric(d2["Beta"], errors="coerce").dropna().values

                    if (
                        not anova_sig
                        or len(x) < 2
                        or len(y) < 2
                        or (np.nanstd(x) <= 1e-12 and np.nanstd(y) <= 1e-12)
                    ):
                        t_val, p_val = np.nan, np.nan
                    else:
                        t_val, p_val = stats.ttest_ind(
                            x,
                            y,
                            equal_var=False,
                            nan_policy="omit",
                        )

                    rows.append(
                        {
                            "IC_Target": ic,
                            "IC_Name": IC_INFO_MAP.get(ic, {"name": f"Net {ic}"})[
                                "name"
                            ],
                            "Phase": phase,
                            "Modulator": mod,
                            "Group_1": g1,
                            "Group_2": g2,
                            "N_1": len(x),
                            "N_2": len(y),
                            "Mean_Beta_1": np.nanmean(x) if len(x) else np.nan,
                            "Mean_Beta_2": np.nanmean(y) if len(y) else np.nan,
                            "T_Welch": t_val,
                            "P_Welch": p_val,
                        }
                    )

    df = pd.DataFrame(rows)
    df_anova = pd.DataFrame(anova_rows)

    df = fdr_correct_table(
        df,
        p_col="P_Welch",
        out_p_col="P_Welch_FDR",
        out_sig_col="Significant_Welch_FDR",
        alpha=FDR_ALPHA,
    )

    df_anova = fdr_correct_table(
        df_anova,
        p_col="P_ANOVA",
        out_p_col="P_ANOVA_FDR",
        out_sig_col="Significant_ANOVA_FDR",
        alpha=FDR_ALPHA,
    )

    return df, df_anova


# ==============================================================================
# 10. VISUALIZATION
# ==============================================================================


def plot_all_modulators_bar(df_group_one_sample, modulators, ic_target, out_name):
    """
    Barplot for a single IC:
        Phase -> Modulator -> Group (High / Moderate / Low)

    Stars above bars:
        FDR-corrected one-sample beta vs zero.
    """
    cfg = {
        "font_label": 14,
        "font_tick": 14,
        "font_modulator": 14,
        "font_phase": 14,
        "font_star": 12,
        "line_width": 0.75,
        "cap_size": 2,
        "bar_width": 0.65,
        "gap_group": 1.0,
        "gap_modulator": 1.2,
        "gap_phase": 1.4,
        "fig_size": (7, 3.5),
        "y_pad_ratio": 0.08,
        "y_star_offset": (0.002, 0.002),
    }

    ic_colors = get_group_colors(IC_INFO_MAP[ic_target]["color"])
    group_color_map = {
        "High": ic_colors[0],
        "Moderate": ic_colors[1],
        "Low": ic_colors[2],
    }

    df = df_group_one_sample.copy()

    df = df[
        (df["IC_Target"] == ic_target)
        & (df["Phase"].isin(PHASE_ORDER))
        & (df["Group"].isin(GROUP_ORDER))
        & (df["Modulator"].isin(modulators))
    ].copy()

    if df.empty:
        print(f"Skip bar plot: IC={ic_target}, no data.")
        return

    x_positions = []
    values = []
    sems = []
    colors = []
    hatches = []
    p_fdrs = []
    xtick_labels = []

    current_x = 0.0
    mod_centers = []
    mod_labels = []
    phase_centers = []
    phase_labels = []
    separator_positions = []

    hatch_map = {"Task": "", "ACC": "", "RT": ""}

    for phase_idx, phase in enumerate(PHASE_ORDER):
        phase_start = current_x

        for mod_idx, mod in enumerate(modulators):
            mod_start = current_x

            for group in GROUP_ORDER:
                d = df[
                    (df["Phase"] == phase)
                    & (df["Group"] == group)
                    & (df["Modulator"] == mod)
                ]

                if d.empty:
                    mean_beta = np.nan
                    sem_beta = np.nan
                    p_fdr = np.nan
                else:
                    mean_beta = d.iloc[0]["Mean_Beta"]
                    sem_beta = d.iloc[0]["SEM_Beta"]
                    p_fdr = d.iloc[0]["P_vs_0_FDR"]

                x_positions.append(current_x)
                values.append(mean_beta if np.isfinite(mean_beta) else 0.0)
                sems.append(sem_beta if np.isfinite(sem_beta) else 0.0)
                colors.append(group_color_map[group])
                hatches.append(hatch_map.get(mod, ""))
                p_fdrs.append(p_fdr)
                xtick_labels.append(GROUP_SHORT[group])

                current_x += cfg["gap_group"]

            mod_end = current_x - cfg["gap_group"]
            mod_centers.append((mod_start + mod_end) / 2.0)
            mod_labels.append(mod)

            current_x += cfg["gap_modulator"]

        phase_end = current_x - cfg["gap_modulator"]
        phase_centers.append((phase_start + phase_end) / 2.0)
        phase_labels.append(phase)

        current_x += cfg["gap_phase"]

        if phase_idx < len(PHASE_ORDER) - 1:
            separator_positions.append(current_x - cfg["gap_phase"])

    fig, ax = plt.subplots(figsize=cfg["fig_size"])

    for i in range(len(x_positions)):
        bar = ax.bar(
            x_positions[i],
            values[i],
            yerr=sems[i],
            color=colors[i],
            edgecolor="black",
            linewidth=cfg["line_width"],
            width=cfg["bar_width"],
            capsize=cfg["cap_size"],
            error_kw={"elinewidth": cfg["line_width"], "capthick": cfg["line_width"]},
            hatch=hatches[i],
        )

        star = get_significance_stars(p_fdrs[i])
        if star:
            h = values[i]
            y_pos = (
                h + sems[i] + cfg["y_star_offset"][0]
                if h >= 0
                else h - sems[i] - cfg["y_star_offset"][1]
            )
            va = "bottom" if h >= 0 else "top"
            ax.text(
                x_positions[i],
                y_pos,
                star,
                ha="center",
                va=va,
                fontsize=cfg["font_star"],
            )

    ax.axhline(0, color="black", linewidth=cfg["line_width"])

    # Compute ylim dynamically from current IC data (positive/negative need not be symmetric)
    finite_values = np.asarray(values, dtype=float)
    finite_sems = np.asarray(sems, dtype=float)

    y_low = np.nanmin(finite_values - finite_sems)
    y_high = np.nanmax(finite_values + finite_sems)
    y_low = min(y_low, 0)
    y_high = max(y_high, 0)

    pad = cfg["y_pad_ratio"] * max(y_high - y_low, 0.10)
    pad_low = pad
    pad_high = pad

    # Net15 tightens the negative axis; no need for excessive negative space
    if ic_target == 15:
        pad_low = pad * 0.35

    ax.set_ylim(y_low - pad_low, y_high + pad_high)

    for sep in separator_positions:
        ax.axvline(
            sep,
            color="#444444",
            linestyle="--",
            linewidth=cfg["line_width"] * 0.7,
            alpha=0.55,
        )

    ax.set_xticks(x_positions)
    ax.set_xticklabels(xtick_labels, rotation=0, fontsize=cfg["font_tick"])

    for pos, name in zip(mod_centers, mod_labels):
        ax.text(
            pos,
            -0.14,
            name,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            clip_on=False,
            fontsize=cfg["font_modulator"],
        )

    for pos, name in zip(phase_centers, phase_labels):
        ax.text(
            pos,
            1.06,
            name,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="bottom",
            clip_on=False,
            fontsize=cfg["font_phase"],
        )

    ax.set_ylabel("Beta", fontsize=cfg["font_label"])

    ax.yaxis.set_major_locator(LinearLocator(numticks=5))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.tick_params(axis="y", labelsize=cfg["font_tick"])

    sns.despine(ax=ax)

    ax.spines["left"].set_linewidth(cfg["line_width"])
    ax.spines["bottom"].set_linewidth(cfg["line_width"])

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.12, top=0.85)

    out_path = OUTPUT_FOLDER / out_name
    plt.savefig(out_path, dpi=300)
    plt.close()

    print(f"Saved bar plot: {out_path}")


# ==============================================================================
# 11. EXECUTION
# ==============================================================================

print("\n" + "=" * 80)
print("Loading all groups")
print("=" * 80)

all_data_dicts = [
    load_group_data_dict(path, name)
    for path, name in zip(subjects_list_source_list, GROUP_NAMES)
]

print("\nLoaded subjects:")
for name, d in zip(GROUP_NAMES, all_data_dicts):
    print(f"  {name}: {len(d)} subjects")


print("\n" + "=" * 80)
print("Running HRF-informed subject-level GLM")
print("=" * 80)

all_subject_rows = []

for group_name, group_dict in zip(GROUP_NAMES, all_data_dicts):
    print(f"\nProcessing group: {group_name}")

    for subj_id, subj_data in tqdm(
        group_dict.items(),
        total=len(group_dict),
        desc=f"Subject GLM {group_name}",
    ):
        for ic_target in IC_ORDER:
            for phase_name in PHASE_ORDER:
                rows = run_subject_phase_ic_glm(
                    subj_id=subj_id,
                    subj_data=subj_data,
                    group_name=group_name,
                    ic_target=ic_target,
                    phase_name=phase_name,
                )
                all_subject_rows.extend(rows)

df_subject = pd.DataFrame(all_subject_rows)

if df_subject.empty:
    raise RuntimeError(
        "No subject-level GLM results were generated. Please check input paths and data."
    )


# ==============================================================================
# 12. GROUP-LEVEL STATS
# ==============================================================================

print("\n" + "=" * 80)
print("Running group-level statistics")
print("=" * 80)

df_one_sample = one_sample_tests(df_subject)
df_group_compare, df_anova = anova_and_welch_group_comparisons(df_subject)


# ==============================================================================
# 13. EXPORT TABLES
# ==============================================================================

subject_xlsx = OUTPUT_FOLDER / "Subject_Level_HRF_GLM_Betas.xlsx"
subject_csv = OUTPUT_FOLDER / "Subject_Level_HRF_GLM_Betas.csv"

one_sample_xlsx = OUTPUT_FOLDER / "Group_Level_OneSample_Beta_vs_Zero_FDR.xlsx"
one_sample_csv = OUTPUT_FOLDER / "Group_Level_OneSample_Beta_vs_Zero_FDR.csv"

anova_xlsx = OUTPUT_FOLDER / "Group_ANOVA_FDR.xlsx"
anova_csv = OUTPUT_FOLDER / "Group_ANOVA_FDR.csv"

compare_xlsx = OUTPUT_FOLDER / "Group_Comparison_Welch_Beta_FDR.xlsx"
compare_csv = OUTPUT_FOLDER / "Group_Comparison_Welch_Beta_FDR.csv"

df_subject.to_excel(subject_xlsx, index=False)
df_subject.to_csv(subject_csv, index=False, encoding="utf-8-sig")

df_one_sample.to_excel(one_sample_xlsx, index=False)
df_one_sample.to_csv(one_sample_csv, index=False, encoding="utf-8-sig")

df_anova.to_excel(anova_xlsx, index=False)
df_anova.to_csv(anova_csv, index=False, encoding="utf-8-sig")

df_group_compare.to_excel(compare_xlsx, index=False)
df_group_compare.to_csv(compare_csv, index=False, encoding="utf-8-sig")

print(f"Subject-level GLM beta table saved:\n  {subject_xlsx}\n  {subject_csv}")
print(f"Group one-sample table saved:\n  {one_sample_xlsx}\n  {one_sample_csv}")
print(f"Group ANOVA table saved:\n  {anova_xlsx}\n  {anova_csv}")
print(f"Group comparison table saved:\n  {compare_xlsx}\n  {compare_csv}")


# ==============================================================================
# 14. PLOTS
# ==============================================================================

print("\n" + "=" * 80)
print("Generating plots")
print("=" * 80)

# Plot a separate barplot for each Net
for ic_target in IC_ORDER:
    plot_all_modulators_bar(
        df_group_one_sample=df_one_sample,
        modulators=MODULATOR_ORDER,
        ic_target=ic_target,
        out_name=f"Barplot_HRF_GLM_MeanBeta_Net{ic_target}_OneSample_FDR.png",
    )


# ==============================================================================
# 15. SUMMARY PRINT
# ==============================================================================

print("\n" + "=" * 80)
print("Significant FDR-corrected one-sample effects")
print("=" * 80)

sig_one = df_one_sample[df_one_sample["Significant_vs_0_FDR"] == True].copy()

if sig_one.empty:
    print("No FDR-significant one-sample beta effects.")
else:
    print(
        sig_one[
            [
                "IC_Name",
                "Phase",
                "Modulator",
                "Group",
                "N",
                "Mean_Beta",
                "T_vs_0",
                "P_vs_0",
                "P_vs_0_FDR",
            ]
        ].to_string(index=False)
    )

print("\n" + "=" * 80)
print("Significant FDR-corrected ANOVA effects")
print("=" * 80)

sig_anova = df_anova[df_anova["Significant_ANOVA_FDR"] == True].copy()

if sig_anova.empty:
    print("No FDR-significant ANOVA effects.")
else:
    print(
        sig_anova[
            [
                "IC_Target",
                "Phase",
                "Modulator",
                "F_ANOVA",
                "P_ANOVA",
                "P_ANOVA_FDR",
            ]
        ].to_string(index=False)
    )

print("\n" + "=" * 80)
print("Significant FDR-corrected group differences")
print("=" * 80)

sig_comp = df_group_compare[df_group_compare["Significant_Welch_FDR"] == True].copy()

if sig_comp.empty:
    print("No FDR-significant group differences.")
else:
    print(
        sig_comp[
            [
                "IC_Name",
                "Phase",
                "Modulator",
                "Group_1",
                "Group_2",
                "N_1",
                "N_2",
                "Mean_Beta_1",
                "Mean_Beta_2",
                "T_Welch",
                "P_Welch",
                "P_Welch_FDR",
            ]
        ].to_string(index=False)
    )

print("\nAll done.")
print(f"Results saved in:\n{OUTPUT_FOLDER}")
