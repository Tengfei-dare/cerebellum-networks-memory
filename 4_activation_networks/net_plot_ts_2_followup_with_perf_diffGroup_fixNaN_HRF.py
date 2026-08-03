#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Longitudinal HRF-informed brain-behavior modulation analysis.
Baseline vs Follow-up, maintain / decrease groups.

One barplot per group x IC (Phase -> Modulator -> Timepoint).

Main model:
    IC(t) ~ Task_HRF(t) + ACC_HRF(t) + RT_HRF(t) + drift + intercept
    - ACC / RT are trial-level parametric modulators
    - AR(1) prewhitening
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

PHASE_ORDER = ["Encoding", "Retrieval"]

# Target ICs
IC_ORDER = [26, 37, 15]
TARGET_ICS = IC_ORDER

COLOR_BLUE = "#4da1d5"
COLOR_RED = "#ff5a5a"
COLOR_ORANGE = "#fd995f"

IC_INFO_MAP = {
    26: {"color": COLOR_RED, "name": "Net 26"},
    37: {"color": COLOR_BLUE, "name": "Net 37"},
    15: {"color": COLOR_ORANGE, "name": "Net 15"},
}

MODULATOR_ORDER = ["Task", "ACC", "RT"]
TIMEPOINT_ORDER = ["baseline", "followup"]
TIMEPOINT_LABEL = {"baseline": "Baseline", "followup": "Follow-up"}
TIMEPOINT_SHORT = {"baseline": "B", "followup": "F"}

GROUP_VAR = "recall_ACC_diff"
GROUP_ORDER = ["maintain", "decrease"]

# Design settings
HRF_OVERSAMPLING = 16
HIGH_PASS_SEC = 128.0
USE_AR1_PREWHITENING = True
STANDARDIZE_Y = True
STANDARDIZE_REGRESSORS = True

# Multiple comparison correction
FDR_ALPHA = 0.05

# Paths
FOLDER_PSY = Path("../psydata_batteries/")

FNAME_EXCEL = (
    "final_subj_EM_all_1212_complete_info_update20251016_merged_preproc_paired_py_"
    "Old50_dataNum913_with_criterion_followup_SubjNum78_change_maxdiff.xlsx"
)
FPATH_EXCEL = FOLDER_PSY / FNAME_EXCEL

FNAME_IMG_INFO = (
    "final_subj_EM_all_1212_complete_info_update20251016_merged_preproc_paired_py_"
    "Old50_dataNum913_with_criterion.xlsx"
)
FPATH_IMG_INFO = FOLDER_PSY / FNAME_IMG_INFO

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

OUTPUT_ROOT = Path(
    f"./results_4_followup_HRF_dynamic_brain_behavior_modulation_{DictLearn_obj_name}"
)
OUTPUT_ROOT.mkdir(exist_ok=True, parents=True)


# ==============================================================================
# 2. PLOTTING STYLE
# ==============================================================================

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


def adjust_color(hex_color, factor):
    """
    factor > 1: lighten
    factor < 1: darken
    """
    rgb = np.array(mcolors.to_rgb(hex_color))

    if factor < 1:
        return mcolors.to_hex(rgb * factor)

    return mcolors.to_hex(1 - (1 - rgb) / factor)


def get_timepoint_color(base_hex, timepoint):
    """Baseline slightly lighter, Follow-up slightly darker, kept distinguishable."""
    if timepoint == "baseline":
        return adjust_color(base_hex, 1.30)
    return adjust_color(base_hex, 0.78)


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


def sem_safe(vals):
    vals = pd.to_numeric(pd.Series(vals), errors="coerce").dropna().values

    if len(vals) < 2:
        return np.nan

    return stats.sem(vals)


# ==============================================================================
# 4. HRF AND DESIGN MATRIX FUNCTIONS
# ==============================================================================


def spm_hrf(tr, oversampling=16, time_length=32.0, onset=0.0):
    """
    Approximate SPM canonical HRF using double-gamma function.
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
    Convolve TR-level neural regressor with canonical HRF.
    """
    neural = np.asarray(neural, dtype=float)
    n_tr = len(neural)

    neural_up = np.repeat(neural, oversampling)
    hrf = spm_hrf(tr, oversampling=oversampling)

    conv_up = np.convolve(neural_up, hrf)[: len(neural_up)]
    conv = conv_up[::oversampling][:n_tr]

    return conv


def make_cosine_drift(n_scans, tr=2.0, high_pass=128.0):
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
    values = np.asarray(values, dtype=float)
    out = values.copy()
    mask = np.isfinite(out)

    if mask.sum() < 2:
        return out

    out[mask] = out[mask] - np.nanmean(out[mask])
    return out


def build_phase_design_matrix(trial_df, n_scans, tr=2.0):
    """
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

    trial_df = trial_df.copy().reset_index(drop=True)

    acc_vals = center_parametric_values(trial_df["acc"].values)
    rt_vals = center_parametric_values(trial_df["rt_z"].values)

    for i, row in trial_df.iterrows():
        onset_tr = int(row["onset_tr"])

        add_boxcar_event(
            task_neural,
            onset_tr=onset_tr,
            dur_tr=TRIAL_DUR_TR,
            amplitude=1.0,
        )

        acc_amp = acc_vals[i]
        if np.isfinite(acc_amp):
            add_boxcar_event(
                acc_neural,
                onset_tr=onset_tr,
                dur_tr=TRIAL_DUR_TR,
                amplitude=acc_amp,
            )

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

    # Remove zero columns except const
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
    block_i = idx // N_TRIALS_PER_BLOCK
    trial_j = idx % N_TRIALS_PER_BLOCK
    onset_tr = block_i * BLOCK_LEN_TR + trial_j * TRIAL_DUR_TR
    return onset_tr


def prepare_behavior_trial_tables(img_id):
    """
    Encoding ACC:
        subsequent_hit, i.e. whether encoded stimulus is later correctly recognized.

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

    # Trial accuracy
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
# 7. METADATA PREPARATION
# ==============================================================================


def prepare_metadata():
    if not FPATH_EXCEL.exists():
        raise FileNotFoundError(f"Excel not found: {FPATH_EXCEL}")

    if not FPATH_IMG_INFO.exists():
        raise FileNotFoundError(f"Image info Excel not found: {FPATH_IMG_INFO}")

    df_all = pd.read_excel(FPATH_EXCEL)
    df_img_info = pd.read_excel(FPATH_IMG_INFO)

    required_cols = ["subj_id", "sess_id_1", "sess_id_2", GROUP_VAR]
    missing_cols = [c for c in required_cols if c not in df_all.columns]

    if missing_cols:
        raise ValueError(f"Missing columns in main Excel: {missing_cols}")

    for c in required_cols:
        df_all[c] = pd.to_numeric(df_all[c], errors="coerce")

    df_all = df_all.dropna(subset=required_cols).copy()

    df_all["subj_id"] = df_all["subj_id"].astype(int)
    df_all["sess_id_1"] = df_all["sess_id_1"].astype(int)
    df_all["sess_id_2"] = df_all["sess_id_2"].astype(int)

    sess_col_info = "session_id" if "session_id" in df_img_info.columns else "sess_id"

    df_img_sub = (
        df_img_info[["subj_id", sess_col_info, "img_id"]].drop_duplicates().copy()
    )

    for c in ["subj_id", sess_col_info, "img_id"]:
        df_img_sub[c] = pd.to_numeric(df_img_sub[c], errors="coerce")

    df_img_sub = df_img_sub.dropna(subset=["subj_id", sess_col_info, "img_id"]).copy()

    df_img_sub["subj_id"] = df_img_sub["subj_id"].astype(int)
    df_img_sub[sess_col_info] = df_img_sub[sess_col_info].astype(int)
    df_img_sub["img_id"] = df_img_sub["img_id"].astype(int)

    for col in ["img_id_1", "img_id_2", "img_id_x", "img_id_y", "img_id"]:
        if col in df_all.columns:
            df_all = df_all.drop(columns=[col])

    df_all = df_all.merge(
        df_img_sub.rename(columns={sess_col_info: "sess_id_1", "img_id": "img_id_1"}),
        on=["subj_id", "sess_id_1"],
        how="left",
    )

    df_all = df_all.merge(
        df_img_sub.rename(columns={sess_col_info: "sess_id_2", "img_id": "img_id_2"}),
        on=["subj_id", "sess_id_2"],
        how="left",
    )

    df_all = df_all.dropna(subset=["img_id_1", "img_id_2"]).copy()
    df_all["img_id_1"] = df_all["img_id_1"].astype(int)
    df_all["img_id_2"] = df_all["img_id_2"].astype(int)

    out_excel_path = OUTPUT_ROOT / f"{FPATH_EXCEL.stem}_with_imgID.xlsx"
    df_all.to_excel(out_excel_path, index=False)

    return df_all


# ==============================================================================
# 8. DATA LOADING
# ==============================================================================


def is_excluded(subj_id, session_id):
    if subj_exclude.empty:
        return False

    if (
        "subj_id" not in subj_exclude.columns
        or "session_id" not in subj_exclude.columns
    ):
        return False

    if subj_id not in subj_exclude.subj_id.values:
        return False

    excluded_sessions = subj_exclude[subj_exclude.subj_id == subj_id].session_id.values

    return session_id in excluded_sessions


def load_one_session(subj_id, session_id, img_id):
    """
    Load fMRI time series and behavior trial tables for one session.
    """
    if is_excluded(subj_id, session_id):
        return None

    subj_folder = f"sub-{subj_id}"
    ts_path = IMG_FOLDER_IN / subj_folder / f"{subj_folder}_ses-{session_id}.csv"

    if not ts_path.exists():
        return None

    ts = pd.read_csv(ts_path)

    if CUT_BEGIN > 0:
        ts = ts.iloc[CUT_BEGIN:, :]

    if CUT_END > 0:
        ts = ts.iloc[:-CUT_END, :]

    fmri_data = ts.reset_index(drop=True).T.to_numpy()

    trial_tables = prepare_behavior_trial_tables(img_id)

    if trial_tables is None:
        return None

    return {
        "subj_id": subj_id,
        "session_id": session_id,
        "img_id": img_id,
        "ts": fmri_data,
        "trial_tables": trial_tables,
    }


def load_paired_group_data(df_group, group_name):
    """
    Load baseline and follow-up data for all valid paired subjects in one group.
    """
    group_data = {}

    for row in tqdm(
        df_group.itertuples(),
        total=len(df_group),
        desc=f"Loading paired sessions: {group_name}",
    ):
        subj_id = int(row.subj_id)
        sess1 = int(row.sess_id_1)
        sess2 = int(row.sess_id_2)
        img1 = int(row.img_id_1)
        img2 = int(row.img_id_2)

        baseline_data = load_one_session(subj_id, sess1, img1)
        followup_data = load_one_session(subj_id, sess2, img2)

        if baseline_data is None or followup_data is None:
            continue

        group_data[subj_id] = {
            "subj_id": subj_id,
            "Group": group_name,
            "baseline": baseline_data,
            "followup": followup_data,
            GROUP_VAR: row.recall_ACC_diff,
        }

    return group_data


# ==============================================================================
# 9. SUBJECT-LEVEL HRF-INFORMED GLM
# ==============================================================================


def run_subject_timepoint_phase_ic_glm(
    subj_id,
    subj_data_tp,
    group_name,
    timepoint,
    ic_target,
    phase_name,
    recall_acc_diff=np.nan,
):
    ic_idx = ic_target - 1
    fmri_data = subj_data_tp["ts"]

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

    trial_df = subj_data_tp["trial_tables"][phase_name].copy()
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
            "session_id": subj_data_tp["session_id"],
            "img_id": subj_data_tp["img_id"],
            "Group": group_name,
            "Timepoint": timepoint,
            "Timepoint_Label": TIMEPOINT_LABEL[timepoint],
            GROUP_VAR: recall_acc_diff,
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


def run_group_subject_glm(group_data, group_name):
    all_rows = []

    for subj_id, subj_pair in tqdm(
        group_data.items(),
        total=len(group_data),
        desc=f"Subject GLM: {group_name}",
    ):
        recall_acc_diff = subj_pair.get(GROUP_VAR, np.nan)

        for timepoint in TIMEPOINT_ORDER:
            subj_data_tp = subj_pair[timepoint]

            for ic_target in IC_ORDER:
                for phase_name in PHASE_ORDER:
                    rows = run_subject_timepoint_phase_ic_glm(
                        subj_id=subj_id,
                        subj_data_tp=subj_data_tp,
                        group_name=group_name,
                        timepoint=timepoint,
                        ic_target=ic_target,
                        phase_name=phase_name,
                        recall_acc_diff=recall_acc_diff,
                    )
                    all_rows.extend(rows)

    return pd.DataFrame(all_rows)


# ==============================================================================
# 10. LONGITUDINAL GROUP-LEVEL STATISTICS
# ==============================================================================


def one_sample_tests_by_timepoint(df_subject):
    """
    Test beta vs 0 within each group × timepoint × IC × phase × modulator.
    """
    rows = []

    for group in GROUP_ORDER:
        for tp in TIMEPOINT_ORDER:
            for ic in IC_ORDER:
                for phase in PHASE_ORDER:
                    for mod in MODULATOR_ORDER:
                        d = df_subject[
                            (df_subject["Group"] == group)
                            & (df_subject["Timepoint"] == tp)
                            & (df_subject["IC_Target"] == ic)
                            & (df_subject["Phase"] == phase)
                            & (df_subject["Modulator"] == mod)
                        ]

                        vals = pd.to_numeric(d["Beta"], errors="coerce").dropna().values

                        if len(vals) < 2 or np.nanstd(vals) <= 1e-12:
                            t_val, p_val = np.nan, np.nan
                        else:
                            t_val, p_val = stats.ttest_1samp(vals, popmean=0.0)

                        rows.append(
                            {
                                "Group": group,
                                "Timepoint": tp,
                                "Timepoint_Label": TIMEPOINT_LABEL[tp],
                                "IC_Target": ic,
                                "IC_Name": IC_INFO_MAP.get(ic, {"name": f"Net {ic}"})[
                                    "name"
                                ],
                                "Phase": phase,
                                "Modulator": mod,
                                "N": len(vals),
                                "Mean_Beta": np.nanmean(vals) if len(vals) else np.nan,
                                "SEM_Beta": (
                                    stats.sem(vals) if len(vals) >= 2 else np.nan
                                ),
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


def paired_baseline_followup_tests(df_subject):
    """
    Paired t-test:
        Follow-up beta vs Baseline beta
    within each group × IC × phase × modulator.
    """
    rows = []

    for group in GROUP_ORDER:
        for ic in IC_ORDER:
            for phase in PHASE_ORDER:
                for mod in MODULATOR_ORDER:
                    d = df_subject[
                        (df_subject["Group"] == group)
                        & (df_subject["IC_Target"] == ic)
                        & (df_subject["Phase"] == phase)
                        & (df_subject["Modulator"] == mod)
                    ].copy()

                    d["Beta"] = pd.to_numeric(d["Beta"], errors="coerce")

                    wide = d.pivot_table(
                        index="subj_id",
                        columns="Timepoint",
                        values="Beta",
                        aggfunc="mean",
                    )

                    if "baseline" not in wide.columns or "followup" not in wide.columns:
                        vals_base = np.array([])
                        vals_foll = np.array([])
                    else:
                        wide = wide.dropna(subset=["baseline", "followup"])
                        vals_base = wide["baseline"].values
                        vals_foll = wide["followup"].values

                    if (
                        len(vals_base) < 2
                        or len(vals_foll) < 2
                        or np.nanstd(vals_foll - vals_base) <= 1e-12
                    ):
                        t_val, p_val = np.nan, np.nan
                    else:
                        t_val, p_val = stats.ttest_rel(
                            vals_foll,
                            vals_base,
                            nan_policy="omit",
                        )

                    delta = vals_foll - vals_base

                    rows.append(
                        {
                            "Group": group,
                            "IC_Target": ic,
                            "IC_Name": IC_INFO_MAP.get(ic, {"name": f"Net {ic}"})[
                                "name"
                            ],
                            "Phase": phase,
                            "Modulator": mod,
                            "N_paired": len(delta),
                            "Baseline_Mean_Beta": (
                                np.nanmean(vals_base) if len(vals_base) else np.nan
                            ),
                            "Followup_Mean_Beta": (
                                np.nanmean(vals_foll) if len(vals_foll) else np.nan
                            ),
                            "Mean_Delta_Beta_Followup_minus_Baseline": (
                                np.nanmean(delta) if len(delta) else np.nan
                            ),
                            "SEM_Delta_Beta": (
                                stats.sem(delta) if len(delta) >= 2 else np.nan
                            ),
                            "T_paired_Followup_vs_Baseline": t_val,
                            "P_paired_Followup_vs_Baseline": p_val,
                        }
                    )

    df = pd.DataFrame(rows)

    df = fdr_correct_table(
        df,
        p_col="P_paired_Followup_vs_Baseline",
        out_p_col="P_paired_Followup_vs_Baseline_FDR",
        out_sig_col="Significant_Paired_FDR",
        alpha=FDR_ALPHA,
    )

    return df


# ==============================================================================
# 11. VISUALIZATION: BAR PLOT
# ==============================================================================


def plot_all_modulators_bar_longitudinal(
    df_one_sample,
    df_paired,
    group_name,
    ic_target,
    out_path,
):
    """Barplot for a single IC x Group: Phase -> Modulator -> Timepoint (B / F)."""
    cfg = {
        "font_label": 16,
        "font_tick": 16,
        "font_modulator": 16,
        "font_phase": 16,
        "font_star": 14,
        "line_width": 0.75,
        "cap_size": 2,
        "bar_width": 0.65,
        "gap_timepoint": 1.0,
        "gap_modulator": 1.2,
        "gap_phase": 1.4,
        "fig_size": (5.5, 3.5),
        "y_pad_ratio": 0.08,
        "y_star_offset": (0.002, 0.002),
    }

    base_color = IC_INFO_MAP[ic_target]["color"]
    timepoint_color_map = {
        "baseline": get_timepoint_color(base_color, "baseline"),
        "followup": get_timepoint_color(base_color, "followup"),
    }

    df = df_one_sample.copy()
    df["IC_Target"] = pd.to_numeric(df["IC_Target"], errors="coerce")
    df = df[
        (df["Group"] == group_name)
        & (df["IC_Target"] == ic_target)
        & (df["Phase"].isin(PHASE_ORDER))
        & (df["Timepoint"].isin(TIMEPOINT_ORDER))
        & (df["Modulator"].isin(MODULATOR_ORDER))
    ].copy()

    if df.empty:
        print(f"Skip bar plot: group={group_name}, IC={ic_target}, no data.")
        return

    x_positions = []
    values = []
    sems = []
    colors = []
    hatches = []
    p_fdrs = []
    xtick_labels = []
    bar_key = []

    current_x = 0.0
    mod_centers = []
    mod_labels = []
    phase_centers = []
    phase_labels = []
    separator_positions = []

    x_map = {}
    hatch_map = {"Task": "", "ACC": "", "RT": ""}

    for phase_idx, phase in enumerate(PHASE_ORDER):
        phase_start = current_x
        for mod_idx, mod in enumerate(MODULATOR_ORDER):
            mod_start = current_x
            for tp in TIMEPOINT_ORDER:
                d = df[
                    (df["Phase"] == phase)
                    & (df["Modulator"] == mod)
                    & (df["Timepoint"] == tp)
                ]
                if d.empty:
                    mean_beta, sem_beta, p_fdr = np.nan, np.nan, np.nan
                else:
                    mean_beta = d.iloc[0]["Mean_Beta"]
                    sem_beta = d.iloc[0]["SEM_Beta"]
                    p_fdr = d.iloc[0]["P_vs_0_FDR"]

                xpos = current_x
                x_positions.append(xpos)
                values.append(mean_beta if np.isfinite(mean_beta) else 0.0)
                sems.append(sem_beta if np.isfinite(sem_beta) else 0.0)
                colors.append(timepoint_color_map[tp])
                hatches.append(hatch_map.get(mod, ""))
                p_fdrs.append(p_fdr)
                xtick_labels.append(TIMEPOINT_SHORT[tp])
                bar_key.append((ic_target, phase, mod, tp))
                x_map[(ic_target, phase, mod, tp)] = xpos
                current_x += cfg["gap_timepoint"]

            mod_end = current_x - cfg["gap_timepoint"]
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
        ax.bar(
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

    # Paired FDR brackets (current IC only)
    y_min, y_max = ax.get_ylim()
    y_range = y_max - y_min

    dfp = df_paired.copy()
    if not dfp.empty:
        dfp["IC_Target"] = pd.to_numeric(dfp["IC_Target"], errors="coerce")
        dfp = dfp[
            (dfp["Group"] == group_name)
            & (dfp["IC_Target"] == ic_target)
            & (dfp["Phase"].isin(PHASE_ORDER))
            & (dfp["Modulator"].isin(MODULATOR_ORDER))
            & (dfp["Significant_Paired_FDR"] == True)
        ].copy()

        bracket_level_counter = {}
        for _, row in dfp.iterrows():
            phase = row["Phase"]
            mod = row["Modulator"]
            k1 = (ic_target, phase, mod, "baseline")
            k2 = (ic_target, phase, mod, "followup")
            if k1 not in x_map or k2 not in x_map:
                continue
            x1 = x_map[k1]
            x2 = x_map[k2]
            star = get_significance_stars(row["P_paired_Followup_vs_Baseline_FDR"])
            if not star:
                continue
            idx1 = bar_key.index(k1)
            idx2 = bar_key.index(k2)
            y_base = max(values[idx1] + sems[idx1], values[idx2] + sems[idx2], 0)
            key = (ic_target, phase)
            level = bracket_level_counter.get(key, 0)
            bracket_level_counter[key] = level + 1
            y = y_base + y_range * (0.04 + level * 0.05)
            h = y_range * 0.018
            ax.plot(
                [x1, x1, x2, x2],
                [y, y + h, y + h, y],
                color="black",
                linewidth=cfg["line_width"],
                clip_on=False,
            )
            ax.text(
                (x1 + x2) / 2.0,
                y + h,
                star,
                ha="center",
                va="bottom",
                fontsize=cfg["font_star"],
                clip_on=False,
            )

    # Dashed separators between phases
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

    # Modulator labels at the bottom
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

    # Phase labels at the top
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

    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved bar plot: {out_path}")


# ==============================================================================
# 12. GROUP PIPELINE
# ==============================================================================


def run_one_group(df_group, group_name, group_rule_label):
    group_n = len(df_group)

    output_folder = OUTPUT_ROOT / f"group-{group_name}_{group_rule_label}_N{group_n}"
    output_folder.mkdir(parents=True, exist_ok=True)

    df_group.to_csv(
        output_folder / f"SubjectList_{group_name}_N{group_n}.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\n" + "=" * 80)
    print(f"Group: {group_name}")
    print(f"Rule : {group_rule_label}")
    print(f"N    : {group_n}")
    print(f"Out  : {output_folder}")
    print("=" * 80)

    paired_data = load_paired_group_data(df_group, group_name)

    print(f"Valid paired subjects loaded: {len(paired_data)}")

    if len(paired_data) == 0:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    df_subject = run_group_subject_glm(paired_data, group_name)

    if df_subject.empty:
        print(f"No subject-level GLM rows for group={group_name}.")
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    df_one_sample = one_sample_tests_by_timepoint(df_subject)
    df_paired = paired_baseline_followup_tests(df_subject)

    # Export tables
    df_subject.to_excel(
        output_folder / "Subject_Level_HRF_GLM_Betas_Baseline_Followup.xlsx",
        index=False,
    )
    df_subject.to_csv(
        output_folder / "Subject_Level_HRF_GLM_Betas_Baseline_Followup.csv",
        index=False,
        encoding="utf-8-sig",
    )

    df_one_sample.to_excel(
        output_folder / "Group_Level_OneSample_Beta_vs_Zero_FDR.xlsx",
        index=False,
    )
    df_one_sample.to_csv(
        output_folder / "Group_Level_OneSample_Beta_vs_Zero_FDR.csv",
        index=False,
        encoding="utf-8-sig",
    )

    df_paired.to_excel(
        output_folder / "Paired_Baseline_vs_Followup_Beta_FDR.xlsx",
        index=False,
    )
    df_paired.to_csv(
        output_folder / "Paired_Baseline_vs_Followup_Beta_FDR.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # Plot a separate barplot for each Net
    print(f"\n  --- Barplots for {group_name}: splitting by IC ---")
    for ic_target in IC_ORDER:
        print(f"  Generating barplot for IC={ic_target}...")
        plot_all_modulators_bar_longitudinal(
            df_one_sample=df_one_sample,
            df_paired=df_paired,
            group_name=group_name,
            ic_target=ic_target,
            out_path=output_folder
            / f"Barplot_HRF_GLM_MeanBeta_Net{ic_target}_Baseline_vs_Followup_FDR.png",
        )

    # Summary print
    print("\n" + "=" * 80)
    print(f"[{group_name}] Significant FDR-corrected one-sample effects")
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
                    "Timepoint_Label",
                    "N",
                    "Mean_Beta",
                    "T_vs_0",
                    "P_vs_0",
                    "P_vs_0_FDR",
                ]
            ].to_string(index=False)
        )

    print("\n" + "=" * 80)
    print(f"[{group_name}] Significant FDR-corrected paired Baseline-Follow-up effects")
    print("=" * 80)

    sig_pair = df_paired[df_paired["Significant_Paired_FDR"] == True].copy()

    if sig_pair.empty:
        print("No FDR-significant paired Baseline-Follow-up effects.")
    else:
        print(
            sig_pair[
                [
                    "IC_Name",
                    "Phase",
                    "Modulator",
                    "N_paired",
                    "Baseline_Mean_Beta",
                    "Followup_Mean_Beta",
                    "Mean_Delta_Beta_Followup_minus_Baseline",
                    "T_paired_Followup_vs_Baseline",
                    "P_paired_Followup_vs_Baseline",
                    "P_paired_Followup_vs_Baseline_FDR",
                ]
            ].to_string(index=False)
        )

    return df_subject, df_one_sample, df_paired


# ==============================================================================
# 13. MAIN EXECUTION
# ==============================================================================


def main():
    if Path.cwd().parent.name == "code_py":
        os.chdir(Path.cwd().parent)

    print("\n" + "=" * 80)
    print("Preparing metadata")
    print("=" * 80)

    df_all = prepare_metadata()

    df_all[GROUP_VAR] = pd.to_numeric(df_all[GROUP_VAR], errors="coerce")
    df_all = df_all.dropna(subset=[GROUP_VAR]).reset_index(drop=True)

    df_maintain = df_all[df_all[GROUP_VAR] >= 0].reset_index(drop=True)
    df_decrease = df_all[df_all[GROUP_VAR] < 0].reset_index(drop=True)

    group_summary = pd.DataFrame(
        {
            "group": ["maintain", "decrease"],
            "rule": ["recall_ACC_diff >= 0", "recall_ACC_diff < 0"],
            "N": [len(df_maintain), len(df_decrease)],
        }
    )

    group_summary.to_csv(
        OUTPUT_ROOT / "GroupSummary_recall_ACC_diff.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\nGroup summary:")
    print(group_summary)

    all_subject_tables = []
    all_one_sample_tables = []
    all_paired_tables = []

    if len(df_maintain) > 0:
        df_subject, df_one, df_pair = run_one_group(
            df_group=df_maintain,
            group_name="maintain",
            group_rule_label="recallACCdiff_ge0",
        )

        if not df_subject.empty:
            all_subject_tables.append(df_subject)
        if not df_one.empty:
            all_one_sample_tables.append(df_one)
        if not df_pair.empty:
            all_paired_tables.append(df_pair)

    if len(df_decrease) > 0:
        df_subject, df_one, df_pair = run_one_group(
            df_group=df_decrease,
            group_name="decrease",
            group_rule_label="recallACCdiff_lt0",
        )

        if not df_subject.empty:
            all_subject_tables.append(df_subject)
        if not df_one.empty:
            all_one_sample_tables.append(df_one)
        if not df_pair.empty:
            all_paired_tables.append(df_pair)

    # Export all-group tables
    if all_subject_tables:
        df_subject_all = pd.concat(all_subject_tables, axis=0, ignore_index=True)

        df_subject_all.to_excel(
            OUTPUT_ROOT
            / "Subject_Level_HRF_GLM_Betas_Baseline_Followup_AllGroups.xlsx",
            index=False,
        )
        df_subject_all.to_csv(
            OUTPUT_ROOT / "Subject_Level_HRF_GLM_Betas_Baseline_Followup_AllGroups.csv",
            index=False,
            encoding="utf-8-sig",
        )

    if all_one_sample_tables:
        df_one_all = pd.concat(all_one_sample_tables, axis=0, ignore_index=True)

        df_one_all.to_excel(
            OUTPUT_ROOT / "Group_Level_OneSample_Beta_vs_Zero_FDR_AllGroups.xlsx",
            index=False,
        )
        df_one_all.to_csv(
            OUTPUT_ROOT / "Group_Level_OneSample_Beta_vs_Zero_FDR_AllGroups.csv",
            index=False,
            encoding="utf-8-sig",
        )

    if all_paired_tables:
        df_pair_all = pd.concat(all_paired_tables, axis=0, ignore_index=True)

        df_pair_all.to_excel(
            OUTPUT_ROOT / "Paired_Baseline_vs_Followup_Beta_FDR_AllGroups.xlsx",
            index=False,
        )
        df_pair_all.to_csv(
            OUTPUT_ROOT / "Paired_Baseline_vs_Followup_Beta_FDR_AllGroups.csv",
            index=False,
            encoding="utf-8-sig",
        )

    print("\nAll done.")
    print(f"Results saved in:\n{OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
