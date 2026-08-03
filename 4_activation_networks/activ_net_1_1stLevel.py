#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Script: First-level (participant-level) activation estimation on cerebellar
        network time series.

For each subject and each contrast family, a first-level GLM is fitted to the
IC time series using the Glover canonical HRF, an AR(1) noise model and a
cosine drift basis. Contrast z-maps are saved per subject, then merged into
one group-level table per contrast.

All contrast families are processed in a fixed order; no interactive choice.
"""

from pathlib import Path
import os

import numpy as np
import pandas as pd
from tqdm import tqdm

from nilearn import image
from nilearn.glm.first_level import FirstLevelModel

from viz import pcolors

# --------------------------------------------------
# check cwd, if code_py/xxxx/here, cd to code_py/here
if Path.cwd().parent.name == "code_py":
    os.chdir(Path.cwd().parent)


# ==============================================================================
# 1. Configuration
# ==============================================================================

# Contrast families to process (previously an interactive choice).
contrast_names = [
    "Encoding_Retrieval",
    "Old_New",
    "HandMove_Left1_Right4",
]

# Shared events folder for the per-subject condition files.
events_folder_in = Path("../psydata_fmri_exp/")
events_fname_shared = "EM_cond.csv"

n_scans = 303
tr = 2.0

# ------------------------------------------------------
subjects_list_source = "../psydata_batteries/final_subj_EM_all_1212_complete_info_update20251016_merged_preproc_paired_py_Old50_dataNum914.xlsx"
subj_info_pd = pd.read_excel(subjects_list_source)

# ------------------------------------------------------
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

IMG_FOLDER_IN = Path(
    f"../DATA_time_series_{DictLearn_obj_name}_{DL_folder.name.split('DictLearn_model_')[-1]}/"
)
RES_FOLDER_OUT = Path(
    f"../DATA_activ_voxel_1stLevel_{DictLearn_obj_name}_{DL_folder.name.split('DictLearn_model_')[-1]}/"
)

# Standard cerebellar mask of MNI152NLin6Asym
mask_MNI152NLin6Asym_fpath = Path(
    "./atlas/tpl-MNI152NLin6AsymC_desc-cereb_mask_resampled.nii.gz"
)
mask_MNI152NLin6Asym = image.load_img(mask_MNI152NLin6Asym_fpath)


# ==============================================================================
# 2. Contrast definitions
# ==============================================================================


def build_conditions(condition_lists, n_runs, user_choice_contrast):
    """Build per-run condition indicator dicts for the given contrast family."""
    if user_choice_contrast == "Encoding_Retrieval":
        return [
            {
                "encoding": (condition_lists[i] == "encoding").astype(int),
                "recognition": (condition_lists[i] == "recognition").astype(int),
                "fix_encod": (condition_lists[i] == "fix_encod").astype(int),
                "fix_recog": (condition_lists[i] == "fix_recog").astype(int),
            }
            for i in range(n_runs)
        ]

    if user_choice_contrast == "Old_New":
        return [
            {
                "Retrieval_Old": (condition_lists[i] == "Retrieval_R").astype(int),
                "Retrieval_New": (condition_lists[i] == "Retrieval_New").astype(int),
                "Retrieval_fixation": (
                    condition_lists[i] == "Retrieval_fixation"
                ).astype(int),
            }
            for i in range(n_runs)
        ]

    if user_choice_contrast == "HandMove_Left1_Right4":
        return [
            {
                "HandMove_Left1": (condition_lists[i] == 1).astype(int),
                "HandMove_Right4": (condition_lists[i] == 4).astype(int),
                "NoMove": (condition_lists[i] == 0).astype(int),
            }
            for i in range(n_runs)
        ]

    return None


def build_contrasts_dict(user_choice_contrast):
    """Return the list of contrast definitions for the given family."""
    if user_choice_contrast == "Encoding_Retrieval":
        return [
            {
                "name": "encoding-fix_encod",
                "expression": lambda cond: cond["encoding"] - cond["fix_encod"],
            },
            {
                "name": "recognition-fix_recog",
                "expression": lambda cond: cond["recognition"] - cond["fix_recog"],
            },
            {
                "name": "encoding-fix_encod-vs-recognition-fix_recog",
                "expression": lambda cond: (cond["encoding"] - cond["fix_encod"])
                - (cond["recognition"] - cond["fix_recog"]),
            },
        ]

    if user_choice_contrast == "Old_New":
        return [
            {
                "name": "Retrieval_Old-fix",
                "expression": lambda cond: cond["Retrieval_Old"]
                - 0.5 * cond["Retrieval_fixation"],
            },
            {
                "name": "Retrieval_New-fix",
                "expression": lambda cond: cond["Retrieval_New"]
                - 0.5 * cond["Retrieval_fixation"],
            },
            {
                "name": "Retrieval_Old-vs-New",
                "expression": lambda cond: cond["Retrieval_Old"]
                - cond["Retrieval_New"],
            },
        ]

    if user_choice_contrast == "HandMove_Left1_Right4":
        return [
            {
                "name": "HandMove_Left1-fix",
                "expression": lambda cond: cond["HandMove_Left1"] - cond["NoMove"],
            },
            {
                "name": "HandMove_Right4-fix",
                "expression": lambda cond: cond["HandMove_Right4"] - cond["NoMove"],
            },
            {
                "name": "HandMove_Left1-vs-Right4",
                "expression": lambda cond: cond["HandMove_Left1"]
                - cond["HandMove_Right4"],
            },
        ]

    return None


# Result contrast names produced by each contrast family (used when merging).
RESULTS_CONTRAST_NAMES = {
    "Encoding_Retrieval": [
        "encoding-fix_encod",
        "recognition-fix_recog",
        "encoding-fix_encod-vs-recognition-fix_recog",
    ],
    "Old_New": [
        "Retrieval_Old-fix",
        "Retrieval_New-fix",
        "Retrieval_Old-vs-New",
    ],
    "HandMove_Left1_Right4": [
        "HandMove_Left1-fix",
        "HandMove_Right4-fix",
        "HandMove_Left1-vs-Right4",
    ],
}

# Per-subject events folder (used for all families except plain Encoding_Retrieval).
events_folder_subj = Path("../psydata_fmri_exp/EM_A_stim_cond/")


def load_shared_events():
    """Load the shared encoding/retrieval condition file (single run design)."""
    events_shared = pd.read_csv(
        events_folder_in / events_fname_shared, sep=",", engine="python"
    )
    return events_shared[["trial_type", "onset", "duration"]]


# ==============================================================================
# 3. First-level model fitting (per subject, per contrast family)
# ==============================================================================


def run_first_level(user_choice_contrast):
    """Fit the first-level GLM for every subject of the given contrast family."""
    is_shared_events = user_choice_contrast == "Encoding_Retrieval"

    for row in tqdm(subj_info_pd.itertuples()):
        subj_id = row.subj_id
        session_id = row.session_id
        subj_folder = "sub-" + str(subj_id)

        glm_folder_out_subj = RES_FOLDER_OUT / subj_folder
        result_fname_out = (
            glm_folder_out_subj
            / f"{subj_folder}_ses-{session_id}_{user_choice_contrast}_z_map.csv"
        )
        if result_fname_out.exists():
            continue
        glm_folder_out_subj.mkdir(parents=True, exist_ok=True)

        # ------------------------------------------------------------------
        # Build the events for this subject.
        if is_shared_events:
            fmri_events = load_shared_events()
        else:
            img_id = subj_info_pd[
                (subj_info_pd["subj_id"] == subj_id)
                & (subj_info_pd["session_id"] == session_id)
            ]["img_id"].values[0]

            events_fname_run1 = f"EM_A_img-{img_id}_taskCondList_py.xlsx"
            events_run1 = pd.read_excel(
                events_folder_subj / events_fname_run1, engine="openpyxl"
            )

            if user_choice_contrast == "Old_New":
                events_run1["condition"] = events_run1["condition"].fillna("fixation")
                events_run1["trial_type"] = (
                    events_run1["Phase"] + "_" + events_run1["condition"]
                )
                fmri_events = events_run1[["trial_type", "onset", "duration"]]
            elif user_choice_contrast == "HandMove_Left1_Right4":
                events_run1["en1.RESP"] = events_run1["en1.RESP"].fillna(0)
                events_run1["recall1.RESP"] = events_run1["recall1.RESP"].fillna(0)
                events_run1["trial_type"] = (
                    events_run1["en1.RESP"] + events_run1["recall1.RESP"]
                )
                events_run1["trial_type"] = events_run1["trial_type"].replace(
                    {2: 1, 3: 4}
                )
                # First 3 trials are instruction trials, marked as -1.
                events_run1.loc[:2, "trial_type"] = -1
                events_run1["trial_type"] = events_run1["trial_type"].astype(int)
                fmri_events = events_run1[["trial_type", "onset", "duration"]]

        # ------------------------------------------------------------------
        # Load the IC time series for this subject/session.
        img_fname_pattern = f"{subj_folder}/{subj_folder}_ses-{session_id}.csv"
        img_fnames = list(IMG_FOLDER_IN.glob(img_fname_pattern))
        if not img_fnames:
            continue

        fmri_img_run1 = pd.read_csv(img_fnames[0])
        num_ICs = fmri_img_run1.shape[1]
        num_tp = fmri_img_run1.shape[0]

        # Transpose so time series are in rows, then wrap as a 4D Nifti image.
        fmri_ic_ts = fmri_img_run1.T.to_numpy()
        fmri_ic_img = image.new_img_like(
            mask_MNI152NLin6Asym,
            fmri_ic_ts.reshape(1, 1, num_ICs, num_tp),
            copy_header=True,
        )

        # ------------------------------------------------------------------
        # Fit first-level model: Glover HRF, AR(1) noise, cosine drift.
        model = FirstLevelModel(
            t_r=tr,
            noise_model="ar1",
            standardize="zscore_sample",
            hrf_model="glover",
            drift_model="cosine",
            signal_scaling=False,
            smoothing_fwhm=None,
            memory="nilearn_cache_dictLearn_1stLevel",
            memory_level=1,
            verbose=0,
            mask_img=False,
        )
        model.fit(
            run_imgs=fmri_ic_img,
            events=fmri_events,
        )

        # ------------------------------------------------------------------
        # Build per-run condition indicators and contrast definitions.
        design_matrices = model.design_matrices_
        condition_lists = [dm.columns.to_numpy() for dm in design_matrices]
        n_runs = len(design_matrices)

        conditions = build_conditions(condition_lists, n_runs, user_choice_contrast)
        contrasts_dict = build_contrasts_dict(user_choice_contrast)

        # ------------------------------------------------------------------
        # Compute each contrast and collect the z-scores per IC.
        results_array_ICs = {}
        for contrast in contrasts_dict:
            contrast_val = [contrast["expression"](cond) for cond in conditions]
            for i, vec in enumerate(contrast_val):
                assert (
                    len(vec) == design_matrices[i].shape[1]
                ), f"Run {i} contrast length mismatch"

            results = model.compute_contrast(contrast_val, output_type="all")
            beta_val = results["z_score"].get_fdata().squeeze()
            results_array_ICs[contrast["name"]] = beta_val

        results_df = pd.DataFrame(results_array_ICs)
        results_df.index = [f"IC_{i+1}" for i in range(num_ICs)]
        results_df.to_csv(result_fname_out, index=True)


# ==============================================================================
# 4. Merge first-level results across subjects (per group / per contrast)
# ==============================================================================

# Subject lists to merge (full sample and baseline performance subgroups).
subjects_list_source_list = [
    "../psydata_batteries/final_subj_EM_all_1212_complete_info_update20251016_merged_preproc_paired_py_Old50_dataNum914.xlsx",
    "../psydata_batteries/final_subj_EM_all_1212_complete_info_update20251016_merged_preproc_paired_py_Old50_dataNum914_task_retrieval_acc_high_baseline_SubjNum216.xlsx",
    "../psydata_batteries/final_subj_EM_all_1212_complete_info_update20251016_merged_preproc_paired_py_Old50_dataNum914_task_retrieval_acc_moderate_baseline_SubjNum390.xlsx",
    "../psydata_batteries/final_subj_EM_all_1212_complete_info_update20251016_merged_preproc_paired_py_Old50_dataNum914_task_retrieval_acc_low_baseline_SubjNum262.xlsx",
]


def merge_first_level(user_choice_contrast):
    """Concatenate per-subject z-maps into one table per contrast and group."""
    results_contrast_names_list = RESULTS_CONTRAST_NAMES[user_choice_contrast]

    for subjects_list_source in subjects_list_source_list:
        out_endfix = subjects_list_source.split("_preproc_paired_py_")[-1].replace(
            ".xlsx", ""
        )
        subj_info_pd_merge = pd.read_excel(subjects_list_source)

        results_all_subjects = {
            contrast: pd.DataFrame() for contrast in results_contrast_names_list
        }

        for row in tqdm(subj_info_pd_merge.itertuples()):
            subj_id = row.subj_id
            session_id = row.session_id
            subj_folder = "sub-" + str(subj_id)

            results_fname = (
                f"{subj_folder}/{subj_folder}_ses-{session_id}"
                f"_{user_choice_contrast}_z_map.csv"
            )
            if not (RES_FOLDER_OUT / results_fname).exists():
                continue
            results_tmp = pd.read_csv(RES_FOLDER_OUT / results_fname, index_col=0)

            for contrast in results_contrast_names_list:
                result_con_tmp = results_tmp[contrast].to_frame().T
                result_con_tmp.insert(0, "subj_id", subj_id)
                result_con_tmp.insert(1, "session_id", session_id)
                results_all_subjects[contrast] = pd.concat(
                    [results_all_subjects[contrast], result_con_tmp],
                    ignore_index=True,
                )

        realNnum = len(results_all_subjects[results_contrast_names_list[0]])
        print(
            f"{pcolors.OkGreen}Total subjects with results for "
            f"{user_choice_contrast}: {realNnum}{pcolors.EndC}"
        )

        for contrast, results_df in results_all_subjects.items():
            temp_fname_out = RES_FOLDER_OUT / f"results_{contrast}_{out_endfix}.csv"
            results_df.to_csv(temp_fname_out, index=False)
            print(f"Results for {contrast} saved to: {temp_fname_out}")


# ==============================================================================
# 5. Entry point
# ==============================================================================

if __name__ == "__main__":
    for contrast_name in contrast_names:
        print(f"{pcolors.OkGreen}Contrast family:{pcolors.EndC} {contrast_name}")
        run_first_level(contrast_name)
        merge_first_level(contrast_name)


