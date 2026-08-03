#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
2nd-level voxel-wise one-sample t-test across subjects for selected contrasts.
FDR correction applied for voxel-wise analyses.
"""

import os
from pathlib import Path
from tqdm import tqdm

import pandas as pd
import numpy as np

from nilearn import image
from nilearn.glm import threshold_stats_img
from nilearn.glm.second_level import SecondLevelModel

from utils_data import check_cwd
from viz import pcolors

check_cwd()


# ================================================================
# Paths (hardcoded)
# ================================================================
SUBJ_LIST_FPATH = Path("./subject_list/subjects_preproc_paired_py.xlsx")
SUBJ_EXCLUDE_FPATH = Path("./afterPrep_check_log_merge.xlsx")

IMGS_FOLDER_IN = Path("../DATA_activ_voxel_1stLevel/")
OUT_DIR = Path("../DATA_activ_voxel_2ndLevel/contrast/")
OUT_DIR.mkdir(parents=True, exist_ok=True)

ATLAS_FPATH = Path("./atlas/tpl-MNI152NLin6Asym_res-02_desc-brain_mask.nii.gz")

# Covariates for confound regression
COVAR_LIST = ["Gender", "Age", "EDUTotal"]

# Contrast names (hardcoded, matching 1st-level output)
CONTRAST_NAMES = [
    # Memory phase
    "con_1_encoding-fix_encod",
    "con_2_recognition-fix_recog",
    # Retrieval stimulus-type
    "con_1_Retrieval_Old-fix",
    "con_2_Retrieval_New-fix",
    "con_3_Retrieval_Old-vs-New",
    # Motor response
    "con_1_HandMove_Left1-vs-Right4",
]
# Set to a subset if only specific contrasts are needed
WHICH_CON_LIST = CONTRAST_NAMES


# ================================================================
# Load and filter subjects
# ================================================================
subjects_df_all = pd.read_excel(SUBJ_LIST_FPATH)
print(
    f"{pcolors.OkPurple}Total subjects from source{pcolors.EndC}: {len(subjects_df_all)}"
)
subjects_df_all["Gender"] = subjects_df_all["Gender"].map({1: 1, 2: -1})

subj_exclude = pd.read_excel(SUBJ_EXCLUDE_FPATH)
subjects_df_all = subjects_df_all.merge(
    subj_exclude[["subj_id", "session_id"]],
    on=["subj_id", "session_id"],
    how="outer",
    indicator=True,
)
subjects_df_all = subjects_df_all[subjects_df_all["_merge"] == "left_only"]
subjects_df_all = subjects_df_all.drop(columns=["_merge"])
print(
    f"{pcolors.OkPurple}Subjects after exclusion{pcolors.EndC}: {len(subjects_df_all)}"
)

# Remove subjects with NaN covariates
nan_indices = subjects_df_all[COVAR_LIST].isna().any(axis=1)
if nan_indices.any():
    subjects_df_all = subjects_df_all[~nan_indices].reset_index(drop=True)
    print(
        f"{pcolors.OkPurple}Subjects after covariate filtering{pcolors.EndC}: "
        f"{subjects_df_all.shape}"
    )


# ================================================================
# Load brain mask
# ================================================================
atlas_MNI152NLin6Asym = image.load_img(ATLAS_FPATH)


# ================================================================
# Output directory
# ================================================================
print(f"{pcolors.OkPurple}Input folder{pcolors.EndC}: {IMGS_FOLDER_IN}")
print(f"{pcolors.OkPurple}Output folder{pcolors.EndC}: {OUT_DIR}")
print(f"{pcolors.OkBlue}Contrasts to process{pcolors.EndC}: {WHICH_CON_LIST}")


# ================================================================
# Loop over contrasts
# ================================================================
for which_con in WHICH_CON_LIST:
    print("----------------------------------------------------------")
    print(f"{pcolors.OkYellow}Computing contrast{pcolors.EndC}: {which_con}")

    subjects_df = subjects_df_all.copy()

    # ----------------------------------------------------------
    # Collect 1st-level images for all subjects
    # ----------------------------------------------------------
    for _, subj_row in tqdm(subjects_df.iterrows()):
        subj_id = subj_row["subj_id"]
        session_id = subj_row["session_id"]
        subj_foldername = f"sub-{subj_id}"

        directory = IMGS_FOLDER_IN / f"{subj_foldername}/ses-{session_id}/"
        img_con = list(directory.glob(f"{subj_foldername}_*_{which_con}_z_map.nii.gz"))

        if len(img_con) != 1:
            print(
                f"{pcolors.WarnRed}Warning: sub-{subj_id}, session {session_id}"
                f"{pcolors.EndC} has {len(img_con)} images for {which_con}, skipping..."
            )
            continue

        subjects_df.loc[
            (subjects_df["subj_id"] == subj_id)
            & (subjects_df["session_id"] == session_id),
            "img_path",
        ] = str(img_con[0])

    subjects_df = subjects_df.dropna(subset=["img_path"]).reset_index(drop=True)
    print(
        f"{pcolors.OkGreen}Total images{pcolors.EndC}: {len(subjects_df)}"
    )
    print(f"{pcolors.OkGreen}First 3 images{pcolors.EndC}:")
    print(*subjects_df["img_path"][:3], sep="\n")

    # ----------------------------------------------------------
    # Load images
    # ----------------------------------------------------------
    print(f"{pcolors.OkGreen}Reading images...{pcolors.EndC}")
    first_level_imgs = []
    for _, row in subjects_df.iterrows():
        img = row["img_path"]
        subj_id = row["subj_id"]
        session_id = row["session_id"]
        try:
            first_level_imgs.append(image.load_img(img))
            subjects_df.loc[
                (subjects_df["subj_id"] == subj_id)
                & (subjects_df["session_id"] == session_id),
                "read_ok",
            ] = True
        except Exception as e:
            print(f"{pcolors.WarnRed}Error loading {img}{pcolors.EndC}: {e}")
            os.remove(img)
            continue

    subjects_df = subjects_df[subjects_df["read_ok"] == True].reset_index(drop=True)
    assert len(first_level_imgs) == len(subjects_df), (
        "Loaded image count mismatch"
    )
    n_samples = len(subjects_df)

    subjects_df["subject_label"] = subjects_df["subj_id"].astype(str)

    # ----------------------------------------------------------
    # Fit 2nd-level model (one-sample t-test with covariates)
    # ----------------------------------------------------------
    print(f"{pcolors.OkGreen}Fitting model...{pcolors.EndC}")
    design_matrix = pd.DataFrame(np.ones(n_samples), columns=["intercept"])
    second_level_model = SecondLevelModel(
        mask_img=atlas_MNI152NLin6Asym,
        smoothing_fwhm=None,
        memory="nilearn_cache_activ_voxel_2ndLevel",
        memory_level=1,
    ).fit(
        first_level_imgs,
        design_matrix=design_matrix,
        confounds=subjects_df[COVAR_LIST + ["subject_label"]],
    )
    results_maps = second_level_model.compute_contrast("intercept", output_type="all")

    # ----------------------------------------------------------
    # Save results
    # ----------------------------------------------------------
    print(f"{pcolors.OkGreen}Saving results...{pcolors.EndC}")
    subjects_df.to_excel(
        OUT_DIR / f"{which_con}_subjects_list_afterReadImg.xlsx", index=False
    )

    results_maps["z_score"].to_filename(
        str(OUT_DIR / f"{which_con}_1sampleT_z_map.nii.gz")
    )

    # ----------------------------------------------------------
    # FDR correction (voxel-wise)
    # ----------------------------------------------------------
    thresholded_map_fdr, threshold_fdr = threshold_stats_img(
        results_maps["z_score"], alpha=0.05, height_control="fdr"
    )
    print(f"The FDR=.05 threshold is {threshold_fdr:.3g}")
    thresholded_map_fdr.to_filename(
        str(OUT_DIR / f"{which_con}_1sampleT_z_map_thresholded_fdr_05.nii")
    )
