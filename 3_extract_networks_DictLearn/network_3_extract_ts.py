#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Extract time series from fitted DictLearn model via transform().
Saves per-subject component weight time series as CSV files.
"""

import os
from pathlib import Path
import pandas as pd
import dill
from tqdm import tqdm

# --------------------------------------------------
# Ensure working directory is project root
if Path.cwd().parent.name == "code_py":
    os.chdir(Path.cwd().parent)

# ====================================================================
# 1. Load subject BOLD time series
# ====================================================================

IMG_FOLDER_IN = Path("../DATA_prepro_BOLD_clean/")
subjects_list_source = (
    "../psydata_batteries/"
    "final_subj_EM_all_1212_complete_info_update20251016_merged_preproc_paired_py_Old50_dataNum914.xlsx"
)
subj_info_pd = pd.read_excel(subjects_list_source)
subjects_list_exclude = "./afterPrep_check_log_merge.xlsx"
subj_exclude = pd.read_excel(subjects_list_exclude)

# Gather subject functional image paths
func_filenames = []
subj_folders = []
session_ids = []

for i_row, row in tqdm(enumerate(subj_info_pd.itertuples())):
    subj_id = row.subj_id
    session_id = row.session_id
    subj_folder = f"sub-{subj_id}"

    # Skip excluded subjects
    if subj_id in subj_exclude.subj_id.values:
        if (
            session_id
            in subj_exclude[subj_exclude.subj_id == subj_id].session_id.values
        ):
            continue

    img_fname_pattern = (
        f"{subj_folder}/{subj_folder}_ses-{session_id}_task-EM_run-001"
        f"_space-MNI152NLin6Asym_res-02_desc-preproc_bold_ConfsCleaned_Detrended_fwhm4.nii.gz"
    )

    img_fnames = list(IMG_FOLDER_IN.glob(img_fname_pattern))

    if not img_fnames:
        continue
    func_filenames.append(img_fnames[0])
    subj_folders.append(subj_folder)
    session_ids.append(session_id)

print(f"Found {len(func_filenames)} matching functional image files.")

# ====================================================================
# 2. Load fitted DictLearn model
# ====================================================================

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
DL_path = (
    DL_folder
    / "extractor"
    / f"DictLearn_comp{n_comp}_spars{spars_alpha}_numImg{N_images_DL}.pkl"
)
with open(DL_path, "rb") as f:
    dict_learn = dill.load(f)

# ====================================================================
# 3. Transform: extract component weight time series
# ====================================================================

subj_time_series = dict_learn.transform(func_filenames)

# ====================================================================
# 4. Save each subject's time series to their folder
# ====================================================================

print(len(subj_time_series))

DL_ts_folder = Path(
    f"../DATA_time_series_{DL_path.stem}_{DL_folder.name.split('DictLearn_model_')[-1]}/"
)

for subj_folder, session_id, subj_ts in tqdm(
    zip(subj_folders, session_ids, subj_time_series)
):
    subj_folder_path = DL_ts_folder / subj_folder
    subj_folder_path.mkdir(parents=True, exist_ok=True)

    ts_df = pd.DataFrame(subj_ts)
    ts_df.to_csv(
        subj_folder_path / f"{subj_folder}_ses-{session_id}.csv",
        index=False,
    )
