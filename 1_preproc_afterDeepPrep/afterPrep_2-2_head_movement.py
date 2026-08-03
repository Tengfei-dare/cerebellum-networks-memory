#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Check head movement parameters from confound files.
Flag subjects exceeding translation / rotation thresholds
and return a table merged with subject info from an Excel file.
"""

from pathlib import Path
from tqdm import tqdm
import pandas as pd

from utils_data import check_cwd
from viz import pcolors

check_cwd()


# --------------------------------------------------
threshold_trans = 3  # mm
threshold_rot = 3  # degree

# --------------------------------------------------
# Load subject list
subjects_list_source = "../DATA_prepro_DeepPrep/DeepPrep_BOLD_files_info.xlsx"
out_endfix = Path(subjects_list_source).stem
subjects_df_all = pd.read_excel(subjects_list_source)
print(
    f"{pcolors.OkPurple}Total subjects from source{pcolors.EndC}: {len(subjects_df_all)}"
)


# %% ----------------------------------------------------------
# subject list source

# Set input folder
imgs_folder_in = f"../DATA_prepro_DeepPrep/BOLD/"
imgs_folder_out = Path(
    f"../DATA_prepro_DeepPrep_check/results_headMovement_Trans{threshold_trans}_Rot{threshold_rot}/"
)
imgs_folder_out.mkdir(parents=True, exist_ok=True)
print(f"{pcolors.OkPurple}Input folder{pcolors.EndC}: {imgs_folder_in}")
print(f"{pcolors.OkPurple}Output folder{pcolors.EndC}: {imgs_folder_out}")

# --------------------------------------------------
conf_paths = []
conf_subj_ids = []
conf_session_ids = []
# Read confound files for all subjects
for _, subj_row in tqdm(subjects_df_all.iterrows()):
    subj_id = subj_row["subj_id"]
    subj_foldername = f"sub-{subj_row['subj_id']}"
    subj_session_id = subj_row["session_id"]
    directory = Path(imgs_folder_in + f"{subj_foldername}/")
    conf_fpath = list(
        directory.glob(
            f"**/{subj_foldername}_ses-{subj_session_id}_task-EM_run-001_desc-confounds_timeseries.tsv"
        )
    )
    if len(conf_fpath) != 1:
        print(
            f"{pcolors.WarnRed}Warning: sub-{subj_id}, session {subj_session_id}{pcolors.EndC}"
            f" has {len(conf_fpath)} matching confound files, skipping..."
        )
        continue
    conf_paths.append(conf_fpath[0])
    conf_subj_ids.append(subj_id)  # keep track of subject IDs
    conf_session_ids.append(subj_session_id)  # keep track of session IDs

# check number of confounds files
n_samples_conf_paths = len(conf_paths)
print(
    f"{pcolors.OkGreen}Total Confounds files number{pcolors.EndC}: {n_samples_conf_paths}"
)
# check first 3 confounds files
print(f"{pcolors.OkGreen}First 3 confounds files{pcolors.EndC}: ")
print(*conf_paths[:3], sep="\n")

# -------------------------------------------
# read confounds files
print(f"{pcolors.OkGreen}Reading confounds files...{pcolors.EndC}")

_if_valid = []
_max_trans_x = []
_max_trans_y = []
_max_trans_z = []
_max_rot_x = []
_max_rot_y = []
_max_rot_z = []
for conf, subj_id, session_id in tqdm(zip(conf_paths, conf_subj_ids, conf_session_ids)):
    try:
        # read confounds file
        conf_df = pd.read_csv(conf, sep="\t")
        # check head movement columns
        trans_x = conf_df["trans_x"].abs().max()
        trans_y = conf_df["trans_y"].abs().max()
        trans_z = conf_df["trans_z"].abs().max()
        rot_x = conf_df["rot_x"].abs().max()
        rot_y = conf_df["rot_y"].abs().max()
        rot_z = conf_df["rot_z"].abs().max()

        # check if exceed threshold
        valid = 1
        if (
            trans_x > threshold_trans
            or trans_y > threshold_trans
            or trans_z > threshold_trans
            or rot_x > threshold_rot
            or rot_y > threshold_rot
            or rot_z > threshold_rot
        ):
            valid = 0

        # store results
        _if_valid.append(valid)
        _max_trans_x.append(trans_x)
        _max_trans_y.append(trans_y)
        _max_trans_z.append(trans_z)
        _max_rot_x.append(rot_x)
        _max_rot_y.append(rot_y)
        _max_rot_z.append(rot_z)

    except Exception as e:
        print(
            f"{pcolors.WarnRed}Error loading confounds file {conf}{pcolors.EndC}: {e}"
        )
        # remove the corresponding path from conf_paths
        conf_paths.remove(conf)
        # remove the corresponding subject ID from conf_subj_ids
        conf_subj_ids.remove(subj_id)
        # remove the corresponding session ID from conf_session_ids
        conf_session_ids.remove(session_id)
        # decrease the count of samples
        n_samples_conf_paths -= 1
        continue

# -------------------------------------------
# create dataframe and save results
results_df = pd.DataFrame(
    {
        "subj_id": conf_subj_ids,
        "session_id": conf_session_ids,
        "if_valid": _if_valid,
        "max_trans_x": _max_trans_x,
        "max_trans_y": _max_trans_y,
        "max_trans_z": _max_trans_z,
        "max_rot_x": _max_rot_x,
        "max_rot_y": _max_rot_y,
        "max_rot_z": _max_rot_z,
        "confounds_path": conf_paths,
    }
)
# merge with subjects_df_all to get full subject info
results_df = results_df.merge(subjects_df_all, on=["subj_id", "session_id"], how="left")

# save results to Excel
results_df.to_excel(
    f"{imgs_folder_out}/headMovement_{out_endfix}.xlsx",
    index=False,
)
