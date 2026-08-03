#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
1st-level voxel-wise GLM for fMRI task-evoked activation.
Estimates participant-level activation maps from the experimental design.

Three classes of contrasts:
  (1) Memory phase: encoding vs fixation, retrieval vs fixation
  (2) Retrieval stimulus-type: old vs fixation, new vs fixation, old vs new
  (3) Motor response: left hand vs right hand
"""

from pathlib import Path
import pandas as pd
from tqdm import tqdm

from nilearn import image
from nilearn.glm.first_level import FirstLevelModel

from viz import pcolors
from utils_data import check_cwd

check_cwd()


# ================================================================
# Paths (hardcoded)
# ================================================================
IMG_FOLDER_IN = Path("../DATA_prepro_BOLD_clean/")
OUT_DIR = Path("../DATA_activ_voxel_1stLevel/")

# Subject list
SUBJ_IDS_FPATH = Path("./subject_list/subjects_preproc_paired_py.xlsx")

# Exclusion list
SUBJ_EXCLUDE_FPATH = Path("./afterPrep_check_log_merge.xlsx")

# Events: memory phase (same for all subjects)
EVENTS_DESIGN_FOLDER_IN = Path("../psydata_fmri_exp/")
EVENTS_FNAME = "EM_cond.csv"

# Events: retrieval stimulus-type and motor response (per-subject, per-image)
TASK_RESP_FOLDER_IN = Path("../psydata_fmri_exp/EM_A_stim_cond/")

# MNI152 brain mask
ATLAS_FPATH = Path("./atlas/tpl-MNI152NLin6Asym_res-02_desc-brain_mask.nii.gz")

# Log file
LOG_FILE = Path("./main_1st_level_EM_DeepPrep_run_log.txt")

# Output image expected shape
EXPECTED_SHAPE = (91, 109, 91)

print(f"{pcolors.OkPurple}Input folder{pcolors.EndC}: {IMG_FOLDER_IN}")
print(f"{pcolors.OkPurple}Output folder{pcolors.EndC}: {OUT_DIR}")


# ================================================================
# Load and filter subjects
# ================================================================
subj_info_pd = pd.read_excel(SUBJ_IDS_FPATH)
subj_exclude = pd.read_excel(SUBJ_EXCLUDE_FPATH)

# Remove excluded subjects (match on subj_id and session_id)
subj_info_pd = subj_info_pd.merge(
    subj_exclude[["subj_id", "session_id"]],
    on=["subj_id", "session_id"],
    how="outer",
    indicator=True,
)
subj_info_pd = subj_info_pd[subj_info_pd["_merge"] == "left_only"]
subj_info_pd = subj_info_pd.drop(columns=["_merge"])
print(f"{pcolors.OkBlue}Subjects after exclusion{pcolors.EndC}: {len(subj_info_pd)}")


# ================================================================
# Load brain mask
# ================================================================
atlas_MNI152NLin6Asym = image.load_img(ATLAS_FPATH)


# ================================================================
# Contrast class definitions
# Ordered list of (label, file_check_patterns) for each class
# ================================================================
CONTRAST_CLASSES = [
    {
        "label": "Memory Phase",
        "check_patterns": [
            "con_1_encoding-fix_encod_z_map.nii.gz",
            "con_2_recognition-fix_recog_z_map.nii.gz",
        ],
    },
    {
        "label": "Old vs New",
        "check_patterns": [
            "con_1_Retrieval_Old-fix_z_map.nii.gz",
            "con_2_Retrieval_New-fix_z_map.nii.gz",
            "con_3_Retrieval_Old-vs-New_z_map.nii.gz",
        ],
    },
    {
        "label": "Left vs Right",
        "check_patterns": [
            "con_1_HandMove_Left1-vs-Right4_z_map.nii.gz",
        ],
    },
]


# ================================================================
# Helper: load per-subject task-response events for Old/New and Motor
# ================================================================
def _load_task_resp_events(img_id):
    """Load and return the per-image task-response DataFrame (raw)."""
    task_resp_fname = f"EM_A_img-{img_id}_taskCondList_py.xlsx"
    task_resp_fpath = TASK_RESP_FOLDER_IN / task_resp_fname
    return pd.read_excel(task_resp_fpath, engine="openpyxl")


# ================================================================
# Loop over contrast classes
# ================================================================
for cc in CONTRAST_CLASSES:
    cc_label = cc["label"]
    check_patterns = cc["check_patterns"]

    print("\n" + "#" * 40)
    print(f"{pcolors.OkYellow}Contrast class: {cc_label}{pcolors.EndC}")

    # ----------------------------------------------------------
    # Load events (outer scope for Memory Phase; inner for others)
    # ----------------------------------------------------------
    fmri_events_mem = None
    if cc_label == "Memory Phase":
        # Memory phase uses the same event file for all subjects
        events_fpath = EVENTS_DESIGN_FOLDER_IN / EVENTS_FNAME
        events_df = pd.read_csv(events_fpath, sep=",", engine="python")
        print(f"{pcolors.OkBlue}Events{pcolors.EndC}: {events_df.shape}")
        fmri_events_mem = events_df[["trial_type", "onset", "duration"]]

    # ----------------------------------------------------------
    # Subject loop
    # ----------------------------------------------------------
    for i_row, row in tqdm(enumerate(subj_info_pd.itertuples())):
        subj_id = row.subj_id
        session_id = row.session_id
        subj_folder = f"sub-{subj_id}"
        img_id = int(row.img_id)

        # ------------------------------------------------------
        # Output directory
        # ------------------------------------------------------
        glm_folder_out_subj_sess = (
            OUT_DIR / subj_folder / f"ses-{session_id}"
        )

        # ------------------------------------------------------
        # Skip if all output files already exist and are valid
        # ------------------------------------------------------
        check_out_fpath_list = [
            glm_folder_out_subj_sess / f"{subj_folder}_ses-{session_id}_{pat}"
            for pat in check_patterns
        ]
        all_exist = all(p.exists() for p in check_out_fpath_list)
        if all_exist:
            try:
                for check_out_fpath in check_out_fpath_list:
                    img_tmp = image.load_img(check_out_fpath)
                    assert img_tmp.shape == EXPECTED_SHAPE, (
                        f"Image shape invalid: {img_tmp.shape}"
                    )
                continue
            except Exception as e:
                print(
                    f"{pcolors.WarnRed}File exists but error, recomputing...{pcolors.EndC}: {e}"
                )

        # ------------------------------------------------------
        # Load fMRI image
        # ------------------------------------------------------
        img_fname_pattern = (
            f"{subj_folder}_ses-{session_id}_task-EM_run-001"
            f"_space-MNI152NLin6Asym_res-02_desc-preproc_bold_ConfsCleaned_Detrended.nii.gz"
        )
        img_fpath_list = list(IMG_FOLDER_IN / subj_folder).glob(img_fname_pattern)
        if len(img_fpath_list) != 1:
            print(f"{pcolors.WarnRed}Image file count invalid{pcolors.EndC}")
            print(f"Subject: {subj_id}, session: {session_id}")
            continue
        img_fpath = img_fpath_list[0]
        fmri_img = image.load_img(img_fpath)

        # ------------------------------------------------------
        # Build events and contrasts per contrast class
        # ------------------------------------------------------
        confounds_df = None

        if cc_label == "Memory Phase":
            fmri_events = fmri_events_mem

        elif cc_label == "Old vs New":
            if img_id is None:
                print(
                    f"{pcolors.WarnRed}Image ID missing for {subj_folder}, "
                    f"session {session_id}{pcolors.EndC}"
                )
                continue

            try:
                task_resp = _load_task_resp_events(img_id)
            except Exception:
                print(
                    f"{pcolors.WarnRed}Events file not found for {subj_folder}, "
                    f"session {session_id}, image {img_id}{pcolors.EndC}"
                )
                continue

            task_resp["condition"] = task_resp["condition"].fillna("fixation")
            task_resp["trial_type"] = (
                task_resp["Phase"].astype(str)
                + "_"
                + task_resp["condition"].astype(str)
            )
            fmri_events = task_resp[["trial_type", "onset", "duration"]]

        elif cc_label == "Left vs Right":
            if img_id is None:
                print(
                    f"{pcolors.WarnRed}Image ID missing for {subj_folder}, "
                    f"session {session_id}{pcolors.EndC}"
                )
                continue

            try:
                task_resp = _load_task_resp_events(img_id)
            except Exception:
                print(
                    f"{pcolors.WarnRed}Events file not found for {subj_folder}, "
                    f"session {session_id}, image {img_id}{pcolors.EndC}"
                )
                continue

            task_resp["en1.RESP"] = task_resp["en1.RESP"].fillna(0).astype(int)
            task_resp["recall1.RESP"] = task_resp["recall1.RESP"].fillna(0).astype(int)

            # Combine hand movement codes: 2->1 (left), 3->4 (right)
            task_resp["trial_type"] = (
                task_resp["en1.RESP"] + task_resp["recall1.RESP"]
            )
            task_resp["trial_type"] = task_resp["trial_type"].replace({2: 1, 3: 4})

            # Validate trial_type values
            valid_vals = set(task_resp["trial_type"])
            if not valid_vals.issubset({0, 1, 4}):
                msg = (
                    f"Invalid trial_type values: Image {img_id}, "
                    f"RESP: {valid_vals}"
                )
                print(f"{pcolors.WarnRed}{msg}{pcolors.EndC}")
                with open(LOG_FILE, "a") as log_f:
                    log_f.write(
                        f"==== Invalid trial_type values ====\n{msg}\n"
                    )

            # First 3 rows are pre-task, set to -1 (excluded)
            task_resp.loc[:2, "trial_type"] = -1
            task_resp["trial_type"] = task_resp["trial_type"].astype(int)

            fmri_events = task_resp[["trial_type", "onset", "duration"]]

        else:
            raise ValueError(f"Unknown contrast class: {cc_label}")

        # ======================================================
        # Fit GLM
        # ======================================================
        print(f"{pcolors.OkGreen}GLM fitting...{pcolors.EndC}")
        model = FirstLevelModel(
            t_r=2,
            noise_model="ar1",
            standardize="zscore_sample",
            hrf_model="glover",
            drift_model="cosine",
            signal_scaling=False,
            smoothing_fwhm=None,
            memory="nilearn_cache_activ_voxel_1stLevel",
            memory_level=1,
            verbose=0,
            mask_img=atlas_MNI152NLin6Asym,
        )

        try:
            model = model.fit(fmri_img, events=fmri_events, confounds=confounds_df)
            print(f"{pcolors.OkGreen}GLM fit done{pcolors.EndC}")
        except Exception:
            print(
                f"{pcolors.WarnRed}GLM fit failed{pcolors.EndC}. "
                f"Continue next subject..."
            )
            continue

        # ======================================================
        # Build condition vectors from design matrix columns
        # ======================================================
        design_matrices = model.design_matrices_
        n_runs = len(design_matrices)

        if cc_label == "Memory Phase":
            condition_lists = [dm.columns.to_numpy() for dm in design_matrices]
            conditions = [
                {
                    "encoding": (condition_lists[i] == "encoding").astype(int),
                    "recognition": (condition_lists[i] == "recognition").astype(int),
                    "fix_encod": (condition_lists[i] == "fix_encod").astype(int),
                    "fix_recog": (condition_lists[i] == "fix_recog").astype(int),
                }
                for i in range(n_runs)
            ]

            contrasts_dict = [
                {
                    "name": "encoding-fix_encod",
                    "expression": lambda cond: cond["encoding"] - cond["fix_encod"],
                },
                {
                    "name": "recognition-fix_recog",
                    "expression": lambda cond: cond["recognition"] - cond["fix_recog"],
                },
            ]

        elif cc_label == "Old vs New":
            condition_lists = [dm.columns.to_numpy() for dm in design_matrices]
            conditions = [
                {
                    "Retrieval_Old": (condition_lists[i] == "Retrieval_R").astype(int),
                    "Retrieval_New": (condition_lists[i] == "Retrieval_New").astype(int),
                    "Retrieval_fixation": (
                        condition_lists[i] == "Retrieval_fixation"
                    ).astype(int),
                }
                for i in range(n_runs)
            ]

            contrasts_dict = [
                {
                    "name": "Retrieval_Old-fix",
                    "expression": lambda cond: cond["Retrieval_Old"]
                    - cond["Retrieval_fixation"],
                },
                {
                    "name": "Retrieval_New-fix",
                    "expression": lambda cond: cond["Retrieval_New"]
                    - cond["Retrieval_fixation"],
                },
                {
                    "name": "Retrieval_Old-vs-New",
                    "expression": lambda cond: cond["Retrieval_Old"]
                    - cond["Retrieval_New"],
                },
            ]

        elif cc_label == "Left vs Right":
            condition_lists = [dm.columns.to_numpy() for dm in design_matrices]
            conditions = [
                {
                    "HandMove_Left1": (condition_lists[i] == 1).astype(int),
                    "HandMove_Right4": (condition_lists[i] == 4).astype(int),
                }
                for i in range(n_runs)
            ]

            contrasts_dict = [
                {
                    "name": "HandMove_Left1-vs-Right4",
                    "expression": lambda cond: cond["HandMove_Left1"]
                    - cond["HandMove_Right4"],
                },
            ]

        # ======================================================
        # Compute and save contrasts
        # ======================================================
        if not glm_folder_out_subj_sess.exists():
            glm_folder_out_subj_sess.mkdir(parents=True)

        for idx, contrast in enumerate(contrasts_dict):
            try:
                contrast_val = [contrast["expression"](cond) for cond in conditions]
                for i, vec in enumerate(contrast_val):
                    assert len(vec) == design_matrices[i].shape[1], (
                        f"Run {i} contrast vector length mismatch: "
                        f"{len(vec)} vs {design_matrices[i].shape[1]}"
                    )

                results = model.compute_contrast(contrast_val, output_type="all")

                base_path = (
                    glm_folder_out_subj_sess
                    / f"{subj_folder}_ses-{session_id}_con_{idx+1}_{contrast['name']}"
                )
                results["z_score"].to_filename(f"{base_path}_z_map.nii.gz")

            except Exception as e:
                print(
                    f"{pcolors.WarnRed}Contrast {contrast['name']} failed{pcolors.EndC}: {e}"
                )
                continue
