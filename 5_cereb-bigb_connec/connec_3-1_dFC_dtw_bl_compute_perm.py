# %%
from pathlib import Path
import os
import json
import numpy as np
import pandas as pd
from tqdm import tqdm
from dtaidistance import dtw

# --------------------------------------------------
# working directory
if Path.cwd().parent.name == "code_py":
    os.chdir(Path.cwd().parent)

# --------------------------------------------------
# parameters
N_PERM = 5000
RANDOM_SEED = 42
rng = np.random.default_rng(RANDOM_SEED)

RESULT_DIR = Path("results_5_dFC_dtw_permutation_test")
RESULT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# group order: high, moderate, low
group_names = ["high", "moderate", "low"]

subjects_list_source_list = [
    "../psydata_batteries/final_subj_EM_all_1212_complete_info_update20251016_merged_preproc_paired_py_Old50_dataNum821_with_criterion_split_recall_ACC_high_Num299.xlsx",
    "../psydata_batteries/final_subj_EM_all_1212_complete_info_update20251016_merged_preproc_paired_py_Old50_dataNum821_with_criterion_split_recall_ACC_moderate_Num271.xlsx",
    "../psydata_batteries/final_subj_EM_all_1212_complete_info_update20251016_merged_preproc_paired_py_Old50_dataNum821_with_criterion_split_recall_ACC_low_Num251.xlsx",
]

subj_info_pd_list = [pd.read_excel(f) for f in subjects_list_source_list]

# --------------------------------------------------
# input paths
IMG_FOLDER_IN_cereb = Path(
    "../DATA_cereb_bigbrain_dyn_connec_DictLearn_comp50_spars55_fitted_Cerebellum_statMap_epoch50_batch20_seed42/"
)

brain_atlas_name = "schaefer_2018_400Parcels_17Networks"
step_size = 1

window_sizes = [10, 15, 24]
cereb_ic_list = [26, 37, 15]

time_points_slice_options = {
    "Encoding": slice(0, 144 - 12 + 1, 1),
    "Retrieval": slice(144 + 6, 283, 1),
}

group_pairs = [
    (0, 1),  # high vs moderate
    (0, 2),  # high vs low
    (1, 2),  # moderate vs low
]


# --------------------------------------------------
# functions
def get_group_indices(subj_df, subj_info_pd_list, merge_on=("subj_id", "session_id")):
    group_indices = []

    for group_name, info_df in zip(group_names, subj_info_pd_list):
        merged_df = pd.merge(subj_df, info_df, on=list(merge_on), how="inner")
        idx = merged_df["index_dyn_conn"].to_numpy()
        group_indices.append(idx)
        print(f"{group_name}: n = {len(idx)}")

    return group_indices


def cross_median_from_distance_matrix(D, idx1, idx2):
    return np.median(D[np.ix_(idx1, idx2)])


def dtw_permutation_test_one_contrast(data, idx1_global, idx2_global, n_perm=1000):
    """
    data: n_subjects x n_timepoints x n_features

    Run a DTW permutation test for one between-group comparison.

    Test direction:
    H1: the observed between-group DTW median is greater than the DTW median
    under random group assignment, i.e. an upper-tail permutation test.
    """

    pooled_global_idx = np.concatenate([idx1_global, idx2_global])
    n1 = len(idx1_global)
    n2 = len(idx2_global)
    n_total = n1 + n2
    n_features = data.shape[-1]

    # Positional indices within the pooled data
    obs_idx1 = np.arange(n1)
    obs_idx2 = np.arange(n1, n_total)

    # Pre-generate all permutation labels; all features share the same permutations
    perm_orders = np.array([rng.permutation(n_total) for _ in range(n_perm)])

    obs_stat = np.zeros(n_features)
    perm_mean = np.zeros(n_features)
    perm_sd = np.zeros(n_features)
    p_perm = np.zeros(n_features)

    data_pooled = data[pooled_global_idx]

    for k in tqdm(range(n_features), desc="DTW features"):
        ts = data_pooled[:, :, k]

        # Compute the full DTW distance matrix only once per feature
        D = dtw.distance_matrix_fast(ts, compact=False)
        D = np.asarray(D, dtype=float)

        obs = cross_median_from_distance_matrix(D, obs_idx1, obs_idx2)
        obs_stat[k] = obs

        perm_stats = np.zeros(n_perm)

        for b in range(n_perm):
            perm = perm_orders[b]
            perm_idx1 = perm[:n1]
            perm_idx2 = perm[n1:]
            perm_stats[b] = cross_median_from_distance_matrix(D, perm_idx1, perm_idx2)

        perm_mean[k] = perm_stats.mean()
        perm_sd[k] = perm_stats.std(ddof=1)

        # upper-tail permutation p value
        p_perm[k] = (np.sum(perm_stats >= obs) + 1) / (n_perm + 1)

    z_perm = (obs_stat - perm_mean) / perm_sd
    z_perm[perm_sd == 0] = np.nan

    return pd.DataFrame(
        {
            "connection_index": np.arange(1, n_features + 1),
            "dtw_median_observed": obs_stat,
            "perm_mean": perm_mean,
            "perm_sd": perm_sd,
            "z_perm": z_perm,
            "p_perm_upper": p_perm,
            "significant_p_0.05": p_perm < 0.05,
        }
    )


# --------------------------------------------------
# main analysis
for window_size in window_sizes:
    print(f"\nWindow size: {window_size}")

    IMG_FOLDER_IN_dyn_connec = (
        IMG_FOLDER_IN_cereb
        / f"{brain_atlas_name}_corr_LedoitWolf_win{window_size}_step{step_size}"
    )

    for i_cereb_input in cereb_ic_list:
        print(f"\nCerebellar IC: {i_cereb_input}")

        n_subj = 887

        file2read_npy = (
            IMG_FOLDER_IN_dyn_connec
            / f"SubjNum{n_subj}_dyn_connec_cerebIC{i_cereb_input}_RemoveCovar_Standardized.npy"
        )

        file2read_excel = IMG_FOLDER_IN_dyn_connec / f"SubjNum{n_subj}_Covar.xlsx"

        if not file2read_npy.exists() or not file2read_excel.exists():
            print(f"File not found, skip: {file2read_npy}")
            continue

        dyn_data = np.load(file2read_npy)
        subj_df = pd.read_excel(file2read_excel)
        subj_df.insert(0, "index_dyn_conn", range(len(subj_df)))

        print(f"Loaded data shape: {dyn_data.shape}")

        group_indices = get_group_indices(subj_df, subj_info_pd_list)

        for stage_name, stage_slice in time_points_slice_options.items():
            print(f"\nStage: {stage_name}")

            data_stage = dyn_data[:, stage_slice, :]
            print(f"Stage data shape: {data_stage.shape}")

            for g1, g2 in group_pairs:
                contrast_name = f"{group_names[g1]}_vs_{group_names[g2]}"
                print(f"\nContrast: {contrast_name}")

                out_path = (
                    RESULT_DIR / f"dtw_permutation_win{window_size}_step{step_size}_"
                    f"cerebIC{i_cereb_input}_{stage_name}_{contrast_name}.csv"
                )

                if out_path.exists():
                    print(f"Existing result, skip: {out_path}")
                    continue

                res_df = dtw_permutation_test_one_contrast(
                    data=data_stage,
                    idx1_global=group_indices[g1],
                    idx2_global=group_indices[g2],
                    n_perm=N_PERM,
                )

                res_df.insert(0, "window_size", window_size)
                res_df.insert(1, "step_size", step_size)
                res_df.insert(2, "cereb_ic", i_cereb_input)
                res_df.insert(3, "stage", stage_name)
                res_df.insert(4, "contrast", contrast_name)
                res_df.insert(5, "group_1", group_names[g1])
                res_df.insert(6, "group_2", group_names[g2])
                res_df.insert(7, "n_group_1", len(group_indices[g1]))
                res_df.insert(8, "n_group_2", len(group_indices[g2]))
                res_df.insert(9, "n_perm", N_PERM)

                res_df.to_csv(out_path, index=False)
                print(f"Saved: {out_path}")


# --------------------------------------------------
# save config
config = {
    "group_order": group_names,
    "n_perm": N_PERM,
    "random_seed": RANDOM_SEED,
    "test_type": "upper-tail permutation test",
    "statistic": "median of all pairwise between-group DTW distances",
    "multiple_comparison": "none",
    "significance": "p_perm_upper < 0.05",
    "result_dir": str(RESULT_DIR),
}

with open(RESULT_DIR / "analysis_config.json", "w", encoding="utf-8") as f:
    json.dump(config, f, ensure_ascii=False, indent=2)

print("\nAll done.")
