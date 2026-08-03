# %%
"""
Dynamic functional connectivity K-means clustering analysis (whole 3*400 matrix clustering).
Function: supports outlier removal, computation only, per-k result saving, and elbow plotting.
"""

from pathlib import Path
import os
from tqdm import tqdm
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.ticker import MaxNLocator, FormatStrFormatter
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import pickle
import json
import time

# --------------------------------------------------
# Outlier handling: remove the top 1% of samples by maximum absolute connectivity value
OUTLIER_TOP_FRACTION = 0.01  # fraction of extreme samples removed before clustering

# --------------------------------------------------
# Check working directory
if Path.cwd().parent.name == "code_py":
    os.chdir(Path.cwd().parent)

# %% [markdown]
# ## 1. Data loading and preprocessing

# %%
# Parameter settings
IMG_FOLDER_IN_cereb = Path(
    "../DATA_cereb_bigbrain_dyn_connec_DictLearn_comp50_spars55_fitted_Cerebellum_statMap_epoch50_batch20_seed42/"
)
brain_atlas_name = "schaefer_2018_400Parcels_17Networks"
IMG_FOLDER_IN_brain = Path(f"../DATA_time_series_{brain_atlas_name}/")

# Dynamic connectivity parameters
window_size = 12
step_size = 1
user_choice_condition = "WholeTask"
name_connec_matrix = "ICs"

# Number of cerebellar and cerebral ROIs
n_c = 50  # number of cerebellar ICs
n_b = 400  # number of cerebral ICs

# Selected cerebellar targets (1-based indices)
i_cereb_targets = np.array([26, 37, 15]) - 1  # convert to 0-based
n_cereb_targets = len(i_cereb_targets)

# Subject information
subjects_list_source = (
    f"../psydata_batteries/"
    f"final_subj_EM_all_1212_complete_info_update20251016_merged_preproc_paired_py_Old50_dataNum821_with_criterion.xlsx"
)
subj_info_pd = pd.read_excel(subjects_list_source)

# Output folder
IMG_FOLDER_IN_dyn_connec = (
    IMG_FOLDER_IN_cereb
    / f"{brain_atlas_name}_corr_LedoitWolf_win{window_size}_step{step_size}"
)
output_folder = (
    IMG_FOLDER_IN_cereb
    / f"{brain_atlas_name}_corr_LedoitWolf_win{window_size}_step{step_size}_cluster_analysis"
)
output_folder.mkdir(parents=True, exist_ok=True)

print(f"Output folder: {output_folder}")

# %% [markdown]
# ## 2. Load dynamic connectivity data for all subjects (whole 3*400 matrix)


# %%
def load_dynamic_connectivity_data_full_matrix(
    subj_info_pd,
    IMG_FOLDER_IN_dyn_connec,
    i_cereb_targets,
    n_c,
    n_b,
    window_size,
    step_size,
    user_choice_condition,
    name_connec_matrix,
):
    """
    Load dynamic connectivity data for all subjects, keeping the 3*400 matrix
    structure and flattening it into a 1200-dim vector.

    Returns:
        X: (n_samples, n_cereb_targets*n_b) - flattened 3*400 matrix
        metadata: dict - metadata including subject info, time points, etc.
    """
    all_dyn_conn_matrices = []
    all_subj_ids = []
    all_session_ids = []
    all_time_points = []

    for i_row, row in tqdm(subj_info_pd.iterrows(), total=len(subj_info_pd)):
        subj_id = row.subj_id
        session_id = row.session_id
        subj_folder = f"sub-{subj_id}"

        # Read dynamic connectivity matrix
        dyn_conn_file = (
            IMG_FOLDER_IN_dyn_connec
            / subj_folder
            / f"sub-{subj_id}_ses-{session_id}_{name_connec_matrix}_dyn_conn_{user_choice_condition}_win{window_size}_step{step_size}.npy"
        )

        if not dyn_conn_file.exists():
            continue

        dyn_conn = np.load(dyn_conn_file)  # shape: (n_windows, n_c, n_b)

        # Extract connectivity matrices of the 3 cerebellar targets and flatten to 1200-dim vector
        dyn_conn_targets = dyn_conn[:, i_cereb_targets, :]
        n_windows = dyn_conn_targets.shape[0]
        dyn_conn_flat = dyn_conn_targets.reshape(n_windows, -1)

        all_dyn_conn_matrices.append(dyn_conn_flat)
        all_subj_ids.extend([subj_id] * n_windows)
        all_session_ids.extend([session_id] * n_windows)
        all_time_points.extend(list(range(1, n_windows + 1)))

    # Merge all data
    X = np.vstack(all_dyn_conn_matrices)  # shape: (n_total_samples, 1200)

    metadata = {
        "subj_ids": np.array(all_subj_ids),
        "session_ids": np.array(all_session_ids),
        "time_points": np.array(all_time_points),
        "n_samples": X.shape[0],
        "n_features": X.shape[1],
        "n_cereb_targets": n_cereb_targets,
        "n_brain_rois": n_b,
    }

    return X, metadata


# Load data
print("Loading dynamic connectivity data (3*400 matrix)...")
start_time = time.time()
X, metadata = load_dynamic_connectivity_data_full_matrix(
    subj_info_pd,
    IMG_FOLDER_IN_dyn_connec,
    i_cereb_targets,
    n_c,
    n_b,
    window_size,
    step_size,
    user_choice_condition,
    name_connec_matrix,
)
load_time = time.time() - start_time

print(f"Data loading complete, elapsed: {load_time:.1f}s")
print(f"Data shape: {X.shape}")
print(f"Total samples: {metadata['n_samples']}")
print(f"Number of features (flattened 3*400 matrix): {metadata['n_features']}")
print(f"Number of subjects: {len(np.unique(metadata['subj_ids']))}")

# %% [markdown]
# ## 2 Outlier detection and removal

# %%
"""
Outlier detection and handling: remove the top 1% of samples by max absolute connectivity value
"""

print("\n" + "=" * 70)
print("Outlier detection and handling")
print("=" * 70)
remove_outliers = True

# Compute the maximum absolute value per sample
max_abs_per_sample = np.max(np.abs(X), axis=1)

# ========== Step 1: plot distribution ==========
print("\nStep 1: plotting connectivity strength distribution...")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# Histogram
axes[0].hist(max_abs_per_sample, bins=50, color="#2166ac", alpha=0.7, edgecolor="black")
axes[0].set_xlabel("Max Absolute Connectivity Value", fontweight="bold")
axes[0].set_ylabel("Frequency", fontweight="bold")
axes[0].set_title("Distribution of Max Absolute Connectivity", fontweight="bold")
axes[0].grid(True, alpha=0.3)
axes[0].axvline(
    np.mean(max_abs_per_sample),
    color="red",
    linestyle="--",
    linewidth=2,
    label=f"Mean: {np.mean(max_abs_per_sample):.3f}",
)
axes[0].axvline(
    np.median(max_abs_per_sample),
    color="orange",
    linestyle="--",
    linewidth=2,
    label=f"Median: {np.median(max_abs_per_sample):.3f}",
)
axes[0].legend()

# Box plot
bp = axes[1].boxplot(max_abs_per_sample, vert=True, patch_artist=True)
bp["boxes"][0].set_facecolor("#2166ac")
bp["boxes"][0].set_alpha(0.7)
axes[1].set_ylabel("Max Absolute Connectivity Value", fontweight="bold")
axes[1].set_title("Box Plot of Max Absolute Connectivity", fontweight="bold")
axes[1].grid(True, alpha=0.3, axis="y")

# Add statistics
q1 = np.percentile(max_abs_per_sample, 25)
q3 = np.percentile(max_abs_per_sample, 75)
iqr = q3 - q1
axes[1].text(
    1.15,
    np.max(max_abs_per_sample) * 0.95,
    f"Q1: {q1:.3f}\nMedian: {np.median(max_abs_per_sample):.3f}\nQ3: {q3:.3f}\nIQR: {iqr:.3f}",
    fontsize=10,
    bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
)

plt.tight_layout()
plt.savefig(
    output_folder / "outlier_distribution_analysis.png", dpi=300, bbox_inches="tight"
)

print(f"Distribution plot saved: {output_folder / 'outlier_distribution_analysis.png'}")

# Print statistics
print(f"\nConnectivity strength statistics:")
print(f"  Min: {np.min(max_abs_per_sample):.4f}")
print(f"  Q1 (25%): {np.percentile(max_abs_per_sample, 25):.4f}")
print(f"  Median (50%): {np.median(max_abs_per_sample):.4f}")
print(f"  Q3 (75%): {np.percentile(max_abs_per_sample, 75):.4f}")
print(f"  Mean: {np.mean(max_abs_per_sample):.4f}")
print(f"  Max: {np.max(max_abs_per_sample):.4f}")
print(f"  Std: {np.std(max_abs_per_sample):.4f}")

# ========== Step 2: outlier detection (top 1% by max absolute value) ==========
print("\n" + "-" * 70)
print("Step 2: outlier detection (top 1% by max absolute value)")
print("-" * 70)

selected_method = "top_fraction"
method_param = OUTLIER_TOP_FRACTION
# Threshold is the (1 - 1%) quantile of the per-sample max absolute value;
# samples above it are the top 1% extreme outliers
threshold = np.quantile(max_abs_per_sample, 1 - OUTLIER_TOP_FRACTION)
outlier_mask = max_abs_per_sample > threshold

# ========== Step 3: detection results ==========
print("\n" + "-" * 70)
print("Step 3: detection results")
print("-" * 70)

n_outliers = np.sum(outlier_mask)
outlier_pct = n_outliers / len(X) * 100

print(f"\nDetection method: {selected_method}")
print(f"Detection parameter: {method_param}")
print(f"Detection threshold: {threshold:.4f}")
print(f"\nDetection results:")
print(f"  Number of outlier samples: {n_outliers} ({outlier_pct:.2f}%)")
print(f"  Number of retained samples: {len(X) - n_outliers} ({100 - outlier_pct:.2f}%)")

if n_outliers > 0:
    outlier_max_values = max_abs_per_sample[outlier_mask]
    print(f"\nDetailed outlier statistics:")
    print(f"  Max: {outlier_max_values.max():.4f}")
    print(f"  Min: {outlier_max_values.min():.4f}")
    print(f"  Mean: {outlier_max_values.mean():.4f}")
    print(f"  Median: {np.median(outlier_max_values):.4f}")
    print(f"  Std: {np.std(outlier_max_values):.4f}")

    # Distribution of removed samples across subjects
    outlier_info = pd.DataFrame(
        {
            "subj_id": metadata["subj_ids"][outlier_mask],
            "session_id": metadata["session_ids"][outlier_mask],
            "time_point": metadata["time_points"][outlier_mask],
            "max_abs_value": max_abs_per_sample[outlier_mask],
        }
    )

    outlier_subj_counts = outlier_info["subj_id"].value_counts()
    print(f"\nSubjects with the most removed samples (top 5):")
    for subj_id, count in outlier_subj_counts.head(5).items():
        print(f"  - subject {subj_id}: {count} samples")
else:
    print(f"\n[OK] No outliers detected")
    outlier_info = None

# ========== Handle final results ==========
print("\n" + "-" * 70)
print("Handling outliers")
print("-" * 70)

if np.sum(outlier_mask) > 0:
    # Remove outliers
    X_filtered = X[~outlier_mask]
    metadata_filtered = {
        "subj_ids": metadata["subj_ids"][~outlier_mask],
        "session_ids": metadata["session_ids"][~outlier_mask],
        "time_points": metadata["time_points"][~outlier_mask],
        "n_samples": len(X_filtered),
        "n_features": metadata["n_features"],
        "n_cereb_targets": metadata["n_cereb_targets"],
        "n_brain_rois": metadata["n_brain_rois"],
    }

    # Save outlier sample information
    outlier_info_file = (
        output_folder / f"outlier_samples_{selected_method}_param{method_param}.csv"
    )
    outlier_info.to_csv(outlier_info_file, index=False)
    print(f"\nOutlier sample information saved: {outlier_info_file}")

    # Save removal report
    filtering_report = f"""
    # Outlier Removal Report

    ## Detection Method
    - Method: {selected_method}
    - Parameter: {method_param}
    - Threshold: {threshold:.4f}

    ## Removal Results
    - Original number of samples: {metadata['n_samples']}
    - Number of outlier samples: {np.sum(outlier_mask)}
    - Outlier percentage: {np.sum(outlier_mask) / len(X) * 100:.2f}%
    - Number of retained samples: {len(X_filtered)}
    - Retained percentage: {len(X_filtered) / len(X) * 100:.2f}%

    ## Outlier Statistics
    - Max absolute value: {max_abs_per_sample[outlier_mask].max():.4f}
    - Min absolute value: {max_abs_per_sample[outlier_mask].min():.4f}
    - Mean absolute value: {max_abs_per_sample[outlier_mask].mean():.4f}
    - Median absolute value: {np.median(max_abs_per_sample[outlier_mask]):.4f}
    - Std: {np.std(max_abs_per_sample[outlier_mask]):.4f}

    ## Subject Distribution
    """

    outlier_subj_counts = outlier_info["subj_id"].value_counts()
    filtering_report += f"\nSubjects with the most removed samples (top 10):\n"
    for subj_id, count in outlier_subj_counts.head(10).items():
        filtering_report += f"  - subject {subj_id}: {count} samples\n"

    filtering_report_file = (
        output_folder / f"filtering_report_{selected_method}_param{method_param}.txt"
    )
    with open(filtering_report_file, "w", encoding="utf-8") as f:
        f.write(filtering_report)

    print(f"Removal report saved: {filtering_report_file}")

    # Use the filtered data
    X = X_filtered
    metadata = metadata_filtered

    print(f"\n[OK] Outliers removed, continuing clustering with filtered data")
    print(f"  New data shape: {X.shape}")

else:
    print(f"\n[OK] Keeping all data, continuing clustering")
    outlier_mask = None

print("\n" + "=" * 70)

# %% [markdown]
# ## 3. Data standardization

# %%
print("\nStandardizing data...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print(f"Mean after standardization: {X_scaled.mean(axis=0)[:5]}")
print(f"Std after standardization: {X_scaled.std(axis=0)[:5]}")

# Save the scaler (used globally)
with open(output_folder / "scaler_global.pkl", "wb") as f:
    pickle.dump(scaler, f)
print(f"Global scaler saved")

# %% [markdown]
# ## 4. Elbow method: compute all k values and save results one by one

# %%
print("\n" + "=" * 70)
print("Starting elbow method computation...")
print("=" * 70)

k_range = range(2, 6)
start_time = time.time()

# Store results for all k values
all_results = {
    "k_values": [],
    "inertias": [],
    "silhouette_scores": [],
    "computation_times": [],
}

for k in tqdm(k_range, desc="Computing clustering for different k values"):
    k_start_time = time.time()

    # Run K-means clustering
    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=20,
        verbose=0,
    )
    cluster_labels = kmeans.fit_predict(X_scaled)

    # Compute metrics
    inertia = kmeans.inertia_
    silhouette = silhouette_score(X_scaled, cluster_labels)
    k_time = time.time() - k_start_time

    # Record to global results
    all_results["k_values"].append(k)
    all_results["inertias"].append(inertia)
    all_results["silhouette_scores"].append(silhouette)
    all_results["computation_times"].append(k_time)

    print(
        f"k={k}, inertia={inertia:.2f}, silhouette={silhouette:.4f}, time={k_time:.1f}s"
    )

    # ========== Save all results for this k value ==========

    # 1. Save K-means classifier
    with open(output_folder / f"kmeans_classifier_k{k}.pkl", "wb") as f:
        pickle.dump(kmeans, f)

    # 2. Save cluster labels (including full subject and time-point information)
    results_df = pd.DataFrame(
        {
            "subj_id": metadata["subj_ids"],
            "session_id": metadata["session_ids"],
            "time_point": metadata["time_points"],
            "cluster_label": cluster_labels + 1,  # numbering starts from 1
        }
    )
    results_df["subj_session"] = (
        results_df["subj_id"].astype(str)
        + "_ses"
        + results_df["session_id"].astype(str)
    )
    results_df.to_csv(output_folder / f"cluster_labels_k{k}.csv", index=False)

    # 3. Save cluster centers (original scale)
    cluster_centers_original = scaler.inverse_transform(kmeans.cluster_centers_)
    np.save(
        output_folder / f"cluster_centers_original_k{k}.npy", cluster_centers_original
    )

    # 4. Compute per-subject clustering statistics
    subj_sessions = results_df["subj_session"].unique()
    subj_cluster_stats = []

    for subj_session in subj_sessions:
        subj_data = results_df[results_df["subj_session"] == subj_session]
        total_samples = len(subj_data)

        for cluster in range(1, k + 1):
            count = len(subj_data[subj_data["cluster_label"] == cluster])
            pct = count / total_samples * 100

            subj_cluster_stats.append(
                {
                    "subj_session": subj_session,
                    "cluster": cluster,
                    "count": count,
                    "percentage": pct,
                }
            )

    subj_cluster_stats_df = pd.DataFrame(subj_cluster_stats)
    subj_cluster_stats_df.to_csv(
        output_folder / f"subj_cluster_statistics_k{k}.csv", index=False
    )

    # 5. Generate state sequences
    state_sequences = {}
    for subj_session in subj_sessions:
        subj_data = results_df[results_df["subj_session"] == subj_session].sort_values(
            "time_point"
        )
        state_sequences[subj_session] = subj_data["cluster_label"].values.tolist()

    with open(output_folder / f"state_sequences_k{k}.json", "w") as f:
        json.dump(state_sequences, f, indent=2)

    # 6. Save metadata for this k value
    metadata_k = {
        "k": int(k),
        "n_samples": int(metadata["n_samples"]),
        "n_features": int(metadata["n_features"]),
        "n_subjects": int(len(np.unique(metadata["subj_ids"]))),
        "n_cereb_targets": int(metadata["n_cereb_targets"]),
        "n_brain_rois": int(metadata["n_brain_rois"]),
        "cereb_targets": [int(x) for x in i_cereb_targets + 1],
        "window_size": window_size,
        "step_size": step_size,
        "inertia": float(inertia),
        "silhouette_score": float(silhouette),
        "computation_time": float(k_time),
        "outlier_removal": {
            "applied": remove_outliers,
            "threshold": float(threshold) if remove_outliers else None,
            "n_outliers_removed": int(np.sum(outlier_mask)) if remove_outliers else 0,
        },
    }

    with open(output_folder / f"metadata_k{k}.json", "w") as f:
        json.dump(metadata_k, f, indent=2)

    print(f"  [OK] All results for k={k} saved")

elbow_time = time.time() - start_time
print(f"\nElbow method computation complete, total elapsed: {elbow_time:.1f}s")

# %% [markdown]
# ## 5. Save elbow method data (for re-plotting)

# %%
print("\nSaving elbow method data...")

# Create elbow method dataframe
elbow_data = pd.DataFrame(
    {
        "k": all_results["k_values"],
        "inertia": all_results["inertias"],
        "silhouette_score": all_results["silhouette_scores"],
        "computation_time": all_results["computation_times"],
    }
)

elbow_data.to_csv(output_folder / "elbow_method_data.csv", index=False)
print(f"Elbow method data saved: {output_folder / 'elbow_method_data.csv'}")

# Save in JSON format (backup)
elbow_json = {
    "k_values": [int(k) for k in all_results["k_values"]],
    "inertias": [float(v) for v in all_results["inertias"]],
    "silhouette_scores": [float(v) for v in all_results["silhouette_scores"]],
    "computation_times": [float(v) for v in all_results["computation_times"]],
}

with open(output_folder / "elbow_method_data.json", "w") as f:
    json.dump(elbow_json, f, indent=2)
print(f"Elbow method data (JSON) saved: {output_folder / 'elbow_method_data.json'}")

# %% [markdown]
# ## 6. Plot elbow method figure (Nature style)

# %%
print("\nPlotting elbow method figure (Nature style)...")

# ========== Nature style configuration ==========
plt.style.use("default")
mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 10,
        "axes.labelsize": 11,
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

# ========== Color definitions ==========
COLOR_INERTIA = "#2166ac"  # blue
COLOR_SILHOUETTE = "#b35806"  # orange
COLOR_MARKER = "#ca0020"  # red

# ========== Create figure ==========
fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))

# Left panel: Inertia
ax1 = axes[0]
ax1.plot(
    all_results["k_values"],
    all_results["inertias"],
    color=COLOR_INERTIA,
    marker="o",
    markersize=6,
    markeredgecolor="white",
    markeredgewidth=1.0,
    linewidth=2.0,
)
ax1.set_xlabel("Number of Clusters (k)", fontweight="bold")
ax1.set_ylabel("Inertia", fontweight="bold")
ax1.set_title("Elbow Method - Inertia", fontweight="bold")
ax1.grid(True, alpha=0.3, linestyle="-", linewidth=0.5)
ax1.set_axisbelow(True)

# Control y-axis ticks (about 4)
ax1.yaxis.set_major_locator(MaxNLocator(nbins=3))
ax1.yaxis.set_major_formatter(FormatStrFormatter("%.0f"))

# Right panel: Silhouette Score
ax2 = axes[1]
ax2.plot(
    all_results["k_values"],
    all_results["silhouette_scores"],
    color=COLOR_SILHOUETTE,
    marker="s",
    markersize=6,
    markeredgecolor="white",
    markeredgewidth=1.0,
    linewidth=2.0,
)

# Mark the optimal k value (max Silhouette)
best_k_idx = np.argmax(all_results["silhouette_scores"])
best_k = all_results["k_values"][best_k_idx]
best_silhouette = all_results["silhouette_scores"][best_k_idx]

ax2.scatter(
    best_k,
    best_silhouette,
    s=200,
    marker="*",
    color=COLOR_MARKER,
    edgecolors="white",
    linewidth=1.5,
    zorder=20,
)

ax2.set_xlabel("Number of Clusters (k)", fontweight="bold")
ax2.set_ylabel("Silhouette Score", fontweight="bold")
ax2.set_title("Silhouette Analysis", fontweight="bold")
ax2.grid(True, alpha=0.3, linestyle="-", linewidth=0.5)
ax2.set_axisbelow(True)

# Control y-axis ticks (about 4, 2 decimal places)
ax2.yaxis.set_major_locator(MaxNLocator(nbins=3))
ax2.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))

# Remove top and right spines
for ax in axes:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

plt.tight_layout()

# Save figure
elbow_plot_path = output_folder / "elbow_method_nature_style.png"
plt.savefig(elbow_plot_path, dpi=300, bbox_inches="tight", facecolor="white")
print(f"Elbow method figure saved: {elbow_plot_path}")

# %% [markdown]
# ## 7. Generate final summary report

# %%
print("\nGenerating final summary report...")

summary_report = f"""
# K-Means Clustering Analysis Summary Report

## Data Information
- Original number of samples: {metadata['n_samples'] + (np.sum(outlier_mask) if remove_outliers else 0)}
- Number of samples used: {metadata['n_samples']}
- Number of subjects: {len(np.unique(metadata['subj_ids']))}
- Feature dimension (3*400 matrix flattened to 1200-d): {metadata['n_features']}
- Number of cerebellar targets: {metadata['n_cereb_targets']}
- Cerebellar target indices: {[int(x) for x in i_cereb_targets + 1]}
- Number of cerebral ROIs: {metadata['n_brain_rois']}

## Outlier Handling
- Removed: {'Yes' if remove_outliers else 'No'}
"""

if remove_outliers:
    summary_report += f"""- Removal threshold: {threshold}
- Number of removed samples: {np.sum(outlier_mask)}
- Removed percentage: {np.sum(outlier_mask) / (metadata['n_samples'] + np.sum(outlier_mask)) * 100:.2f}%
- Number of retained samples: {metadata['n_samples']}
- Retained percentage: {metadata['n_samples'] / (metadata['n_samples'] + np.sum(outlier_mask)) * 100:.2f}%
"""

summary_report += f"""
## Clustering Parameters
- Tested k range: {min(k_range)} - {max(k_range)}
- Standardization method: StandardScaler
- K-means number of initializations: 20
- Random seed: 42
- Parallel processing: 16 cores

## Clustering Quality Metrics Summary
"""

for k, inertia, silhouette, comp_time in zip(
    all_results["k_values"],
    all_results["inertias"],
    all_results["silhouette_scores"],
    all_results["computation_times"],
):
    summary_report += f"k={k}: inertia={inertia:.2f}, silhouette={silhouette:.4f}, time={comp_time:.1f}s\n"

    summary_report += f"""
    ## Recommended Result
    - Optimal number of clusters (based on Silhouette Score): k={best_k}
    - Best Silhouette Score: {best_silhouette:.4f}
    - Corresponding Inertia: {all_results['inertias'][best_k_idx]:.2f}
    ## Computation Time Statistics
    - Data loading: {load_time:.1f}s
    - Elbow method computation: {elbow_time:.1f}s
    - Total elapsed: {load_time + elbow_time:.1f}s
    ## Output File Description
    ### Outlier-handling related files:
    """
    if remove_outliers:
        summary_report += f"""- outlier_samples_threshold{threshold}.csv: detailed information of removed outlier samples
    - filtering_report_threshold{threshold}.txt: detailed outlier removal report
    """
    else:
        summary_report += """- (no outlier removal performed)
    """
    summary_report += f"""
    ### For each k value, the generated files include:
    - cluster_labels_k{{k}}.csv: cluster labels (including subject ID, session ID, time point)
    - kmeans_classifier_k{{k}}.pkl: K-means classifier
    - cluster_centers_original_k{{k}}.npy: cluster centers (1200-d)
    - state_sequences_k{{k}}.json: subject state sequences
    - subj_cluster_statistics_k{{k}}.csv: per-subject cluster proportion statistics
    - metadata_k{{k}}.json: metadata for this k value (includes outlier-handling info)
    ### Global files:
    - scaler_global.pkl: data scaler
    - elbow_method_data.csv: elbow method data (for re-plotting)
    - elbow_method_data.json: elbow method data (JSON format)
    - elbow_method_nature_style.png: elbow method figure (Nature style)
    - clustering_summary_report.txt: this summary report
    ## Data Structure Description
    ### Column description for cluster_labels_k{{k}}.csv:
    - subj_id: subject ID
    - session_id: session ID
    - time_point: task time point (starting from 1)
    - cluster_label: cluster label (starting from 1)
    - subj_session: subject-session identifier (format: subj_id_sessession_id)
    ### Meaning of each sample:
    - Each row represents a 3*400 connectivity matrix within one time window
    - The 3 rows represent 3 cerebellar targets (IC26, IC37, IC15)
    - The 400 columns represent 400 cerebral ROIs
    - K-means finds the typical patterns of these 1200-d vectors
    ## Suggestions for Follow-up Analysis
    1. Use the recommended k={best_k} for follow-up analysis
    2. Load the corresponding classifier for new-data prediction
    3. Use state_sequences_k{{k}}.json for correlation analysis with behavioral data
    4. Analyze transition dynamics of cluster states and individual differences
    5. Compare clustering stability across different k values
    6. If outlier removal is unsatisfactory, adjust the threshold and rerun
    ## Scientific Rationale for Outlier Handling
    """
    if remove_outliers:
        summary_report += f"""
    - Threshold selection: {threshold}
    - Removal reason: an overly large absolute connection strength may indicate data-quality problems or abnormal brain activity
    - Original data retention: information of all removed samples is saved in outlier_samples_threshold{threshold}.csv
    - Traceability: each sample retains subject ID, session ID, and time-point information for later verification
    """
    else:
        summary_report += """
    - No outlier removal performed
    - All original data retained for clustering
    - If extreme clusters appear in the results, consider rerunning with outlier removal enabled
    """
    summary_report += f"""
    ## Data Quality Checklist
    [OK] Data loading complete
    [OK] Data standardization complete
    """
    if remove_outliers:
        summary_report += f"""[OK] Outlier detection complete (threshold={threshold})
    [OK] Outlier samples saved
    """
    else:
        summary_report += """[OK] No outlier removal performed
    """
    summary_report += f"""[OK] K-means clustering complete (k={min(k_range)}-{max(k_range)})
    [OK] Clustering quality metrics computed
    [OK] All results saved
    ## Version Information
    - Algorithm version: K-means with optional outlier removal
    - Creation time: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
    - Output folder: {output_folder}
    """
    report_path = output_folder / "clustering_summary_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(summary_report)
    print(f"Summary report saved: {report_path}")
    print(summary_report)

    # %% [markdown]
    # ## 8. Final statistics
    # %%
    print("\n" + "=" * 70)
    print("K-MEANS CLUSTERING ANALYSIS COMPLETE!")
    print("=" * 70)
    print(f"\nData processing summary:")
    if remove_outliers:
        print(f"  Original number of samples: {metadata['n_samples'] + np.sum(outlier_mask)}")
        print(
            f"  Number of removed samples: {np.sum(outlier_mask)} ({np.sum(outlier_mask) / (metadata['n_samples'] + np.sum(outlier_mask)) * 100:.2f}%)"
        )
        print(f"  Number of samples used: {metadata['n_samples']}")
    else:
        print(f"  Total number of samples: {metadata['n_samples']}")
        print(f"  (no outlier removal performed)")
    print(f"\nClustering results:")
    print(f"  Recommended optimal number of clusters: k={best_k}")
    print(f"  Best Silhouette Score: {best_silhouette:.4f}")
    print(f"  Corresponding Inertia: {all_results['inertias'][best_k_idx]:.2f}")
    print(f"\nComputation time:")
    print(f"  Data loading: {load_time:.1f}s")
    print(f"  Elbow method computation: {elbow_time:.1f}s")
    print(f"  Total elapsed: {load_time + elbow_time:.1f}s")
    print(f"\nAll results saved to: {output_folder}")
    print(f"\nKey files:")
    print(f"  - elbow_method_nature_style.png (elbow method figure)")
    print(f"  - elbow_method_data.csv (elbow method data)")
    print(f"  - clustering_summary_report.txt (summary report)")
    print(f"  - kmeans_classifier_k{best_k}.pkl (optimal classifier)")
    print(f"  - cluster_labels_k{best_k}.csv (optimal cluster labels)")
    if remove_outliers:
        print(f"\nOutlier handling files:")
        print(f"  - outlier_samples_threshold{threshold}.csv (removed samples)")
        print(f"  - filtering_report_threshold{threshold}.txt (removal report)")
    print("=" * 70)
