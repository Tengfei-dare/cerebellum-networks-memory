# %%
from pathlib import Path
import os
import gc
import pandas as pd
from nilearn import image
from tqdm import tqdm

from viz import pcolors

# --------------------------------------------------
# Ensure working directory is project root
if Path.cwd().parent.name == "code_py":
    os.chdir(Path.cwd().parent)

# ====================================================================
# 1. Directories
# ====================================================================

results_dir = Path("./results_3_compare_dictlearn")
source_dir = Path(
    "../DATA_DictLearn_model_fitted_Cerebellum_statMap_epoch50_batch20_seed42/extractor"
)

if not results_dir.exists():
    raise FileNotFoundError(f"Results directory {results_dir} does not exist.")
if not source_dir.exists():
    raise FileNotFoundError(
        f"Source directory {source_dir} does not exist. Please check the path."
    )

# ====================================================================
# 2. Map all source 4D DictLearn files in the extractor folder
# ====================================================================

print(
    f"{pcolors.OkYellow}[info]{pcolors.EndC} Scanning for source 4D files in {source_dir}..."
)

source_path_dict = {}
for p in source_dir.rglob("*.nii*"):
    if "DictLearn" in p.name:
        base_name = p.name.replace(".nii.gz", "").replace(".nii", "")
        source_path_dict[base_name] = p

print(
    f"{pcolors.OkBlue}[info]{pcolors.EndC} Mapped {len(source_path_dict)} source files."
)

# ====================================================================
# 3. Process each target and extract best-matching components
# ====================================================================

target_index_list = [26, 37, 15]

for target_index in target_index_list:
    print(
        f"\n{pcolors.OkBlue}{'='*50}{pcolors.EndC}"
    )
    print(f"{pcolors.OkBlue}Processing Target Component {target_index}{pcolors.EndC}")

    # Find the Excel results file for this target
    search_pattern = f"Similarity_Target_*comp{target_index}.xlsx"
    excel_files = list(results_dir.glob(search_pattern))

    if not excel_files:
        print(
            f"{pcolors.WarnRed}[warning] Excel file for target {target_index} "
            f"not found. Skipping...{pcolors.EndC}"
        )
        continue

    excel_path = excel_files[0]
    print(
        f"{pcolors.OkBlue}[info]{pcolors.EndC} Reading results: {excel_path.name}"
    )

    # Read the summary sheet
    try:
        summary_df = pd.read_excel(excel_path, sheet_name="Best_Match_Summary")
    except Exception as e:
        print(
            f"{pcolors.WarnRed}[error] Could not read 'Best_Match_Summary' sheet. "
            f"Error: {e}{pcolors.EndC}"
        )
        continue

    # Create output directory
    excel_stem = excel_path.stem
    save_dir = results_dir / f"{excel_stem}_most_similar"
    save_dir.mkdir(exist_ok=True, parents=True)

    print(f"{pcolors.OkBlue}[info]{pcolors.EndC} Extracting files to: {save_dir}")

    # Extract each best-matching component as a 3D NIfTI
    for idx, row in tqdm(
        summary_df.iterrows(),
        total=len(summary_df),
        desc=f"Extracting target {target_index}",
    ):
        source_base_name = row["source_file"]
        best_comp_name = row["most_similar_comp"]

        if source_base_name not in source_path_dict:
            print(
                f"\n{pcolors.WarnRed}[warning] Source file '{source_base_name}' "
                f"not found. Skipping...{pcolors.EndC}"
            )
            continue

        src_nii_path = source_path_dict[source_base_name]

        # Parse component index (1-based string to 0-based integer)
        try:
            comp_idx_str = best_comp_name.split("_comp_")[-1]
            comp_idx_0_based = int(comp_idx_str) - 1
        except ValueError:
            print(
                f"\n{pcolors.WarnRed}[error] Could not parse component index from "
                f"{best_comp_name}. Skipping...{pcolors.EndC}"
            )
            continue

        out_filename = f"BestMatch_{best_comp_name}.nii"
        out_filepath = save_dir / out_filename

        if out_filepath.exists():
            continue

        # Load 4D image, extract the specific 3D volume, and save
        try:
            img_4d = image.load_img(src_nii_path)
            img_3d = image.index_img(img_4d, comp_idx_0_based)
            img_3d.to_filename(out_filepath)

            # Free memory
            img_4d.uncache()
            del img_4d, img_3d
            gc.collect()

        except Exception as e:
            print(
                f"\n{pcolors.WarnRed}[error] Failed to process {best_comp_name}. "
                f"Error: {e}{pcolors.EndC}"
            )

    print(
        f"{pcolors.OkGreen}[success] Finished extraction for Target {target_index}.{pcolors.EndC}\n"
    )

print(f"{pcolors.OkGreen}=== All Tasks Completed ==={pcolors.EndC}")
# %%
