# %%
import os
import re
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

from viz import pcolors

# --------------------------------------------------
# Ensure working directory is project root
if Path.cwd().parent.name == "code_py":
    os.chdir(Path.cwd().parent)


# ====================================================================
# Configuration
# ====================================================================

# Directory containing the DictLearn plot PNG files to combine
PNG_SOURCE_DIR = Path(
    "../DATA_DictLearn_model_fitted_Cerebellum_statMap_epoch50_batch20_seed42/"
    "plot_roi/"
)

# Whether to overlay component/alpha text labels on each image
IF_TEXT_IDX = True


# ====================================================================
# Helper functions
# ====================================================================

def get_comp_alpha(file_path):
    """
    Extract 'comp' and 'alpha' values from the filename.
    Returns: (comp_val, alpha_val)
    """
    filename = Path(file_path).name.lower()

    comp_matches = re.findall(r"comp_?(\d+)", filename)
    comp_val = int(comp_matches[0]) if comp_matches else 0

    alpha_matches = re.findall(r"spars_?([0-9\.]+)", filename)
    alpha_val = int(alpha_matches[0]) if alpha_matches else 0

    return comp_val, alpha_val


def crop_and_combine_matrix(png_files, if_text_idx=False):
    """
    Read PNG list, parse comp/alpha from filenames, crop target area,
    and combine them into a strict comp/alpha matrix grid.
    """
    if not png_files:
        print(f"{pcolors.WarnRed}[error] No files to process.{pcolors.EndC}")
        return

    print(
        f"{pcolors.OkBlue}[info]{pcolors.EndC} Parsing parameters from filenames..."
    )

    # 1. Map files to their (alpha, comp) coordinates
    file_dict = {}
    unique_comps = set()
    unique_alphas = set()

    for f in png_files:
        comp, alpha = get_comp_alpha(f)
        file_dict[(alpha, comp)] = f
        unique_comps.add(comp)
        unique_alphas.add(alpha)

    # 2. Sort unique values to define the matrix axes
    # Rows = alpha (sorted), Columns = comp (sorted)
    sorted_alphas = sorted(list(unique_alphas))
    sorted_comps = sorted(list(unique_comps))

    num_rows = len(sorted_alphas)
    num_cols = len(sorted_comps)

    print(
        f"{pcolors.OkBlue}[info]{pcolors.EndC} Matrix Layout: "
        f"{num_rows} rows (alpha) x {num_cols} cols (comp)"
    )
    print(f"  Alphas (Rows): {sorted_alphas}")
    print(f"  Comps (Cols): {sorted_comps}")

    # 3. Determine crop size from first image
    with Image.open(png_files[0]) as sample_img:
        w, h = sample_img.size
        left, upper = int(w * 0.15), int(h * 0.15)
        right, lower = int(w * 0.8), int(h * 0.8)
        crop_w = right - left
        crop_h = lower - upper

    # 4. Create the canvas
    canvas_width = crop_w * num_cols
    canvas_height = crop_h * num_rows
    combined_image = Image.new(
        "RGBA", (canvas_width, canvas_height), (255, 255, 255, 0)
    )

    # 5. Process and paste images into the grid
    print(
        f"{pcolors.OkBlue}[info]{pcolors.EndC} Cropping and arranging images into grid..."
    )

    for row_idx, alpha_val in enumerate(tqdm(sorted_alphas, desc="Rows (Alpha)")):
        for col_idx, comp_val in enumerate(sorted_comps):

            if (alpha_val, comp_val) not in file_dict:
                continue  # leave blank if no file for this combination

            file_path = file_dict[(alpha_val, comp_val)]

            try:
                with Image.open(file_path) as img:
                    cropped_img = img.crop((left, upper, right, lower))

                    # Optional text overlay
                    if if_text_idx:
                        draw = ImageDraw.Draw(cropped_img)
                        font_size = max(10, int(crop_h * 0.1))
                        try:
                            font = ImageFont.truetype("arial.ttf", font_size)
                        except IOError:
                            font = ImageFont.load_default()

                        label_text = f"C={comp_val}\nS={alpha_val}"
                        text_x, text_y = int(crop_w * 0.02), int(crop_h * 0.02)
                        draw.text(
                            (text_x, text_y), label_text, fill=(0, 0, 0), font=font
                        )

                    # Paste into combined grid
                    x_offset = col_idx * crop_w
                    y_offset = row_idx * crop_h
                    combined_image.paste(cropped_img, (x_offset, y_offset))

            except Exception as e:
                print(
                    f"{pcolors.WarnRed}[error] Failed to process "
                    f"{Path(file_path).name}: {e}{pcolors.EndC}"
                )

    # 6. Save final output
    save_dir = Path(png_files[0]).parent
    output_name = f"matrix_combined_rows{num_rows}_cols{num_cols}.png"
    output_path = save_dir / output_name

    combined_image.save(output_path, dpi=(300, 300))
    print(f"\n{pcolors.OkGreen}=== Matrix Plotting Successful ==={pcolors.EndC}")
    print(f"Saved to: {output_path}")


# ====================================================================
# Main
# ====================================================================

if __name__ == "__main__":
    if not PNG_SOURCE_DIR.exists():
        print(
            f"{pcolors.WarnRed}[error] PNG source directory not found: "
            f"{PNG_SOURCE_DIR}{pcolors.EndC}"
        )
        exit()

    png_file_list = list(PNG_SOURCE_DIR.glob("*.png"))
    if not png_file_list:
        print(
            f"{pcolors.WarnRed}[warning] No PNG files found in "
            f"{PNG_SOURCE_DIR}. Exiting.{pcolors.EndC}"
        )
        exit()

    print(
        f"{pcolors.OkBlue}[info]{pcolors.EndC} Found {len(png_file_list)} PNG files."
    )

    crop_and_combine_matrix(png_file_list, if_text_idx=IF_TEXT_IDX)
# %%
