# Official tutorial: https://github.com/xaviergp/littlebrain/blob/master/LittleBrain_v3_Manual.pdf
# Custom code for LittleBrain gradient-based cerebellar flatmap visualization

# ------------------------------------------------------------------

import warnings

warnings.filterwarnings("ignore")
import subprocess, matplotlib, seaborn as sns, matplotlib.pyplot as plt, pandas as pd
import matplotlib.cm as cm, nibabel as nib, numpy as np, ipywidgets as widgets, glob, os
from IPython.display import display, clear_output
from ipywidgets import Layout
from matplotlib.colors import LinearSegmentedColormap

# --- 1. Initialize paths and cleanup ---
uploadedfileslist = glob.glob("/src/LittleBrain/LOAD_NIFTI_FILE_HERE/*.nii*")
oldfileslist = glob.glob("/src/LittleBrain/OUTPUT_FILES/image*")
for x in oldfileslist:
    try:
        os.remove(x)
    except:
        pass

for x in uploadedfileslist:
    print(x[38:200])

print(
    "\nThe list above shows the nifti files you have uploaded.\n"
    'Copy name of nifti file you want to map (including the ".nii" or ".nii.gz") '
    "and paste it in the box below:"
)

# --- 2. UI widgets and color definitions ---
text = widgets.Text(description="File Name:")
display(text)

print(
    "Write a threshold number in the box below if you want to threshold your file; "
    "if no threshold leave blank:"
)
thr = widgets.Text(description="Threshold:")
display(thr)

drop_type = widgets.Dropdown(
    options=[
        ("Non-Binary Map", "non-binary"),
        ("Binary Map", "binary"),
        ("Network-Colored Map", "network-colored"),
    ],
    value="non-binary",
    description="Map Type:",
)
display(drop_type)

drop_color = widgets.Dropdown(
    options=[
        ("Nature Red", "Nature_Red"),
        ("Nature Blue", "Nature_Blue"),
        ("Nature Orange", "Nature_Orange"),
    ],
    value="Nature_Red",
    description="Color Scale:",
)
display(drop_color)

layout = Layout(width="auto")
button1 = widgets.Button(description="Generate map", layout=layout)
display(button1)


def get_nature_cmap(scheme_name):
    """Nature-inspired colormap replicating MATLAB Nature journal palette."""
    colors_dict = {
        "Nature_Red": {"start": [253, 234, 235], "end": [139, 0, 22]},
        "Nature_Blue": {"start": [240, 249, 255], "end": [8, 48, 107]},
        "Nature_Orange": {"start": [255, 245, 235], "end": [127, 39, 4]},
    }
    conf = colors_dict.get(scheme_name, colors_dict["Nature_Red"])
    start_rgb = np.array(conf["start"]) / 255.0
    end_rgb = np.array(conf["end"]) / 255.0
    return LinearSegmentedColormap.from_list(scheme_name, [start_rgb, end_rgb], N=256)


# --- 3. Core processing logic ---
def button_clicked(b):
    try:
        clear_output()
        print(
            "Generating map for: "
            + text.value
            + "\nThreshold selected: "
            + thr.value
            + "\nMap Type: "
            + drop_type.value
            + "\nPlease wait..."
        )

        inputdirectory = "/src/LittleBrain/LOAD_NIFTI_FILE_HERE/"
        outputdirectory = "/src/LittleBrain/OUTPUT_FILES"
        requiredfilesfolder = "/src/LittleBrain/DEFAULT_FILES"
        niftifile = inputdirectory + text.value
        os.chdir(outputdirectory)

        # ---------------------------------------------------------
        # A. FSL and Connectome Workbench pipeline
        # ---------------------------------------------------------
        if drop_type.value in ["binary", "network-colored"]:
            try:
                subprocess.check_output(
                    "fslmaths "
                    + niftifile
                    + " -thr "
                    + thr.value
                    + " -mul 100 -bin image_binarized.nii",
                    shell=True,
                )
            except:
                subprocess.check_output(
                    "fslmaths " + niftifile + " -mul 100 -bin image_binarized.nii",
                    shell=True,
                )
            subprocess.check_output("gzip -d image_binarized.nii.gz", shell=True)
            subprocess.check_output(
                "flirt -in image_binarized.nii -ref image_binarized.nii "
                "-out image_binarized_2mm.nii -applyisoxfm 2 -noresampblur",
                shell=True,
            )
            subprocess.check_output("gzip -d image_binarized_2mm.nii.gz", shell=True)
            subprocess.check_output(
                "fslroi image_binarized_2mm.nii "
                "image_binarized_2mm_resized.nii 0 91 0 109 0 91",
                shell=True,
            )
            subprocess.check_output(
                "gzip -d image_binarized_2mm_resized.nii.gz", shell=True
            )
            subprocess.check_output(
                "mri_mask image_binarized_2mm_resized.nii "
                + requiredfilesfolder
                + "/cerebellum_bilateral.nii "
                "image_binarized_2mm_resized_cerebellummasked.nii",
                shell=True,
            )
            subprocess.check_output(
                "flirt -2D -interp nearestneighbour "
                "-in image_binarized_2mm_resized_cerebellummasked.nii "
                "-ref "
                + requiredfilesfolder
                + "/cerebellum_bilateral_everything0_forFLIRT.nii "
                "-out image_binarized_2mm_resized_cerebellummasked_postsecondFLIRT.nii "
                "-usesqform -minsampling 9999",
                shell=True,
            )
            subprocess.check_output(
                "gzip -d image_binarized_2mm_resized_cerebellummasked_postsecondFLIRT.nii.gz",
                shell=True,
            )
            subprocess.check_output(
                "wb_command -cifti-create-dense-from-template "
                + requiredfilesfolder
                + "/result_fromcerebellumtocerebellum.dscalar.nii "
                "image.dscalar.nii -volume-all "
                "image_binarized_2mm_resized_cerebellummasked_postsecondFLIRT.nii",
                shell=True,
            )

            data_file = "image.dscalar.nii"

        else:  # non-binary
            try:
                subprocess.check_output(
                    "fslmaths "
                    + niftifile
                    + " -thr "
                    + thr.value
                    + " -mul 100 image_notbinarized.nii",
                    shell=True,
                )
            except:
                subprocess.check_output(
                    "fslmaths " + niftifile + " -mul 100 image_notbinarized.nii",
                    shell=True,
                )
            subprocess.check_output("gzip -f -d image_notbinarized.nii.gz", shell=True)
            subprocess.check_output(
                "flirt -in image_notbinarized.nii -ref image_notbinarized.nii "
                "-out image_notbinarized_2mm.nii -applyisoxfm 2 -noresampblur",
                shell=True,
            )
            subprocess.check_output(
                "gzip -f -d image_notbinarized_2mm.nii.gz", shell=True
            )
            subprocess.check_output(
                "fslroi image_notbinarized_2mm.nii "
                "image_notbinarized_2mm_resized.nii 0 91 0 109 0 91",
                shell=True,
            )
            subprocess.check_output(
                "gzip -f -d image_notbinarized_2mm_resized.nii.gz", shell=True
            )
            subprocess.check_output(
                "mri_mask image_notbinarized_2mm_resized.nii "
                + requiredfilesfolder
                + "/cerebellum_bilateral.nii "
                "image_notbinarized_2mm_resized_cerebellummasked.nii",
                shell=True,
            )
            subprocess.check_output(
                "flirt -2D -interp nearestneighbour "
                "-in image_notbinarized_2mm_resized_cerebellummasked.nii "
                "-ref "
                + requiredfilesfolder
                + "/cerebellum_bilateral_everything0_forFLIRT.nii "
                "-out image_notbinarized_2mm_resized_cerebellummasked_postsecondFLIRT.nii "
                "-usesqform -minsampling 9999",
                shell=True,
            )
            subprocess.check_output(
                "gzip -f -d image_notbinarized_2mm_resized_cerebellummasked_postsecondFLIRT.nii.gz",
                shell=True,
            )
            subprocess.check_output(
                "wb_command -cifti-create-dense-from-template "
                + requiredfilesfolder
                + "/result_fromcerebellumtocerebellum.dscalar.nii "
                "image_notbinarized.dscalar.nii -volume-all "
                "image_notbinarized_2mm_resized_cerebellummasked_postsecondFLIRT.nii",
                shell=True,
            )

            data_file = "image_notbinarized.dscalar.nii"

        # ---------------------------------------------------------
        # B. Load data using original get_data() approach
        # ---------------------------------------------------------
        CLUSTER1 = nib.load(outputdirectory + "/" + data_file).get_data()
        CLUSTER1 = CLUSTER1[0]

        # Load gradient data
        gradients = nib.load(
            requiredfilesfolder + "/result_fromcerebellumtocerebellum.dscalar.nii"
        ).get_data()
        gradients.shape = (8, 17853)
        gradient1 = gradients[0]
        gradient2 = gradients[1]

        # ---------------------------------------------------------
        # C. Data filtering and plotting
        # ---------------------------------------------------------
        fig, ax = plt.subplots(figsize=(6, 6))

        # Background: light gray dots
        ax.scatter(
            gradient2, gradient1, c="#E0E0E0", s=8, alpha=0.15, edgecolors="none"
        )

        if drop_type.value == "binary":
            CLUSTER1[CLUSTER1 > 0.00000001] = 1
            mask = CLUSTER1 == 1
            cmap_now = get_nature_cmap(drop_color.value)
            ax.scatter(
                gradient2[mask],
                gradient1[mask],
                c=[cmap_now(1.0)],
                s=25,
                edgecolors="none",
            )

        elif drop_type.value == "non-binary":
            CLUSTER1[CLUSTER1 == 0] = np.nan
            valid_mask = ~np.isnan(CLUSTER1) & (CLUSTER1 > 0.00000001)
            cmap_now = get_nature_cmap(drop_color.value)

            sc = ax.scatter(
                gradient2[valid_mask],
                gradient1[valid_mask],
                c=CLUSTER1[valid_mask],
                cmap=cmap_now,
                s=25,
                edgecolors="none",
            )
            cbar = plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
            cbar.outline.set_visible(False)
            cbar.ax.tick_params(labelsize=14)
            cbar.set_label("Intensity", fontsize=16)

        elif drop_type.value == "network-colored":
            CLUSTER1[CLUSTER1 > 0.00000001] = 1
            mask = CLUSTER1 == 1

            # Buckner 7-network parcellation
            BUCKNERatlas = nib.load(
                requiredfilesfolder + "/buckner7networks.dscalar.nii"
            ).get_data()
            BUCKNERatlas = BUCKNERatlas[0]
            BUCKNERatlas[BUCKNERatlas == 0] = 10000
            BUCKNERatlas[BUCKNERatlas < 1.5] = 1000
            BUCKNERatlas[BUCKNERatlas < 2.5] = 2000
            BUCKNERatlas[BUCKNERatlas < 3.5] = 3000
            BUCKNERatlas[BUCKNERatlas < 4.5] = 4000
            BUCKNERatlas[BUCKNERatlas < 5.5] = 5000
            BUCKNERatlas[BUCKNERatlas < 6.5] = 6000
            BUCKNERatlas[BUCKNERatlas < 7.5] = 7000

            net_colors = {
                1000: [0.47, 0.07, 0.53],  # Visual
                2000: [0.27, 0.51, 0.71],  # Somatomotor
                3000: [0.00, 0.46, 0.05],  # Dorsal Attention
                4000: [0.77, 0.23, 0.98],  # Ventral Attention
                5000: [0.86, 0.97, 0.64],  # Limbic
                6000: [0.90, 0.58, 0.13],  # Frontoparietal
                7000: [0.80, 0.24, 0.31],  # Default
            }
            for net_id, color in net_colors.items():
                net_mask = (BUCKNERatlas == net_id) & mask
                if np.any(net_mask):
                    ax.scatter(
                        gradient2[net_mask],
                        gradient1[net_mask],
                        c=[color],
                        s=25,
                        edgecolors="none",
                    )

        # ---------------------------------------------------------
        # D. Academic-style formatting
        # ---------------------------------------------------------
        ax.set_xlabel("Gradient 2", fontsize=16, labelpad=15)
        ax.set_ylabel("Gradient 1", fontsize=16, labelpad=15)
        ax.tick_params(axis="both", labelsize=16, length=6, width=2)

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_linewidth(2)
        ax.spines["bottom"].set_linewidth(2)

        ax.set_xlim(np.min(gradient2) - 0.5, np.max(gradient2) + 0.5)
        ax.set_ylim(np.min(gradient1) - 0.5, np.max(gradient1) + 0.5)

        plt.tight_layout()
        plt.savefig(
            os.path.abspath(outputdirectory + "/MAP_Academic.png"),
            format="png",
            dpi=600,
            transparent=False,
        )
        plt.show()

        print("Map generated successfully! Saved as MAP_Academic.png in OUTPUT_FILES.")

    except Exception as e:
        print("An error occurred: " + str(e))
        print(
            'Please check your inputs, and click "Run" at the top of this page to start again.'
        )


button1.on_click(button_clicked)
