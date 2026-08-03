#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Dictionary Learning Parameter Optimization & Visualization.
Analyzes the evaluation results to find optimal (n_components, alpha) using
the Kneedle elbow method, and generates a 3-panel summary figure.
"""

from pathlib import Path

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib import gridspec
from matplotlib.ticker import MaxNLocator, FormatStrFormatter

# ==============================================================================
# 1. Configuration
# ==============================================================================

# Path to the combined evaluation results Excel file
EVAL_EXCEL_PATH = Path(
    "../DATA_DictLearn_model_fitted_Cerebellum_statMap_epoch50_batch20_seed42/"
    "evaluation/eval_overall_combined.xlsx"
)

# --- Visualization Layout ---
FIG_SIZE = (9, 3)
WSPACE = 0.8
WIDTH_RATIOS = [1.2, 0.9, 0.9]

# --- Color Palette ---
COLOR_PURPLE_MAIN = "#54278f"
COLOR_BLUE_MAIN = "#2166ac"
COLOR_RED_MAIN = "#ca0020"
COLOR_ORANGE_MAIN = "#e66101"
COLOR_GRAY_MAIN = "#50505000"

COLOR_HEATMAP = COLOR_GRAY_MAIN
COLOR_MARKER = COLOR_ORANGE_MAIN
COLOR_COMPONENT = COLOR_RED_MAIN
COLOR_SPARSITY = COLOR_BLUE_MAIN

# --- Font Settings ---
FONT_FAMILY = ["Arial", "Helvetica", "DejaVu Sans"]
FONT_SIZE_BASE = 10
DPI_SAVING = 300

# ==============================================================================
# 2. System Configuration & Styles
# ==============================================================================

plt.style.use("default")
mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": FONT_FAMILY,
        "font.size": FONT_SIZE_BASE,
        "axes.labelsize": 12,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "figure.dpi": 150,
        "savefig.dpi": DPI_SAVING,
        "axes.linewidth": 1.0,
        "lines.linewidth": 2.0,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.1,
    }
)

# ==============================================================================
# 3. Kneedle Elbow Analyzer
# ==============================================================================


class KneedleElbowAnalyzer:
    """
    Finds elbow (knee) points in parameter space using the kneed library.
    """

    def __init__(self, excel_path):
        self.excel_path = excel_path
        self.df = None
        self.best_params = None

    def load_and_preprocess_data(self):
        """Load data and validate structure."""
        try:
            self.df = pd.read_excel(self.excel_path)
        except Exception as e:
            raise ValueError(f"Failed to load Excel file: {e}")

        required_cols = ["n_comp", "alpha_spars", "score"]
        missing_cols = [col for col in required_cols if col not in self.df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns in Excel: {missing_cols}")

        self.df = self.df.astype({"n_comp": int, "alpha_spars": int, "score": float})
        print(f"[INFO] Data loaded: {len(self.df)} parameter combinations.")
        return self.df

    def analyze_n_comp_dimension(self):
        """Analyze the n_comp dimension for elbow point."""
        try:
            from kneed import KneeLocator
        except ImportError:
            print("[ERROR] 'kneed' library not installed. Run: pip install kneed")
            return None, None

        n_comp_scores = self.df.groupby("n_comp")["score"].mean().reset_index()
        n_comp_scores = n_comp_scores.sort_values("n_comp")

        kneedle_n_comp = KneeLocator(
            n_comp_scores["n_comp"].values,
            n_comp_scores["score"].values,
            curve="concave",
            direction="increasing",
        )

        if kneedle_n_comp.knee is not None:
            best_n_comp = int(kneedle_n_comp.knee)
            print(f"[ANALYSIS] n_comp elbow point found: {best_n_comp}")
        else:
            best_n_comp = int(
                n_comp_scores.loc[n_comp_scores["score"].idxmax(), "n_comp"]
            )
            print(f"[ANALYSIS] No n_comp elbow found, using max score: {best_n_comp}")

        return best_n_comp, kneedle_n_comp

    def analyze_alpha_spars_dimension(self, best_n_comp):
        """Analyze the alpha_spars dimension given a fixed n_comp."""
        from kneed import KneeLocator

        alpha_scores = self.df[self.df["n_comp"] == best_n_comp][
            ["alpha_spars", "score"]
        ]
        alpha_scores = alpha_scores.sort_values("alpha_spars")

        kneedle_alpha = None

        if len(alpha_scores) > 1:
            kneedle_alpha = KneeLocator(
                alpha_scores["alpha_spars"].values,
                alpha_scores["score"].values,
                curve="concave",
                direction="decreasing",
            )
            if kneedle_alpha.knee is not None:
                best_alpha = int(kneedle_alpha.knee)
                print(f"[ANALYSIS] alpha_spars elbow point found: {best_alpha}")
            else:
                best_alpha = int(
                    alpha_scores.loc[alpha_scores["score"].idxmax(), "alpha_spars"]
                )
                print(f"[ANALYSIS] No alpha elbow found, using max score: {best_alpha}")
        else:
            best_alpha = int(alpha_scores["alpha_spars"].iloc[0])
            print(f"[ANALYSIS] Single alpha value available: {best_alpha}")

        return best_alpha, kneedle_alpha

    def perform_elbow_analysis(self):
        """Execute the full analysis pipeline."""
        print("\n=== Kneedle Elbow Analysis Started ===")
        self.load_and_preprocess_data()

        best_n_comp, kneedle_n_comp = self.analyze_n_comp_dimension()
        if best_n_comp is None:
            return None

        best_alpha, kneedle_alpha = self.analyze_alpha_spars_dimension(best_n_comp)

        try:
            best_score = self.df[
                (self.df["n_comp"] == best_n_comp)
                & (self.df["alpha_spars"] == best_alpha)
            ]["score"].values[0]
        except IndexError:
            best_score = 0.0
            print("[WARN] Exact parameter combination not found in raw data.")

        self.best_params = {
            "n_comp": best_n_comp,
            "alpha_spars": best_alpha,
            "score": best_score,
        }

        self.kneedle_objects = {
            "n_comp": kneedle_n_comp,
            "alpha_spars": kneedle_alpha,
        }

        print(
            f"[RESULT] Recommendation: n_comp={best_n_comp}, "
            f"alpha={best_alpha}, score={best_score:.4f}"
        )
        print("=== Analysis Completed ===\n")
        return self.best_params


# ==============================================================================
# 4. Visualization
# ==============================================================================


class InteractiveParameterVisualizer:
    """
    Manages the plotting of parameter optimization results.
    """

    def __init__(self, excel_path, kneedle_results=None):
        self.excel_path = excel_path
        self.df = None
        self.kneedle_results = kneedle_results
        self.final_params = None
        self.fig = None
        self.axes = None

    def load_data(self):
        self.df = pd.read_excel(self.excel_path)
        self.df = self.df.astype({"n_comp": int, "alpha_spars": int, "score": float})
        return self.df

    def create_visualizations(self, mark_final_selection=None):
        """Generate the 3-panel plot."""
        if self.df is None:
            self.load_data()

        self.fig = plt.figure(figsize=FIG_SIZE)
        gs = gridspec.GridSpec(1, 3, width_ratios=WIDTH_RATIOS, wspace=WSPACE)

        self.axes = [
            plt.subplot(gs[0]),  # Heatmap
            plt.subplot(gs[1]),  # n_comp line plot
            plt.subplot(gs[2]),  # alpha line plot
        ]

        self._plot_heatmap(self.axes[0], mark_final_selection)
        self._plot_n_comp_analysis(self.axes[1], mark_final_selection)
        self._plot_alpha_analysis(self.axes[2], mark_final_selection)

        self._remove_all_legends()
        return self.fig, self.axes

    def _remove_all_legends(self):
        for ax in self.axes:
            if ax.get_legend() is not None:
                ax.get_legend().remove()

    def _plot_marker(self, ax, x, y, size=250):
        """Plot the consistent 'Selected' marker (orange star)."""
        ax.scatter(
            x, y,
            s=size,
            marker="*",
            color=COLOR_MARKER,
            edgecolors="white",
            linewidth=1.5,
            zorder=20,
        )

    def _plot_heatmap(self, ax, mark_final_selection=None):
        """Panel 1: Score heatmap."""
        heatmap_data = self.df.pivot(
            index="n_comp", columns="alpha_spars", values="score"
        )

        cmap = sns.light_palette(COLOR_HEATMAP, as_cmap=True)
        im = ax.imshow(heatmap_data, cmap=cmap, aspect="auto", origin="lower")

        if mark_final_selection:
            user_n = mark_final_selection["n_comp"]
            user_a = mark_final_selection["alpha_spars"]
            if user_n in heatmap_data.index and user_a in heatmap_data.columns:
                user_n_idx = list(heatmap_data.index).index(user_n)
                user_a_idx = list(heatmap_data.columns).index(user_a)
                self._plot_marker(ax, user_a_idx, user_n_idx, size=200)

        ax.set_xlabel("Sparsity")
        ax.set_ylabel("Number of Components")
        ax.set_title("Model Score Landscape")

        cols = list(heatmap_data.columns)
        rows = list(heatmap_data.index)
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels(cols)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels(rows)

        if len(cols) > 8:
            ax.xaxis.set_major_locator(plt.MaxNLocator(8))
        if len(rows) > 8:
            ax.yaxis.set_major_locator(plt.MaxNLocator(8))

        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, format="%.2f")
        cbar.set_label("Model Score", rotation=270, labelpad=15)
        cbar.outline.set_visible(False)

    def _plot_n_comp_analysis(self, ax, mark_final_selection=None):
        """Panel 2: n_comp dimension analysis."""
        n_comp_stats = (
            self.df.groupby("n_comp")["score"].agg(["mean", "std"]).reset_index()
        )

        ax.plot(
            n_comp_stats["n_comp"],
            n_comp_stats["mean"],
            color=COLOR_COMPONENT,
            marker="o",
            markersize=5,
            markeredgecolor="white",
            markeredgewidth=1,
        )

        ax.fill_between(
            n_comp_stats["n_comp"],
            n_comp_stats["mean"] - n_comp_stats["std"],
            n_comp_stats["mean"] + n_comp_stats["std"],
            color=COLOR_COMPONENT,
            alpha=0.15,
            edgecolor=None,
        )

        if mark_final_selection:
            user_n = mark_final_selection["n_comp"]
            ax.axvline(
                x=user_n,
                color=COLOR_HEATMAP,
                linestyle="--",
                alpha=0.6,
                linewidth=1,
            )
            user_mean = n_comp_stats[n_comp_stats["n_comp"] == user_n]["mean"]
            if len(user_mean) > 0:
                self._plot_marker(ax, user_n, user_mean.values[0], size=200)

        ax.set_xlabel("Number of Components")
        ax.set_ylabel("Model Score")
        ax.set_title("Component Analysis")

        ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        sns.despine(ax=ax)

    def _plot_alpha_analysis(self, ax, mark_final_selection=None):
        """Panel 3: alpha dimension analysis."""
        current_n_comp = None
        if mark_final_selection:
            current_n_comp = mark_final_selection["n_comp"]
        elif self.kneedle_results:
            current_n_comp = self.kneedle_results["n_comp"]

        if current_n_comp is not None:
            alpha_data = self.df[self.df["n_comp"] == current_n_comp][
                ["alpha_spars", "score"]
            ].sort_values("alpha_spars")

            ax.plot(
                alpha_data["alpha_spars"],
                alpha_data["score"],
                color=COLOR_SPARSITY,
                marker="o",
                markersize=5,
                markeredgecolor="white",
                markeredgewidth=1,
            )

            if mark_final_selection:
                user_alpha = mark_final_selection["alpha_spars"]
                ax.axvline(
                    x=user_alpha,
                    color=COLOR_HEATMAP,
                    linestyle="--",
                    alpha=0.6,
                    linewidth=1,
                )
                user_score = alpha_data[alpha_data["alpha_spars"] == user_alpha][
                    "score"
                ]
                if len(user_score) > 0:
                    self._plot_marker(ax, user_alpha, user_score.values[0], size=200)

            ax.set_xlabel("Sparsity")
            ax.set_ylabel("Model Score")
            ax.set_title("Sparsity Analysis")

            ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
            sns.despine(ax=ax)
        else:
            ax.text(0.5, 0.5, "Select n_comp to view", ha="center", va="center")
            ax.set_axis_off()

    def accept_kneedle_recommendation(self):
        """Accept the Kneedle-recommended parameters automatically."""
        if self.kneedle_results is None:
            raise ValueError("No Kneedle results available. Run analysis first.")

        self.final_params = self.kneedle_results.copy()
        print(
            f"[CONFIRMED] Using Kneedle recommendation: "
            f"n={self.final_params['n_comp']}, "
            f"a={self.final_params['alpha_spars']}, "
            f"score={self.final_params['score']:.4f}"
        )
        return self.final_params

    def save_final_plot(self, output_path):
        """Save the final figure."""
        if self.fig:
            plt.close(self.fig)

        self.create_visualizations(mark_final_selection=self.final_params)
        try:
            self.fig.savefig(
                output_path, dpi=DPI_SAVING, bbox_inches="tight", facecolor="white"
            )
            print(f"\n[SUCCESS] Figure saved to: {output_path}")
        except Exception as e:
            print(f"[ERROR] Failed to save figure: {e}")

    def run_visualization(self):
        """Main execution flow."""
        print("Initializing visualization...")
        self.load_data()
        self.create_visualizations()
        plt.show(block=False)
        return self.accept_kneedle_recommendation()


# ==============================================================================
# 5. Main Entry Point
# ==============================================================================


def main():
    print("--- Dictionary Learning Optimization Tool ---")

    if not EVAL_EXCEL_PATH.exists():
        print(f"[ERROR] File not found: {EVAL_EXCEL_PATH}")
        return

    try:
        analyzer = KneedleElbowAnalyzer(EVAL_EXCEL_PATH)
        kneedle_results = analyzer.perform_elbow_analysis()

        visualizer = InteractiveParameterVisualizer(EVAL_EXCEL_PATH, kneedle_results)
        final_params = visualizer.run_visualization()

        if final_params:
            output_filename = EVAL_EXCEL_PATH.stem + "_optimal_params_plot.png"
            output_path = EVAL_EXCEL_PATH.parent / output_filename
            visualizer.save_final_plot(output_path)
            print("-" * 50)
            print("Done.")

    except Exception as e:
        print(f"\n[CRITICAL ERROR] {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
