import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Patch, Rectangle

# Output directory for figures
FIGURES_DIR = "./figures"
os.makedirs(FIGURES_DIR, exist_ok=True)

# Base colors for the plots
BASE_COLOR_YELLOW = "#F5D547"
BASE_COLOR_GREEN = "#7CB342"
BASE_COLOR_BLUE = "#5C9BD5"
BASE_COLOR_ORANGE = "#ED7D31"
BASE_COLOR_PURPLE = "#9E7CC3"
BASE_COLOR_TEAL = "#26A69A"

# Manuscript figure style
FIGSIZE = (6, 6)
TITLE_SIZE = 20
LABEL_SIZE = 24
TICK_SIZE = 20
LEGEND_SIZE = 22
BAR_WIDTH = 0.08
LINE_WIDTH = 1.5
BAR_EDGE_WIDTH = 1.0
SPINE_WIDTH = 1.2
DPI = 300

plt.rcParams.update(
    {
        "font.family": "serif",
        "mathtext.fontset": "dejavuserif",
    }
)


def get_alpha_from_weight(weight, min_alpha=0.3, max_alpha=1.0):
    if weight == 0:
        return min_alpha
    return min_alpha + (max_alpha - min_alpha) * weight


def _apply_manuscript_style(ax):
    """Apply consistent manuscript styling to an axes."""
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xticks(np.arange(0, 1.1, 0.2))
    ax.set_yticks(np.arange(0, 1.1, 0.2))
    ax.tick_params(axis="both", labelsize=TICK_SIZE, width=SPINE_WIDTH, length=5)
    for spine in ax.spines.values():
        spine.set_linewidth(SPINE_WIDTH)


def _add_legend(ax):
    """Add manuscript-styled legend."""
    legend_elements = [
        Patch(facecolor="none", edgecolor="black", hatch="...", label="Underconf."),
        Patch(facecolor="none", edgecolor="black", hatch="///", label="Overconf."),
    ]
    ax.legend(
        handles=legend_elements,
        loc="upper left",
        fontsize=LEGEND_SIZE,
        framealpha=0.9,
        edgecolor="gray",
    )


def histogram_plotter_single(model, TP, Total, confidence_bins, output_dir=None):
    accuracy = np.array(torch.div(TP, Total).nan_to_num())
    confidences_bins = np.array(confidence_bins)
    underconfidence = np.maximum(0, accuracy - confidences_bins)
    overconfidence = np.maximum(0, confidences_bins - accuracy)

    total_samples = Total.sum()
    if total_samples > 0:
        weights = np.array(Total / total_samples)
    else:
        weights = np.zeros(10)

    max_weight = weights.max() if weights.max() > 0 else 1
    normalized_weights = weights / max_weight

    x_positions = np.linspace(0.05, 0.95, 10)

    fig, ax = plt.subplots(figsize=FIGSIZE)

    for i, (conf, acc) in enumerate(zip(x_positions, accuracy)):
        alpha = get_alpha_from_weight(
            normalized_weights[i], min_alpha=0.35, max_alpha=1.0
        )

        ax.bar(
            conf,
            acc,
            width=BAR_WIDTH,
            color=BASE_COLOR_YELLOW,
            edgecolor="black",
            linewidth=BAR_EDGE_WIDTH,
            alpha=alpha,
            zorder=2,
        )

        if underconfidence[i] > 0.001:
            ax.add_patch(
                Rectangle(
                    (conf - BAR_WIDTH / 2, confidences_bins[i]),
                    BAR_WIDTH,
                    underconfidence[i],
                    hatch="...",
                    facecolor=BASE_COLOR_YELLOW,
                    edgecolor="black",
                    linewidth=BAR_EDGE_WIDTH,
                    alpha=alpha * 0.7,
                    zorder=3,
                )
            )
        elif overconfidence[i] > 0.001:
            ax.add_patch(
                Rectangle(
                    (conf - BAR_WIDTH / 2, acc),
                    BAR_WIDTH,
                    overconfidence[i],
                    hatch="///",
                    facecolor="white",
                    edgecolor="black",
                    linewidth=BAR_EDGE_WIDTH,
                    alpha=0.7,
                    zorder=3,
                )
            )

    ax.plot([0, 1], [0, 1], "k--", linewidth=LINE_WIDTH, zorder=1)

    ax.set_title("Confidence Calibration Curve", fontsize=TITLE_SIZE, pad=12)
    ax.set_xlabel("Confidence", fontsize=LABEL_SIZE, labelpad=8)
    ax.set_ylabel("Accuracy", fontsize=LABEL_SIZE, labelpad=8)

    _apply_manuscript_style(ax)
    _add_legend(ax)

    plt.tight_layout()

    save_dir = output_dir if output_dir else FIGURES_DIR
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(
        f"{save_dir}/{model}_ece_plot.svg", format="svg", bbox_inches="tight", dpi=DPI
    )
    plt.savefig(
        f"{save_dir}/{model}_ece_plot.png", format="png", bbox_inches="tight", dpi=DPI
    )
    plt.savefig(f"{save_dir}/{model}_ece_plot.pdf", format="pdf", bbox_inches="tight")
    plt.close()

    return fig, ax


def histogram_plotter_cw(model, TP, Total, confidence_bins, output_dir=None):
    accuracy = {"A": [], "B": [], "C": [], "D": [], "Total": {}}
    confidences_bins_dict = {"A": [], "B": [], "C": [], "D": [], "Total": {}}
    underconfidence_bins = {"A": 0, "B": 0, "C": 0, "D": 0, "Total": 0}
    overconfidence_bins = {"A": 0, "B": 0, "C": 0, "D": 0, "Total": 0}
    weight_options = {"A": [], "B": [], "C": [], "D": [], "Total": []}

    TP2 = TP.sum(0)
    Total2 = Total.sum(0)
    confidence_bins2 = (Total * confidence_bins.nan_to_num()).sum(0) / Total2.clamp(
        min=1e-10
    )

    class_colors = {
        "A": BASE_COLOR_GREEN,
        "B": BASE_COLOR_BLUE,
        "C": BASE_COLOR_ORANGE,
        "D": BASE_COLOR_PURPLE,
        "Total": BASE_COLOR_TEAL,
    }

    for option, name in enumerate(accuracy.keys()):
        if option <= 3:
            accuracy[name] = np.array(torch.div(TP[option], Total[option]).nan_to_num())
            confidences_bins_dict[name] = np.array(confidence_bins[option].nan_to_num())
            underconfidence = np.maximum(
                0, accuracy[name] - confidences_bins_dict[name]
            )
            overconfidence = np.maximum(0, confidences_bins_dict[name] - accuracy[name])
            underconfidence_bins[name] = underconfidence
            overconfidence_bins[name] = overconfidence
            total_for_class = Total[option].sum()
            weight_options[name] = (
                np.array(Total[option] / total_for_class)
                if total_for_class > 0
                else np.zeros(10)
            )
        else:
            accuracy[name] = np.array((TP2 / Total2.clamp(min=1e-10)).nan_to_num())
            confidences_bins_dict[name] = np.array(confidence_bins2.nan_to_num())
            underconfidence = np.maximum(
                0, accuracy[name] - confidences_bins_dict[name]
            )
            overconfidence = np.maximum(0, confidences_bins_dict[name] - accuracy[name])
            underconfidence_bins[name] = underconfidence
            overconfidence_bins[name] = overconfidence
            total_overall = Total2.sum()
            weight_options[name] = (
                np.array(Total2 / total_overall) if total_overall > 0 else np.zeros(10)
            )

    x_positions = np.linspace(0.05, 0.95, 10)

    save_dir = output_dir if output_dir else FIGURES_DIR
    os.makedirs(save_dir, exist_ok=True)

    saved_paths = {}

    x_labels = {
        "A": "Prob. of Option A",
        "B": "Prob. of Option B",
        "C": "Prob. of Option C",
        "D": "Prob. of Option D",
        "Total": "Prob. of A, B, C, D",
    }

    for key in ["A", "B", "C", "D", "Total"]:
        acc_values = accuracy[key]

        fig, ax = plt.subplots(figsize=FIGSIZE)

        weights = weight_options[key]
        max_weight = weights.max() if weights.max() > 0 else 1
        normalized_weights = weights / max_weight

        for i, (conf, acc) in enumerate(zip(x_positions, acc_values)):
            alpha = get_alpha_from_weight(
                normalized_weights[i], min_alpha=0.35, max_alpha=1.0
            )

            ax.bar(
                conf,
                acc,
                width=BAR_WIDTH,
                color=class_colors[key],
                edgecolor="black",
                linewidth=BAR_EDGE_WIDTH,
                alpha=alpha,
                zorder=2,
            )

            if underconfidence_bins[key][i] > 0.001:
                ax.add_patch(
                    Rectangle(
                        (conf - BAR_WIDTH / 2, confidences_bins_dict[key][i]),
                        BAR_WIDTH,
                        underconfidence_bins[key][i],
                        hatch="...",
                        facecolor=class_colors[key],
                        edgecolor="black",
                        linewidth=BAR_EDGE_WIDTH,
                        alpha=alpha * 0.7,
                        zorder=3,
                    )
                )
            elif overconfidence_bins[key][i] > 0.001:
                ax.add_patch(
                    Rectangle(
                        (conf - BAR_WIDTH / 2, acc),
                        BAR_WIDTH,
                        overconfidence_bins[key][i],
                        hatch="///",
                        facecolor="white",
                        edgecolor="black",
                        linewidth=BAR_EDGE_WIDTH,
                        alpha=0.7,
                        zorder=3,
                    )
                )

        ax.plot([0, 1], [0, 1], "k--", linewidth=LINE_WIDTH, zorder=1)

        title = f"Class {key}" if key != "Total" else "Total"
        ax.set_title(f"Classwise Calibration - {title}", fontsize=TITLE_SIZE, pad=12)
        ax.set_xlabel(x_labels[key], fontsize=LABEL_SIZE, labelpad=8)
        ax.set_ylabel("Accuracy", fontsize=LABEL_SIZE, labelpad=8)

        _apply_manuscript_style(ax)
        _add_legend(ax)

        plt.tight_layout()

        class_suffix = key.lower() if key != "Total" else "total"
        plt.savefig(
            f"{save_dir}/{model}_cwece_{class_suffix}.svg",
            format="svg",
            bbox_inches="tight",
            dpi=DPI,
        )
        plt.savefig(
            f"{save_dir}/{model}_cwece_{class_suffix}.png",
            format="png",
            bbox_inches="tight",
            dpi=DPI,
        )
        plt.savefig(
            f"{save_dir}/{model}_cwece_{class_suffix}.pdf",
            format="pdf",
            bbox_inches="tight",
        )
        plt.close()

        saved_paths[key] = f"{save_dir}/{model}_cwece_{class_suffix}.png"

    return saved_paths
