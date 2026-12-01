"""Create camera-ready IEEE exports for manuscript Figures 1–11.

This script reads the saved project result tables and feature summaries only.
It does not retrain models or modify any source/result CSV. By default, exports
are written to Work/ieee_camera_ready_figures under the project folder. An
optional output directory may be passed as the first command-line argument.

Run from the project Python environment with pandas, NumPy, Matplotlib 3.8+,
and Pillow installed:
    python plot_ieee_figures_1_11.py [output-directory]
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from PIL import Image


PROJECT = Path(__file__).resolve().parents[1]
WORK = PROJECT / "data"
EXPANDED = WORK / "expanded_study_2026"
IMPROVEMENT = WORK / "improvement_round_2026-10-10"
DEFAULT_OUTPUT = WORK / "ieee_figures_camera_ready"

SINGLE_WIDTH = 3.5
WIDE_WIDTH = 7.16
MAX_HEIGHT = 8.5
PAD_INCHES = 0.05

MODELS = ["SVM_RBF", "Random_Forest", "XGBoost"]
MODEL_LABELS = {
    "SVM_RBF": "RBF SVM",
    "Random_Forest": "Random Forest",
    "XGBoost": "XGBoost",
}
MODEL_COLORS = {
    "SVM_RBF": "#111111",
    "Random_Forest": "#555555",
    "XGBoost": "#888888",
}
MODEL_MARKERS = {"SVM_RBF": "o", "Random_Forest": "s", "XGBoost": "^"}
MODEL_HATCHES = {"SVM_RBF": "//", "Random_Forest": "..", "XGBoost": "xx"}
MODEL_FILLS = {"SVM_RBF": "#FFFFFF", "Random_Forest": "#BDBDBD", "XGBoost": "#666666"}
METHOD_STYLES = {"source_only": "--", "CORAL_unlabeled_target": "-"}

FEATURES = [
    "mean", "std", "rms", "variance", "peak_abs", "peak_to_peak",
    "skewness", "kurtosis_excess", "crest_factor", "dominant_frequency_hz",
    "dominant_amplitude", "spectral_centroid_hz", "spectral_energy",
]

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 7,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "figure.titlesize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#222222",
    "axes.linewidth": 0.65,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "lines.linewidth": 1.15,
    "lines.markersize": 4.0,
    "patch.linewidth": 0.65,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.dpi": 150,
    "savefig.dpi": 600,
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Required results file not found: {path}")
    return pd.read_csv(path)


def add_light_grid(ax: plt.Axes) -> None:
    ax.grid(axis="y", color="#D0D0D0", linewidth=0.45)
    ax.set_axisbelow(True)


def model_line_handles() -> list[Line2D]:
    return [
        Line2D(
            [0], [0], color=MODEL_COLORS[m], marker=MODEL_MARKERS[m],
            linewidth=1.15, markersize=4, label=MODEL_LABELS[m],
        )
        for m in MODELS
    ]


def save_figure(fig: plt.Figure, number: int, width: float, output: Path) -> None:
    """Save tight exports while normalizing the cropped media width to print size."""
    output.mkdir(parents=True, exist_ok=True)
    # Tight cropping is required to retain outside legends and labels. Adjust the
    # canvas width iteratively so the cropped PDF/EPS/PNG still has the requested
    # physical width at 100% print scale.
    for _ in range(8):
        fig.canvas.draw()
        bbox = fig.get_tightbbox(fig.canvas.get_renderer())
        current_tight_width = bbox.width + 2 * PAD_INCHES
        current_width, current_height = fig.get_size_inches()
        if current_tight_width <= 0:
            raise ValueError(f"Figure {number}: invalid tight bounding-box width")
        scale = width / current_tight_width
        if abs(scale - 1.0) < 0.00001:
            break
        fig.set_size_inches(current_width * scale, current_height, forward=True)

    fig.canvas.draw()
    final_bbox = fig.get_tightbbox(fig.canvas.get_renderer())
    rendered_height = final_bbox.height + 2 * PAD_INCHES
    if rendered_height > MAX_HEIGHT:
        raise ValueError(
            f"Figure {number} is {rendered_height:.2f} in tall after tight padding; "
            f"maximum is {MAX_HEIGHT:.1f} in"
        )

    stem = output / f"FIG{number}"
    for extension in ("pdf", "eps", "png"):
        fig.savefig(
            stem.with_suffix(f".{extension}"),
            format=extension,
            dpi=600 if extension == "png" else None,
            bbox_inches="tight",
            pad_inches=PAD_INCHES,
            facecolor="white",
        )
    # Matplotlib's PNG pixel rounding can land one pixel below the requested
    # 600-dpi width even when the vector media box is exact. Add/remove only a
    # white edge pixel so the PNG physical width is exactly round(inches*600).
    png_path = stem.with_suffix(".png")
    pixel_width = round(width * 600)
    with Image.open(png_path) as image:
        if abs(image.width - pixel_width) > 1:
            raise ValueError(f"Figure {number}: PNG width {image.width} px is not near {pixel_width} px")
        if image.width != pixel_width:
            normalized = Image.new("RGB", (pixel_width, image.height), "white")
            normalized.paste(image.convert("RGB"), (0, 0))
            normalized.save(png_path, dpi=(600, 600))
    plt.close(fig)
    print(f"FIG{number}: {width:.2f} in wide, {rendered_height:.2f} in high")


def make_figure_1(output: Path) -> None:
    base = read_csv(WORK / "cross_dataset_pilot_scores.csv")
    coral = read_csv(WORK / "cross_dataset_coral_scores.csv")
    fig, axes = plt.subplots(2, 1, figsize=(SINGLE_WIDTH, 4.4), constrained_layout=True)
    directions = [
        ("Ottawa_to_MCC5", "Ottawa train to MCC5 test"),
        ("MCC5_to_Ottawa", "MCC5 train to Ottawa test"),
    ]
    for ax, (direction, title) in zip(axes, directions):
        for model in MODELS:
            raw = base[
                (base.direction == direction)
                & (base.feature_variant == "raw")
                & (base.model == model)
            ].iloc[0]
            adapted = coral[(coral.direction == direction) & (coral.model == model)].iloc[0]
            ax.plot(
                [0, 1], [raw.macro_f1, adapted.macro_f1],
                color=MODEL_COLORS[model], marker=MODEL_MARKERS[model],
                linestyle="-", label=MODEL_LABELS[model],
            )
        ax.axhline(0.25, color="#222222", linestyle=(0, (3, 2)), linewidth=0.8)
        ax.set_xticks([0, 1], ["Source only", "CORAL\n(unlabeled target)"])
        ax.set_ylim(0, 0.42)
        ax.set_title(title, loc="left", pad=3)
        ax.set_ylabel("Macro-F1")
        add_light_grid(ax)
    fig.legend(handles=model_line_handles(), loc="outside upper center", ncol=3, frameon=False)
    save_figure(fig, 1, SINGLE_WIDTH, output)


def make_figure_2(output: Path) -> None:
    data = read_csv(WORK / "shape_frequency_ablation_scores.csv")
    fig, axes = plt.subplots(2, 1, figsize=(SINGLE_WIDTH, 4.9), sharey=True, constrained_layout=True)
    directions = [("Ottawa_to_MCC5", "Ottawa train to MCC5 test"), ("MCC5_to_Ottawa", "MCC5 train to Ottawa test")]
    features = ["full_13_features", "shape_frequency_5_features"]
    xlabels = ["All 13\nfeatures", "Shape/frequency\nfeatures"]
    line_handles = []
    for ax, (direction, title) in zip(axes, directions):
        for model in MODELS:
            for method in ("source_only", "CORAL_unlabeled_target"):
                part = data[(data.direction == direction) & (data.method == method)]
                rows = part[part.feature_set.isin(features)].set_index(["feature_set", "model"])
                values = [rows.loc[(feature, model), "macro_f1"] for feature in features]
                linestyle = "--" if method == "source_only" else "-"
                ax.plot(
                    range(2), values, color=MODEL_COLORS[model],
                    marker=MODEL_MARKERS[model], linestyle=linestyle,
                    linewidth=1.0, markersize=3.7,
                )
        ax.set_xticks(range(2), xlabels)
        ax.set_ylim(0, 0.36)
        ax.set_title(title, loc="left", pad=3)
        ax.set_ylabel("Macro-F1")
        add_light_grid(ax)
    for model in MODELS:
        line_handles.append(Line2D([0], [0], color=MODEL_COLORS[model], marker=MODEL_MARKERS[model], label=MODEL_LABELS[model], linewidth=1.0, markersize=3.7))
    line_handles.extend([
        Line2D([0], [0], color="#222222", linestyle="--", label="Source only", linewidth=1.0),
        Line2D([0], [0], color="#222222", linestyle="-", label="CORAL, unlabeled target", linewidth=1.0),
    ])
    fig.legend(handles=line_handles, loc="outside upper center", ncol=2, frameon=False, fontsize=6.5, columnspacing=0.9, handlelength=1.5)
    save_figure(fig, 2, SINGLE_WIDTH, output)


def make_figure_3(output: Path) -> None:
    data = read_csv(WORK / "target_group_transfer_scores.csv")
    fig, axes = plt.subplots(2, 1, figsize=(SINGLE_WIDTH, 4.9), sharey=True, constrained_layout=True)
    panels = [
        ("Ottawa_to_MCC5", ["speed_circulation", "torque_circulation"], ["Speed\ncirculation", "Torque\ncirculation"], "MCC5 target operating mode"),
        ("MCC5_to_Ottawa", ["loaded", "unloaded"], ["Loaded", "Unloaded"], "Ottawa target load"),
    ]
    handles = []
    for ax, (direction, groups, labels, xlabel) in zip(axes, panels):
        for model in MODELS:
            for method, linestyle in (("source_only", "--"), ("CORAL_unlabeled_target_group", "-")):
                part = data[(data.direction == direction) & (data.model == model) & (data.method == method)].set_index("target_group").loc[groups]
                ax.plot(range(len(groups)), part.macro_f1, color=MODEL_COLORS[model], marker=MODEL_MARKERS[model], linestyle=linestyle, linewidth=1.0, markersize=3.7)
        ax.set_xticks(range(len(groups)), labels)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Macro-F1")
        ax.set_ylim(0, 0.36)
        ax.set_title("Ottawa to MCC5" if direction == "Ottawa_to_MCC5" else "MCC5 to Ottawa", loc="left", pad=3)
        add_light_grid(ax)
    for model in MODELS:
        handles.append(Line2D([0], [0], color=MODEL_COLORS[model], marker=MODEL_MARKERS[model], label=MODEL_LABELS[model], linewidth=1.0, markersize=3.7))
    handles.extend([
        Line2D([0], [0], color="#222222", linestyle="--", label="Source only", linewidth=1.0),
        Line2D([0], [0], color="#222222", linestyle="-", label="CORAL, unlabeled target group", linewidth=1.0),
    ])
    fig.legend(handles=handles, loc="outside upper center", ncol=2, frameon=False, fontsize=6.5, columnspacing=0.9, handlelength=1.5)
    save_figure(fig, 3, SINGLE_WIDTH, output)


def make_figure_4(output: Path) -> None:
    ottawa = read_csv(WORK / "ottawa_shared_recording_features.csv")
    mcc5 = read_csv(WORK / "mcc5_pilot_recording_features.csv")
    ottawa["dataset"] = "Ottawa"
    mcc5["dataset"] = "MCC5-THU"
    data = pd.concat([ottawa, mcc5], ignore_index=True)
    raw_features = data[FEATURES].to_numpy(dtype=float)
    means = raw_features.mean(axis=0)
    scales = raw_features.std(axis=0)
    scales[scales == 0] = 1.0
    standardized = (raw_features - means) / scales
    # Full SVD matches the original PCA configuration for these data sizes.
    # Apply the same deterministic loading-based sign convention as sklearn's
    # full PCA solver so the displayed axes retain their original orientation.
    u, singular_values, loadings = np.linalg.svd(standardized, full_matrices=False)
    signs = np.sign(loadings[:2][np.arange(2), np.abs(loadings[:2]).argmax(axis=1)])
    signs[signs == 0] = 1.0
    coordinates = u[:, :2] * singular_values[:2] * signs

    fig, ax = plt.subplots(figsize=(SINGLE_WIDTH, 3.15), constrained_layout=True)
    markers = {"Ottawa": "o", "MCC5-THU": "s"}
    shades = {"Ottawa": "#222222", "MCC5-THU": "#888888"}
    for dataset in ("Ottawa", "MCC5-THU"):
        mask = data.dataset.eq(dataset).to_numpy()
        ax.scatter(coordinates[mask, 0], coordinates[mask, 1], marker=markers[dataset], s=20, color=shades[dataset], alpha=1.0, label=dataset, edgecolors="white", linewidths=0.35)
    ax.set_xlabel("Principal component 1")
    ax.set_ylabel("Principal component 2")
    ax.legend(loc="best", frameon=False, fontsize=7)
    ax.grid(color="#D0D0D0", linewidth=0.4)
    save_figure(fig, 4, SINGLE_WIDTH, output)


def make_figure_5(output: Path) -> None:
    transfer = read_csv(EXPANDED / "five_class_transfer_scores.csv")
    channel_pairs = transfer[transfer.channel_configuration != "all_three_channels_each_dataset"]
    vmin, vmax = float(transfer.macro_f1.min()), float(transfer.macro_f1.max())
    fig, axes = plt.subplots(1, 4, figsize=(WIDE_WIDTH, 2.65), constrained_layout=True)
    panel_specs = [
        ("Ottawa_to_MCC5", "source_only", "Ottawa → MCC5\nSource only"),
        ("Ottawa_to_MCC5", "CORAL_unlabeled_target", "Ottawa → MCC5\nCORAL"),
        ("MCC5_to_Ottawa", "source_only", "MCC5 → Ottawa\nSource only"),
        ("MCC5_to_Ottawa", "CORAL_unlabeled_target", "MCC5 → Ottawa\nCORAL"),
    ]
    for ax, (direction, method, title) in zip(axes, panel_specs):
        subset = channel_pairs[(channel_pairs.direction == direction) & (channel_pairs.method == method)]
        matrix = np.zeros((3, 3), dtype=float)
        for i, acc in enumerate(("ACC1", "ACC2", "ACC3")):
            for j, axis in enumerate(("X", "Y", "Z")):
                rows = subset[(subset.ottawa_channels == acc) & (subset.mcc5_channels == axis)]
                matrix[i, j] = rows.macro_f1.mean()
        image = ax.imshow(matrix, vmin=vmin, vmax=vmax, cmap="cividis", aspect="auto")
        ax.set_xticks(range(3), ["X", "Y", "Z"])
        ax.set_yticks(range(3), ["ACC1", "ACC2", "ACC3"])
        ax.tick_params(axis="both", labelsize=7)
        ax.set_xlabel("MCC5 vibration axis")
        ax.set_ylabel("Ottawa sensor" if ax in (axes[0], axes[2]) else "")
        ax.set_title(title, fontsize=7.5, pad=4)
        for i in range(3):
            for j in range(3):
                luminance = (matrix[i, j] - vmin) / max(vmax - vmin, 1e-12)
                ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", color="white" if luminance < 0.48 else "black", fontsize=7)
    colorbar = fig.colorbar(image, ax=list(axes), shrink=0.88, pad=0.025)
    colorbar.set_label("Mean macro-F1", fontsize=8)
    colorbar.ax.tick_params(labelsize=7)
    save_figure(fig, 5, WIDE_WIDTH, output)


def make_figure_6(output: Path) -> None:
    within = read_csv(EXPANDED / "five_class_within_grouped_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(WIDE_WIDTH, 3.1), sharey=True, constrained_layout=True)
    datasets = [
        ("Ottawa", ["ACC1", "ACC2", "ACC3", "ACC1+ACC2+ACC3"], ["ACC1", "ACC2", "ACC3", "ACC1+2+3"]),
        ("MCC5", ["X", "Y", "Z", "X+Y+Z"], ["X", "Y", "Z", "XYZ"]),
    ]
    width = 0.22
    for ax, (dataset, order, labels) in zip(axes, datasets):
        subset = within[within.dataset == dataset]
        positions = np.arange(len(order))
        for j, model in enumerate(MODELS):
            values = []
            for channel_set in order:
                rows = subset[(subset.channel_set == channel_set) & (subset.model == model)]
                values.append(float(rows.macro_f1.iloc[0]) if len(rows) else np.nan)
            x = positions + (j - 1) * width
            ax.bar(x, values, width, label=MODEL_LABELS[model], color=MODEL_FILLS[model], edgecolor="#111111", hatch=MODEL_HATCHES[model], linewidth=0.55)
        ax.set_xticks(positions, labels)
        ax.set_ylim(0, 1)
        ax.set_title(f"{dataset} grouped condition holdouts")
        ax.set_ylabel("Macro-F1" if ax is axes[0] else "")
        add_light_grid(ax)
    fig.legend(handles=[Patch(facecolor=MODEL_FILLS[m], edgecolor="#111111", hatch=MODEL_HATCHES[m], label=MODEL_LABELS[m]) for m in MODELS], loc="outside upper center", ncol=3, frameon=False)
    save_figure(fig, 6, WIDE_WIDTH, output)


def make_figure_7(output: Path) -> None:
    severity = read_csv(EXPANDED / "winding_severity_recall.csv")
    subset = severity[severity.method == "source_only"]
    fig, axes = plt.subplots(1, 3, figsize=(WIDE_WIDTH, 2.75), sharey=True, constrained_layout=True)
    channels = ["ACC1", "ACC2", "ACC3"]
    x = np.arange(len(channels))
    width = 0.34
    severities = [("low", "Low severity", "//", "#FFFFFF"), ("high", "High severity", "xx", "#BDBDBD")]
    for ax, model in zip(axes, MODELS):
        for j, (level, label, hatch, face) in enumerate(severities):
            rows = subset[(subset.model == model) & (subset.mcc5_winding_severity == level)].set_index("ottawa_channel")
            values = [float(rows.loc[channel, "winding_recall"]) for channel in channels]
            ax.bar(x + (j - 0.5) * width, values, width, label=label, color=face, edgecolor="#111111", hatch=hatch, linewidth=0.55)
        ax.set_xticks(x, channels)
        ax.set_ylim(0, 1)
        ax.set_title(MODEL_LABELS[model])
        add_light_grid(ax)
    axes[0].set_ylabel("Winding-class recall")
    fig.legend(handles=[Patch(facecolor=face, edgecolor="#111111", hatch=hatch, label=label) for _, label, hatch, face in severities], loc="outside upper center", ncol=2, frameon=False)
    save_figure(fig, 7, WIDE_WIDTH, output)


def make_figure_8(output: Path) -> None:
    within = read_csv(WORK / "within_dataset_holdout_summary.csv")
    external = read_csv(WORK / "cross_dataset_pilot_scores.csv")
    groups = [
        ("Ottawa\nwithin", "Ottawa", "within"),
        ("MCC5\nwithin", "MCC5-THU", "within"),
        ("Ottawa →\nMCC5", "Ottawa_to_MCC5", "external"),
        ("MCC5 →\nOttawa", "MCC5_to_Ottawa", "external"),
    ]
    fig, ax = plt.subplots(figsize=(SINGLE_WIDTH, 3.9), constrained_layout=True)
    width = 0.21
    x = np.arange(len(groups))
    for j, model in enumerate(MODELS):
        values = []
        for _, key, kind in groups:
            if kind == "within":
                row = within[(within.dataset == key) & (within.feature_variant == "raw") & (within.model == model)].iloc[0]
                values.append(float(row.pooled_macro_f1))
            else:
                row = external[(external.direction == key) & (external.feature_variant == "raw") & (external.model == model)].iloc[0]
                values.append(float(row.macro_f1))
        ax.bar(x + (j - 1) * width, values, width, label=MODEL_LABELS[model], color=MODEL_FILLS[model], edgecolor="#111111", hatch=MODEL_HATCHES[model], linewidth=0.55)
    ax.axhline(0.25, color="#111111", linestyle=(0, (3, 2)), linewidth=0.8, label="Four-class chance reference")
    ax.set_xticks(x, [g[0] for g in groups])
    ax.set_ylabel("Pooled macro-F1")
    ax.set_ylim(0, 0.78)
    add_light_grid(ax)
    handles = [Patch(facecolor=MODEL_FILLS[m], edgecolor="#111111", hatch=MODEL_HATCHES[m], label=MODEL_LABELS[m]) for m in MODELS]
    handles.append(Line2D([0], [0], color="#111111", linestyle=(0, (3, 2)), label="Chance reference", linewidth=0.8))
    fig.legend(handles=handles, loc="outside upper center", ncol=2, frameon=False, fontsize=6.5)
    save_figure(fig, 8, SINGLE_WIDTH, output)


def make_figure_9(output: Path) -> None:
    data = read_csv(WORK / "binary_cross_dataset_scores.csv")
    fig, axes = plt.subplots(2, 1, figsize=(SINGLE_WIDTH, 4.7), sharey=True, constrained_layout=True)
    directions = [("Ottawa_to_MCC5", "Ottawa to MCC5"), ("MCC5_to_Ottawa", "MCC5 to Ottawa")]
    methods = [("source_only", "Source only", "//"), ("CORAL_unlabeled_target", "CORAL, unlabeled target", "xx")]
    x = np.arange(len(MODELS))
    width = 0.34
    for ax, (direction, title) in zip(axes, directions):
        part = data[data.direction == direction]
        for j, (method, _, hatch) in enumerate(methods):
            rows = part[part.method == method].set_index("model").loc[MODELS]
            ax.bar(x + (j - 0.5) * width, rows.balanced_accuracy, width, color=[MODEL_FILLS[m] for m in MODELS], edgecolor="#111111", hatch=hatch, linewidth=0.55)
        ax.axhline(0.5, color="#111111", linewidth=0.8, linestyle=(0, (3, 2)))
        ax.set_xticks(x, ["RBF SVM", "Random\nForest", "XGBoost"])
        ax.set_ylim(0, 0.75)
        ax.set_title(title, loc="left", pad=3)
        ax.set_ylabel("Balanced accuracy")
        add_light_grid(ax)
    legend_handles = [Patch(facecolor="#FFFFFF", edgecolor="#111111", hatch=hatch, label=label) for _, label, hatch in methods]
    legend_handles += [Patch(facecolor=MODEL_FILLS[m], edgecolor="#111111", label=MODEL_LABELS[m]) for m in MODELS]
    fig.legend(handles=legend_handles, loc="outside upper center", ncol=3, frameon=False, fontsize=6)
    save_figure(fig, 9, SINGLE_WIDTH, output)


def make_figure_10(output: Path) -> None:
    data = read_csv(IMPROVEMENT / "mcc5_paired_setting_sensor_summary.csv")
    order = ["X", "Y", "Z", "XYZ"]
    labels = ["X", "Y", "Z", "XYZ"]
    fig, ax = plt.subplots(figsize=(WIDE_WIDTH, 3.0), constrained_layout=True)
    positions = np.arange(len(order))
    width = 0.22
    for j, model in enumerate(MODELS):
        rows = data[data.model == model].set_index("sensor_set")
        values = [float(rows.loc[channel, "pooled_macro_f1"]) for channel in order]
        ax.bar(positions + (j - 1) * width, values, width, label=MODEL_LABELS[model], color=MODEL_FILLS[model], edgecolor="#111111", hatch=MODEL_HATCHES[model], linewidth=0.55)
    ax.set_xticks(positions, labels)
    ax.set_xlabel("MCC5 sensor-axis set")
    ax.set_ylabel("Pooled macro-F1")
    ax.set_ylim(0, 1)
    add_light_grid(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=3, frameon=False)
    save_figure(fig, 10, WIDE_WIDTH, output)


def make_figure_11(output: Path) -> None:
    data = read_csv(IMPROVEMENT / "mcc5_multiaxis_seed_stability_summary.csv")
    fig, ax = plt.subplots(figsize=(SINGLE_WIDTH, 3.45), constrained_layout=True)
    series = [
        ("Random_Forest", "X", "#111111", "-", "o", "Random Forest, X"),
        ("Random_Forest", "XYZ", "#111111", "--", "s", "Random Forest, XYZ"),
        ("XGBoost", "X", "#777777", ":", "^", "XGBoost, X"),
        ("XGBoost", "XYZ", "#777777", "-.", "D", "XGBoost, XYZ"),
    ]
    for model, sensor_set, color, linestyle, marker, label in series:
        rows = data[(data.model == model) & (data.sensor_set == sensor_set)].sort_values("seed")
        ax.plot(rows.seed, rows.pooled_macro_f1, color=color, linestyle=linestyle, marker=marker, markersize=3.8, markerfacecolor="white", markeredgewidth=0.8, label=label)
    ax.set_xlabel("Random seed")
    ax.set_ylabel("Pooled macro-F1")
    ax.set_xticks(sorted(data.seed.unique()))
    ax.set_ylim(0, 1)
    add_light_grid(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=2, frameon=False, fontsize=6.5, columnspacing=0.8, handlelength=1.5)
    save_figure(fig, 11, SINGLE_WIDTH, output)


def main() -> None:
    output = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else DEFAULT_OUTPUT
    makers = [
        make_figure_1, make_figure_2, make_figure_3, make_figure_4,
        make_figure_5, make_figure_6, make_figure_7, make_figure_8,
        make_figure_9, make_figure_10, make_figure_11,
    ]
    for maker in makers:
        maker(output)
    print(f"Saved 33 camera-ready files (PDF, EPS, 600 dpi PNG) in {output}")


if __name__ == "__main__":
    main()
