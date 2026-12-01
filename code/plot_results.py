from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).parent
plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "figure.dpi": 150,
    "savefig.dpi": 600,
    "axes.spines.top": False,
    "axes.spines.right": False,
})
models = ["SVM_RBF", "Random_Forest", "XGBoost"]
model_labels = ["RBF SVM", "Random Forest", "XGBoost"]
colors = ["#326A9C", "#D17A28", "#3A8462"]

results = pd.read_csv(ROOT / "tuned_grouped_results.csv")
nested = results[results.evaluation.str.startswith("nested same-load")].copy()
nested["load"] = nested.evaluation.str.extract(r"nested same-load (unloaded|loaded)")[0]
transfers = results[results.evaluation.str.startswith("tuned cross-load")].copy()

fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), constrained_layout=True)
bar_width = 0.22
load_names = ["unloaded", "loaded"]
positions = np.arange(len(load_names))
for j, (model, label, color) in enumerate(zip(models, model_labels, colors)):
    means, deviations = [], []
    for load in load_names:
        vals = nested[(nested.load == load) & (nested.model == model)].accuracy.to_numpy()
        means.append(vals.mean())
        deviations.append(vals.std(ddof=1))
    x = positions + (j - 1) * bar_width
    axes[0].bar(x, means, bar_width, color=color, label=label,
                yerr=deviations, capsize=3, edgecolor="white", linewidth=0.5)
    for xx, value, spread in zip(x, means, deviations):
        axes[0].text(xx, min(value + spread + 0.015, 0.885), f"{value:.2f}",
                     ha="center", va="bottom", fontsize=8)
axes[0].set_xticks(positions, ["Unloaded", "Loaded"])
axes[0].set_ylim(0, 0.9)
axes[0].yaxis.set_major_formatter(PercentFormatter(1))
axes[0].set_ylabel("Accuracy")
axes[0].set_title("A  Same-load nested profile validation", loc="left", fontweight="bold")
axes[0].axhline(0.125, color="#777777", linestyle=(0, (3, 2)), linewidth=1, label="8-class chance reference")
axes[0].grid(axis="y", color="#D9DEE3", linewidth=0.7)
axes[0].set_axisbelow(True)
axes[1].legend(handles=axes[0].get_legend_handles_labels()[0], labels=axes[0].get_legend_handles_labels()[1], frameon=False, loc="upper right")

directions = ["unloaded to loaded", "loaded to unloaded"]
positions2 = np.arange(len(directions))
for j, (model, label, color) in enumerate(zip(models, model_labels, colors)):
    vals = [float(transfers.loc[(transfers.evaluation == f"tuned cross-load {direction}") &
                                (transfers.model == model), "accuracy"].iloc[0])
            for direction in directions]
    x = positions2 + (j - 1) * bar_width
    axes[1].bar(x, vals, bar_width, color=color, edgecolor="white", linewidth=0.5)
    for xx, value in zip(x, vals):
        axes[1].text(xx, value + 0.025, f"{value:.2f}", ha="center", va="bottom", fontsize=8)
axes[1].set_xticks(positions2, ["Unloaded to loaded", "Loaded to unloaded"])
axes[1].set_ylim(0, 0.9)
axes[1].yaxis.set_major_formatter(PercentFormatter(1))
axes[1].set_ylabel("Accuracy")
axes[1].set_title("B  Source-tuned cross-load transfer", loc="left", fontweight="bold")
axes[1].axhline(0.125, color="#777777", linestyle=(0, (3, 2)), linewidth=1)
axes[1].grid(axis="y", color="#D9DEE3", linewidth=0.7)
axes[1].set_axisbelow(True)
fig.suptitle("Recording-level fault classification across load and speed profiles", fontsize=14, fontweight="bold")
fig.text(0.5, -0.015,
         "Panel A bars show pooled out-of-fold accuracy; error bars show SD across eight held-out profiles. "
         "Panel B uses one target-load set (64 recordings per direction); no between-rig estimate is available.",
         ha="center", va="top", fontsize=8.5)
fig.savefig(ROOT / "figure1_profile_and_load_accuracy.png", bbox_inches="tight")
fig.savefig(ROOT / "figure1_profile_and_load_accuracy.pdf", bbox_inches="tight")
plt.close(fig)

cms = pd.read_csv(ROOT / "tuned_grouped_confusion_matrices.csv")
labels = ["H-H", "R-U", "R-M", "S-W", "V-U", "B-R", "K-A", "F-B"]
fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.7), constrained_layout=True)
for ax, direction in zip(axes, directions):
    subset = cms[(cms.evaluation == f"tuned cross-load {direction}") & (cms.model == "XGBoost")]
    matrix = subset.pivot(index="actual", columns="predicted", values="count").reindex(index=labels, columns=labels).fillna(0).to_numpy()
    row_sums = matrix.sum(axis=1, keepdims=True)
    recall_matrix = np.divide(matrix, row_sums, out=np.zeros_like(matrix, dtype=float), where=row_sums != 0)
    im = ax.imshow(recall_matrix, cmap="Blues", vmin=0, vmax=1, aspect="equal")
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(direction.title(), fontweight="bold")
    for i in range(len(labels)):
        for j in range(len(labels)):
            v = recall_matrix[i, j]
            ax.text(j, i, f"{100*v:.1f}%", ha="center", va="center",
                    color="white" if v > 0.55 else "#202020", fontsize=8)
fig.suptitle("XGBoost cross-load confusion by true class", fontsize=14, fontweight="bold")
colorbar = fig.colorbar(im, ax=axes, shrink=0.82, pad=0.025)
colorbar.set_label("Fraction of recordings in true class")
fig.savefig(ROOT / "figure2_xgboost_crossload_confusion.png", bbox_inches="tight")
fig.savefig(ROOT / "figure2_xgboost_crossload_confusion.pdf", bbox_inches="tight")
plt.close(fig)
print("Saved Figures 1 and 2 as 600 dpi PNG and vector PDF files.")
