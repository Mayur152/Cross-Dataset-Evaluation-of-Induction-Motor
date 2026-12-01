"""Create a concise report and figure from already-saved pilot evaluation tables."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "data"
SCORES = pd.read_csv(WORK / "cross_dataset_pilot_scores.csv")
PRED = pd.read_csv(WORK / "cross_dataset_pilot_predictions.csv")
CLASSWISE = pd.read_csv(WORK / "cross_dataset_pilot_classwise.csv")
REPORT = WORK / "cross_dataset_pilot_report.md"
FIG = WORK / "cross_dataset_pilot_macro_f1.png"
if REPORT.exists() or FIG.exists():
    raise FileExistsError("Refusing to overwrite an existing cross-dataset report/figure")

fig, ax = plt.subplots(figsize=(10.5, 5.5), layout="constrained")
models = ["SVM_RBF", "Random_Forest", "XGBoost"]
colors = {"raw": "#31688e", "per_window_amplitude_normalized": "#35b779"}
markers = {"Ottawa_to_MCC5": "o", "MCC5_to_Ottawa": "s"}
positions = {"Ottawa_to_MCC5": 0, "MCC5_to_Ottawa": 1}
for vi, variant in enumerate(("raw", "per_window_amplitude_normalized")):
    for model in models:
        for direction in positions:
            row = SCORES[(SCORES.feature_variant == variant) & (SCORES.model == model) & (SCORES.direction == direction)].iloc[0]
            x = positions[direction] + (models.index(model)-1)*0.18 + (vi-0.5)*0.055
            ax.scatter(x, row.macro_f1, s=90, marker=markers[direction], color=colors[variant], edgecolor="white", linewidth=0.8, zorder=3)
            ax.annotate(f"{row.macro_f1:.2f}", (x, row.macro_f1), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=7)
ax.set_xticks([0,1], ["Ottawa train → MCC5 test\n64 → 48 recordings", "MCC5 train → Ottawa test\n48 → 64 recordings"])
ax.set_ylabel("Macro F1 (four classes)")
ax.set_ylim(0, 0.45)
ax.set_title("Exploratory cross-dataset transfer: recording-level macro F1")
ax.grid(axis="y", alpha=0.25)
from matplotlib.lines import Line2D
legend = [Line2D([0],[0],marker="o",color="w",label="Raw features",markerfacecolor=colors["raw"],markersize=9),
          Line2D([0],[0],marker="o",color="w",label="Per-window amplitude-normalized",markerfacecolor=colors["per_window_amplitude_normalized"],markersize=9),
          Line2D([0],[0],marker="o",color="#555",label="Ottawa → MCC5",linestyle="None",markersize=7),
          Line2D([0],[0],marker="s",color="#555",label="MCC5 → Ottawa",linestyle="None",markersize=7)]
ax.legend(handles=legend, loc="upper right", fontsize=8, frameon=True)
fig.savefig(FIG, dpi=220)
plt.close(fig)

def fmt(x): return f"{100*x:.1f}%"
lines = [
"# Exploratory cross-dataset pilot — preliminary findings", "",
"## What was run", "",
"- **Source data:** University of Ottawa electric-motor vibration recordings, ACC1, 42 kHz. Four shared coarse fault families were selected: healthy (H-H), broken rotor bar (K-A), stator winding fault (S-W), and voltage unbalance/single phasing (V-U).",
"- **External data:** 48 MCC5-THU recordings (12 per selected family; six per operating mode), using the documented motor vibration X channel (column 3 in the observed CSV layout), sampled at 12.8 kHz.",
"- **Features:** 13 time/frequency descriptors computed on one-second windows. Windows were averaged into one feature vector per original recording before model fitting or scoring. No windows from a recording were split between train and test.",
"- **Comparison:** source-only training and target-only testing in both directions; SVM, Random Forest, and XGBoost; raw features versus per-window demean-and-RMS normalization. Feature scaling for SVM is fitted on source recordings only.",
"- **Label alignment:** semantic, coarse mapping—not proof that the fault severities or test rigs are identical. MCC5 winding and voltage-unbalance classes are low-severity labels; Ottawa categories are named more broadly.", "",
"## Scores", "",
"All test sets are balanced at four classes, so uniform random guessing has an expected accuracy of 25%. A model that predicts only one class can also reach 25% accuracy here; macro F1 and classwise recall therefore matter.", "",
"| Feature variant | Direction | Model | Accuracy | Macro F1 |",
"|---|---|---:|---:|---:|"
]
for _, r in SCORES.iterrows():
    direction = "Ottawa → MCC5" if r.direction == "Ottawa_to_MCC5" else "MCC5 → Ottawa"
    variant = "Raw" if r.feature_variant == "raw" else "Per-window normalized"
    lines.append(f"| {variant} | {direction} | {r.model.replace('_',' ')} | {fmt(r.accuracy)} | {r.macro_f1:.3f} |")
lines += [
"", "![Cross-dataset pilot macro-F1 figure](cross_dataset_pilot_macro_f1.png)", "",
"## Interpretation", "",
"The best accuracy was 25%, at the balanced four-class chance level. Macro F1 remained low (maximum 0.220). Several configurations predicted one class almost exclusively. Per-window amplitude normalization did not produce a consistent transfer improvement: it helped one MCC5-to-Ottawa Random Forest result, but did not recover useful four-class recognition overall.",
"", "This is evidence of a substantial domain shift for this simple, single-channel feature pipeline—not evidence that cross-dataset diagnosis is impossible. Differences in motor/test rig, sensor mounting and orientation, sampling rate, fault severity, signal units, and operating trajectories can all contribute. The four-class crosswalk is approximate, so conclusions must stay exploratory.",
"", "## Important limitations before any paper claim", "",
"1. This is a pilot subset: 48 of the 288 CSVs present in the downloaded MCC5 archive index, not a full-dataset result. The archive count differs from the 282 recordings described in the dataset publication and must be reconciled.",
"2. The original MCC5 CSVs observed here contain a timestamp plus eight measurement columns, while the public README describes eight synchronized measurement channels without a timestamp. The timestamp interval is consistent with 12.8 kHz, and vibration X is column 3 after the timestamp; retain this layout note in provenance.",
"3. The cross-dataset sensor axes are not guaranteed to be physically equivalent. Do not call these channels the same sensor orientation.",
"4. There is no target-domain adaptation or label tuning in this experiment. Results are one fixed-configuration external test, not a benchmark leaderboard or publication-ready validation.",
"", "## Immediate next experiment", "",
"Run recording-level within-dataset checks for both datasets using operating-condition holdouts. If each dataset performs well internally but cross-dataset transfer stays near chance, that supports domain shift as the main issue. If performance is also weak internally, revisit channel selection, feature construction, and the class mapping before attempting normalization methods.",
"", "## Reproducibility files", "",
"- `Codes/process_ottawa_cross_dataset.py` and `Codes/process_mcc5_pilot.py`: feature generation.",
"- `Codes/evaluate_cross_dataset.py`: fixed cross-dataset baseline.",
"- `Work/recording_manifest_current_paths.csv`: corrected current Ottawa paths.",
"- `Work/ottawa_shared_recording_features.csv`, `Work/mcc5_pilot_recording_features.csv`: one row per recording.",
"- `Work/cross_dataset_pilot_scores.csv`, `Work/cross_dataset_pilot_classwise.csv`, `Work/cross_dataset_pilot_confusions.csv`, `Work/cross_dataset_pilot_predictions.csv`: saved outputs.",
"", "## Dataset sources", "",
"- Ottawa dataset article: https://pmc.ncbi.nlm.nih.gov/articles/PMC11636780/",
"- MCC5-THU dataset repository/README: https://github.com/liuzy0708/MCC5-THU-Motor-Benchmark-Datasets",
"- MCC5-THU Mendeley record: https://doi.org/10.17632/6s3dggj9mw.1", ""
]
REPORT.write_text("\n".join(lines), encoding="utf-8")
print(f"Saved {REPORT}")
print(f"Saved {FIG}")
