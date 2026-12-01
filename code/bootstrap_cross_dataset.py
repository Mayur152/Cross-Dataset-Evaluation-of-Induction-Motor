"""Stratified recording-level bootstrap intervals for saved external predictions.

Intervals resample target recordings within each class. They quantify uncertainty
conditional on the trained models and saved predictions; they do not retrain a
model in every resample.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

W = Path(__file__).resolve().parents[1] / "data"
OUT = W / "cross_dataset_bootstrap_intervals.csv"
DIFF = W / "coral_vs_source_bootstrap_differences.csv"
RNG = np.random.default_rng(20261010)
N_BOOT = 5000

def samples_by_class(actual):
    groups = []
    for label in sorted(actual.unique()):
        groups.append(np.flatnonzero(actual.to_numpy() == label))
    return groups

def values(actual, pred, binary=False):
    if binary:
        return {"accuracy": accuracy_score(actual, pred),
                "balanced_accuracy": balanced_accuracy_score(actual, pred),
                "macro_f1": f1_score(actual, pred, average="macro", zero_division=0)}
    return {"accuracy": accuracy_score(actual, pred),
            "macro_f1": f1_score(actual, pred, average="macro", zero_division=0)}

def bootstrap(actual, pred, binary=False):
    groups = samples_by_class(actual)
    output = {key: [] for key in values(actual, pred, binary)}
    for _ in range(N_BOOT):
        indices = np.concatenate([RNG.choice(group, len(group), replace=True) for group in groups])
        current = values(actual.iloc[indices], pred.iloc[indices], binary)
        for key, number in current.items(): output[key].append(number)
    return output

def ci(numbers):
    return float(np.quantile(numbers, .025)), float(np.quantile(numbers, .975))

def main():
    if OUT.exists() or DIFF.exists():
        raise FileExistsError("Refusing to overwrite bootstrap results")
    raw = pd.read_csv(W / "cross_dataset_pilot_predictions.csv")
    coral = pd.read_csv(W / "cross_dataset_coral_predictions.csv")
    raw = raw[raw.feature_variant == "raw"].copy()
    raw["method"] = "source_only_raw"
    coral["method"] = "CORAL_unlabeled_target"
    primary = pd.concat([
        raw[["direction", "model", "recording_id", "label", "predicted", "method"]],
        coral[["direction", "model", "recording_id", "label", "predicted", "method"]],
    ], ignore_index=True)
    rows, diffrows = [], []
    for (direction, model), subset in primary.groupby(["direction", "model"]):
        stored = {}
        for method, part in subset.groupby("method"):
            part = part.sort_values("recording_id").reset_index(drop=True)
            sims = bootstrap(part.label, part.predicted)
            stored[method] = (part, sims)
            point = values(part.label, part.predicted)
            for metric, number in point.items():
                low, high = ci(sims[metric])
                rows.append({"task": "four_class", "direction": direction, "model": model,
                             "method": method, "metric": metric, "estimate": number,
                             "ci95_low": low, "ci95_high": high, "n_bootstrap": N_BOOT,
                             "interval_scope": "stratified target-recording bootstrap; conditional on saved predictions"})
        source, coral_part = stored["source_only_raw"][0], stored["CORAL_unlabeled_target"][0]
        if not source.recording_id.equals(coral_part.recording_id): raise ValueError("Prediction rows do not align")
        groups = samples_by_class(source.label)
        diffs = {"accuracy": [], "macro_f1": []}
        for _ in range(N_BOOT):
            ind = np.concatenate([RNG.choice(g, len(g), replace=True) for g in groups])
            a = values(source.label.iloc[ind], source.predicted.iloc[ind])
            b = values(coral_part.label.iloc[ind], coral_part.predicted.iloc[ind])
            for metric in diffs: diffs[metric].append(b[metric] - a[metric])
        for metric, numbers in diffs.items():
            low, high = ci(numbers)
            diffrows.append({"task": "four_class", "direction": direction, "model": model, "metric": metric,
                             "coral_minus_source_estimate": values(coral_part.label, coral_part.predicted)[metric] - values(source.label, source.predicted)[metric],
                             "ci95_low": low, "ci95_high": high, "n_bootstrap": N_BOOT})
    binary = pd.read_csv(W / "binary_cross_dataset_predictions.csv")
    for (direction, model, method), part in binary.groupby(["direction", "model", "method"]):
        part = part.sort_values("recording_id").reset_index(drop=True)
        sims = bootstrap(part.actual, part.predicted, binary=True)
        point = values(part.actual, part.predicted, binary=True)
        for metric, number in point.items():
            low, high = ci(sims[metric])
            rows.append({"task": "binary_health_screening", "direction": direction, "model": model,
                         "method": method, "metric": metric, "estimate": number,
                         "ci95_low": low, "ci95_high": high, "n_bootstrap": N_BOOT,
                         "interval_scope": "stratified target-recording bootstrap; conditional on saved predictions"})
    pd.DataFrame(rows).to_csv(OUT, index=False)
    pd.DataFrame(diffrows).to_csv(DIFF, index=False)
    print(pd.DataFrame(diffrows).to_string(index=False))
    print(f"Saved {OUT} and {DIFF}")

if __name__ == "__main__": main()
