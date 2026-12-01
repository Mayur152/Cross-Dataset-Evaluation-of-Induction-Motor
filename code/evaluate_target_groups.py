"""Frozen external-transfer protocol across independently defined target groups.

Models/features are identical to the pilot.  The source dataset is used only
for fitting. For CORAL, each target operating group supplies unlabeled feature
values solely for covariance alignment; target fault labels are held out until
scoring. One record remains the unit of analysis.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

W = Path(__file__).resolve().parents[1] / "data"
OUT = W / "target_group_transfer_scores.csv"
PRED = W / "target_group_transfer_predictions.csv"
CM = W / "target_group_transfer_confusions.csv"
FEATURES = ["mean", "std", "rms", "variance", "peak_abs", "peak_to_peak", "skewness",
            "kurtosis_excess", "crest_factor", "dominant_frequency_hz", "dominant_amplitude",
            "spectral_centroid_hz", "spectral_energy"]
CLASSES = ["H-H", "K-A", "S-W", "V-U"]

def model_factories():
    return {
        "SVM_RBF": lambda: SVC(C=1.0, kernel="rbf", class_weight="balanced"),
        "Random_Forest": lambda: RandomForestClassifier(n_estimators=500, min_samples_leaf=2,
            max_features="sqrt", class_weight="balanced_subsample", random_state=42, n_jobs=-1),
        "XGBoost": lambda: XGBClassifier(n_estimators=300, max_depth=3, learning_rate=.05,
            subsample=.8, colsample_bytree=.8, reg_lambda=1.0, objective="multi:softprob",
            eval_metric="mlogloss", tree_method="hist", n_jobs=4, random_state=42),
    }

def zscore(x):
    return (x - x.mean(0)) / np.where(x.std(0) < 1e-12, 1.0, x.std(0))

def symmetric_power(matrix, exponent):
    eig, vec = np.linalg.eigh((matrix + matrix.T) / 2)
    return (vec * np.maximum(eig, 1e-3) ** exponent) @ vec.T

def coral(source, target):
    xs, xt = zscore(source), zscore(target)
    cs = np.cov(xs, rowvar=False) + 1e-3 * np.eye(xs.shape[1])
    ct = np.cov(xt, rowvar=False) + 1e-3 * np.eye(xt.shape[1])
    return xs @ symmetric_power(cs, -.5) @ symmetric_power(ct, .5), xt

def predict(name, model, xs, ys, xt):
    if name == "XGBoost":
        mapping = {label: i for i, label in enumerate(CLASSES)}
        model.fit(xs, pd.Series(ys).map(mapping).to_numpy())
        return np.asarray(CLASSES)[np.asarray(model.predict(xt), dtype=int)]
    model.fit(xs, ys)
    return model.predict(xt)

def main():
    if any(path.exists() for path in (OUT, PRED, CM)):
        raise FileExistsError("Refusing to overwrite existing target-group transfer results")
    ottawa = pd.read_csv(W / "ottawa_shared_recording_features.csv")
    mcc5 = pd.read_csv(W / "mcc5_pilot_recording_features.csv")
    experiments = []
    for group, target in mcc5.groupby("mode"):
        experiments.append(("Ottawa_to_MCC5", "MCC5 operating mode", group, ottawa, target.copy()))
    for group, target in ottawa.groupby("load"):
        experiments.append(("MCC5_to_Ottawa", "Ottawa load", group, mcc5, target.copy()))
    rows, predictions, matrices = [], [], []
    for direction, grouping, group, source, target in experiments:
        if set(target.label) != set(CLASSES):
            raise ValueError(f"Target group lacks a class: {direction}/{group}")
        for method in ("source_only", "CORAL_unlabeled_target_group"):
            xs, xt = source[FEATURES].to_numpy(), target[FEATURES].to_numpy()
            if method == "source_only":
                scale = StandardScaler().fit(xs)
                xs, xt = scale.transform(xs), scale.transform(xt)
            else:
                xs, xt = coral(xs, xt)
            for name, factory in model_factories().items():
                estimated = predict(name, factory(), xs, source.label.to_numpy(), xt)
                actual = target.label.to_numpy()
                p, r, f, _ = precision_recall_fscore_support(actual, estimated, labels=CLASSES, average="macro", zero_division=0)
                rows.append({"direction": direction, "target_grouping": grouping, "target_group": group,
                    "method": method, "model": name, "n_train_recordings": len(source),
                    "n_test_recordings": len(target), "accuracy": accuracy_score(actual, estimated),
                    "macro_precision": p, "macro_recall": r, "macro_f1": f,
                    "target_labels_used_for_fit": False,
                    "uses_unlabeled_target_group_features": method != "source_only"})
                for actual_label in CLASSES:
                    for predicted_label in CLASSES:
                        count = int(((actual == actual_label) & (estimated == predicted_label)).sum())
                        matrices.append({"direction": direction, "target_group": group, "method": method,
                                         "model": name, "actual": actual_label, "predicted": predicted_label,
                                         "count": count})
                for (_, record), prediction in zip(target.iterrows(), estimated):
                    predictions.append({"direction": direction, "target_grouping": grouping, "target_group": group,
                        "method": method, "model": name, "recording_id": record.recording_id,
                        "label": record.label, "predicted": prediction, "correct": record.label == prediction})
                print(f"Done {direction} / {group} / {method} / {name}", flush=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
    pd.DataFrame(predictions).to_csv(PRED, index=False)
    pd.DataFrame(matrices).to_csv(CM, index=False)
    print(pd.DataFrame(rows).to_string(index=False))

if __name__ == "__main__": main()
