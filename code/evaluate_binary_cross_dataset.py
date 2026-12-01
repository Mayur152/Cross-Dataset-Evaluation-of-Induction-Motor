"""Secondary hierarchical task: healthy versus faulty across datasets.

Uses the same one-row-per-recording tables as the four-family experiment.
Target labels are held out during fitting.  CORAL rows use target features only,
which is explicitly recorded as a transductive setup.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

W = Path(__file__).resolve().parents[1] / "data"
OUT = W / "binary_cross_dataset_scores.csv"
PRED = W / "binary_cross_dataset_predictions.csv"
CM = W / "binary_cross_dataset_confusions.csv"
FEATURES = ["mean", "std", "rms", "variance", "peak_abs", "peak_to_peak", "skewness",
            "kurtosis_excess", "crest_factor", "dominant_frequency_hz", "dominant_amplitude",
            "spectral_centroid_hz", "spectral_energy"]
LABELS = ["healthy", "faulty"]

def models():
    return {
        "SVM_RBF": SVC(C=1.0, kernel="rbf", class_weight="balanced"),
        "Random_Forest": RandomForestClassifier(n_estimators=500, min_samples_leaf=2,
            max_features="sqrt", class_weight="balanced_subsample", random_state=42, n_jobs=-1),
        "XGBoost": XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
            objective="binary:logistic", eval_metric="logloss", tree_method="hist",
            n_jobs=4, random_state=42),
    }

def zscore(x):
    std = x.std(axis=0)
    return (x - x.mean(axis=0)) / np.where(std < 1e-12, 1.0, std)

def matrix_power_sym(a, p):
    value, vectors = np.linalg.eigh((a + a.T) * 0.5)
    return (vectors * np.maximum(value, 1e-3) ** p) @ vectors.T

def coral(x_source, x_target):
    xs, xt = zscore(x_source), zscore(x_target)
    cs = np.cov(xs, rowvar=False) + 1e-3 * np.eye(xs.shape[1])
    ct = np.cov(xt, rowvar=False) + 1e-3 * np.eye(xt.shape[1])
    return xs @ matrix_power_sym(cs, -0.5) @ matrix_power_sym(ct, 0.5), xt

def score_row(y, pred):
    precision, recall, f1, support = precision_recall_fscore_support(
        y, pred, labels=LABELS, average=None, zero_division=0)
    macro = precision_recall_fscore_support(y, pred, labels=LABELS, average="macro", zero_division=0)
    return {
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "macro_precision": macro[0], "macro_recall": macro[1], "macro_f1": macro[2],
        "healthy_recall": recall[0], "faulty_recall": recall[1],
        "healthy_support": int(support[0]), "faulty_support": int(support[1]),
    }

def main():
    if any(p.exists() for p in (OUT, PRED, CM)):
        raise FileExistsError("Refusing to overwrite existing binary-transfer outputs")
    ottawa = pd.read_csv(W / "ottawa_shared_recording_features.csv")
    mcc5 = pd.read_csv(W / "mcc5_pilot_recording_features.csv")
    for table in (ottawa, mcc5):
        table["binary_label"] = np.where(table.label == "H-H", "healthy", "faulty")
        if table.recording_id.duplicated().any():
            raise ValueError("Expected exactly one row per recording")
    rows, predictions, confusions = [], [], []
    for direction, source, target in (("Ottawa_to_MCC5", ottawa, mcc5), ("MCC5_to_Ottawa", mcc5, ottawa)):
        for method in ("source_only", "CORAL_unlabeled_target"):
            xs = source[FEATURES].to_numpy()
            xt = target[FEATURES].to_numpy()
            if method == "CORAL_unlabeled_target":
                xs, xt = coral(xs, xt)
            else:
                scaler = StandardScaler().fit(xs)
                xs, xt = scaler.transform(xs), scaler.transform(xt)
            for name, model in models().items():
                y_train = source.binary_label.to_numpy()
                y_test = target.binary_label.to_numpy()
                if name == "XGBoost":
                    model.fit(xs, (y_train == "faulty").astype(int))
                    pred = np.where(model.predict(xt).astype(int) == 1, "faulty", "healthy")
                else:
                    model.fit(xs, y_train)
                    pred = model.predict(xt)
                row = {"direction": direction, "method": method, "model": name,
                       "n_train_recordings": len(source), "n_test_recordings": len(target),
                       "target_labels_used_for_fit": False,
                       "uses_unlabeled_target_features": method == "CORAL_unlabeled_target"}
                row.update(score_row(y_test, pred)); rows.append(row)
                matrix = confusion_matrix(y_test, pred, labels=LABELS)
                for i, actual in enumerate(LABELS):
                    for j, predicted in enumerate(LABELS):
                        confusions.append({"direction": direction, "method": method, "model": name,
                                           "actual": actual, "predicted": predicted, "count": int(matrix[i, j])})
                for (_, record), estimated in zip(target.iterrows(), pred):
                    predictions.append({"direction": direction, "method": method, "model": name,
                                        "recording_id": record.recording_id, "actual": record.binary_label,
                                        "predicted": estimated, "correct": bool(record.binary_label == estimated)})
                print(f"Done {direction} / {method} / {name}", flush=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
    pd.DataFrame(predictions).to_csv(PRED, index=False)
    pd.DataFrame(confusions).to_csv(CM, index=False)
    print(pd.DataFrame(rows).to_string(index=False))

if __name__ == "__main__":
    main()
