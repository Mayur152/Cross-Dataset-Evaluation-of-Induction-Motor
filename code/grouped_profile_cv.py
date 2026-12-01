"""Leave-one-profile-out CV for same-load performance; groups whole profiles."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

ROOT = Path(__file__).parent
FEATURE_FILE = ROOT / "window_features.csv"
SUMMARY_FILE = ROOT / "grouped_profile_cv_results.csv"
FOLD_FILE = ROOT / "grouped_profile_cv_folds.csv"
CM_FILE = ROOT / "grouped_profile_cv_confusion_matrices.csv"
FEATURES = ["mean", "std", "rms", "variance", "peak_abs", "peak_to_peak",
            "skewness", "kurtosis_excess", "crest_factor", "dominant_frequency_hz",
            "dominant_amplitude", "spectral_centroid_hz", "spectral_energy"]
LABELS = ["H-H", "R-U", "R-M", "S-W", "V-U", "B-R", "K-A", "F-B"]


def models():
    return {
        "SVM_RBF": make_pipeline(StandardScaler(), SVC(C=1.0, kernel="rbf", class_weight="balanced")),
        "Random_Forest": RandomForestClassifier(n_estimators=500, min_samples_leaf=2,
            max_features="sqrt", class_weight="balanced_subsample", random_state=42, n_jobs=-1),
        "XGBoost": XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
            objective="multi:softprob", eval_metric="mlogloss", tree_method="hist",
            n_jobs=4, random_state=42),
    }


def main():
    frames = pd.read_csv(FEATURE_FILE)
    data = frames.groupby(["recording_id", "label", "load", "profile", "speed_type"], as_index=False)[FEATURES].mean()
    label_to_id = {label: i for i, label in enumerate(LABELS)}
    id_to_label = np.asarray(LABELS)
    fold_rows, summary_rows, cm_rows = [], [], []
    for load in ("unloaded", "loaded"):
        part = data[data.load == load]
        for model_name, estimator in models().items():
            y_true_all, y_pred_all = [], []
            accuracies = []
            for profile in range(1, 9):
                train, test = part[part.profile != profile], part[part.profile == profile]
                y_train = np.asarray([label_to_id[x] for x in train.label])
                y_test = test.label.to_numpy()
                estimator.fit(train[FEATURES].to_numpy(), y_train)
                pred = id_to_label[np.asarray(estimator.predict(test[FEATURES].to_numpy()), dtype=int)]
                acc = accuracy_score(y_test, pred)
                accuracies.append(acc)
                y_true_all.extend(y_test)
                y_pred_all.extend(pred)
                fold_rows.append({"load": load, "model": model_name, "held_out_profile": profile,
                    "train_recordings": len(train), "test_recordings": len(test), "accuracy": acc})
            precision, recall, f1, _ = precision_recall_fscore_support(
                y_true_all, y_pred_all, labels=LABELS, average="macro", zero_division=0)
            summary_rows.append({"load": load, "model": model_name,
                "evaluation": "8-fold leave-one-profile-out",
                "recordings_scored": len(y_true_all), "accuracy": accuracy_score(y_true_all, y_pred_all),
                "accuracy_mean_across_profiles": float(np.mean(accuracies)),
                "accuracy_sd_across_profiles": float(np.std(accuracies, ddof=1)),
                "macro_precision": precision, "macro_recall": recall, "macro_f1": f1})
            cm = confusion_matrix(y_true_all, y_pred_all, labels=LABELS)
            for i, actual in enumerate(LABELS):
                for j, predicted in enumerate(LABELS):
                    cm_rows.append({"load": load, "model": model_name,
                        "actual": actual, "predicted": predicted, "count": int(cm[i, j])})
            print(f"Completed {load} / {model_name}", flush=True)
    pd.DataFrame(summary_rows).to_csv(SUMMARY_FILE, index=False)
    pd.DataFrame(fold_rows).to_csv(FOLD_FILE, index=False)
    pd.DataFrame(cm_rows).to_csv(CM_FILE, index=False)
    print(pd.DataFrame(summary_rows).to_string(index=False))
    print(f"Saved {SUMMARY_FILE}, {FOLD_FILE}, and {CM_FILE}")


if __name__ == "__main__":
    main()
