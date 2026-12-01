"""Compare recording-level classifiers on fixed, leakage-safe splits."""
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
FEATURES = ROOT / "window_features.csv"
RESULTS = ROOT / "model_comparison_results_v2.csv"
CONFUSIONS = ROOT / "model_comparison_confusion_matrices_v2.csv"
COLS = ["mean", "std", "rms", "variance", "peak_abs", "peak_to_peak",
        "skewness", "kurtosis_excess", "crest_factor", "dominant_frequency_hz",
        "dominant_amplitude", "spectral_centroid_hz", "spectral_energy"]
LABELS = ["H-H", "R-U", "R-M", "S-W", "V-U", "B-R", "K-A", "F-B"]
MODELS = {
    "SVM_RBF": make_pipeline(StandardScaler(), SVC(C=1.0, kernel="rbf", class_weight="balanced")),
    "Random_Forest": RandomForestClassifier(n_estimators=500, min_samples_leaf=2,
        max_features="sqrt", class_weight="balanced_subsample", random_state=42, n_jobs=-1),
    "XGBoost": XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
        objective="multi:softprob", eval_metric="mlogloss", tree_method="hist",
        n_jobs=4, random_state=42),
}


def main():
    windows = pd.read_csv(FEATURES)
    data = windows.groupby(["recording_id", "label", "load", "profile", "speed_type"], as_index=False)[COLS].mean()
    experiments = []
    for load in ("unloaded", "loaded"):
        group = data[data.load == load]
        experiments.append((f"same-load {load}: profiles 1-6 train, 7-8 test",
                           group[group.profile <= 6], group[group.profile >= 7]))
    u, l = data[data.load == "unloaded"], data[data.load == "loaded"]
    experiments.extend([("cross-load unloaded to loaded", u, l), ("cross-load loaded to unloaded", l, u)])

    scores, cms = [], []
    for exp_name, train, test in experiments:
        x_train, x_test = train[COLS].to_numpy(), test[COLS].to_numpy()
        y_train_labels, y_test = train.label.to_numpy(), test.label.to_numpy()
        label_to_id = {label: i for i, label in enumerate(LABELS)}
        id_to_label = np.asarray(LABELS)
        y_train = np.asarray([label_to_id[label] for label in y_train_labels])
        for model_name, estimator in MODELS.items():
            estimator.fit(x_train, y_train)
            pred = id_to_label[np.asarray(estimator.predict(x_test), dtype=int)]
            precision, recall, f1, _ = precision_recall_fscore_support(
                y_test, pred, labels=LABELS, average="macro", zero_division=0)
            scores.append({"experiment": exp_name, "model": model_name,
                "train_recordings": len(train), "test_recordings": len(test),
                "accuracy": accuracy_score(y_test, pred), "macro_precision": precision,
                "macro_recall": recall, "macro_f1": f1})
            cm = confusion_matrix(y_test, pred, labels=LABELS)
            for i, actual in enumerate(LABELS):
                for j, predicted in enumerate(LABELS):
                    cms.append({"experiment": exp_name, "model": model_name,
                        "actual": actual, "predicted": predicted, "count": int(cm[i, j])})
        print(f"Completed: {exp_name}", flush=True)
    result_frame = pd.DataFrame(scores)
    result_frame.to_csv(RESULTS, index=False)
    pd.DataFrame(cms).to_csv(CONFUSIONS, index=False)
    print(result_frame.to_string(index=False))
    print(f"Saved {RESULTS} and {CONFUSIONS}")


if __name__ == "__main__":
    main()
