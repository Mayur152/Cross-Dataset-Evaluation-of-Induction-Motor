"""Small profile-grouped tuning search with held-out outer evaluation."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

ROOT = Path(__file__).parent
FEATURE_FILE = ROOT / "window_features.csv"
RESULTS_FILE = ROOT / "tuned_grouped_results.csv"
FOLDS_FILE = ROOT / "tuned_grouped_folds.csv"
CONF_FILE = ROOT / "tuned_grouped_confusion_matrices.csv"
FEATURES = ["mean", "std", "rms", "variance", "peak_abs", "peak_to_peak",
            "skewness", "kurtosis_excess", "crest_factor", "dominant_frequency_hz",
            "dominant_amplitude", "spectral_centroid_hz", "spectral_energy"]
LABELS = ["H-H", "R-U", "R-M", "S-W", "V-U", "B-R", "K-A", "F-B"]
LABEL_TO_ID = {label: i for i, label in enumerate(LABELS)}
ID_TO_LABEL = np.asarray(LABELS)

# Deliberately compact grids: 2 candidates per model, selected only using
# grouped inner folds on the training side of each evaluation.
GRIDS = {
    "SVM_RBF": [
        {"C": 1.0, "gamma": "scale"},
        {"C": 10.0, "gamma": "scale"},
    ],
    "Random_Forest": [
        {"n_estimators": 300, "min_samples_leaf": 1, "max_features": "sqrt"},
        {"n_estimators": 300, "min_samples_leaf": 2, "max_features": "sqrt"},
    ],
    "XGBoost": [
        {"n_estimators": 120, "max_depth": 2, "learning_rate": 0.05},
        {"n_estimators": 120, "max_depth": 3, "learning_rate": 0.05},
    ],
}


def make_estimator(name, params):
    if name == "SVM_RBF":
        return make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced", **params))
    if name == "Random_Forest":
        return RandomForestClassifier(class_weight="balanced_subsample", random_state=42,
                                      n_jobs=-1, **params)
    return XGBClassifier(subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
                         objective="multi:softprob", eval_metric="mlogloss",
                         tree_method="hist", n_jobs=4, random_state=42, **params)


def fit_predict(name, params, train, test):
    model = make_estimator(name, params)
    ytr = np.asarray([LABEL_TO_ID[x] for x in train.label])
    model.fit(train[FEATURES].to_numpy(), ytr)
    return ID_TO_LABEL[np.asarray(model.predict(test[FEATURES].to_numpy()), dtype=int)]


def tune(name, train):
    profiles = sorted(train.profile.unique())
    candidate_scores = []
    for params in GRIDS[name]:
        y_true, y_pred = [], []
        for profile in profiles:
            fold_train = train[train.profile != profile]
            fold_valid = train[train.profile == profile]
            pred = fit_predict(name, params, fold_train, fold_valid)
            y_true.extend(fold_valid.label.to_numpy())
            y_pred.extend(pred)
        candidate_scores.append((f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0), params))
    # Deterministic tie-break: first (simpler) candidate wins.
    return max(candidate_scores, key=lambda item: item[0])


def evaluate(name, context, train, test, chosen, tuning_f1, results, fold_rows, cm_rows):
    pred = fit_predict(name, chosen, train, test)
    truth = test.label.to_numpy()
    precision, recall, macro_f1, _ = precision_recall_fscore_support(
        truth, pred, labels=LABELS, average="macro", zero_division=0)
    results.append({"evaluation": context, "model": name, "train_recordings": len(train),
        "test_recordings": len(test), "selected_parameters": json.dumps(chosen, sort_keys=True),
        "inner_grouped_macro_f1": tuning_f1, "accuracy": accuracy_score(truth, pred),
        "macro_precision": precision, "macro_recall": recall, "macro_f1": macro_f1})
    for rid, actual, predicted in zip(test.recording_id, truth, pred):
        fold_rows.append({"evaluation": context, "model": name, "recording_id": rid,
                          "actual": actual, "predicted": predicted, "correct": actual == predicted})
    matrix = confusion_matrix(truth, pred, labels=LABELS)
    for i, actual in enumerate(LABELS):
        for j, predicted in enumerate(LABELS):
            cm_rows.append({"evaluation": context, "model": name,
                "actual": actual, "predicted": predicted, "count": int(matrix[i, j])})


def main():
    windows = pd.read_csv(FEATURE_FILE)
    data = windows.groupby(["recording_id", "label", "load", "profile", "speed_type"], as_index=False)[FEATURES].mean()
    results, fold_rows, cm_rows = [], [], []
    # Nested leave-one-profile-out: inner profiles select parameters; outer
    # profile is never used for fitting or selection before its prediction.
    for load in ("unloaded", "loaded"):
        subset = data[data.load == load]
        for outer_profile in sorted(subset.profile.unique()):
            outer_train = subset[subset.profile != outer_profile]
            outer_test = subset[subset.profile == outer_profile]
            for name in GRIDS:
                inner_f1, chosen = tune(name, outer_train)
                evaluate(name, f"nested same-load {load}, held-out profile {outer_profile}",
                         outer_train, outer_test, chosen, inner_f1, results, fold_rows, cm_rows)
            print(f"Finished nested outer fold: {load}, profile {outer_profile}", flush=True)
    # For cross-load, tune only within the source load; the destination is never
    # inspected until final evaluation.
    for source, target in (("unloaded", "loaded"), ("loaded", "unloaded")):
        train, test = data[data.load == source], data[data.load == target]
        for name in GRIDS:
            inner_f1, chosen = tune(name, train)
            evaluate(name, f"tuned cross-load {source} to {target}", train, test,
                     chosen, inner_f1, results, fold_rows, cm_rows)
        print(f"Finished tuned transfer: {source} to {target}", flush=True)
    result_frame = pd.DataFrame(results)
    result_frame.to_csv(RESULTS_FILE, index=False)
    pd.DataFrame(fold_rows).to_csv(FOLDS_FILE, index=False)
    pd.DataFrame(cm_rows).to_csv(CONF_FILE, index=False)
    print("\nNested same-load pooled out-of-fold results:")
    nested = result_frame[result_frame.evaluation.str.startswith("nested")]
    # Each outer test contains one recording per class. Recompute pooled metrics
    # from saved row predictions, while also reporting the mean outer-fold score.
    predictions = pd.DataFrame(fold_rows)
    for (evaluation_prefix, model_name), group in predictions.groupby([
            predictions.evaluation.str.extract(r"nested same-load (\w+)")[0], "model"]):
        if pd.isna(evaluation_prefix):
            continue
        precision, recall, f1, _ = precision_recall_fscore_support(
            group.actual, group.predicted, labels=LABELS, average="macro", zero_division=0)
        print(evaluation_prefix, model_name, "n", len(group),
              "accuracy", round(accuracy_score(group.actual, group.predicted), 4),
              "macro_f1", round(f1, 4))
    print("\nTuned cross-load results:")
    print(result_frame[result_frame.evaluation.str.startswith("tuned cross")].to_string(index=False))
    print(f"Saved {RESULTS_FILE}, {FOLDS_FILE}, and {CONF_FILE}")


if __name__ == "__main__":
    main()
