"""Recording-level, source-only cross-dataset evaluation (exploratory pilot)."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "data"
OTTAWA = WORK / "ottawa_shared_recording_features.csv"
MCC5 = WORK / "mcc5_pilot_recording_features.csv"
SCORES = WORK / "cross_dataset_pilot_scores.csv"
CLASSWISE = WORK / "cross_dataset_pilot_classwise.csv"
CONFUSIONS = WORK / "cross_dataset_pilot_confusions.csv"
PREDICTIONS = WORK / "cross_dataset_pilot_predictions.csv"
RAW = ["mean", "std", "rms", "variance", "peak_abs", "peak_to_peak",
       "skewness", "kurtosis_excess", "crest_factor", "dominant_frequency_hz",
       "dominant_amplitude", "spectral_centroid_hz", "spectral_energy"]
CLASSES = ["H-H", "K-A", "S-W", "V-U"]
MODELS = {
    "SVM_RBF": lambda: make_pipeline(StandardScaler(), SVC(C=1.0, kernel="rbf", class_weight="balanced")),
    "Random_Forest": lambda: RandomForestClassifier(n_estimators=500, min_samples_leaf=2,
        max_features="sqrt", class_weight="balanced_subsample", random_state=42, n_jobs=-1),
    "XGBoost": lambda: XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, objective="multi:softprob",
        eval_metric="mlogloss", tree_method="hist", n_jobs=4, random_state=42),
}

def main():
    paths = [OTTAWA, MCC5, SCORES, CLASSWISE, CONFUSIONS, PREDICTIONS]
    if any(p.exists() for p in paths[2:]):
        raise FileExistsError("Refusing to overwrite an existing cross-dataset pilot result")
    a, b = pd.read_csv(OTTAWA), pd.read_csv(MCC5)
    a["dataset"] = "Ottawa"
    b["dataset"] = "MCC5-THU"
    if len(a) != 64 or len(b) != 48 or set(a.label) != set(CLASSES) or set(b.label) != set(CLASSES):
        raise ValueError(f"Unexpected recording rows/classes: Ottawa={len(a)}, MCC5={len(b)}")
    if a.recording_id.duplicated().any() or b.recording_id.duplicated().any():
        raise ValueError("Recording IDs must be unique before splitting")
    records = pd.concat([a, b], ignore_index=True)
    rows, classrows, cmrows, predrows = [], [], [], []
    for feat_name, cols in (("raw", RAW), ("per_window_amplitude_normalized", [f"ampnorm_{c}" for c in RAW])):
        for direction, source, target in (("Ottawa_to_MCC5", a, b), ("MCC5_to_Ottawa", b, a)):
            for model_name, factory in MODELS.items():
                model = factory()
                if model_name == "XGBoost":
                    label_to_id = {lab: i for i, lab in enumerate(CLASSES)}
                    id_to_label = np.asarray(CLASSES)
                    model.fit(source[cols].to_numpy(), source.label.map(label_to_id).to_numpy())
                    yhat = id_to_label[np.asarray(model.predict(target[cols].to_numpy()), dtype=int)]
                else:
                    model.fit(source[cols].to_numpy(), source.label.to_numpy())
                    yhat = model.predict(target[cols].to_numpy())
                y = target.label.to_numpy()
                p, r, f, _ = precision_recall_fscore_support(y, yhat, labels=CLASSES, average="macro", zero_division=0)
                rows.append({"feature_variant": feat_name, "direction": direction, "model": model_name,
                    "n_train_recordings": len(source), "n_test_recordings": len(target),
                    "accuracy": accuracy_score(y, yhat), "macro_precision": p, "macro_recall": r, "macro_f1": f,
                    "scope": "exploratory; source dataset only for fitting; target used only for testing"})
                cm = confusion_matrix(y, yhat, labels=CLASSES)
                pp, rr, ff, support = precision_recall_fscore_support(y, yhat, labels=CLASSES, zero_division=0)
                for i, lab in enumerate(CLASSES):
                    classrows.append({"feature_variant": feat_name, "direction": direction, "model": model_name,
                        "class": lab, "precision": pp[i], "recall": rr[i], "f1": ff[i], "support": int(support[i])})
                    for j, predlab in enumerate(CLASSES):
                        cmrows.append({"feature_variant": feat_name, "direction": direction, "model": model_name,
                            "actual": lab, "predicted": predlab, "count": int(cm[i,j])})
                for (_, rec), pred in zip(target.iterrows(), yhat):
                    predrows.append({"feature_variant": feat_name, "direction": direction, "model": model_name,
                        "recording_id": rec.recording_id, "dataset": rec.dataset, "label": rec.label,
                        "predicted": pred, "mode": rec.get("mode", ""),
                        "correct": bool(rec.label == pred)})
                print(f"Done {feat_name} / {direction} / {model_name}", flush=True)
    pd.DataFrame(rows).to_csv(SCORES, index=False)
    pd.DataFrame(classrows).to_csv(CLASSWISE, index=False)
    pd.DataFrame(cmrows).to_csv(CONFUSIONS, index=False)
    pd.DataFrame(predrows).to_csv(PREDICTIONS, index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    # Descriptive diagnostic by MCC5 operating mode; not another independent test.
    out = pd.DataFrame(predrows)
    m = out[(out.feature_variant == "raw") & (out.direction == "Ottawa_to_MCC5")]
    print("\nOttawa→MCC5 raw-feature accuracy by MCC5 mode:")
    print(m.groupby("model").apply(lambda g: g.groupby("mode").correct.mean(), include_groups=False).to_string())
    print(f"Saved score, classwise, confusion, and prediction tables in {WORK}")

if __name__ == "__main__":
    main()
