"""Descriptive, label-free feature-space audit of Ottawa versus MCC5 pilot data."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

W = Path(__file__).resolve().parents[1] / "data"
FEATURES = ["mean", "std", "rms", "variance", "peak_abs", "peak_to_peak", "skewness",
            "kurtosis_excess", "crest_factor", "dominant_frequency_hz", "dominant_amplitude",
            "spectral_centroid_hz", "spectral_energy"]
TABLE = W / "domain_shift_feature_audit.csv"
SUMMARY = W / "domain_shift_audit_summary.csv"
FIG = W / "domain_shift_pca.png"

def main():
    if any(p.exists() for p in (TABLE, SUMMARY, FIG)):
        raise FileExistsError("Refusing to overwrite existing domain-shift audit")
    ottawa = pd.read_csv(W / "ottawa_shared_recording_features.csv")
    mcc5 = pd.read_csv(W / "mcc5_pilot_recording_features.csv")
    ottawa["dataset"] = "Ottawa"; mcc5["dataset"] = "MCC5-THU"
    data = pd.concat([ottawa, mcc5], ignore_index=True)
    x = data[FEATURES].to_numpy()
    z = StandardScaler().fit_transform(x)
    rows = []
    for i, f in enumerate(FEATURES):
        a = z[data.dataset.eq("Ottawa"), i]
        b = z[data.dataset.eq("MCC5-THU"), i]
        pooled = np.sqrt(((len(a)-1)*a.var(ddof=1)+(len(b)-1)*b.var(ddof=1))/(len(a)+len(b)-2))
        rows.append({"feature": f, "ottawa_standardized_mean": a.mean(), "mcc5_standardized_mean": b.mean(),
                     "mean_difference": a.mean()-b.mean(), "cohens_d": (a.mean()-b.mean())/pooled if pooled else 0.0})
    details = pd.DataFrame(rows).sort_values("cohens_d", key=lambda x: x.abs(), ascending=False)
    details.to_csv(TABLE, index=False)
    pca = PCA(n_components=2, random_state=42).fit_transform(z)
    fig, ax = plt.subplots(figsize=(7.4, 5.4), layout="constrained")
    for dataset, color, marker in (("Ottawa", "#31688e", "o"), ("MCC5-THU", "#e76f51", "s")):
        mask = data.dataset.eq(dataset)
        ax.scatter(pca[mask,0], pca[mask,1], c=color, marker=marker, s=52, alpha=.82, label=dataset, edgecolor="white", linewidth=.5)
    ax.set_xlabel("Principal component 1")
    ax.set_ylabel("Principal component 2")
    ax.set_title("Recording-level feature space before adaptation")
    ax.legend(); ax.grid(alpha=.2)
    fig.savefig(FIG, dpi=220); plt.close(fig)
    y = data.dataset.eq("MCC5-THU").astype(int).to_numpy()
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=20, random_state=42)
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced", random_state=42))
    scores = []
    for train, test in cv.split(x, y):
        model.fit(x[train], y[train])
        scores.append(balanced_accuracy_score(y[test], model.predict(x[test])))
    summary = pd.DataFrame([{
        "n_ottawa_recordings": int((data.dataset == "Ottawa").sum()),
        "n_mcc5_recordings": int((data.dataset == "MCC5-THU").sum()),
        "pca_pc1_explained_variance": PCA(n_components=2, random_state=42).fit(z).explained_variance_ratio_[0],
        "pca_pc2_explained_variance": PCA(n_components=2, random_state=42).fit(z).explained_variance_ratio_[1],
        "domain_classifier_mean_balanced_accuracy": float(np.mean(scores)),
        "domain_classifier_sd_balanced_accuracy": float(np.std(scores, ddof=1)),
        "cv": "5-fold stratified, 20 repeats; labels are dataset identity only",
        "interpretation": "Descriptive evidence of feature-distribution shift; not a fault-classification score"
    }])
    summary.to_csv(SUMMARY, index=False)
    print(summary.to_string(index=False))
    print(details.head(8).to_string(index=False))

if __name__ == "__main__": main()
