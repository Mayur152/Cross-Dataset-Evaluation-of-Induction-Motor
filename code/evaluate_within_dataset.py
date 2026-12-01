"""Grouped within-dataset checks: held-out Ottawa profiles and MCC5 setpoints."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "data"
OUT = WORK / "within_dataset_holdout_fold_scores.csv"
OOP = WORK / "within_dataset_holdout_predictions.csv"
AGG = WORK / "within_dataset_holdout_summary.csv"
RAW = ["mean", "std", "rms", "variance", "peak_abs", "peak_to_peak", "skewness",
       "kurtosis_excess", "crest_factor", "dominant_frequency_hz", "dominant_amplitude",
       "spectral_centroid_hz", "spectral_energy"]
CLASSES = ["H-H", "K-A", "S-W", "V-U"]
MODELS = {
    "SVM_RBF": lambda: make_pipeline(StandardScaler(), SVC(C=1.0, kernel="rbf", class_weight="balanced")),
    "Random_Forest": lambda: RandomForestClassifier(n_estimators=500, min_samples_leaf=2, max_features="sqrt",
        class_weight="balanced_subsample", random_state=42, n_jobs=-1),
    "XGBoost": lambda: XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, reg_lambda=1.0, objective="multi:softprob", eval_metric="mlogloss",
        tree_method="hist", n_jobs=4, random_state=42),
}

def runs(df, dataset):
    if dataset == "Ottawa":
        return [(f"leave_profile_{int(g)}_out", df[df.profile != g], df[df.profile == g]) for g in sorted(df.profile.unique())]
    folds=[]
    for mode in sorted(df["mode"].unique()):
        part=df[df["mode"]==mode]
        groupcol="nominal_speed_rpm" if mode=="speed_circulation" else "nominal_torque_nm"
        for g in sorted(part[groupcol].unique()):
            folds.append((f"{mode}_holdout_{groupcol}_{g}",part[part[groupcol]!=g],part[part[groupcol]==g]))
    return folds

def predict(model_name, model, xtrain, ytrain, xtest):
    if model_name == "XGBoost":
        to_id={c:i for i,c in enumerate(CLASSES)}
        model.fit(xtrain, pd.Series(ytrain).map(to_id).to_numpy())
        return np.asarray(CLASSES)[np.asarray(model.predict(xtest),dtype=int)]
    model.fit(xtrain,ytrain)
    return model.predict(xtest)

def main():
    if any(p.exists() for p in (OUT,OOP,AGG)):
        raise FileExistsError("Refusing to overwrite existing grouped validation outputs")
    a=pd.read_csv(WORK/"ottawa_shared_recording_features.csv")
    b=pd.read_csv(WORK/"mcc5_pilot_recording_features.csv")
    datasets={"Ottawa":a,"MCC5-THU":b}
    scores=[]; predictions=[]
    for ds,df in datasets.items():
        if df.recording_id.duplicated().any() or set(df.label)!=set(CLASSES):
            raise ValueError(f"Bad recording IDs or labels for {ds}")
        folds=runs(df,ds)
        for variant,cols in (("raw",RAW),("per_window_amplitude_normalized",[f"ampnorm_{c}" for c in RAW])):
            for fold,train,test in folds:
                if set(train.label)!=set(CLASSES) or set(test.label)!=set(CLASSES):
                    raise ValueError(f"Fold {ds}/{fold} lacks a class")
                y=test.label.to_numpy()
                for model_name,factory in MODELS.items():
                    model=factory()
                    pred=predict(model_name,model,train[cols].to_numpy(),train.label.to_numpy(),test[cols].to_numpy())
                    p,r,f,s=precision_recall_fscore_support(y,pred,labels=CLASSES,average="macro",zero_division=0)
                    scores.append({"dataset":ds,"feature_variant":variant,"fold":fold,"model":model_name,
                        "n_train_recordings":len(train),"n_test_recordings":len(test),"accuracy":accuracy_score(y,pred),
                        "macro_precision":p,"macro_recall":r,"macro_f1":f})
                    for (_,rec),yhat in zip(test.iterrows(),pred):
                        predictions.append({"dataset":ds,"feature_variant":variant,"fold":fold,"model":model_name,
                            "recording_id":rec.recording_id,"label":rec.label,"predicted":yhat,"correct":bool(rec.label==yhat)})
                print(f"Done {ds} / {variant} / {fold}",flush=True)
    sd=pd.DataFrame(scores); pred_df=pd.DataFrame(predictions)
    sd.to_csv(OUT,index=False); pred_df.to_csv(OOP,index=False)
    summary=sd.groupby(["dataset","feature_variant","model"],as_index=False).agg(
        folds=("fold","nunique"),mean_fold_accuracy=("accuracy","mean"),sd_fold_accuracy=("accuracy","std"),
        mean_fold_macro_f1=("macro_f1","mean"),sd_fold_macro_f1=("macro_f1","std"))
    # Also report pooled out-of-fold performance; each recording appears once per model/variant.
    pooled=[]
    for keys,g in pred_df.groupby(["dataset","feature_variant","model"]):
        _,_,mf,_=precision_recall_fscore_support(g.label,g.predicted,labels=CLASSES,average="macro",zero_division=0)
        pooled.append({"dataset":keys[0],"feature_variant":keys[1],"model":keys[2],
            "pooled_macro_f1":mf,"pooled_accuracy":g.correct.mean()})
    summary=summary.merge(pd.DataFrame(pooled),on=["dataset","feature_variant","model"],how="left")
    summary.to_csv(AGG,index=False)
    print(summary.to_string(index=False));print(f"Saved {OUT}, {OOP}, and {AGG}")

if __name__=="__main__":main()
