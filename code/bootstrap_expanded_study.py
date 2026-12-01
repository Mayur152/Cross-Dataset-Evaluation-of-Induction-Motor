"""Paired recording-level stratified bootstrap conditional on saved predictions."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1] / "data" / "expanded_study_2026"
B=5000
CLASSES={
 "four_class_channel_sensitivity":["H-H","K-A","S-W","V-U"],
 "five_class_including_low_severity_bearing":["H-H","K-A","S-W","V-U","F-B"],
}

def f1_from_cm(cm):
    tp=np.diagonal(cm,axis1=1,axis2=2)
    den=cm.sum(axis=1)+cm.sum(axis=2)
    per=np.divide(2*tp,den,out=np.zeros_like(tp,dtype=float),where=den>0)
    return per.mean(axis=1)

def bootstrap_pair(actual,pred_source,pred_coral,classes,rng):
    n=len(actual);k=len(classes);ids={c:i for i,c in enumerate(classes)}
    actual_id=np.array([ids[x] for x in actual]);source_id=np.array([ids[x] for x in pred_source]);coral_id=np.array([ids[x] for x in pred_coral])
    cms=np.zeros((2,B,k,k),dtype=np.int16)
    for c in range(k):
        records=np.flatnonzero(actual_id==c)
        if not len(records):raise ValueError(f"Bootstrap class missing: {classes[c]}")
        draw=records[rng.integers(0,len(records),size=(B,len(records)))]
        for method,pred in enumerate((source_id,coral_id)):
            for j in range(k):cms[method,:,c,j]=(pred[draw]==j).sum(axis=1)
    a,b=f1_from_cm(cms[0]),f1_from_cm(cms[1]);diff=b-a
    observed=np.zeros((2,k,k),dtype=np.int64)
    for method,pred in enumerate((source_id,coral_id)):
        np.add.at(observed[method],(actual_id,pred),1)
    point=float(f1_from_cm(observed[1:2])[0]-f1_from_cm(observed[0:1])[0])
    return point,float(np.quantile(diff,.025)),float(np.quantile(diff,.975)),float(np.mean(diff>0))

def main():
    if (ROOT/"expanded_transfer_bootstrap_differences.csv").exists():raise FileExistsError("Refusing to overwrite bootstrap output")
    rng=np.random.default_rng(20261010);rows=[]
    for analysis,classes in CLASSES.items():
        preds=pd.read_csv(ROOT/("four_class_channel_transfer_predictions.csv" if analysis.startswith("four") else "five_class_transfer_predictions.csv"))
        preds=preds[preds.analysis==analysis]
        keys=["channel_configuration","direction","model"]
        for key,group in preds.groupby(keys,sort=True):
            raw=group[group.method=="source_only"].sort_values("recording_id")
            coral=group[group.method=="CORAL_unlabeled_target"].sort_values("recording_id")
            if raw.recording_id.tolist()!=coral.recording_id.tolist() or raw.label.tolist()!=coral.label.tolist():
                raise ValueError(f"Predictions do not pair by target recording: {key}")
            estimate,lo,hi,prob=bootstrap_pair(raw.label.to_numpy(),raw.predicted.to_numpy(),coral.predicted.to_numpy(),classes,rng)
            rows.append({"analysis":analysis,"channel_configuration":key[0],"direction":key[1],"model":key[2],
                "target_recordings":raw.recording_id.nunique(),"resamples":B,"coral_minus_source_macro_f1":estimate,
                "conditional_95ci_low":lo,"conditional_95ci_high":hi,"bootstrap_fraction_positive":prob,
                "interpretation":"Conditional on fixed predictions; not model-retraining uncertainty; no multiplicity correction"})
            print(f"{analysis}/{key[0]}/{key[1]}/{key[2]}",flush=True)
    pd.DataFrame(rows).to_csv(ROOT/"expanded_transfer_bootstrap_differences.csv",index=False)
    print("Saved",ROOT/"expanded_transfer_bootstrap_differences.csv")

if __name__=="__main__":main()
