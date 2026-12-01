"""Expanded recording-level sensor and fault-family comparison for the Ottawa/MCC5 pilot.

Outputs are written to Work/expanded_study_2026 and never overwrite the original pilot.
All model decisions are fixed; target labels are used only for scoring. CORAL is
explicitly transductive because it uses unlabeled target recording features.
"""
from pathlib import Path
import re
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
OUT = WORK / "expanded_study_2026"
OTTAWA_CHANNELS = {"ACC1": 0, "ACC2": 2, "ACC3": 3}
MCC_CHANNELS = {"X": 3, "Y": 4, "Z": 5}  # observed CSV: time + speed + torque + XYZ + currents
RAW_FEATURES = ["mean", "std", "rms", "variance", "peak_abs", "peak_to_peak", "skewness",
    "kurtosis_excess", "crest_factor", "dominant_frequency_hz", "dominant_amplitude",
    "spectral_centroid_hz", "spectral_energy"]
CLASSES_4 = ["H-H", "K-A", "S-W", "V-U"]
CLASSES_5 = ["H-H", "K-A", "S-W", "V-U", "F-B"]
FS_OTT, FS_MCC, CHUNK = 42_000, 12_800, 100_000
MODELS = {
    "SVM_RBF": lambda: make_pipeline(StandardScaler(), SVC(C=1.0, kernel="rbf", class_weight="balanced")),
    "Random_Forest": lambda: RandomForestClassifier(n_estimators=500, min_samples_leaf=2,
        max_features="sqrt", class_weight="balanced_subsample", random_state=42, n_jobs=-1),
    "XGBoost": lambda: XGBClassifier(n_estimators=300, max_depth=3, learning_rate=.05,
        subsample=.8, colsample_bytree=.8, reg_lambda=1.0, objective="multi:softprob",
        eval_metric="mlogloss", tree_method="hist", n_jobs=4, random_state=42),
}

def feature_values(x, fs):
    x = np.asarray(x, dtype=np.float64)
    mean = float(x.mean()); centered = x - mean
    variance = float(np.mean(centered * centered)); std = float(np.sqrt(variance))
    rms = float(np.sqrt(np.mean(x * x))); peak = float(np.max(np.abs(x)))
    skew = float(np.mean(centered ** 3) / std ** 3) if std else 0.0
    kurt = float(np.mean(centered ** 4) / variance ** 2 - 3) if variance else 0.0
    spectrum = np.abs(np.fft.rfft(centered)); spectrum[0] = 0
    freqs = np.fft.rfftfreq(len(x), d=1 / fs); dominant = int(np.argmax(spectrum))
    mag_sum = float(spectrum.sum())
    return {"mean":mean,"std":std,"rms":rms,"variance":variance,"peak_abs":peak,
        "peak_to_peak":float(np.ptp(x)),"skewness":skew,"kurtosis_excess":kurt,
        "crest_factor":peak/rms if rms else 0.0,"dominant_frequency_hz":float(freqs[dominant]),
        "dominant_amplitude":float(spectrum[dominant]/len(x)),
        "spectral_centroid_hz":float(np.dot(freqs,spectrum)/mag_sum) if mag_sum else 0.0,
        "spectral_energy":float(np.sum(spectrum*spectrum)/(len(x)**2))}

def make_ottawa_records():
    manifest = pd.read_csv(WORK / "recording_manifest_current_paths.csv")
    keep = {"H-H", "K-A", "S-W", "V-U", "F-B"}
    manifest = manifest[manifest.label.isin(keep)].copy()
    if len(manifest) != 80:
        raise ValueError(f"Expected 80 Ottawa recordings across five families; found {len(manifest)}")
    records=[]
    for idx, rec in enumerate(manifest.itertuples(index=False), 1):
        sums={channel:{f:0.0 for f in RAW_FEATURES} for channel in OTTAWA_CHANNELS}
        windows=0; pending=np.empty((0,len(OTTAWA_CHANNELS)))
        for chunk in pd.read_csv(rec.file_path,usecols=list(OTTAWA_CHANNELS.values()),chunksize=CHUNK):
            block=chunk.to_numpy(dtype=np.float64)
            pending=np.concatenate((pending,block),axis=0)
            while len(pending)>=FS_OTT:
                window=pending[:FS_OTT];pending=pending[FS_OTT:]
                for j,channel in enumerate(OTTAWA_CHANNELS):
                    vals=feature_values(window[:,j],FS_OTT)
                    for k,v in vals.items():sums[channel][k]+=v
                windows+=1
        if len(pending)>=FS_OTT//2:
            for j,channel in enumerate(OTTAWA_CHANNELS):
                vals=feature_values(pending[:,j],FS_OTT)
                for k,v in vals.items():sums[channel][k]+=v
            windows+=1
        row={"recording_id":rec.recording_id,"label":rec.label,"load":rec.load,
             "profile":int(rec.profile),"speed_type":rec.speed_type,"n_windows":windows,
             "source_file":rec.file_path}
        for channel in OTTAWA_CHANNELS:
            row.update({f"{channel}__{k}":v/windows for k,v in sums[channel].items()})
        records.append(row)
        print(f"Ottawa {idx}/{len(manifest)} {rec.recording_id}",flush=True)
    result=pd.DataFrame(records)
    if result.recording_id.duplicated().any() or not np.isfinite(result.select_dtypes("number")).all().all():
        raise ValueError("Invalid or duplicate Ottawa recording-level features")
    return result

MCC_LABELS={"health":"H-H","broken_bar":"K-A","winding_L":"S-W","winding_H":"S-W",
    "voltage_unbalance_L":"V-U","bearing_inner_L":"F-B","bearing_outer_L":"F-B","bearing_ball_L":"F-B"}

def mcc_meta(path):
    stem=path.stem; parent=path.parent.name.lower()
    mode="speed_circulation" if "speed_circulation" in parent else "torque_circulation" if "torque_circulation" in parent else ""
    if not mode:raise ValueError(f"Cannot identify MCC5 mode for {path}")
    marker=f"_{mode}_"
    if marker not in stem:raise ValueError(f"Unexpected MCC5 filename: {path.name}")
    fault,condition=stem.split(marker,1)
    match=re.match(r"(\d+)Nm_(\d+)rpm(?:_|$)",condition)
    if fault not in MCC_LABELS or not match:raise ValueError(f"Unmapped MCC5 file {path.name}")
    sev="high" if fault.endswith("_H") else "low" if fault.endswith("_L") else "unspecified"
    return {"recording_id":f"{mode}__{stem}","label":MCC_LABELS[fault],"fault_detail":fault,
        "severity":sev,"mode":mode,"nominal_torque_nm":int(match.group(1)),
        "nominal_speed_rpm":int(match.group(2)),"source_file":str(path)}

def make_mcc_records():
    roots=[ROOT/"Dataset 2"/"Shared_Fault_Pilot",ROOT/"Dataset 2"/"Supplemental_Pilot"]
    files=sorted({p for root in roots for p in root.rglob("*.csv")})
    selected=[p for p in files if p.stem.split("_speed_circulation_")[0].split("_torque_circulation_")[0] in MCC_LABELS]
    if len(selected)!=96:raise ValueError(f"Expected 96 MCC5 pilot + supplemental files; found {len(selected)}")
    records=[]
    for idx,path in enumerate(selected,1):
        meta=mcc_meta(path)
        sums={channel:{f:0.0 for f in RAW_FEATURES} for channel in MCC_CHANNELS}
        pending=np.empty((0,len(MCC_CHANNELS)));windows=0; samples=0
        for chunk in pd.read_csv(path,header=None,usecols=[0,*MCC_CHANNELS.values()],chunksize=CHUNK):
            block=chunk.iloc[:,1:].to_numpy(dtype=np.float64);pending=np.concatenate((pending,block),axis=0);samples+=len(block)
            while len(pending)>=FS_MCC:
                window=pending[:FS_MCC];pending=pending[FS_MCC:]
                for j,channel in enumerate(MCC_CHANNELS):
                    vals=feature_values(window[:,j],FS_MCC)
                    for k,v in vals.items():sums[channel][k]+=v
                windows+=1
        if len(pending)>=FS_MCC//2:
            for j,channel in enumerate(MCC_CHANNELS):
                vals=feature_values(pending[:,j],FS_MCC)
                for k,v in vals.items():sums[channel][k]+=v
            windows+=1
        if samples!=1_152_000 or windows!=90:raise ValueError(f"Unexpected signal length/windows: {path.name}: {samples}/{windows}")
        row=meta|{"n_samples":samples,"n_windows":windows}
        for channel in MCC_CHANNELS:row.update({f"{channel}__{k}":v/windows for k,v in sums[channel].items()})
        records.append(row);print(f"MCC5 {idx}/{len(selected)} {path.name}",flush=True)
    result=pd.DataFrame(records)
    if result.recording_id.duplicated().any() or not np.isfinite(result.select_dtypes("number")).all().all():
        raise ValueError("Invalid or duplicate MCC5 recording-level features")
    return result

def zscore(x):
    sd=x.std(axis=0);return (x-x.mean(axis=0))/np.where(sd<1e-12,1.0,sd)

def sym_power(a,p):
    eig,vec=np.linalg.eigh((a+a.T)*.5);return (vec*np.maximum(eig,1e-3)**p)@vec.T

def coral(xs,xt):
    xs,xt=zscore(xs),zscore(xt)
    cs=np.cov(xs,rowvar=False)+1e-3*np.eye(xs.shape[1]);ct=np.cov(xt,rowvar=False)+1e-3*np.eye(xt.shape[1])
    return xs@sym_power(cs,-.5)@sym_power(ct,.5),xt

def columns(channels):return [f"{c}__{f}" for c in channels for f in RAW_FEATURES]

def fit_predict(model_name,model,xs,ys,xt,classes):
    if model_name=="XGBoost":
        ids={lab:i for i,lab in enumerate(classes)};counts=pd.Series(ys).value_counts()
        weights=np.array([len(ys)/(len(classes)*counts[y]) for y in ys],dtype=float)
        model.fit(xs,pd.Series(ys).map(ids).to_numpy(),sample_weight=weights)
        return np.asarray(classes)[np.asarray(model.predict(xt),dtype=int)]
    model.fit(xs,ys);return model.predict(xt)

def model_factory(name,method="source_only"):
    # CORAL has already standardized both domains; fit the SVM directly so the
    # target transform is not silently replaced by a source-only scaler.
    if name=="SVM_RBF" and method.startswith("CORAL"):
        return SVC(C=1.0,kernel="rbf",class_weight="balanced")
    return MODELS[name]()

def score(y,pred,classes):
    precision,recall,f1,_=precision_recall_fscore_support(y,pred,labels=classes,average="macro",zero_division=0)
    return {"accuracy":accuracy_score(y,pred),"macro_precision":precision,"macro_recall":recall,"macro_f1":f1}

def transfer_eval(a,b,classes,tag,configurations):
    score_rows=[];pred_rows=[];class_rows=[];matrix_rows=[]
    for o_channels,m_channels,config_name in configurations:
        feature_cols_o=columns(o_channels);feature_cols_m=columns(m_channels)
        for direction,source,target,source_cols,target_cols in (
            ("Ottawa_to_MCC5",a,b,feature_cols_o,feature_cols_m),
            ("MCC5_to_Ottawa",b,a,feature_cols_m,feature_cols_o)):
            source=source[source.label.isin(classes)].copy();target=target[target.label.isin(classes)].copy()
            for method in ("source_only","CORAL_unlabeled_target"):
                xs=source[source_cols].to_numpy();xt=target[target_cols].to_numpy()
                if method=="CORAL_unlabeled_target":xs,xt=coral(xs,xt)
                for name,factory in MODELS.items():
                    prediction=fit_predict(name,model_factory(name,method),xs,source.label.to_numpy(),xt,classes)
                    actual=target.label.to_numpy();metrics=score(actual,prediction,classes)
                    score_rows.append({"analysis":tag,"channel_configuration":config_name,"ottawa_channels":"+".join(o_channels),
                        "mcc5_channels":"+".join(m_channels),"direction":direction,"method":method,
                        "model":name,"n_train_recordings":len(source),"n_test_recordings":len(target),**metrics,
                        "target_labels_used_for_fit":False,"uses_unlabeled_target_distribution":method.startswith("CORAL")})
                    p,r,f,s=precision_recall_fscore_support(actual,prediction,labels=classes,zero_division=0)
                    for i,lab in enumerate(classes):class_rows.append({"analysis":tag,"channel_configuration":config_name,
                        "direction":direction,"method":method,"model":name,"class":lab,"precision":p[i],
                        "recall":r[i],"f1":f[i],"support":int(s[i])})
                    cm=confusion_matrix(actual,prediction,labels=classes)
                    for i,actual_label in enumerate(classes):
                        for j,predicted_label in enumerate(classes):matrix_rows.append({"analysis":tag,
                            "channel_configuration":config_name,"direction":direction,"method":method,"model":name,
                            "actual":actual_label,"predicted":predicted_label,"count":int(cm[i,j])})
                    for (_,rec),pr in zip(target.iterrows(),prediction):pred_rows.append({"analysis":tag,
                        "channel_configuration":config_name,"direction":direction,"method":method,"model":name,
                        "recording_id":rec.recording_id,"label":rec.label,"predicted":pr,"correct":rec.label==pr,
                        "fault_detail":rec.get("fault_detail",""),"severity":rec.get("severity",""),
                        "mode":rec.get("mode",""),"load":rec.get("load","")})
                    print(f"Transfer {tag}/{config_name}/{direction}/{method}/{name}: {metrics['macro_f1']:.3f}",flush=True)
    return pd.DataFrame(score_rows),pd.DataFrame(pred_rows),pd.DataFrame(class_rows),pd.DataFrame(matrix_rows)

def target_group_eval(a,b,classes,configs):
    rows=[]
    for o_channels,m_channels,name in configs:
        ocols,mcols=columns(o_channels),columns(m_channels)
        for direction,source,targets,scols,tcols in (
            ("Ottawa_to_MCC5",a,[(f"MCC5_{g}",df) for g,df in b.groupby("mode")],ocols,mcols),
            ("MCC5_to_Ottawa",b,[(f"Ottawa_{g}",df) for g,df in a.groupby("load")],mcols,ocols)):
            for group,target in targets:
                for method in ("source_only","CORAL_unlabeled_target"):
                    xs=source[scols].to_numpy();xt=target[tcols].to_numpy()
                    if method.startswith("CORAL"):xs,xt=coral(xs,xt)
                    for model_name,factory in MODELS.items():
                        pred=fit_predict(model_name,model_factory(model_name,method),xs,source.label.to_numpy(),xt,classes)
                        metrics=score(target.label.to_numpy(),pred,classes)
                        rows.append({"channel_configuration":name,"direction":direction,"target_group":group,
                            "method":method,"model":model_name,"n_train_recordings":len(source),
                            "n_test_recordings":len(target),**metrics})
    return pd.DataFrame(rows)

def grouped_folds(df,dataset):
    if dataset=="Ottawa":
        return [(f"profile_{int(g)}",df[df.profile!=g],df[df.profile==g]) for g in sorted(df.profile.unique())]
    folds=[]
    for mode in sorted(df["mode"].unique()):
        part=df[df["mode"]==mode];groupcol="nominal_speed_rpm" if mode=="speed_circulation" else "nominal_torque_nm"
        for value in sorted(part[groupcol].unique()):folds.append((f"{mode}_{groupcol}_{value}",part[part[groupcol]!=value],part[part[groupcol]==value]))
    return folds

def within_eval(a,b,classes):
    rows=[];pred_rows=[]
    for dataset,df,chsets in (("Ottawa",a,[(c,) for c in OTTAWA_CHANNELS]+[("ACC1","ACC2","ACC3")]),
                              ("MCC5",b,[(c,) for c in MCC_CHANNELS]+[("X","Y","Z")])):
        for channels in chsets:
            cols=columns(channels)
            for fold,train,test in grouped_folds(df,dataset):
                for model_name,factory in MODELS.items():
                    pred=fit_predict(model_name,factory(),train[cols].to_numpy(),train.label.to_numpy(),test[cols].to_numpy(),classes)
                    metrics=score(test.label.to_numpy(),pred,classes)
                    rows.append({"dataset":dataset,"channel_set":"+".join(channels),"fold":fold,"model":model_name,
                                 "n_train_recordings":len(train),"n_test_recordings":len(test),**metrics})
                    for (_,rec),guess in zip(test.iterrows(),pred):pred_rows.append({"dataset":dataset,
                        "channel_set":"+".join(channels),"fold":fold,"model":model_name,
                        "recording_id":rec.recording_id,"label":rec.label,"predicted":guess,
                        "correct":rec.label==guess})
    return pd.DataFrame(rows),pd.DataFrame(pred_rows)

def main():
    OUT.mkdir(exist_ok=True)
    outputs=["ottawa_multisensor_recording_features.csv","mcc5_multiaxis_recording_features.csv",
        "four_class_channel_transfer_scores.csv","four_class_channel_transfer_predictions.csv",
        "four_class_channel_transfer_classwise.csv","four_class_channel_transfer_confusions.csv","five_class_transfer_scores.csv",
        "five_class_transfer_predictions.csv","five_class_transfer_classwise.csv",
        "five_class_transfer_confusions.csv","five_class_target_group_scores.csv","five_class_within_grouped_fold_scores.csv",
        "five_class_within_grouped_predictions.csv","five_class_within_grouped_summary.csv",
        "winding_severity_recall.csv","protocol_and_data_audit.md"]
    feature_paths=[OUT/outputs[0],OUT/outputs[1]]
    if all(p.exists() for p in feature_paths):
        a=pd.read_csv(feature_paths[0]);b=pd.read_csv(feature_paths[1])
    elif any(p.exists() for p in feature_paths):
        raise FileExistsError("Only one expanded feature table exists; resolve it before resuming")
    else:
        a=make_ottawa_records();b=make_mcc_records()
        a.to_csv(feature_paths[0],index=False);b.to_csv(feature_paths[1],index=False)
    four_a=a[a.label.isin(CLASSES_4)].copy();four_b=b[(b.label.isin(CLASSES_4))&(~b.fault_detail.eq("winding_H"))].copy()
    configs4=[((oc,),(mc,),f"Ottawa_{oc}__MCC5_{mc}") for oc in OTTAWA_CHANNELS for mc in MCC_CHANNELS]
    configs4.append((("ACC1","ACC2","ACC3"),("X","Y","Z"),"all_three_channels_each_dataset"))
    if not all((OUT/outputs[i]).exists() for i in range(2,6)):
        if any((OUT/outputs[i]).exists() for i in range(2,6)):raise FileExistsError("Partial four-class transfer bundle exists")
        s,p,c,cm=transfer_eval(four_a,four_b,CLASSES_4,"four_class_channel_sensitivity",configs4)
        s.to_csv(OUT/outputs[2],index=False);p.to_csv(OUT/outputs[3],index=False);c.to_csv(OUT/outputs[4],index=False);cm.to_csv(OUT/outputs[5],index=False)
    five_a=a[a.label.isin(CLASSES_5)].copy();five_b=b[(b.label.isin(CLASSES_5))&(~b.fault_detail.eq("winding_H"))].copy()
    if len(five_a)!=80 or len(five_b)!=84:raise ValueError(f"Expected 80 Ottawa/84 MCC5 five-class rows; found {len(five_a)}/{len(five_b)}")
    configs5=[((oc,),(mc,),f"Ottawa_{oc}__MCC5_{mc}") for oc in OTTAWA_CHANNELS for mc in MCC_CHANNELS]
    configs5.append((("ACC1","ACC2","ACC3"),("X","Y","Z"),"all_three_channels_each_dataset"))
    if not all((OUT/outputs[i]).exists() for i in range(6,10)):
        if any((OUT/outputs[i]).exists() for i in range(6,10)):raise FileExistsError("Partial five-class transfer bundle exists")
        s,p,c,cm=transfer_eval(five_a,five_b,CLASSES_5,"five_class_including_low_severity_bearing",configs5)
        s.to_csv(OUT/outputs[6],index=False);p.to_csv(OUT/outputs[7],index=False);c.to_csv(OUT/outputs[8],index=False);cm.to_csv(OUT/outputs[9],index=False)
    if not (OUT/outputs[10]).exists():target_group_eval(five_a,five_b,CLASSES_5,configs5).to_csv(OUT/outputs[10],index=False)
    within_bundle=[OUT/outputs[i] for i in (11,12,13)]
    if not all(p.exists() for p in within_bundle):
        if any(p.exists() for p in within_bundle):raise FileExistsError("Partial grouped-validation bundle exists")
        within_scores,within_predictions=within_eval(five_a,five_b,CLASSES_5)
        within_scores.to_csv(within_bundle[0],index=False);within_predictions.to_csv(within_bundle[1],index=False)
        pooled=[]
        for keys,group in within_predictions.groupby(["dataset","channel_set","model"]):
            q=score(group.label.to_numpy(),group.predicted.to_numpy(),CLASSES_5)
            pooled.append({"dataset":keys[0],"channel_set":keys[1],"model":keys[2],"n_recordings":group.recording_id.nunique(),**q})
        summary=within_scores.groupby(["dataset","channel_set","model"],as_index=False).agg(
            folds=("fold","nunique"),mean_fold_accuracy=("accuracy","mean"),sd_fold_accuracy=("accuracy","std"),
            mean_fold_macro_f1=("macro_f1","mean"),sd_fold_macro_f1=("macro_f1","std"))
        summary=summary.merge(pd.DataFrame(pooled),on=["dataset","channel_set","model"],how="left")
        summary.to_csv(within_bundle[2],index=False)
    # Severity sensitivity is a fixed Ottawa-trained cross-domain test; compare only the
    # held-out MCC5 winding-class recall on low versus high severity recordings.
    severity_path=OUT/outputs[14]
    sev=[];wind_low=four_b.copy();wind_high=b[(b.label.isin(CLASSES_4))&b.fault_detail.eq("winding_H")].copy()
    wind_high_target=pd.concat([four_b[four_b.fault_detail.ne("winding_L")],wind_high],ignore_index=True)
    for oc in OTTAWA_CHANNELS:
        cols=columns((oc,));xs=four_a[cols].to_numpy();
        for method in ("source_only","CORAL_unlabeled_target"):
            for band,target in (("low",wind_low),("high",wind_high_target)):
                xsrc,xte=xs,target[columns(("X",))].to_numpy()
                if method.startswith("CORAL"):xsrc,xte=coral(xsrc,xte)
                for name,factory in MODELS.items():
                    pred=fit_predict(name,model_factory(name,method),xsrc,four_a.label.to_numpy(),xte,CLASSES_4)
                    mask=target.label.to_numpy()=="S-W";actual=target.label.to_numpy()[mask];guess=pred[mask]
                    sev.append({"ottawa_channel":oc,"method":method,"model":name,"mcc5_winding_severity":band,
                                "n_winding_recordings":int(mask.sum()),"winding_recall":float(np.mean(guess=="S-W"))})
    if not severity_path.exists():pd.DataFrame(sev).to_csv(severity_path,index=False)
    audit="""# Expanded study: protocol and data audit (10 October 2026)\n\n## Frozen protocol\n\n- Experimental unit is one original recording; all windows from a recording are averaged before fitting or scoring.\n- Ottawa sensor columns read from the local dataset: ACC1 (CSV column 1), ACC2 (column 3), and ACC3 (column 4). Acoustic (column 2) and temperature (column 5) are excluded from cross-dataset comparisons because MCC5 does not provide matched modalities.\n- MCC5 vibration X/Y/Z are read from observed CSV columns 4/5/6 (one-based), after timestamp, key-phase, and torque. The repository documents motor-drive-end horizontal radial, axial, and vertical radial vibration; the local files include an initial timestamp column that is absent from the repository's stated eight-channel layout. The selected data columns match the documented order after that timestamp.\n- Core four-class MCC5 set: health, broken_bar, winding_L, voltage_unbalance_L (12 files per label). The selected pilot therefore already contained every file for these four available labels in the downloaded archive.\n- Expanded five-class sensitivity: add all 36 low-severity single-bearing files (12 each inner/outer/ball) under one coarse bearing-family label; Ottawa has its general faulty-bearing class. Do not describe this as identical bearing subtype/severity.\n- Separate severity sensitivity: test 12 MCC5 winding_H recordings against Ottawa winding training; do not merge this severity condition into the balanced primary 4-class table.\n- Fixed RBF-SVM, Random Forest, and XGBoost settings; class-weighted XGBoost for expanded 5-class runs; no target labels used for fitting. CORAL uses unlabeled target feature batches and is transductive.\n- ACC1/2/3 are separately compared against MCC5 X/Y/Z in all 9 channel pairings; a three-channel concatenation is an additional sensitivity check. Axis labels describe each dataset only and are not treated as physically equivalent installations.\n\n## Provenance notes\n\nThe downloaded MCC5 archive lists 288 files while the dataset article/repository describes 282. This expanded subset uses low-severity single-bearing categories, each with 12 archive files, and avoids the known inner_H/outer_H six-file discrepancy. The local archive has 9 CSV columns (timestamp + eight signals); public documentation describes eight signals without a timestamp. The time step and selected channel sequence were checked, but this file-layout discrepancy should remain explicit in any paper.\n\n## Interpretation constraint\n\nAll new sensor/family comparisons are exploratory because target samples are small, there is one dataset per test rig, fault mappings are coarse, and multiple channel/model comparisons are made. No acceptance or novelty guarantee follows from these analyses.\n"""
    if not (OUT/outputs[15]).exists():(OUT/outputs[15]).write_text(audit,encoding="utf-8")
    print("Outputs saved to",OUT)

if __name__=="__main__":main()
