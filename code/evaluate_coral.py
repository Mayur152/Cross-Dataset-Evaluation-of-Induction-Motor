"""Transductive, unlabeled-target CORAL baseline for two-way dataset transfer."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

W=Path(__file__).resolve().parents[1] / "data"
OUT=W/"cross_dataset_coral_scores.csv"
CLASSWISE=W/"cross_dataset_coral_classwise.csv"
PRED=W/"cross_dataset_coral_predictions.csv"
COLS=["mean","std","rms","variance","peak_abs","peak_to_peak","skewness","kurtosis_excess",
      "crest_factor","dominant_frequency_hz","dominant_amplitude","spectral_centroid_hz","spectral_energy"]
CLASSES=["H-H","K-A","S-W","V-U"]
MODELS={
 "SVM_RBF":lambda: SVC(C=1.0,kernel="rbf",class_weight="balanced"),
 "Random_Forest":lambda: RandomForestClassifier(n_estimators=500,min_samples_leaf=2,max_features="sqrt",
   class_weight="balanced_subsample",random_state=42,n_jobs=-1),
 "XGBoost":lambda: XGBClassifier(n_estimators=300,max_depth=3,learning_rate=0.05,subsample=0.8,colsample_bytree=0.8,
   reg_lambda=1.0,objective="multi:softprob",eval_metric="mlogloss",tree_method="hist",n_jobs=4,random_state=42),
}

def zscore_domain(x):
    mu=x.mean(axis=0); sd=x.std(axis=0)
    sd=np.where(sd<1e-12,1.0,sd)
    return (x-mu)/sd

def sym_power(a,power,floor=1e-3):
    eig,vec=np.linalg.eigh((a+a.T)*0.5)
    return (vec*np.maximum(eig,floor)**power)@vec.T

def coral(x_source,x_target):
    """Align source covariance to target covariance after domainwise z-scoring."""
    xs=zscore_domain(x_source); xt=zscore_domain(x_target)
    cs=np.cov(xs,rowvar=False)+1e-3*np.eye(xs.shape[1])
    ct=np.cov(xt,rowvar=False)+1e-3*np.eye(xt.shape[1])
    xs_aligned=xs@sym_power(cs,-0.5)@sym_power(ct,0.5)
    return xs_aligned,xt

def main():
    if any(p.exists() for p in (OUT,CLASSWISE,PRED)):
        raise FileExistsError("Refusing to overwrite existing CORAL outputs")
    a=pd.read_csv(W/"ottawa_shared_recording_features.csv")
    b=pd.read_csv(W/"mcc5_pilot_recording_features.csv")
    score=[]; cw=[]; pr=[]
    for direction,src,tgt in (("Ottawa_to_MCC5",a,b),("MCC5_to_Ottawa",b,a)):
        xs,xt=coral(src[COLS].to_numpy(),tgt[COLS].to_numpy())
        ys=src.label.to_numpy(); yt=tgt.label.to_numpy()
        for name,factory in MODELS.items():
            model=factory()
            if name=="XGBoost":
                ids={c:i for i,c in enumerate(CLASSES)}
                model.fit(xs,pd.Series(ys).map(ids).to_numpy())
                yhat=np.asarray(CLASSES)[np.asarray(model.predict(xt),dtype=int)]
            elif name=="SVM_RBF":
                # CORAL inputs are already domain-standardized; don't refit a source-only scaler.
                model.fit(xs,ys); yhat=model.predict(xt)
            else:
                model.fit(xs,ys); yhat=model.predict(xt)
            p,r,f,s=precision_recall_fscore_support(yt,yhat,labels=CLASSES,average="macro",zero_division=0)
            score.append({"direction":direction,"method":"CORAL; source and unlabeled target domainwise z-score, then source covariance alignment",
                "model":name,"n_train_recordings":len(src),"n_test_recordings":len(tgt),"accuracy":accuracy_score(yt,yhat),
                "macro_precision":p,"macro_recall":r,"macro_f1":f,
                "target_labels_used_for_fit":False,"uses_unlabeled_target_feature_distribution":True})
            pp,rr,ff,ss=precision_recall_fscore_support(yt,yhat,labels=CLASSES,zero_division=0)
            for i,lab in enumerate(CLASSES):
                cw.append({"direction":direction,"model":name,"class":lab,"precision":pp[i],"recall":rr[i],"f1":ff[i],"support":int(ss[i])})
            for (_,rec),pred in zip(tgt.iterrows(),yhat):
                pr.append({"direction":direction,"model":name,"recording_id":rec.recording_id,"label":rec.label,
                    "predicted":pred,"correct":bool(rec.label==pred)})
            print(f"Done CORAL / {direction} / {name}",flush=True)
    pd.DataFrame(score).to_csv(OUT,index=False);pd.DataFrame(cw).to_csv(CLASSWISE,index=False);pd.DataFrame(pr).to_csv(PRED,index=False)
    print(pd.DataFrame(score).to_string(index=False));print(f"Saved CORAL outputs in {W}")

if __name__=="__main__":main()
