"""Predeclared amplitude-independent descriptor ablation for external transfer.

The descriptor set excludes mean and amplitude/energy level measures. It is set
before the experiment from physical motivation, rather than selected using
target fault labels. CORAL rows use target feature values, never target labels.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

W=Path(__file__).resolve().parents[1] / "data"
OUT=W/"shape_frequency_ablation_scores.csv"
PRED=W/"shape_frequency_ablation_predictions.csv"
FULL=["mean","std","rms","variance","peak_abs","peak_to_peak","skewness","kurtosis_excess","crest_factor","dominant_frequency_hz","dominant_amplitude","spectral_centroid_hz","spectral_energy"]
SHAPE_FREQ=["skewness","kurtosis_excess","crest_factor","dominant_frequency_hz","spectral_centroid_hz"]
CLASSES=["H-H","K-A","S-W","V-U"]

def factories():
    return {"SVM_RBF":lambda:SVC(C=1.0,kernel="rbf",class_weight="balanced"),
      "Random_Forest":lambda:RandomForestClassifier(n_estimators=500,min_samples_leaf=2,max_features="sqrt",class_weight="balanced_subsample",random_state=42,n_jobs=-1),
      "XGBoost":lambda:XGBClassifier(n_estimators=300,max_depth=3,learning_rate=.05,subsample=.8,colsample_bytree=.8,reg_lambda=1.0,objective="multi:softprob",eval_metric="mlogloss",tree_method="hist",n_jobs=4,random_state=42)}

def zscore(x):
    return (x-x.mean(0))/np.where(x.std(0)<1e-12,1,x.std(0))
def power(a,p):
    val,vec=np.linalg.eigh((a+a.T)*.5)
    return (vec*np.maximum(val,1e-3)**p)@vec.T
def coral(xs,xt):
    xs,xt=zscore(xs),zscore(xt)
    cs=np.cov(xs,rowvar=False)+1e-3*np.eye(xs.shape[1]);ct=np.cov(xt,rowvar=False)+1e-3*np.eye(xt.shape[1])
    return xs@power(cs,-.5)@power(ct,.5),xt
def main():
    if OUT.exists() or PRED.exists():raise FileExistsError("Refusing to overwrite ablation outputs")
    a=pd.read_csv(W/"ottawa_shared_recording_features.csv");b=pd.read_csv(W/"mcc5_pilot_recording_features.csv")
    rows=[];preds=[]
    for feature_set,cols in (("full_13_features",FULL),("shape_frequency_5_features",SHAPE_FREQ)):
      for direction,src,tgt in (("Ottawa_to_MCC5",a,b),("MCC5_to_Ottawa",b,a)):
        for method in ("source_only","CORAL_unlabeled_target"):
          xs,xt=src[cols].to_numpy(),tgt[cols].to_numpy()
          if method=="source_only":
            scaler=StandardScaler().fit(xs);xs,xt=scaler.transform(xs),scaler.transform(xt)
          else:xs,xt=coral(xs,xt)
          for name,factory in factories().items():
            model=factory(); y=src.label.to_numpy();actual=tgt.label.to_numpy()
            if name=="XGBoost":
              code={c:i for i,c in enumerate(CLASSES)};model.fit(xs,pd.Series(y).map(code).to_numpy());estimated=np.asarray(CLASSES)[np.asarray(model.predict(xt),dtype=int)]
            else:model.fit(xs,y);estimated=model.predict(xt)
            p,r,f,_=precision_recall_fscore_support(actual,estimated,labels=CLASSES,average="macro",zero_division=0)
            rows.append({"feature_set":feature_set,"features":";".join(cols),"direction":direction,"method":method,"model":name,"n_features":len(cols),"accuracy":accuracy_score(actual,estimated),"macro_precision":p,"macro_recall":r,"macro_f1":f,"target_labels_used_for_fit":False,"uses_unlabeled_target_features":method=="CORAL_unlabeled_target"})
            for (_,rec),estimate in zip(tgt.iterrows(),estimated):preds.append({"feature_set":feature_set,"direction":direction,"method":method,"model":name,"recording_id":rec.recording_id,"label":rec.label,"predicted":estimate,"correct":bool(rec.label==estimate)})
            print(f"Done {feature_set} / {direction} / {method} / {name}",flush=True)
    pd.DataFrame(rows).to_csv(OUT,index=False);pd.DataFrame(preds).to_csv(PRED,index=False)
    print(pd.DataFrame(rows).to_string(index=False))
if __name__=="__main__":main()
