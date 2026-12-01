"""Publication-style figures for outputs from Codes/sensor_expansion.py."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1] / "data" / "expanded_study_2026"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,"axes.spines.right":False})

def main():
    transfer=pd.read_csv(ROOT/"five_class_transfer_scores.csv")
    fig,axes=plt.subplots(1,4,figsize=(14,4.2),constrained_layout=True)
    directions=["Ottawa_to_MCC5","MCC5_to_Ottawa"]
    methods=["source_only","CORAL_unlabeled_target"]
    pairs=[(f"ACC{i}",axis) for i in (1,2,3) for axis in ("X","Y","Z")]
    vmin=float(transfer.macro_f1.min());vmax=float(transfer.macro_f1.max())
    for ax,(direction,method) in zip(axes,[(d,m) for d in directions for m in methods]):
        sub=transfer[(transfer.direction==direction)&(transfer.method==method)&
                     (transfer.channel_configuration!="all_three_channels_each_dataset")]
        mat=np.zeros((3,3))
        for i,acc in enumerate(("ACC1","ACC2","ACC3")):
            for j,axis in enumerate(("X","Y","Z")):
                rows=sub[(sub.ottawa_channels==acc)&(sub.mcc5_channels==axis)]
                mat[i,j]=rows.macro_f1.mean()
        im=ax.imshow(mat,vmin=vmin,vmax=vmax,cmap="viridis",aspect="auto")
        ax.set_xticks(range(3),["X","Y","Z"]);ax.set_yticks(range(3),["ACC1","ACC2","ACC3"])
        ax.set_xlabel("MCC5 vibration axis")
        ax.set_ylabel("Ottawa sensor" if ax in (axes[0],axes[2]) else "")
        ax.set_title(direction.replace("_to_"," → ")+"\n"+method.replace("_"," "))
        for i in range(3):
            for j in range(3):ax.text(j,i,f"{mat[i,j]:.2f}",ha="center",va="center",color="white" if mat[i,j]<(vmin+vmax)/2 else "black")
    fig.colorbar(im,ax=axes,shrink=.83,label="Mean macro F1 across three fixed models")
    fig.suptitle("Five-family cross-dataset transfer by sensor-channel pairing",fontsize=13)
    fig.savefig(ROOT/"sensor_channel_transfer_heatmap.png",dpi=220,bbox_inches="tight");plt.close(fig)

    within=pd.read_csv(ROOT/"five_class_within_grouped_summary.csv")
    fig,axes=plt.subplots(1,2,figsize=(11,4.2),constrained_layout=True)
    for ax,dataset in zip(axes,("Ottawa","MCC5")):
        sub=within[within.dataset==dataset]
        order=["ACC1","ACC2","ACC3","ACC1+ACC2+ACC3"] if dataset=="Ottawa" else ["X","Y","Z","X+Y+Z"]
        models=["SVM_RBF","Random_Forest","XGBoost"]
        xpos=np.arange(len(order));width=.23
        for k,model in enumerate(models):
            vals=[]
            for channel_set in order:
                g=sub[(sub.channel_set==channel_set)&(sub.model==model)]
                vals.append(float(g.macro_f1.iloc[0]) if len(g) else np.nan)
            ax.bar(xpos+(k-1)*width,vals,width,label=model.replace("_"," "))
        ax.set_xticks(xpos,order);ax.set_ylim(0,1);ax.set_ylabel("Pooled macro F1")
        ax.set_title(dataset+" grouped condition holdouts");ax.grid(axis="y",alpha=.22)
    axes[1].legend(frameon=False,fontsize=8)
    fig.suptitle("Within-dataset performance by vibration sensor set (five families)",fontsize=13)
    fig.savefig(ROOT/"within_dataset_sensor_comparison.png",dpi=220,bbox_inches="tight");plt.close(fig)

    sev=pd.read_csv(ROOT/"winding_severity_recall.csv")
    sub=sev[sev.method=="source_only"]
    fig,axes=plt.subplots(1,3,figsize=(10,3.8),sharey=True,constrained_layout=True)
    for ax,model in zip(axes,["SVM_RBF","Random_Forest","XGBoost"]):
        g=sub[sub.model==model];x=np.arange(3);w=.35
        low=[g[(g.ottawa_channel==c)&(g.mcc5_winding_severity=="low")].winding_recall.iloc[0] for c in ("ACC1","ACC2","ACC3")]
        high=[g[(g.ottawa_channel==c)&(g.mcc5_winding_severity=="high")].winding_recall.iloc[0] for c in ("ACC1","ACC2","ACC3")]
        ax.bar(x-w/2,low,w,label="MCC5 winding L");ax.bar(x+w/2,high,w,label="MCC5 winding H")
        ax.set_xticks(x,["ACC1","ACC2","ACC3"]);ax.set_title(model.replace("_"," "));ax.set_ylim(0,1);ax.grid(axis="y",alpha=.2)
    axes[0].set_ylabel("Winding-class recall");axes[-1].legend(frameon=False,fontsize=8)
    fig.suptitle("Ottawa-trained classifier: target winding recall by MCC5 severity",fontsize=12)
    fig.savefig(ROOT/"mcc5_winding_severity_recall.png",dpi=220,bbox_inches="tight");plt.close(fig)
    print("Saved three figures in",ROOT)

if __name__=="__main__":main()
