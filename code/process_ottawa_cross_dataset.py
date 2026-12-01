"""Build current-path manifest and comparable raw/normalized Ottawa features."""
from pathlib import Path
import csv
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "raw" / "ottawa"
CODE = ROOT / "Codes"
OUT = ROOT / "Work"
FS = 42_000
WINDOW = FS
CHUNK_ROWS = 100_000
LABEL_MAP = {"H_H":"H-H","R_U":"R-U","R_M":"R-M","S_W":"S-W","V_U":"V-U","B_R":"B-R","K_A":"K-A","F_B":"F-B"}
SHARED = {"H-H", "K-A", "V-U", "S-W"}


def features(x, fs):
    x = np.asarray(x, dtype=np.float64)
    mean = float(x.mean()); centered = x - mean
    variance = float(np.mean(centered * centered)); std = float(np.sqrt(variance))
    rms = float(np.sqrt(np.mean(x * x))); peak = float(np.max(np.abs(x)))
    skew = float(np.mean(centered ** 3) / std ** 3) if std else 0.0
    kurt = float(np.mean(centered ** 4) / variance ** 2 - 3) if variance else 0.0
    spectrum = np.abs(np.fft.rfft(centered)); spectrum[0] = 0
    freqs = np.fft.rfftfreq(len(x), d=1 / fs); dom = int(np.argmax(spectrum)); mag_sum = float(spectrum.sum())
    return {
        "mean":mean,"std":std,"rms":rms,"variance":variance,"peak_abs":peak,
        "peak_to_peak":float(np.ptp(x)),"skewness":skew,"kurtosis_excess":kurt,
        "crest_factor":peak/rms if rms else 0.0,"dominant_frequency_hz":float(freqs[dom]),
        "dominant_amplitude":float(spectrum[dom]/len(x)),
        "spectral_centroid_hz":float(np.dot(freqs,spectrum)/mag_sum) if mag_sum else 0.0,
        "spectral_energy":float(np.sum(spectrum*spectrum)/(len(x)**2)),
    }


def current_manifest():
    dirs = [p for p in DATASET.glob("University of Ottawa Electric Motor Dataset*") if p.is_dir()]
    if len(dirs) != 1:
        raise RuntimeError(f"Expected one Ottawa dataset folder in {DATASET}, found {len(dirs)}")
    files = sorted((dirs[0] / "2_CSV_Data_Files").glob("*/*.csv"))
    if len(files) != 128:
        raise RuntimeError(f"Expected 128 Ottawa CSVs, found {len(files)}")
    rows=[]
    for f in files:
        tok=f.stem.split("_"); code="_".join(tok[:2]); profile=int(tok[2]); load=int(tok[3])
        rows.append({"recording_id":f.stem,"label":LABEL_MAP[code],"load":"loaded" if load else "unloaded",
                     "profile":profile,"speed_type":"constant" if profile<=4 else "variable",
                     "sampling_rate_hz":FS,"file_path":str(f),"file_size_bytes":f.stat().st_size})
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(exist_ok=True)
    manifest_path=OUT/"recording_manifest_current_paths.csv"
    window_path=OUT/"ottawa_shared_window_features.csv"
    record_path=OUT/"ottawa_shared_recording_features.csv"
    if any(x.exists() for x in (window_path,record_path)):
        raise FileExistsError("Refusing to overwrite an existing feature output")
    manifest=current_manifest()
    if manifest_path.exists():
        existing = pd.read_csv(manifest_path)
        if list(existing.columns) != list(manifest.columns) or len(existing) != len(manifest) or not existing.equals(manifest):
            raise ValueError(f"Existing manifest differs from current dataset inventory: {manifest_path}")
    else:
        manifest.to_csv(manifest_path,index=False)
    names=list(features(np.ones(WINDOW),FS)); fields=names+[f"ampnorm_{n}" for n in names]+[
        "recording_id","label","load","profile","speed_type","window_index","sample_count"]
    with window_path.open("w",newline="",encoding="utf-8") as out:
        writer=csv.DictWriter(out,fieldnames=fields);writer.writeheader()
        for i,rec in manifest.iterrows():
            if rec.label not in SHARED: continue
            pending=np.empty(0,dtype=np.float64); win=0; n=0
            for frame in pd.read_csv(rec.file_path,usecols=[0],chunksize=CHUNK_ROWS):
                sig=frame.iloc[:,0].to_numpy(dtype=np.float64);n+=len(sig);pending=np.concatenate((pending,sig))
                while len(pending)>=WINDOW:
                    x=pending[:WINDOW];pending=pending[WINDOW:]
                    raw=features(x,FS);rms_ac=float(np.sqrt(np.mean((x-x.mean())**2)))
                    xn=(x-x.mean())/rms_ac if rms_ac else x-x.mean(); norm=features(xn,FS)
                    row=raw|{f"ampnorm_{k}":v for k,v in norm.items()}|{
                        "recording_id":rec.recording_id,"label":rec.label,"load":rec.load,
                        "profile":int(rec.profile),"speed_type":rec.speed_type,
                        "window_index":win,"sample_count":WINDOW}
                    writer.writerow(row);win+=1
            if len(pending)>=WINDOW//2:
                raw=features(pending,FS);rms_ac=float(np.sqrt(np.mean((pending-pending.mean())**2)))
                xn=(pending-pending.mean())/rms_ac if rms_ac else pending-pending.mean();norm=features(xn,FS)
                row=raw|{f"ampnorm_{k}":v for k,v in norm.items()}|{
                    "recording_id":rec.recording_id,"label":rec.label,"load":rec.load,
                    "profile":int(rec.profile),"speed_type":rec.speed_type,
                    "window_index":win,"sample_count":len(pending)}
                writer.writerow(row);win+=1
            print(f"[{i+1}/128] {rec.recording_id}: {n} samples, {win} windows",flush=True)
    win_df=pd.read_csv(window_path)
    features_all=names+[f"ampnorm_{n}" for n in names]
    groups=["recording_id","label","load","profile","speed_type"]
    win_df.groupby(groups,as_index=False)[features_all].mean().to_csv(record_path,index=False)
    print(f"Saved current-path manifest: {manifest_path}")
    print(f"Saved {len(win_df)} Ottawa windows / {len(pd.read_csv(record_path))} recording rows")
    print(f"Feature outputs: {window_path} ; {record_path}")


if __name__=="__main__":main()
