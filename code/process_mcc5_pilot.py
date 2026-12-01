"""Extract comparable recording-level ACC-X features from the MCC5 pilot.

The script reads only the presumed vibration-X column (column index 3 in the
observed 9-column CSV: time + eight measured channels), using the published
12.8 kHz sample rate. The channel order must be checked against the dataset
documentation before treating these results as final.

For each 1-second window, it stores both raw features and a simple
instance-normalized variant (demean, then divide by window RMS). The latter is
an amplitude-normalization ablation, not a claimed solution.
"""
from pathlib import Path
import csv
import re
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "data" / "raw" / "Shared_Fault_Pilot"
OUT = ROOT / "Work"
FS = 12_800
WINDOW = FS
CHUNK_ROWS = 100_000
VIBRATION_X_COLUMN = 3
LABELS = {
    "health": "H-H",
    "broken_bar": "K-A",
    "voltage_unbalance_L": "V-U",
    "winding_L": "S-W",
}


def features(x, fs):
    x = np.asarray(x, dtype=np.float64)
    mean = float(x.mean())
    centered = x - mean
    variance = float(np.mean(centered * centered))
    std = float(np.sqrt(variance))
    rms = float(np.sqrt(np.mean(x * x)))
    peak = float(np.max(np.abs(x)))
    skew = float(np.mean(centered ** 3) / (std ** 3)) if std else 0.0
    kurt = float(np.mean(centered ** 4) / (variance ** 2) - 3) if variance else 0.0
    spectrum = np.abs(np.fft.rfft(centered))
    spectrum[0] = 0
    freqs = np.fft.rfftfreq(len(x), d=1 / fs)
    dominant = int(np.argmax(spectrum))
    mag_sum = float(spectrum.sum())
    return {
        "mean": mean, "std": std, "rms": rms, "variance": variance,
        "peak_abs": peak, "peak_to_peak": float(np.ptp(x)),
        "skewness": skew, "kurtosis_excess": kurt,
        "crest_factor": peak / rms if rms else 0.0,
        "dominant_frequency_hz": float(freqs[dominant]),
        "dominant_amplitude": float(spectrum[dominant] / len(x)),
        "spectral_centroid_hz": float(np.dot(freqs, spectrum) / mag_sum) if mag_sum else 0.0,
        "spectral_energy": float(np.sum(spectrum * spectrum) / (len(x) ** 2)),
    }


def metadata(path):
    stem = path.stem
    parent = path.parent.name.lower()
    mode = "speed_circulation" if "speed_circulation" in parent else "torque_circulation"
    prefix = f"_{mode}_"
    if prefix not in stem:
        raise ValueError(f"Unexpected MCC5 filename: {path.name}")
    fault, condition = stem.split(prefix, 1)
    m = re.match(r"(\d+)Nm_(\d+)rpm(?:_|$)", condition)
    if not m:
        raise ValueError(f"Cannot parse torque/speed from: {path.name}")
    return {
        "recording_id": f"{mode}__{stem}",
        "label": LABELS[fault],
        "mcc5_fault_label": fault,
        "mode": mode,
        "nominal_torque_nm": int(m.group(1)),
        "nominal_speed_rpm": int(m.group(2)),
        "source_file": path.name,
    }


def main():
    if not PILOT.exists():
        raise FileNotFoundError(PILOT)
    if not OUT.exists():
        raise FileNotFoundError(OUT)
    window_path = OUT / "mcc5_pilot_window_features.csv"
    recording_path = OUT / "mcc5_pilot_recording_features.csv"
    for path in (window_path, recording_path):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite {path}")

    files = sorted(PILOT.rglob("*.csv"))
    if len(files) != 48:
        raise ValueError(f"Expected 48 pilot CSV files, found {len(files)}")
    raw_names = list(features(np.ones(WINDOW), FS))
    fields = raw_names + [f"ampnorm_{name}" for name in raw_names] + [
        "recording_id", "label", "mcc5_fault_label", "mode", "nominal_torque_nm",
        "nominal_speed_rpm", "source_file", "window_index", "sample_count",
    ]
    total_rows = 0
    with window_path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=fields)
        writer.writeheader()
        for file_i, path in enumerate(files, start=1):
            meta = metadata(path)
            pending = np.empty(0, dtype=np.float64)
            window_index = 0
            sample_count = 0
            for chunk in pd.read_csv(path, header=None, usecols=[0, VIBRATION_X_COLUMN], chunksize=CHUNK_ROWS):
                timestamps = chunk.iloc[:, 0].to_numpy(dtype=np.float64)
                signal = chunk.iloc[:, 1].to_numpy(dtype=np.float64)
                if file_i == 1 and sample_count == 0:
                    dt = np.median(np.diff(timestamps[:min(1000, len(timestamps))]))
                    if not np.isclose(dt, 1 / FS, rtol=0.005, atol=1e-10):
                        raise ValueError(f"Timestamp step {dt} does not match 12.8 kHz")
                sample_count += len(signal)
                pending = np.concatenate((pending, signal))
                while len(pending) >= WINDOW:
                    x = pending[:WINDOW]
                    pending = pending[WINDOW:]
                    values = features(x, FS)
                    rms_ac = float(np.sqrt(np.mean((x - x.mean()) ** 2)))
                    x_norm = (x - x.mean()) / rms_ac if rms_ac else x - x.mean()
                    norm_values = features(x_norm, FS)
                    row = values | {f"ampnorm_{k}": v for k, v in norm_values.items()} | meta
                    row.update({"window_index": window_index, "sample_count": WINDOW})
                    writer.writerow(row)
                    window_index += 1
                    total_rows += 1
            if len(pending) >= WINDOW // 2:
                values = features(pending, FS)
                rms_ac = float(np.sqrt(np.mean((pending - pending.mean()) ** 2)))
                x_norm = (pending - pending.mean()) / rms_ac if rms_ac else pending - pending.mean()
                norm_values = features(x_norm, FS)
                row = values | {f"ampnorm_{k}": v for k, v in norm_values.items()} | meta
                row.update({"window_index": window_index, "sample_count": len(pending)})
                writer.writerow(row)
                window_index += 1
                total_rows += 1
            print(f"[{file_i}/{len(files)}] {path.name}: {sample_count} samples, {window_index} windows", flush=True)

    table = pd.read_csv(window_path)
    grouping = ["recording_id", "label", "mcc5_fault_label", "mode", "nominal_torque_nm", "nominal_speed_rpm", "source_file"]
    table.groupby(grouping, as_index=False)[raw_names + [f"ampnorm_{name}" for name in raw_names]].mean().to_csv(recording_path, index=False)
    print(f"Saved {total_rows} windows to {window_path}")
    print(f"Saved {len(files)} recording rows to {recording_path}")


if __name__ == "__main__":
    main()
