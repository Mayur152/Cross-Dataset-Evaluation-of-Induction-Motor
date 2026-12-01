"""Extract recording-window features from the Ottawa motor CSV dataset.

Reads only Accelerometer 1 and writes window_features.csv in this folder.
Each row retains recording_id so all windows from a recording can stay in
the same train/test partition.
"""
from pathlib import Path
import csv
import numpy as np
import pandas as pd

MANIFEST = Path(__file__).with_name("recording_manifest.csv")
OUTPUT = Path(__file__).with_name("window_features.csv")
FS = 42_000
WINDOW_SECONDS = 1
WINDOW = FS * WINDOW_SECONDS
CHUNK_ROWS = 100_000


def features(x):
    x = np.asarray(x, dtype=np.float64)
    mean = float(x.mean())
    centered = x - mean
    variance = float(np.mean(centered * centered))
    std = float(np.sqrt(variance))
    rms = float(np.sqrt(np.mean(x * x)))
    peak = float(np.max(np.abs(x)))
    skew = float(np.mean(centered ** 3) / (std ** 3)) if std else 0.0
    kurtosis = float(np.mean(centered ** 4) / (variance ** 2) - 3) if variance else 0.0
    spectrum = np.abs(np.fft.rfft(centered))
    spectrum[0] = 0
    freqs = np.fft.rfftfreq(len(x), d=1 / FS)
    dom = int(np.argmax(spectrum))
    mag_sum = float(spectrum.sum())
    return {
        "mean": mean, "std": std, "rms": rms, "variance": variance,
        "peak_abs": peak, "peak_to_peak": float(np.ptp(x)),
        "skewness": skew, "kurtosis_excess": kurtosis,
        "crest_factor": peak / rms if rms else 0.0,
        "dominant_frequency_hz": float(freqs[dom]),
        "dominant_amplitude": float(spectrum[dom] / len(x)),
        "spectral_centroid_hz": float(np.dot(freqs, spectrum) / mag_sum) if mag_sum else 0.0,
        "spectral_energy": float(np.sum(spectrum * spectrum) / (len(x) ** 2)),
    }


def read_accel1(path):
    # Chunked CSV reads keep memory usage modest for the ~20 MB recordings.
    for frame in pd.read_csv(path, usecols=[0], chunksize=CHUNK_ROWS):
        yield frame.iloc[:, 0].to_numpy(dtype=np.float64)


def main():
    manifest = pd.read_csv(MANIFEST)
    total = len(manifest)
    with OUTPUT.open("w", newline="", encoding="utf-8") as out:
        writer = None
        for index, rec in manifest.iterrows():
            pending = np.empty(0, dtype=np.float64)
            window_index = 0
            for chunk in read_accel1(rec.file_path):
                pending = np.concatenate((pending, chunk))
                while len(pending) >= WINDOW:
                    row = features(pending[:WINDOW])
                    pending = pending[WINDOW:]
                    row.update({
                        "recording_id": rec.recording_id,
                        "label": rec.label,
                        "load": rec.load,
                        "profile": int(rec.profile),
                        "speed_type": rec.speed_type,
                        "window_index": window_index,
                    })
                    if writer is None:
                        writer = csv.DictWriter(out, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    window_index += 1
            if len(pending):
                # Keep the final partial window only if it has at least half
                # the standard window's samples; records should be 10 s.
                if len(pending) >= WINDOW // 2:
                    row = features(pending)
                    row.update({"recording_id": rec.recording_id, "label": rec.label,
                                "load": rec.load, "profile": int(rec.profile),
                                "speed_type": rec.speed_type, "window_index": window_index})
                    if writer is None:
                        writer = csv.DictWriter(out, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    window_index += 1
            print(f"[{index + 1}/{total}] {rec.recording_id}: {window_index} windows", flush=True)
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()
