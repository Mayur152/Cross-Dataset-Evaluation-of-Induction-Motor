from pathlib import Path
import csv, re, subprocess

ROOT = Path(__file__).parents[1]
ARCHIVE = ROOT / "Dataset 2" / "_archive_inspection" / "Multi-mode Fault Diagnosis Datasets of Three-phase" / "MCC5-THU Motor.7z"
OUTPUT = ROOT / "Work" / "mcc5_archive_inventory.csv"
if OUTPUT.exists(): raise FileExistsError(OUTPUT)
listing = subprocess.run(["tar", "-tvf", str(ARCHIVE)], check=True, capture_output=True, text=True).stdout
rows = []
for line in listing.splitlines():
    parts = line.split()
    if len(parts) < 9 or not parts[-1].lower().endswith(".csv"): continue
    size = int(parts[4])
    member = " ".join(parts[8:])
    pieces = member.split("/")
    filename = pieces[-1]
    mode = "speed_circulation" if "speed_circulation" in pieces[-2] else "torque_circulation"
    label = re.sub(r"_(speed|torque)_circulation_.*$", "", filename)
    rows.append({"archive_member": member, "archive_size_bytes": size, "mode": mode, "fault_label": label, "filename": filename})
with OUTPUT.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader(); writer.writerows(rows)
print(f"Listed {len(rows)} CSV recordings; wrote {OUTPUT}")

