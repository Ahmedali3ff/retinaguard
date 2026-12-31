"""Build manifests for DDR (primary) and IDRiD (external validation).

DDR: official train/valid/test split as released in DR_grading/{split}.txt.
Grade 5 in the DDR label files is the "cannot grade" class (1,151 images);
it is excluded from the labelled cohort because there is no usable ground truth.

IDRiD: the authors' official 413/103 training/testing split.
"""
import argparse
import csv
import io
import os
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DDR_GRADING = Path(os.environ.get("DDR_GRADING", "/tmp/ddr/DDR-dataset/DR_grading"))
IDRID_ZIP = DATA / "raw" / "idrid_B.zip"


def build_ddr():
    rows = []
    for split in ("train", "valid", "test"):
        with open(DDR_GRADING / f"{split}.txt") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                name, grade = line.rsplit(" ", 1)
                rows.append(
                    {
                        "image": name,
                        "path": str(DDR_GRADING / split / name),
                        "grade": int(grade),
                        "split": split,
                    }
                )
    total = len(rows)
    gradable = [r for r in rows if r["grade"] != 5]
    out = DATA / "ddr_manifest.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["image", "path", "grade", "split"])
        w.writeheader()
        w.writerows(gradable)
    print(f"DDR: {total} labelled images, {total - len(gradable)} ungradable (grade 5) excluded, "
          f"{len(gradable)} kept -> {out}")
    for split in ("train", "valid", "test"):
        sub = [r for r in gradable if r["split"] == split]
        counts = {g: sum(1 for r in sub if r["grade"] == g) for g in range(5)}
        print(f"  {split:5s} n={len(sub):5d} grades={counts}")


def build_idrid():
    if not IDRID_ZIP.exists():
        print("IDRiD zip missing, skipping")
        return
    zf = zipfile.ZipFile(IDRID_ZIP)
    base = "B. Disease Grading/"
    out_dir = DATA / "idrid"
    out_dir.mkdir(parents=True, exist_ok=True)
    csvs = {
        "train": base + "2. Groundtruths/a. IDRiD_Disease Grading_Training Labels.csv",
        "test": base + "2. Groundtruths/b. IDRiD_Disease Grading_Testing Labels.csv",
    }
    img_dirs = {
        "train": base + "1. Original Images/a. Training Set/",
        "test": base + "1. Original Images/b. Testing Set/",
    }
    rows = []
    for split, csv_name in csvs.items():
        text = zf.read(csv_name).decode("utf-8-sig")
        for rec in csv.DictReader(io.StringIO(text)):
            name = (rec.get("Image name") or "").strip()
            if not name:
                continue
            grade = int(rec["Retinopathy grade"])
            member = img_dirs[split] + name + ".jpg"
            dest = out_dir / f"{name}.jpg"
            if not dest.exists():
                dest.write_bytes(zf.read(member))
            rows.append({"image": name + ".jpg", "path": str(dest), "grade": grade, "split": split})
    out = DATA / "idrid_manifest.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["image", "path", "grade", "split"])
        w.writeheader()
        w.writerows(rows)
    for split in ("train", "test"):
        sub = [r for r in rows if r["split"] == split]
        counts = {g: sum(1 for r in sub if r["grade"] == g) for g in range(5)}
        print(f"IDRiD {split:5s} n={len(sub):4d} grades={counts}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["ddr", "idrid"], default=None)
    args = ap.parse_args()
    if args.only in (None, "ddr"):
        build_ddr()
    if args.only in (None, "idrid"):
        build_idrid()
