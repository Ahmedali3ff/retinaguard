"""Rebuild the DDR split so it is not confounded by capture source.

The released split puts 100% of the timestamp-named images in train/valid at grade
0-1 while the same group is 34% referable in test, which teaches a model the wrong
shortcut. This re-splits with stratification on (source group, grade) and a fixed
seed, then checks for duplicate images across the new splits.

Source group is inferred from the filename, the only provenance DDR exposes:
  A = NNN-NNNN-NNN.jpg   B = capture-timestamp.jpg
"""
import argparse
import collections
import csv
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CACHE = Path("/tmp/rgcache/ddr")


def source_of(name: str) -> str:
    parts = name.rsplit(".", 1)[0].split("-")
    return "A" if len(parts) == 3 and all(p.isdigit() for p in parts) else "B"


def dhash(path: Path, size: int = 8) -> int:
    im = Image.open(path).convert("L").resize((size + 1, size), Image.BILINEAR)
    a = np.asarray(im, dtype=np.int16)
    diff = a[:, 1:] > a[:, :-1]
    bits = 0
    for v in diff.flatten():
        bits = (bits << 1) | int(v)
    return bits


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fractions", default="0.70,0.15,0.15")
    ap.add_argument("--dup-check", action="store_true")
    args = ap.parse_args()
    fr = [float(x) for x in args.fractions.split(",")]

    with open(DATA / "ddr_manifest.csv") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["source"] = source_of(r["image"])

    rng = np.random.default_rng(args.seed)
    strata = collections.defaultdict(list)
    for r in rows:
        strata[(r["source"], int(r["grade"]))].append(r)

    out_rows = []
    for key in sorted(strata):
        group = strata[key]
        idx = rng.permutation(len(group))
        n = len(group)
        n_tr = int(round(fr[0] * n))
        n_va = int(round(fr[1] * n))
        for rank, i in enumerate(idx):
            split = "train" if rank < n_tr else ("valid" if rank < n_tr + n_va else "test")
            r = dict(group[i])
            r["split"] = split
            out_rows.append(r)

    out = DATA / "ddr_split_clean.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["image", "path", "grade", "source", "split"])
        w.writeheader()
        for r in out_rows:
            w.writerow({k: r[k] for k in w.fieldnames})
    print(f"wrote {out} ({len(out_rows)} rows)")

    print("\nper-source per-grade counts (train/valid/test):")
    for src in ["A", "B"]:
        for g in range(5):
            counts = [sum(1 for r in out_rows if r["source"] == src and r["grade"] == g and r["split"] == s)
                      for s in ["train", "valid", "test"]]
            if sum(counts):
                print(f"  {src} grade {g}: {counts}")
    print("\nreferable rate by split and source:")
    for s in ["train", "valid", "test"]:
        for src in ["A", "B"]:
            sub = [r for r in out_rows if r["split"] == s and r["source"] == src]
            if sub:
                ref = np.mean([int(r["grade"]) >= 2 for r in sub])
                print(f"  {s:5s} {src}: n={len(sub):5d} referable={ref:.3f}")
    for s in ["train", "valid", "test"]:
        sub = [r for r in out_rows if r["split"] == s]
        print(f"  total {s}: n={len(sub)} referable={np.mean([int(r['grade'])>=2 for r in sub]):.3f}")

    if args.dup_check:
        print("\nhashing images for duplicate detection...", flush=True)
        hashes = {}
        missing = 0
        for r in out_rows:
            p = CACHE / r["image"]
            if not p.exists():
                missing += 1
                continue
            hashes[r["image"]] = dhash(p)
        print(f"hashed {len(hashes)} images ({missing} missing from cache)")
        by_hash = collections.defaultdict(list)
        for name, h in hashes.items():
            by_hash[h].append(name)
        split_of = {r["image"]: r["split"] for r in out_rows}
        cross = [v for v in by_hash.values() if len({split_of[n] for n in v}) > 1]
        print(f"exact perceptual duplicates across splits: {len(cross)}")
        for v in cross[:5]:
            print("   ", v)


if __name__ == "__main__":
    main()
