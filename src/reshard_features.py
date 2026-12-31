"""Re-assign cached features to a new split without re-running the backbone."""
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FEAT = Path("/tmp/rgfeat")
OUT = Path("/tmp/rgfeat_clean")


def main() -> None:
    feats, labels, names = [], [], []
    for split in ["train", "valid", "test"]:
        for p in sorted((FEAT / f"ddr_{split}").glob("*.npz")):
            z = np.load(p)
            feats.append(z["features"]); labels.append(z["labels"]); names.extend(z["names"].tolist())
    F = np.concatenate(feats); L = np.concatenate(labels)
    idx = {n: i for i, n in enumerate(names)}
    print(f"loaded {F.shape} features")
    rows = list(csv.DictReader(open(ROOT / "data" / "ddr_split_clean.csv")))
    for split in ["train", "valid", "test"]:
        sub = [r for r in rows if r["split"] == split and r["image"] in idx]
        d = OUT / f"ddr_{split}"; d.mkdir(parents=True, exist_ok=True)
        sel = np.array([idx[r["image"]] for r in sub])
        np.savez(d / "00000.npz", features=F[sel], labels=np.array([int(r["grade"]) for r in sub]),
                 names=np.array([r["image"] for r in sub]))
        print(f"{split}: n={len(sub)} -> {d}")


if __name__ == "__main__":
    main()
