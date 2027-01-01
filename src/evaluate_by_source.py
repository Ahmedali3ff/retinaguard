"""Score the shipped model on the held-out test set, broken down by capture source.

The clean split in data/ddr_split_clean.csv records which of DDR's two capture
sources each image came from (A = NNN-NNNN-NNN.jpg, B = capture timestamp). This
script reads the committed test predictions and reports the same metrics per
source, so a subgroup that performs worse is visible rather than averaged away.

Only the committed CSVs are read, so it runs in seconds and needs no dataset.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def auc(y: np.ndarray, p: np.ndarray) -> float:
    order = np.argsort(p)
    ranks = np.empty(len(p), dtype=float)
    ranks[order] = np.arange(1, len(p) + 1)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def referral(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    pred = p >= threshold
    tp = int((pred & (y == 1)).sum())
    fn = int((~pred & (y == 1)).sum())
    tn = int((~pred & (y == 0)).sum())
    fp = int((pred & (y == 0)).sum())
    sens = tp / (tp + fn) if tp + fn else float("nan")
    spec = tn / (tn + fp) if tn + fp else float("nan")
    return {
        "threshold": threshold,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "sensitivity": round(sens, 4),
        "specificity": round(spec, 4),
        "accuracy": round((tp + tn) / len(y), 4),
        "referred_fraction": round(float(pred.mean()), 4),
    }


def load(prefix: str) -> tuple[list[dict], dict[str, str]]:
    with open(RES / f"{prefix}_test_predictions.csv") as fh:
        rows = list(csv.DictReader(fh))
    with open(ROOT / "data" / "ddr_split_clean.csv") as fh:
        source = {r["image"]: r["source"] for r in csv.DictReader(fh)}
    return rows, source


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="finetuned_clean")
    ap.add_argument("--threshold", type=float, default=0.295)
    args = ap.parse_args()

    rows, source = load(args.prefix)
    y = np.array([int(r["grade"]) >= 2 for r in rows], dtype=int)
    p = np.array([float(r["p_referable"]) for r in rows])
    group = np.array([source.get(r["image"], "?") for r in rows])

    out = {
        "model": args.prefix,
        "n": len(rows),
        "referable_rate": round(float(y.mean()), 4),
        "auc": round(auc(y, p), 4),
        "overall": referral(y, p, args.threshold),
        "by_source": {},
    }
    for g in sorted(set(group)):
        mask = group == g
        out["by_source"][g] = {
            "n": int(mask.sum()),
            "referable_rate": round(float(y[mask].mean()), 4),
            "auc": round(auc(y[mask], p[mask]), 4),
            "at_threshold": referral(y[mask], p[mask], args.threshold),
        }

    print(f"{args.prefix}: n={out['n']} AUC={out['auc']} "
          f"sens={out['overall']['sensitivity']} spec={out['overall']['specificity']} "
          f"@ {args.threshold}")
    for g, v in out["by_source"].items():
        print(f"  source {g}: n={v['n']:4d} referable={v['referable_rate']:.3f} "
              f"AUC={v['auc']:.4f} sens={v['at_threshold']['sensitivity']:.4f} "
              f"spec={v['at_threshold']['specificity']:.4f}")

    with open(RES / f"{args.prefix}_by_source.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"wrote results/{args.prefix}_by_source.json")


if __name__ == "__main__":
    main()
