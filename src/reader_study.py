"""Build the reader-study package and analyse it once the readers are done.

The question is whether the tool helps a person, not whether the model scores well. That
needs readers, and this file does not recruit any: it builds the package they read and the
analysis that turns their sheets into paired numbers, so the study is ready the day there
are readers.

Three arms, same 120 cases, balanced so no arm sees an easier set:

  no_ai    the photograph and the patient's age, nothing else
  score    the photograph plus the referable score and the grade
  full     the photograph, the score, the grade, the heat map and the quality flag

Design choices worth stating. The cases are drawn from three public cohorts so the set is
not one camera; the reference is the published grade, and the study is explicit that this is
a proxy for an ophthalmologist rather than a substitute for one. Each arm is a separate
sheet, and a reader sees each case once, in one arm, so the comparison is between readers
rather than within them unless a reader is willing to read the set three times.

    python src/reader_study.py build --out /workspace/reader-study
    python src/reader_study.py analyse --dir /workspace/reader-study

The analysis needs nothing but the completed sheets: accuracy, sensitivity, specificity with
bootstrap intervals, the paired delta against the no-AI arm, reading time, Cohen's kappa
against the reference, and the over-reliance rate - how often a reader followed a wrong AI
call on a case the model got wrong.
"""
import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
CASES = 120
SEED = 20270101
ARMS = ["no_ai", "score", "full"]


def load_predictions():
    """Cases come from cohorts whose predictions are committed, so a case's score is real."""
    out = []
    for name, path in [("ddr", RES / "finetuned_clean_test_predictions.csv"),
                       ("fdr26", RES / "fdr26_predictions.csv"),
                       ("paraguay", RES / "paraguay_predictions.csv")]:
        if not path.exists():
            continue
        for r in csv.DictReader(open(path)):
            key = "p_referable" if "p_referable" in r else "pref"
            grade = int(r["grade"]) if "grade" in r else int(r["label"])
            out.append({"cohort": name, "image": r.get("image") or r.get("id"),
                        "grade": grade, "p_referable": float(r[key])})
    return out


def build(out_dir: Path, images: dict) -> None:
    rows = load_predictions()
    rng = random.Random(SEED)
    # stratify on cohort x referable, so every arm gets the same mix
    strata = {}
    for r in rows:
        strata.setdefault((r["cohort"], r["grade"] >= 2), []).append(r)
    per = CASES // max(1, len(strata))
    chosen = []
    for key, items in sorted(strata.items()):
        rng.shuffle(items)
        chosen.extend(items[:per])
    rng.shuffle(chosen)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = out_dir / "manifest.csv"
    with open(manifest, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["case", "cohort", "image", "reference_grade", "referable",
                    "p_referable", "arm", "reader"])
        for i, r in enumerate(chosen, 1):
            for arm in ARMS:
                w.writerow([f"case{i:03d}", r["cohort"], r["image"], r["grade"],
                            int(r["grade"] >= 2), f"{r['p_referable']:.4f}", arm, ""])
    for arm in ARMS:
        with open(out_dir / f"sheet_{arm}.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["case", "reader", "decision", "seconds", "confidence_1_to_5"])
            for i in range(1, len(chosen) + 1):
                w.writerow([f"case{i:03d}", "", "", "", ""])
    print(f"built {len(chosen)} cases x {len(ARMS)} arms in {out_dir}")
    print(f"  manifest: {manifest}")
    for arm in ARMS:
        print(f"  sheet:    {out_dir / f'sheet_{arm}.csv'}")
    missing = [r["image"] for r in chosen if r["image"] not in images]
    if missing:
        print(f"  {len(missing)} case images are not on this machine; copy them into the "
              f"package before the study (paths are in the manifest)")


def read_sheet(path: Path) -> list:
    if not path.exists():
        return []
    out = []
    for r in csv.DictReader(open(path)):
        if not r.get("decision"):
            continue
        out.append({
            "case": r["case"], "reader": r.get("reader") or "anon",
            "decision": 1 if str(r["decision"]).strip().lower() in ("1", "refer", "yes", "y") else 0,
            "seconds": float(r["seconds"]) if r.get("seconds") else None,
            "confidence": float(r["confidence_1_to_5"]) if r.get("confidence_1_to_5") else None,
        })
    return out


def boot(vals, draws=2000, seed=SEED):
    rng = np.random.default_rng(seed)
    vals = np.array([v for v in vals if np.isfinite(v)])
    if not len(vals):
        return None
    idx = rng.integers(0, len(vals), (draws, len(vals)))
    means = vals[idx].mean(axis=1)
    return [round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)]


def cohens_kappa(a, b):
    a, b = np.array(a), np.array(b)
    if not len(a):
        return float("nan")
    po = float((a == b).mean())
    pe = float((a == 1).mean() * (b == 1).mean() + (a == 0).mean() * (b == 0).mean())
    return round((po - pe) / (1 - pe), 4) if pe < 1 else float("nan")


def analyse(directory: Path) -> dict:
    truth = {r["case"]: r for r in csv.DictReader(open(directory / "manifest.csv"))}
    ref = {c: int(r["referable"]) for c, r in truth.items()}
    p_ref = {c: float(r["p_referable"]) for c, r in truth.items()}
    out = {"arms": {}, "cases": len(ref)}
    for arm in ARMS:
        rows = read_sheet(directory / f"sheet_{arm}.csv")
        if not rows:
            out["arms"][arm] = {"n": 0, "note": "no completed sheet"}
            continue
        y = np.array([ref[r["case"]] for r in rows])
        d = np.array([r["decision"] for r in rows])
        tp = int((d & (y == 1)).sum()); fn = int((~d.astype(bool) & (y == 1)).sum())
        tn = int((~d.astype(bool) & (y == 0)).sum()); fp = int((d & (y == 0)).sum())
        per_reader = []
        for reader in sorted({r["reader"] for r in rows}):
            sel = [i for i, r in enumerate(rows) if r["reader"] == reader]
            yy = y[sel]; dd = d[sel]
            per_reader.append(float((dd == yy).mean()))
        ai = np.array([p_ref[r["case"]] >= 0.295 for r in rows])
        wrong_ai = ai != y.astype(bool)
        followed = (d == ai) & wrong_ai
        times = [r["seconds"] for r in rows if r["seconds"]]
        out["arms"][arm] = {
            "n": int(len(rows)),
            "accuracy": round(float((d == y).mean()), 4),
            "accuracy_ci": boot((d == y).astype(float)),
            "sensitivity": round(tp / max(1, tp + fn), 4),
            "specificity": round(tn / max(1, tn + fp), 4),
            "kappa_vs_reference": cohens_kappa(d, y),
            "median_seconds": round(float(np.median(times)), 1) if times else None,
            "over_reliance": round(float(followed.sum() / max(1, wrong_ai.sum())), 4) if wrong_ai.sum() else None,
            "readers": len(per_reader),
            "per_reader_accuracy": [round(v, 4) for v in per_reader],
        }
    base = out["arms"].get("no_ai", {})
    for arm in ARMS[1:]:
        a = out["arms"].get(arm, {})
        if base.get("n") and a.get("n"):
            a["delta_accuracy_vs_no_ai"] = round(a["accuracy"] - base["accuracy"], 4)
            a["delta_sensitivity_vs_no_ai"] = round(a["sensitivity"] - base["sensitivity"], 4)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["build", "analyse"])
    ap.add_argument("--out", default="/workspace/reader-study")
    ap.add_argument("--dir", default="/workspace/reader-study")
    args = ap.parse_args()
    if args.command == "build":
        build(Path(args.out), {})
    else:
        res = analyse(Path(args.dir))
        Path(RES / "reader_study.json").write_text(json.dumps(res, indent=2) + "\n")
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
