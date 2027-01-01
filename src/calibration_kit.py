"""How many local photographs does a clinic need before the threshold is right?

Per-camera recalibration works (see results/*_recalibration.json), but a clinic will not
label 1,400 eyes. This measures the size of the sample actually needed: fit the referral
threshold for 90% sensitivity on n local photographs, then score the rest of that cohort,
for n = 10, 20, 50, 100, 200.

Two ways to fit, because a clinic may have no labels at all:

  labelled    the highest threshold on the n sample that still reaches 90% sensitivity
  label-free  the threshold that refers the same share of eyes the training cohort referred
              at its shipped operating point, which needs no labels, only the n photographs

Every number is a median over 200 random draws of the n sample, with the 2.5th and 97.5th
percentiles across those draws, so the spread is the sampling noise of a real clinic's small
sample rather than a confidence interval borrowed from the whole cohort.

PPV and NPV are recomputed at a local prevalence instead of being carried over from DDR,
where the referable rate is 0.449 and no clinic in the world looks like that.

    python src/calibration_kit.py --out results/calibration_kit.json

Reads committed prediction CSVs only. Messidor-2 is not among the cohorts: it is released on
request to ADCIS, so using it would mean accepting its terms, and that is not mine to accept.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SIZES = [10, 20, 50, 100, 200]
DRAWS = 200
TARGET_SENSITIVITY = 0.90
SEED = 42
GRID = np.round(np.arange(0.02, 0.9801, 0.005), 4)

CARD = json.load(open(ROOT / "web" / "model" / "model_card.json"))
SHIPPED = float(CARD["referral_threshold"])
VALID = RES / "ddr_valid_predictions.csv"


def load(path: Path):
    rows = list(csv.DictReader(open(path)))
    key = "p_referable" if "p_referable" in rows[0] else "pref"
    if "grade" in rows[0]:
        y = np.array([1 if int(r["grade"]) >= 2 else 0 for r in rows])
    else:
        y = np.array([int(r["label"]) for r in rows])
    return y, np.array([float(r[key]) for r in rows])


def fit_labelled(y: np.ndarray, p: np.ndarray) -> float:
    best = GRID[0]
    for thr in GRID:
        call = p >= thr
        tp = int((call & (y == 1)).sum())
        fn = int((~call & (y == 1)).sum())
        if tp + fn and tp / (tp + fn) >= TARGET_SENSITIVITY:
            best = thr
    return float(best)


def operating(y: np.ndarray, p: np.ndarray, thr: float) -> dict:
    call = p >= thr
    tp = int((call & (y == 1)).sum()); fp = int((call & (y == 0)).sum())
    tn = int((~call & (y == 0)).sum()); fn = int((~call & (y == 1)).sum())
    sens = tp / (tp + fn) if tp + fn else float("nan")
    spec = tn / (tn + fp) if tn + fp else float("nan")
    return {"sensitivity": sens, "specificity": spec,
            "refer_rate": float(call.mean())}


def ppv_npv(sens: float, spec: float, prev: float) -> tuple:
    num = sens * prev
    den = num + (1 - spec) * (1 - prev)
    ppv = num / den if den > 0 else float("nan")
    num2 = spec * (1 - prev)
    den2 = num2 + (1 - sens) * prev
    npv = num2 / den2 if den2 > 0 else float("nan")
    return ppv, npv


def summarise(values) -> dict:
    v = np.array([x for x in values if np.isfinite(x)])
    if not len(v):
        return {}
    return {"median": round(float(np.median(v)), 4),
            "lo": round(float(np.percentile(v, 2.5)), 4),
            "hi": round(float(np.percentile(v, 97.5)), 4)}


def study(y: np.ndarray, p: np.ndarray, target_refer_rate: float) -> dict:
    rng = np.random.default_rng(SEED)
    out = {"n": int(len(y)), "prevalence": round(float(y.mean()), 4), "sizes": {}}
    whole = fit_labelled(y, p)
    out["whole_cohort_fit"] = {"threshold": round(whole, 4),
                               **{k: round(v, 4) for k, v in operating(y, p, whole).items()}}
    out["shipped"] = {"threshold": round(SHIPPED, 4),
                      **{k: round(v, 4) for k, v in operating(y, p, SHIPPED).items()}}
    for n in SIZES:
        if n >= len(y) // 2:
            continue
        lab, free = [], []
        for _ in range(DRAWS):
            idx = rng.choice(len(y), size=n, replace=False)
            mask = np.zeros(len(y), dtype=bool); mask[idx] = True
            rest = ~mask
            if y[rest].sum() == 0 or (1 - y[rest]).sum() == 0:
                continue
            thr = fit_labelled(y[mask], p[mask])
            lab.append(operating(y[rest], p[rest], thr))
            # label-free: match the training cohort's referral volume on the local scores
            q = float(np.quantile(p[mask], 1 - target_refer_rate))
            free.append(operating(y[rest], p[rest], q))
        block = {}
        for name, runs in [("labelled", lab), ("label_free", free)]:
            block[name] = {
                "sensitivity": summarise([r["sensitivity"] for r in runs]),
                "specificity": summarise([r["specificity"] for r in runs]),
                "refer_rate": summarise([r["refer_rate"] for r in runs]),
            }
            for prev_name, prev in [("cohort_prevalence", float(y.mean())), ("clinic_30pct", 0.30)]:
                ppv = [ppv_npv(r["sensitivity"], r["specificity"], prev)[0] for r in runs]
                npv = [ppv_npv(r["sensitivity"], r["specificity"], prev)[1] for r in runs]
                block[name][f"ppv_at_{prev_name}"] = summarise(ppv)
                block[name][f"npv_at_{prev_name}"] = summarise(npv)
        out["sizes"][str(n)] = block
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(RES / "calibration_kit.json"))
    args = ap.parse_args()

    yv, pv = load(VALID)
    target = float((pv >= SHIPPED).mean())     # the training cohort's referral volume
    print(f"training cohort refers {target:.4f} of eyes at {SHIPPED}", flush=True)

    cohorts = {
        "ddr_test": RES / "finetuned_clean_test_predictions.csv",
        "idrid_test": RES / "idrid_test_predictions.csv",
        "fdr26": RES / "fdr26_predictions.csv",
        "paraguay": RES / "paraguay_predictions.csv",
    }
    out = {
        "protocol": f"fit the 90%-sensitivity threshold on n local images, score the rest; "
                    f"{DRAWS} draws per n; medians with 2.5-97.5 percentiles across draws",
        "training_refer_volume": round(target, 4),
        "shipped_threshold": round(SHIPPED, 4),
        "cohorts": {},
    }
    for name, path in cohorts.items():
        if not path.exists():
            continue
        y, p = load(path)
        out["cohorts"][name] = study(y, p, target)
        print(f"  {name}: n={len(y)} prevalence={y.mean():.3f}", flush=True)

    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    for name, c in out["cohorts"].items():
        line = [f"{name:11s} whole-fit thr {c['whole_cohort_fit']['threshold']:.3f} "
                f"sens {c['whole_cohort_fit']['sensitivity']:.3f} spec {c['whole_cohort_fit']['specificity']:.3f}"]
        for n in SIZES:
            b = c["sizes"].get(str(n))
            if b:
                s = b["labelled"]["sensitivity"]
                line.append(f"n={n}: sens {s['median']:.2f} [{s['lo']:.2f}-{s['hi']:.2f}]")
        print("\n  ".join(line))


if __name__ == "__main__":
    main()
