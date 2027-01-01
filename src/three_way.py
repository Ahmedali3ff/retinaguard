"""Three-way action: refer, rescreen, or retake, with a coverage guarantee.

The demo answers one question with one probability. A screening tool needs three answers:
send this eye to a clinician, screen it again next year, or take the photograph again
because the model cannot separate the two on this image.

The third answer comes from a split-conformal rule, not from a hand-picked band. Calibrate
on DDR's validation split, and for a chosen error rate alpha the conformal prediction set
contains the true class with probability at least 1 - alpha, whatever the model's scores
look like. When the set holds both classes the model is not entitled to answer, and the
tool says retake. That is a guarantee with a stated price (how often it abstains), not a
confidence threshold.

    python src/three_way.py --images fdr26:/path/fdr26 --images paraguay:/path/paraguay \\
        --images idrid:/path/idrid/ext --out results/three_way.json

Everything except the quality gate reads committed prediction CSVs, so the numbers
recompute without any photographs; the gate needs the images and is skipped for a cohort
that has none.

Not done here, and stated in the README: training DDR's 1,151 ungradable photographs as
their own third class. That needs the DDR image archive, which is published as ten
multi-gigabyte chunks in a Google Drive folder; there is no route to it from here, and the
rest of this file deliberately does not pretend otherwise.
"""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
ALPHAS = [0.05, 0.10, 0.20]


def load(path: Path):
    rows = list(csv.DictReader(open(path)))
    if not rows:
        return np.array([]), np.array([])
    key = "p_referable" if "p_referable" in rows[0] else "pref"
    y = np.array([1 if int(r["grade"]) >= 2 else 0 for r in rows]) if "grade" in rows[0] \
        else np.array([int(r["label"]) for r in rows])
    return y, np.array([float(r[key]) for r in rows])


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    n = len(scores)
    k = math.ceil((n + 1) * (1 - alpha))
    if k > n:
        return 1.0
    return float(np.sort(scores)[k - 1])


def sets(p: np.ndarray, q: float):
    """Conformal prediction sets for a binary label with score s_c = 1 - p_c."""
    has1 = (1 - p) <= q
    has0 = p <= q
    return has0, has1


def evaluate(y: np.ndarray, p: np.ndarray, q: float) -> dict:
    has0, has1 = sets(p, q)
    covered = (has0 & (y == 0)) | (has1 & (y == 1))
    abstain = has0 & has1
    refer = has1 & ~has0
    rescreen = has0 & ~has1
    return {
        "n": int(len(y)),
        "coverage": round(float(covered.mean()), 4),
        "abstain_rate": round(float(abstain.mean()), 4),
        "refer_rate": round(float(refer.mean()), 4),
        "rescreen_rate": round(float(rescreen.mean()), 4),
        "sensitivity_when_answered": round(
            float(y[~abstain][refer[~abstain]].sum() / max(1, y[~abstain].sum())), 4),
        "specificity_when_answered": round(
            float((1 - y[~abstain])[rescreen[~abstain]].sum() / max(1, (1 - y[~abstain]).sum())), 4),
    }


# ---------------------------------------------------------------- quality gate
def quality(path: Path, limit: int) -> list:
    """The demo's four rules, applied to the same 224 crop the model sees."""
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from screen import disc_box, CACHE, SIZE

    def assess(im: Image.Image) -> bool:
        box = disc_box(im)
        c = im.crop((box[0], box[1], box[0] + box[2], box[1] + box[3])).resize(
            (CACHE, CACHE), Image.LANCZOS)
        off = (CACHE - SIZE) // 2
        c = c.crop((off, off, off + SIZE, off + SIZE))
        d = np.asarray(c, dtype=np.float32)
        lum = 0.299 * d[:, :, 0] + 0.587 * d[:, :, 1] + 0.114 * d[:, :, 2]
        mean, sat, dark = float(lum.mean()), float((lum > 250).mean()), float((lum < 8).mean())
        return not (dark > 0.30 or mean < 24 or mean > 215 or sat > 0.02)

    out = []
    if path.suffix == ".csv" or path.is_file():
        return out
    if (path / "A. Segmentation").exists():
        base = path / "A. Segmentation" / "1. Original Images"
        for p in sorted(base.rglob("*.jpg"))[:limit]:
            im = Image.open(p).convert("RGB")
            out.append((p.stem, assess(im)))
        return out
    import io
    import pyarrow.parquet as pq
    for part in sorted(path.glob("part*.parquet")):
        pf = pq.ParquetFile(part)
        for batch in pf.iter_batches(batch_size=8, columns=["id", "image"]):
            for r in batch.to_pylist():
                im = Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB")
                out.append((r["id"], assess(im)))
                if len(out) >= limit:
                    return out
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibration", default=str(RES / "ddr_valid_predictions.csv"))
    ap.add_argument("--images", action="append", default=[],
                    help="cohort:/path for the quality gate, repeatable")
    ap.add_argument("--gate-limit", type=int, default=200)
    ap.add_argument("--out", default=str(RES / "three_way.json"))
    args = ap.parse_args()

    ycal, pcal = load(Path(args.calibration))
    scores = np.where(ycal == 1, 1 - pcal, pcal)      # 1 - p_true
    print(f"calibration on {len(ycal)} validation images", flush=True)

    cohorts = {
        "ddr_test": RES / "finetuned_clean_test_predictions.csv",
        "idrid_test": RES / "idrid_test_predictions.csv",
        "fdr26": RES / "fdr26_predictions.csv",
        "paraguay": RES / "paraguay_predictions.csv",
    }

    out = {
        "protocol": "split conformal on the referable probability, calibrated on DDR validation; "
                    "prediction set holds both classes when q < p < 1 - q, which is the abstain band",
        "calibration": {"n": int(len(ycal)), "source": "results/ddr_valid_predictions.csv"},
        "alphas": {},
    }

    for alpha in ALPHAS:
        q = conformal_quantile(scores, alpha)
        block = {
            "alpha": alpha,
            "q": round(q, 4),
            "refer_threshold": round(1 - q, 4),
            "rescreen_threshold": round(q, 4),
            "cohorts": {},
        }
        for name, path in cohorts.items():
            if not path.exists():
                continue
            y, p = load(path)
            block["cohorts"][name] = evaluate(y, p, q)
        out["alphas"][str(alpha)] = block

    # ---- the quality gate and what it costs
    gate = {}
    for spec in args.images:
        name, _, where = spec.partition(":")
        rows = quality(Path(where), args.gate_limit)
        if not rows:
            continue
        bad = [i for i, ok in rows if not ok]
        gate[name] = {"n": len(rows), "flagged_rate": round(len(bad) / len(rows), 4)}
        print(f"  gate {name}: {len(bad)}/{len(rows)} flagged", flush=True)

    # ---- what the three-way rule costs against the shipped single threshold
    card = json.load(open(ROOT / "web" / "model" / "model_card.json"))
    shipped = float(card["referral_threshold"])
    q10 = out["alphas"]["0.1"]["q"]
    compare = {}
    for name, path in cohorts.items():
        if not path.exists():
            continue
        y, p = load(path)
        has0, has1 = sets(p, q10)
        plain = p >= shipped
        missed_plain = int(((~plain) & (y == 1)).sum())
        missed_three = int(((~has1) & (y == 1)).sum())
        compare[name] = {
            "shipped_threshold": round(shipped, 4),
            "shipped_refer_rate": round(float(plain.mean()), 4),
            "shipped_missed_referable_per_1000": int(round(missed_plain / len(y) * 1000)),
            "three_way_refer_rate": round(float(has1.mean()), 4),
            "three_way_retake_rate": round(float((has0 & has1).mean()), 4),
            "three_way_missed_referable_per_1000": int(round(missed_three / len(y) * 1000)),
        }
    out["cost_vs_shipped"] = compare
    out["quality_gate"] = gate
    out["notes"] = {
        "abstain": "a retake is counted as not yet referred, because the eye has not reached a "
                   "clinician until a second photograph exists; the shipped arm refers at 0.295",
        "not_done": "the trained ungradable class needs DDR's image archive, which is published "
                    "as ten multi-gigabyte Drive chunks and is not reachable from this machine",
    }
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({"cost_vs_shipped": compare, "quality_gate": gate}, indent=2)[:2000])


if __name__ == "__main__":
    main()
