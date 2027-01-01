"""Measure what per-camera recalibration buys on an external cohort.

The model and its temperature never change here. Only the decision threshold moves:
fit one threshold on half of the cohort for 90% sensitivity, then report the other,
untouched half at DDR's shipped threshold and at the fitted one.

Two steps, both reproducible:

    # 1. run the shipped ONNX over the cohort once, writing one row per image
    python src/evaluate_recalibration.py --cohort fdr26 --data /workspace/data/fdr26 \\
        --predictions results/fdr26_predictions.csv

    # 2. turn those predictions into the reported numbers
    python src/evaluate_recalibration.py --cohort fdr26 \\
        --predictions results/fdr26_predictions.csv --out results/fdr26_recalibration.json

Step 2 needs only numpy and the committed CSV, so anyone can recheck a published
number without downloading 2 GB of photographs. CI runs it on every push.

Cohorts, both CC BY 4.0 and downloadable without an account or an agreement:

  fdr26     FDR26, Oujda, Morocco. 2,999 images / 1,918 patients, five grades.
            doi:10.5281/zenodo.23101200
  paraguay  Paraguay, Hospital de Clinicas, San Lorenzo. 1,437 images, seven stages,
            Zeiss Visucam 500. doi:10.5281/zenodo.4891308 (Castillo Benitez et al.,
            Data in Brief 36:107068, 2021)

The parquet files are the Hugging Face mirrors of both releases (dronefreak/*); the
bytes are the published ones, only repacked.
"""
import argparse
import csv
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from screen import CACHE, MEAN, SIZE, STD, disc_box  # noqa: E402

COHORTS = {
    "fdr26": {
        "name": "FDR26",
        "place": "Oujda, Morocco",
        "release": "2,999 images / 1,918 patients",
        "camera": "Topcon (see the dataset note)",
        "doi": "10.5281/zenodo.23101200",
        "licence": "CC BY 4.0",
        "group": "patient",
        "split_note": "patient-level split of the model-naive cohort",
        "labels": {0: 0, 1: 0, 2: 1, 3: 1, 4: 1},
        "stages": ["none", "mild", "moderate", "severe", "proliferative"],
        "label_note": "referable = moderate or worse, the five published grades",
    },
    "paraguay": {
        "name": "Paraguay",
        "place": "San Lorenzo, Paraguay",
        "release": "1,437 images in seven stages",
        "camera": "Zeiss Visucam 500",
        "doi": "10.5281/zenodo.4891308",
        "licence": "CC BY 4.0",
        "group": "image",
        "split_note": (
            "image-level split: the release publishes no patient numbers, so photographs "
            "of one patient cannot be kept together"
        ),
        "labels": {0: 0, 1: 0, 2: 1, 3: 1, 4: 1, 5: 1, 6: 1},
        "stages": ["no DR", "mild NPDR", "moderate NPDR", "severe NPDR",
                   "very severe NPDR", "PDR", "advanced PDR"],
        "label_note": (
            "seven published stages collapsed to the same binary question: "
            "no_dr and mild_npdr are not referable, moderate_npdr and worse are"
        ),
    },
}

CARD = json.load(open(ROOT / "web" / "model" / "model_card.json"))
TEMPERATURE = float(CARD["temperature"])
DDR_THRESHOLD = float(CARD["referral_threshold"])
TARGET_SENSITIVITY = 0.90
GRID = np.round(np.arange(0.05, 0.9501, 0.005), 4)


# ---------------------------------------------------------------- inference
def prep(raw: bytes) -> np.ndarray:
    im = Image.open(io.BytesIO(raw))
    im.draft("RGB", (640, 640))
    im = im.convert("RGB")
    box = disc_box(im)
    crop = im.crop((box[0], box[1], box[0] + box[2], box[1] + box[3])).resize(
        (CACHE, CACHE), Image.BILINEAR
    )
    off = (CACHE - SIZE) // 2
    crop = crop.crop((off, off, off + SIZE, off + SIZE))
    x = np.asarray(crop, dtype=np.float32) / 255.0
    x = (x - MEAN) / STD
    return np.transpose(x, (2, 0, 1))[None, ...].astype(np.float32)


def predict(cohort: str, data: Path, out_csv: Path) -> None:
    import onnxruntime as ort
    import pyarrow.parquet as pq

    cfg = COHORTS[cohort]
    sess = ort.InferenceSession(
        str(ROOT / "web" / "model" / "retinaguard.onnx"),
        providers=["CPUExecutionProvider"],
    )

    done = set()
    if out_csv.exists():
        with open(out_csv, newline="") as fh:
            done = {r["id"] for r in csv.DictReader(fh)}
    new = not out_csv.exists()
    fh = open(out_csv, "a", newline="")
    w = csv.writer(fh)
    if new:
        w.writerow(["id", "group", "stage", "label", "pref", "pred"])

    parts = sorted(data.glob("part*.parquet"))
    if not parts:
        raise SystemExit(f"no parquet parts in {data}")
    n = 0
    seen = set(done)
    for part in parts:
        pf = pq.ParquetFile(part)
        cols = ["id", "label", "image"]
        if cohort == "fdr26":
            cols += ["patient_id", "same_photo_as", "copy_has_other_grade"]
        for batch in pf.iter_batches(batch_size=16, columns=cols):
            for r in batch.to_pylist():
                rid = r["id"]
                if rid in seen:
                    continue
                if cohort == "fdr26":
                    if r["copy_has_other_grade"]:
                        continue
                    twin = r["same_photo_as"]
                    if twin is not None and twin < rid:
                        continue
                    group = r["patient_id"]
                else:
                    group = rid
                logits = sess.run(None, {"image": prep(r["image"]["bytes"])})[1][0]
                z = logits / TEMPERATURE
                p = np.exp(z - z.max())
                p /= p.sum()
                pref = float(p[2:].sum())
                w.writerow([rid, group, int(r["label"]),
                            int(cfg["labels"][int(r["label"])]),
                            f"{pref:.6f}", int(p.argmax())])
                seen.add(rid)
                n += 1
            fh.flush()
            print(f"{cohort}: {len(seen)} images", flush=True)
    fh.close()
    print(f"wrote {out_csv} ({len(seen)} images, {n} new)", flush=True)


# ---------------------------------------------------------------- metrics
def half(group: str) -> int:
    return int(hashlib.sha1(group.encode()).hexdigest()[:8], 16) % 2


def auc(y: np.ndarray, s: np.ndarray) -> float:
    """Rank-based AUC, ties averaged."""
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1)
    # average ranks inside tie groups
    uniq, inv, counts = np.unique(s, return_inverse=True, return_counts=True)
    sums = np.zeros(len(uniq))
    np.add.at(sums, inv, ranks)
    ranks = (sums / counts)[inv]
    pos = y == 1
    n1, n0 = pos.sum(), (~pos).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def operating(y: np.ndarray, pref: np.ndarray, thr: float) -> dict:
    call = pref >= thr
    tp = int((call & (y == 1)).sum())
    fp = int((call & (y == 0)).sum())
    tn = int((~call & (y == 0)).sum())
    fn = int((~call & (y == 1)).sum())
    sens = tp / (tp + fn) if tp + fn else float("nan")
    spec = tn / (tn + fp) if tn + fp else float("nan")
    return {
        "threshold": round(float(thr), 4),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "sensitivity": round(sens, 4),
        "specificity": round(spec, 4),
        "accuracy": round((tp + tn) / len(y), 4),
        "referred_fraction": round(float(call.mean()), 4),
    }


def fit_threshold(y: np.ndarray, pref: np.ndarray) -> float:
    """Highest threshold that still reaches the target sensitivity."""
    best = GRID[0]
    for thr in GRID:
        call = pref >= thr
        tp = int((call & (y == 1)).sum())
        fn = int((~call & (y == 1)).sum())
        if tp + fn and tp / (tp + fn) >= TARGET_SENSITIVITY:
            best = thr
    return float(best)


def bootstrap_auc_ci(y: np.ndarray, s: np.ndarray, n_boot: int = 500, seed: int = 42):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        vals.append(auc(y[idx], s[idx]))
    if not vals:
        return None
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def stage_breakdown(rows, pref, thr, names) -> list:
    """How often each published stage is flagged at the fitted threshold."""
    out = []
    stages = np.array([int(r["stage"]) for r in rows])
    for i, name in enumerate(names):
        sel = stages == i
        if not sel.any():
            continue
        out.append({
            "stage": name,
            "n": int(sel.sum()),
            "referable": int(rows[int(np.argmax(sel))]["label"]),
            "flagged_at_threshold": round(float((pref[sel] >= thr).mean()), 4),
        })
    return out


def report(cohort: str, preds_csv: Path, out_json: Path) -> dict:
    cfg = COHORTS[cohort]
    rows = list(csv.DictReader(open(preds_csv, newline="")))
    y = np.array([int(r["label"]) for r in rows])
    pref = np.array([float(r["pref"]) for r in rows])
    h = np.array([half(r["group"]) for r in rows])
    a, b = h == 0, h == 1

    thr = fit_threshold(y[a], pref[a])
    out = {
        "dataset": f"{cfg['name']} ({cfg['place']}), {cfg['release']}, "
                   f"{cfg['licence']} (Zenodo {cfg['doi']})",
        "cohort": cohort,
        "place": cfg["place"],
        "camera": cfg["camera"],
        "doi": cfg["doi"],
        "licence": cfg["licence"],
        "protocol": f"{cfg['split_note']}; threshold fitted on half A for "
                    f"{int(TARGET_SENSITIVITY * 100)}% sensitivity, evaluated once on half B; "
                    f"model, temperature unchanged",
        "label_mapping": cfg["label_note"],
        "n": len(rows),
        "n_A": int(a.sum()),
        "n_B": int(b.sum()),
        "referable_rate": round(float(y.mean()), 4),
        "auc_all": round(auc(y, pref), 4),
        "auc_ci95": bootstrap_auc_ci(y, pref),
        "auc_A": round(auc(y[a], pref[a]), 4),
        "auc_B": round(auc(y[b], pref[b]), 4),
        "ddr_threshold": round(DDR_THRESHOLD, 4),
        "threshold_fitted_on_A": round(thr, 4),
        "B_before": operating(y[b], pref[b], DDR_THRESHOLD),
        "B_after": operating(y[b], pref[b], thr),
        "A_before": operating(y[a], pref[a], DDR_THRESHOLD),
        "A_after": operating(y[a], pref[a], thr),
        "by_stage": stage_breakdown(rows, pref, thr, cfg["stages"]),
    }
    out_json.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", required=True, choices=sorted(COHORTS))
    ap.add_argument("--data", help="folder of parquet parts, for the prediction step")
    ap.add_argument("--predictions", required=True, help="prediction CSV, written or read")
    ap.add_argument("--out", help="where to write the metrics JSON")
    args = ap.parse_args()

    preds = Path(args.predictions)
    if args.data:
        predict(args.cohort, Path(args.data), preds)
    if args.out:
        report(args.cohort, preds, Path(args.out))


if __name__ == "__main__":
    main()
