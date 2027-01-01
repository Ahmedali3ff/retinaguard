"""Write the camera profiles the demo shows, from measured files only.

The demo lets a reader pick the camera the photograph came from and see what the
decision threshold does there. Every number in `web/model/camera_profiles.json` comes
from a committed file, never from this script's author:

  ddr       results/finetuned_clean_test_predictions.csv, the held-out test set
  fdr26     results/fdr26_recalibration.json + results/fdr26_predictions.csv
  paraguay  results/paraguay_recalibration.json + results/paraguay_predictions.csv

Each profile carries the whole measured operating curve for that cohort, so the demo's
slider reads real sensitivity and specificity at any position, not an interpolation.

    python src/export_camera_profiles.py
"""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "web" / "model" / "camera_profiles.json"
GRID = np.round(np.arange(0.05, 0.9501, 0.005), 4)

CARD = json.load(open(ROOT / "web" / "model" / "model_card.json"))

LABELS = {
    "ddr": {"en": "DDR · China", "ar": "DDR · الصين",
            "note_en": "the training cohort, held-out test set",
            "note_ar": "مجموعة التدريب، مجموعة الاختبار المحجوزة"},
    "fdr26": {"en": "FDR26 · Morocco", "ar": "FDR26 · المغرب",
              "note_en": "different country, different cameras",
              "note_ar": "بلد مختلف وكاميرات مختلفة"},
    "paraguay": {"en": "Paraguay", "ar": "باراجواي",
                 "note_en": "different country, Zeiss Visucam 500",
                 "note_ar": "بلد مختلف، كاميرا Zeiss Visucam 500"},
}


def curve(y: np.ndarray, p: np.ndarray) -> list:
    out = []
    for thr in GRID:
        call = p >= thr
        tp = int((call & (y == 1)).sum())
        fn = int((~call & (y == 1)).sum())
        tn = int((~call & (y == 0)).sum())
        fp = int((call & (y == 0)).sum())
        out.append({
            "threshold": float(thr),
            "sensitivity": round(tp / (tp + fn), 4) if tp + fn else None,
            "specificity": round(tn / (tn + fp), 4) if tn + fp else None,
            "referred_fraction": round(float(call.mean()), 4),
        })
    return out


def at(c: list, thr: float) -> dict:
    return min(c, key=lambda r: abs(r["threshold"] - thr))


def ddr_profile() -> dict:
    rows = list(csv.DictReader(open(RES / "finetuned_clean_test_predictions.csv")))
    y = np.array([1 if int(r["grade"]) >= 2 else 0 for r in rows])
    p = np.array([float(r["p_referable"]) for r in rows])
    c = curve(y, p)
    thr = float(CARD["referral_threshold"])
    return {
        "id": "ddr",
        "labels": LABELS["ddr"],
        "cohort": "DDR (OIA-DDR), China",
        "n": len(rows),
        "auc": round(CARD["metrics"]["test_auc"], 4),
        "fitted_threshold": round(thr, 4),
        "fitted_note_en": "highest threshold on validation that still reaches 90% sensitivity",
        "fitted_note_ar": "أعلى حد على بيانات التحقق مع الحفاظ على حساسية ٩٠٪",
        "whole_cohort_point": at(c, thr),
        "curve": c,
        "source": "results/finetuned_clean_test_predictions.csv",
    }


def external_profile(cohort: str) -> dict:
    m = json.load(open(RES / f"{cohort}_recalibration.json"))
    rows = list(csv.DictReader(open(RES / f"{cohort}_predictions.csv")))
    y = np.array([int(r["label"]) for r in rows])
    p = np.array([float(r["pref"]) for r in rows])
    c = curve(y, p)
    thr = float(m["threshold_fitted_on_A"])
    return {
        "id": cohort,
        "labels": LABELS[cohort],
        "cohort": m["dataset"],
        "place": m["place"],
        "camera": m["camera"],
        "doi": m["doi"],
        "licence": m["licence"],
        "n": m["n"],
        "auc": m["auc_all"],
        "auc_ci95": m.get("auc_ci95"),
        "fitted_threshold": round(thr, 4),
        "fitted_note_en": f"fitted on half A ({m['n_A']} images) for 90% sensitivity, "
                          f"then measured once on half B ({m['n_B']} images)",
        "fitted_note_ar": f"اتحدّد على النص الأول ({m['n_A']} صورة) عند حساسية ٩٠٪، "
                          f"وبعدين اتقاس مرة واحدة على النص التاني ({m['n_B']} صورة)",
        "ddr_threshold_result": m["B_before"],
        "recalibrated_result": m["B_after"],
        "whole_cohort_point": at(c, thr),
        "curve": c,
        "source": f"results/{cohort}_recalibration.json",
    }


def main() -> None:
    profiles = [ddr_profile(), external_profile("fdr26"), external_profile("paraguay")]
    out = {
        "generated_by": "src/export_camera_profiles.py",
        "shipped_threshold": round(float(CARD["referral_threshold"]), 4),
        "profiles": profiles,
    }
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    for pr in profiles:
        h = pr["whole_cohort_point"]
        print(f"{pr['id']:9s} n={pr['n']:5d} auc={pr['auc']:.4f} thr={pr['fitted_threshold']:.3f} "
              f"sens={h['sensitivity']:.3f} spec={h['specificity']:.3f}")
    print("wrote", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
