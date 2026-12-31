"""External validation on IDRiD.

Nothing is fitted here: temperature and referral threshold come from the DDR
validation split, and are applied unchanged. IDRiD is a different country,
different cameras and shares no patients with DDR by construction.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import metrics as M
from model import build_model, eval_transform

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CACHE = Path("/tmp/rgcache/idrid")
RES = ROOT / "results"
IDRID_NAMES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative"]


@torch.no_grad()
def infer(model, rows, batch=16):
    model.eval()
    logits, labels, names = [], [], []
    for i in range(0, len(rows), batch):
        chunk = rows[i:i + batch]
        x = torch.stack([eval_transform(Image.open(CACHE / r["image"]).convert("RGB")) for r in chunk])
        logits.append(model(x).numpy())
        labels.extend(int(r["grade"]) for r in chunk)
        names.extend(r["image"] for r in chunk)
    return np.concatenate(logits), np.array(labels), names


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/tmp/rgfinetune_clean/state.pt")
    args = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)

    model = build_model(hidden=0, dropout=0.0, pretrained=False)
    st = torch.load(args.ckpt, map_location="cpu")
    model.load_state_dict(st["model"])

    meta = torch.load(ROOT / "artifacts" / "retinaguard_finetuned_clean.pt", map_location="cpu")
    T, thresh = float(meta["temperature"]), float(meta["threshold"])
    print(f"applying DDR-validation temperature={T:.3f} threshold={thresh:.3f} unchanged")

    with open(DATA / "idrid_manifest.csv") as fh:
        rows = list(csv.DictReader(fh))

    out = {"protocol": {"temperature_from": "DDR validation", "threshold_from": "DDR validation",
                        "temperature": T, "threshold": thresh, "fitted_on_idrid": False}}
    for split in ["test", "train"]:
        sub = [r for r in rows if r["split"] == split]
        logits, labels, names = infer(model, sub)
        rep = M.full_report(logits, labels, temperature=T, threshold=0.5)
        rep_t = M.full_report(logits, labels, temperature=T, threshold=thresh)
        rep["referral_at_ddr_threshold"] = rep_t["referral"]
        out[split] = rep
        print(f"IDRiD {split} (n={rep['n']}): acc={rep['five_class']['accuracy']:.4f} "
              f"qwk={rep['five_class']['quadratic_weighted_kappa']:.4f} AUC={rep['referral']['auc']:.4f} "
              f"@0.5 sens={rep['referral']['sensitivity']:.4f} spec={rep['referral']['specificity']:.4f} "
              f"| @{thresh:.2f} sens={rep_t['referral']['sensitivity']:.4f} "
              f"spec={rep_t['referral']['specificity']:.4f}", flush=True)
        probs = M.softmax(logits / T)
        with open(RES / f"idrid_{split}_predictions.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["image", "grade", "pred_grade", "p_referable"])
            for n, g, pr in zip(names, labels, probs):
                w.writerow([n, int(g), int(pr.argmax()), f"{pr[2:].sum():.5f}"])

    with open(RES / "idrid_external_metrics.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print("wrote results/idrid_external_metrics.json")


if __name__ == "__main__":
    main()
