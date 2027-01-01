"""Evaluate the fine-tuned model: calibrate on validation, then read the test split once."""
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
CACHE = Path("/tmp/rgcache/ddr")
RES = ROOT / "results"
ART = ROOT / "artifacts"


def read_rows(split):
    import os
    with open(DATA / os.environ.get("RG_MANIFEST", "ddr_manifest.csv")) as fh:
        return [r for r in csv.DictReader(fh) if r["split"] == split]


@torch.no_grad()
def infer(model, rows, batch=24):
    model.eval()
    logits, labels, names = [], [], []
    for i in range(0, len(rows), batch):
        chunk = rows[i:i + batch]
        x = torch.stack([eval_transform(Image.open(CACHE / r["image"]).convert("RGB")) for r in chunk])
        logits.append(model(x).numpy())
        labels.extend(int(r["grade"]) for r in chunk)
        names.extend(r["image"] for r in chunk)
    return np.concatenate(logits), np.array(labels), names


def fit_temperature(logits, labels):
    best = (1e9, 1.0)
    for T in np.linspace(0.5, 5.0, 250):
        p = M.softmax(logits / T)
        nll = -np.log(np.clip(p[np.arange(len(labels)), labels], 1e-12, None)).mean()
        if nll < best[0]:
            best = (nll, float(T))
    return best[1]


def pick_threshold(probs_ref, y_ref, target_sens=0.90):
    """Highest threshold that still reaches the sensitivity target on validation."""
    chosen = 0.05
    for t in np.linspace(0.95, 0.05, 181):
        if M.binary_operating_point(y_ref, probs_ref, float(t))["sensitivity"] >= target_sens:
            chosen = float(t)
            break
    return chosen


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/tmp/rgfinetune/state.pt")
    ap.add_argument("--prefix", default="finetuned_clean",
                    help="prefix for results/<prefix>_metrics.json and predictions")
    args = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    ART.mkdir(parents=True, exist_ok=True)

    model = build_model(hidden=0, dropout=0.2, pretrained=False)
    st = torch.load(args.ckpt, map_location="cpu")
    model.load_state_dict(st["model"])
    print(f"loaded epoch {st['epoch']} checkpoint", flush=True)

    vlog, vlab, _ = infer(model, read_rows("valid"))
    T = fit_temperature(vlog, vlab)
    vprobs = M.softmax(vlog / T)
    thresh = pick_threshold(vprobs[:, 2:].sum(1), M.referable(vlab), 0.90)
    vrep = M.full_report(vlog, vlab, temperature=T, threshold=thresh)
    print(f"temperature={T:.3f} tuned threshold={thresh:.3f}")
    print(f"valid: acc={vrep['five_class']['accuracy']:.4f} qwk={vrep['five_class']['quadratic_weighted_kappa']:.4f} "
          f"AUC={vrep['referral']['auc']:.4f} sens={vrep['referral']['sensitivity']:.4f} "
          f"spec={vrep['referral']['specificity']:.4f}", flush=True)

    tlog, tlab, tnames = infer(model, read_rows("test"))
    trep = M.full_report(tlog, tlab, temperature=T, threshold=0.5)
    trep_tuned = M.full_report(tlog, tlab, temperature=T, threshold=thresh)
    trep["referral_at_tuned_threshold"] = trep_tuned["referral"]
    print(f"test : acc={trep['five_class']['accuracy']:.4f} qwk={trep['five_class']['quadratic_weighted_kappa']:.4f} "
          f"AUC={trep['referral']['auc']:.4f} sens={trep['referral']['sensitivity']:.4f} "
          f"spec={trep['referral']['specificity']:.4f}")
    print(f"test @tuned({thresh:.2f}): sens={trep_tuned['referral']['sensitivity']:.4f} "
          f"spec={trep_tuned['referral']['specificity']:.4f} "
          f"acc={trep_tuned['referral']['accuracy']:.4f}", flush=True)

    probs = M.softmax(tlog / T)
    with open(RES / f"{args.prefix}_test_predictions.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image", "grade", "pred_grade", "p_no_dr", "p_mild", "p_moderate", "p_severe",
                    "p_proliferative", "p_referable"])
        for n, g, pr in zip(tnames, tlab, probs):
            w.writerow([n, int(g), int(pr.argmax()), *[f"{v:.5f}" for v in pr], f"{pr[2:].sum():.5f}"])

    out = {
        "checkpoint_epoch": int(st["epoch"]),
        "config": {"backbone": "mobilenet_v3_small, ImageNet init, fine-tuned end to end",
                   "head": "linear on 576-d pooled features", "temperature": T,
                   "referral_threshold": thresh, "history": st["history"]},
        "valid": vrep, "test": trep,
    }
    with open(RES / f"{args.prefix}_metrics.json", "w") as fh:
        json.dump(out, fh, indent=2)
    torch.save({"model": st["model"], "temperature": T, "threshold": thresh, "epoch": st["epoch"]},
               ART / f"retinaguard_{args.prefix}.pt")
    print(f"wrote results/{args.prefix}_metrics.json and artifacts/retinaguard_{args.prefix}.pt")


if __name__ == "__main__":
    main()
