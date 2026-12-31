"""Train the classifier head on cached frozen features, calibrate it, evaluate on test.

Selection is done on the validation split only. The test split is read once, at the
end, with the configuration already frozen, so the reported numbers are not tuned
on test.
"""
import argparse
import csv
import itertools
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import metrics as M

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FEAT = Path(os.environ.get("RG_FEAT", "/tmp/rgfeat"))
ART = ROOT / "artifacts"
RES = ROOT / "results"


def load_split(tag, split):
    d = FEAT / f"{tag}_{split}"
    shards = sorted(d.glob("*.npz"))
    if not shards:
        raise SystemExit(f"no features in {d}")
    feats, labels, names = [], [], []
    for p in shards:
        z = np.load(p)
        feats.append(z["features"])
        labels.append(z["labels"])
        names.extend(z["names"].tolist())
    return np.concatenate(feats), np.concatenate(labels), names


def class_weights(labels, mode, num_classes=5):
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    if mode == "none":
        return torch.ones(num_classes)
    w = 1.0 / counts
    if mode == "sqrt":
        w = np.sqrt(w)
    w = w / w.sum() * num_classes
    return torch.tensor(w, dtype=torch.float32)


def make_head(kind, hidden, in_dim=576, num_classes=5):
    if kind == "linear":
        return nn.Linear(in_dim, num_classes)
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.Hardswish(), nn.Dropout(0.3),
                         nn.Linear(hidden, num_classes))


def train_head(Xtr, ytr, Xva, yva, kind, hidden, weight_mode, seed=0, epochs=300, lr=1e-3, wd=1e-3):
    torch.manual_seed(seed)
    head = make_head(kind, hidden)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=wd)
    lossf = nn.CrossEntropyLoss(weight=class_weights(ytr, weight_mode))
    Xtr_t, ytr_t = torch.tensor(Xtr), torch.tensor(ytr)
    Xva_t, yva_t = torch.tensor(Xva), torch.tensor(yva)
    best = (-1e9, None, None)
    for epoch in range(epochs):
        head.train()
        opt.zero_grad()
        out = head(Xtr_t)
        loss = lossf(out, ytr_t)
        loss.backward()
        opt.step()
        if epoch % 5 == 0 or epoch == epochs - 1:
            head.eval()
            with torch.no_grad():
                vlog = head(Xva_t).numpy()
            pred = vlog.argmax(1)
            qwk = M.cohen_kappa_score(yva, pred, weights="quadratic")
            if qwk > best[0]:
                best = (qwk, {k: v.clone() for k, v in head.state_dict().items()}, epoch)
    head.load_state_dict(best[1])
    return head, best[0], best[2]


def fit_temperature(logits, labels, lo=0.5, hi=5.0, steps=200):
    """Grid-search temperature on validation logits (minimise NLL)."""
    best = (1e9, 1.0)
    for T in np.linspace(lo, hi, steps):
        p = M.softmax(logits / T)
        nll = -np.log(np.clip(p[np.arange(len(labels)), labels], 1e-12, None)).mean()
        if nll < best[0]:
            best = (nll, float(T))
    return best[1]


def pick_threshold(probs_ref, y_ref, target_sens=0.90):
    """Lowest calibrated referral threshold on validation that keeps sensitivity
    at or above target; screening should not miss referable eyes."""
    best = 0.5
    for t in np.linspace(0.05, 0.95, 181):
        op = M.binary_operating_point(y_ref, probs_ref, t)
        if op["sensitivity"] >= target_sens:
            best = float(t)
            break
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="ddr")
    ap.add_argument("--out-name", default="head_ddr.pt")
    args = ap.parse_args()
    ART.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)

    Xtr, ytr, _ = load_split(args.tag, "train")
    Xva, yva, _ = load_split(args.tag, "valid")
    print(f"train {Xtr.shape} valid {Xva.shape}")

    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr_n, Xva_n = (Xtr - mu) / sd, (Xva - mu) / sd

    results = []
    for kind, hidden, wmode in itertools.product(["linear", "mlp"], [0, 256],
                                                 ["none", "sqrt", "inv"]):
        if kind == "linear" and hidden:
            continue
        head, qwk, epoch = train_head(Xtr_n, ytr, Xva_n, yva, kind, hidden, wmode)
        with torch.no_grad():
            vlog = head(torch.tensor(Xva_n)).numpy()
        rep = M.full_report(vlog, yva)
        print(f"{kind:6s} h={hidden:3d} w={wmode:4s} valQWK={qwk:.4f} "
              f"val5acc={rep['five_class']['accuracy']:.4f} valAUC={rep['referral']['auc']:.4f}",
              flush=True)
        results.append({"kind": kind, "hidden": hidden, "weight_mode": wmode, "val_qwk": float(qwk),
                        "val_acc": rep["five_class"]["accuracy"], "val_auc": rep["referral"]["auc"],
                        "epoch": epoch, "head": head})

    best = max(results, key=lambda r: (r["val_qwk"], r["val_auc"]))
    print(f"\nselected: {best['kind']} hidden={best['hidden']} weights={best['weight_mode']}")

    head = best["head"]
    with torch.no_grad():
        vlog = head(torch.tensor(Xva_n)).numpy()
    T = fit_temperature(vlog, yva)
    vprobs = M.softmax(vlog / T)
    thresh = pick_threshold(vprobs[:, 2:].sum(1), M.referable(yva), 0.90)
    print(f"temperature={T:.3f} referral_threshold(sens>=0.90 on val)={thresh:.3f}")

    torch.save({"state_dict": head.state_dict(), "kind": best["kind"], "hidden": best["hidden"],
                "mu": torch.tensor(mu), "sd": torch.tensor(sd), "temperature": T,
                "threshold": thresh, "val_qwk": best["val_qwk"]}, ART / args.out_name)

    out = {"config": {"kind": best["kind"], "hidden": best["hidden"],
                      "weight_mode": best["weight_mode"], "temperature": T,
                      "referral_threshold": thresh,
                      "backbone": "mobilenet_v3_small (ImageNet IMAGENET1K_V1), frozen",
                      "input": "288px disc-cropped cache, resized 246 -> centre crop 224"},
           "selection": [{k: v for k, v in r.items() if k != "head"} for r in results]}

    for split in ["valid", "test"]:
        X, y, names = load_split(args.tag, split)
        Xn = (X - mu) / sd
        with torch.no_grad():
            logits = head(torch.tensor(Xn)).numpy()
        rep = M.full_report(logits, y, temperature=T, threshold=0.5)
        rep_t = M.full_report(logits, y, temperature=T, threshold=thresh)
        rep["referral_at_tuned_threshold"] = rep_t["referral"]
        out[split] = rep
        probs = M.softmax(logits / T)
        with open(RES / f"{args.tag}_{split}_predictions.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["image", "grade", "pred_grade", "p_no_dr", "p_mild", "p_moderate",
                        "p_severe", "p_proliferative", "p_referable"])
            for n, g, pr in zip(names, y, probs):
                w.writerow([n, int(g), int(pr.argmax()), *[f"{v:.5f}" for v in pr],
                            f"{pr[2:].sum():.5f}"])
        print(f"{split}: n={rep['n']} acc={rep['five_class']['accuracy']:.4f} "
              f"qwk={rep['five_class']['quadratic_weighted_kappa']:.4f} "
              f"referral AUC={rep['referral']['auc']:.4f} "
              f"sens={rep['referral']['sensitivity']:.4f} spec={rep['referral']['specificity']:.4f} "
              f"@tuned({thresh:.2f}) sens={rep_t['referral']['sensitivity']:.4f} "
              f"spec={rep_t['referral']['specificity']:.4f}", flush=True)

    with open(RES / f"{args.tag}_metrics.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"wrote {RES / f'{args.tag}_metrics.json'}")


if __name__ == "__main__":
    main()
