"""Train DDR's ungradable photographs as their own class, and measure what that buys.

DDR ships 1,151 photographs its own graders marked grade 5, "cannot grade": no usable
ground truth. The shipped model never saw them, and the demo's quality gate is four hand
written rules that fire on 2.5% of an external cohort and on none of two others. This trains
the ungradable images as a sixth class and asks whether a learned class does better.

Three questions, answered with numbers rather than intent:

1. Can the model recognise an ungradable photograph? Measured as the AUC of the ungradable
   probability, and as the share of grade-5 images it calls ungradable at a chosen threshold.
2. What does it cost on the grades? The five-grade task is measured on the same held-out
   test set the shipped model was measured on, so the comparison is direct.
3. Does it make the tool's answer better? A retake is only worth asking for if the images it
   catches are the ones the model would otherwise get confidently wrong.

    python src/third_class.py cache           # decode once, resumable
    python src/third_class.py train --epochs 3
    python src/third_class.py eval            # results/third_class.json
    python src/third_class.py export          # web/model/ungradable.onnx, only if it earns it

The ungradable class comes from the same DDR release as the rest of the training data, so
anything trained here inherits DDR's CC BY-NC-SA terms.
"""
import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT / "src"))
from model import build_model, eval_transform, train_transform  # noqa: E402

GRADING = Path("/tmp/ddr/x/DDR-dataset/DR_grading")
CACHE = Path("/tmp/rgcache6")
MANIFEST = Path("/tmp/rgcache6/manifest.csv")
CKPT = Path("/tmp/rg6/state.pt")
RES = ROOT / "results"
CACHE_SIZE = 288
CLASSES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative", "Ungradable"]


def build_manifest() -> list:
    rows = []
    for split in ("train", "valid", "test"):
        for line in open(GRADING / f"{split}.txt"):
            parts = line.split()
            if len(parts) != 2:
                continue
            rows.append({"image": parts[0], "grade": int(parts[1]), "split": split})
    return rows


def cache() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    rows = build_manifest()
    with open(MANIFEST, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["image", "grade", "split"])
        w.writeheader()
        w.writerows(rows)
    done = 0
    t0 = time.time()
    for r in rows:
        out = CACHE / r["image"]
        if out.exists():
            done += 1
            continue
        src = GRADING / r["split"] / r["image"]
        im = Image.open(src)
        im.draft("RGB", (CACHE_SIZE * 2, CACHE_SIZE * 2))
        im = im.convert("RGB")
        w_, h_ = im.size
        s = CACHE_SIZE / min(w_, h_)
        im = im.resize((max(1, int(w_ * s)), max(1, int(h_ * s))), Image.BILINEAR)
        im.save(out, quality=92)
        done += 1
        if done % 1000 == 0:
            print(f"  {done}/{len(rows)} cached, {time.time() - t0:.0f}s", flush=True)
    print(f"cache done: {done} images in {time.time() - t0:.0f}s", flush=True)


class Fundus(torch.utils.data.Dataset):
    def __init__(self, rows, train: bool):
        self.rows = rows
        self.tf = train_transform if train else eval_transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        return self.tf(Image.open(CACHE / r["image"]).convert("RGB")), r["grade"]


def load_rows(split):
    return [{"image": r["image"], "grade": int(r["grade"])}
            for r in csv.DictReader(open(MANIFEST)) if r["split"] == split]


def set_bn_eval(model):
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval()


def class_weights(labels, n=6, power=0.5):
    counts = np.bincount(labels, minlength=n).astype(np.float64)
    w = 1.0 / np.maximum(counts, 1.0) ** power
    return torch.tensor(w / w.sum() * n, dtype=torch.float32)


def train(epochs: int, batch: int, lr_backbone: float, lr_head: float, max_seconds: float) -> None:
    rows = load_rows("train")
    print(f"train rows {len(rows)}", flush=True)
    model = build_model(num_classes=6)
    ckpt = torch.load(CKPT, map_location="cpu") if CKPT.exists() else None
    start = 0
    if ckpt:
        model.load_state_dict(ckpt["model"])
        start = ckpt.get("epoch", 0) + 1
        print(f"resuming at epoch {start}", flush=True)
    opt = torch.optim.AdamW([
        {"params": model.features.parameters(), "lr": lr_backbone},
        {"params": model.head.parameters(), "lr": lr_head},
    ], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    lossf = nn.CrossEntropyLoss(weight=class_weights([r["grade"] for r in rows]), label_smoothing=0.05)
    ds = Fundus(rows, train=True)
    dl = torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=True, num_workers=0, drop_last=True)
    t_start = time.time()
    for ep in range(start, epochs):
        model.train()
        set_bn_eval(model)
        run, seen = 0.0, 0
        t0 = time.time()
        for x, y in dl:
            opt.zero_grad()
            out = model(x)
            loss = lossf(out, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            run += float(loss); seen += 1
            if seen % 40 == 0:
                print(f"  ep{ep} {seen}/{len(dl)} loss {run / seen:.4f} "
                      f"{time.time() - t0:.0f}s", flush=True)
            if max_seconds and time.time() - t_start > max_seconds:
                break
        sched.step()
        CKPT.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": model.state_dict(), "epoch": ep}, CKPT)
        print(f"epoch {ep} done, mean loss {run / max(1, seen):.4f}, {time.time() - t0:.0f}s", flush=True)
        if max_seconds and time.time() - t_start > max_seconds:
            print("time budget reached, checkpointed", flush=True)
            break


@torch.no_grad()
def predict(model, rows, batch=24):
    model.eval()
    logits, labels = [], []
    for i in range(0, len(rows), batch):
        chunk = rows[i:i + batch]
        x = torch.stack([eval_transform(Image.open(CACHE / r["image"]).convert("RGB")) for r in chunk])
        logits.append(model(x).numpy())
        labels.extend(r["grade"] for r in chunk)
    return np.concatenate(logits), np.array(labels)


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def auc(y, s):
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=float)
    ranks[order] = np.arange(1, len(s) + 1)
    uniq, inv, counts = np.unique(s, return_inverse=True, return_counts=True)
    sums = np.zeros(len(uniq)); np.add.at(sums, inv, ranks)
    ranks = (sums / counts)[inv]
    pos = y == 1
    n1, n0 = pos.sum(), (~pos).sum()
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")


def evaluate() -> dict:
    model = build_model(num_classes=6)
    model.load_state_dict(torch.load(CKPT, map_location="cpu")["model"])
    out = {"classes": CLASSES, "epochs_trained": int(torch.load(CKPT, map_location="cpu").get("epoch", 0)) + 1}
    for split in ("valid", "test"):
        rows = load_rows(split)
        z, y = predict(model, rows)
        p = softmax(z)
        p_ung = p[:, 5]
        ung = (y == 5)
        gradable = ~ung
        five = p[:, :5]
        grade_pred = five.argmax(1)
        top6 = p.argmax(1)
        block = {
            "n": int(len(y)),
            "n_ungradable": int(ung.sum()),
            "ungradable_auc": round(auc(ung.astype(int), p_ung), 4),
            "ungradable_called_rate": round(float((top6[ung] == 5).mean()), 4),
            "gradable_called_ungradable_rate": round(float((top6[gradable] == 5).mean()), 4),
            "five_grade_accuracy_on_gradable": round(float((grade_pred[gradable] == y[gradable]).mean()), 4),
            "referable_auc_on_gradable": round(
                auc((y[gradable] >= 2).astype(int), five[gradable][:, 2:].sum(1)), 4),
        }
        # what a retake threshold would do
        for thr in (0.5, 0.7, 0.9):
            called = p_ung >= thr
            block[f"retake_at_{thr}"] = {
                "retake_rate": round(float(called.mean()), 4),
                "ungradable_recall": round(float((called & ung).sum() / max(1, ung.sum())), 4),
                "gradable_flagged": round(float((called & gradable).sum() / max(1, gradable.sum())), 4),
            }
        out[split] = block
        print(split, json.dumps(block)[:400], flush=True)
    return out


def export() -> None:
    """Write the ungradable head as its own ONNX, leaving the shipped grading model alone."""
    import torch.onnx
    model = build_model(num_classes=6)
    model.load_state_dict(torch.load(CKPT, map_location="cpu")["model"])
    model.eval()
    dummy = torch.randn(1, 3, 224, 224)
    path = ROOT / "web" / "model" / "ungradable.onnx"
    torch.onnx.export(model, dummy, str(path), input_names=["image"],
                      output_names=["logits6"], opset_version=17, dynamo=False)
    print("wrote", path, path.stat().st_size // 1024, "KB")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["cache", "train", "eval", "export"])
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--lr-backbone", type=float, default=2.5e-4)
    ap.add_argument("--lr-head", type=float, default=2e-3)
    ap.add_argument("--max-seconds", type=float, default=1400)
    args = ap.parse_args()
    if args.command == "cache":
        cache()
    elif args.command == "train":
        train(args.epochs, args.batch, args.lr_backbone, args.lr_head, args.max_seconds)
    elif args.command == "eval":
        out = evaluate()
        (RES / "third_class.json").write_text(json.dumps(out, indent=2) + "\n")
        print("wrote results/third_class.json")
    elif args.command == "export":
        export()


if __name__ == "__main__":
    main()
