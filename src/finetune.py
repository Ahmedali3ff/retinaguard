"""Fine-tune MobileNetV3-Small end to end on DDR, with a linear head.

Frozen ImageNet features under-call moderate DR, so this fine-tunes the whole
backbone. Batch norm runs in eval mode (batch 24 on one CPU core is too small to
re-estimate running statistics safely). Checkpoints after every epoch so a run
that hits the box's time limit loses at most one epoch.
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

import metrics as M
from model import build_model, eval_transform, train_transform

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CACHE = Path("/tmp/rgcache/ddr")
CKPT_DIR = Path("/tmp/rgfinetune")
RES = ROOT / "results"


def read_rows(manifest, split):
    with open(manifest) as fh:
        return [r for r in csv.DictReader(fh) if r["split"] == split]


class FundusSet(torch.utils.data.Dataset):
    def __init__(self, rows, train: bool):
        self.rows = rows
        self.tf = train_transform if train else eval_transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        im = Image.open(CACHE / r["image"]).convert("RGB")
        return self.tf(im), int(r["grade"])


def set_bn_eval(model):
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval()


@torch.no_grad()
def evaluate(model, rows, batch=24):
    model.eval()
    logits, labels = [], []
    for i in range(0, len(rows), batch):
        chunk = rows[i:i + batch]
        x = torch.stack([eval_transform(Image.open(CACHE / r["image"]).convert("RGB")) for r in chunk])
        logits.append(model(x).numpy())
        labels.extend(int(r["grade"]) for r in chunk)
    return np.concatenate(logits), np.array(labels)


def class_weights(labels, num_classes=5, power=0.5):
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    w = 1.0 / np.maximum(counts, 1.0) ** power
    return torch.tensor(w / w.sum() * num_classes, dtype=torch.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--lr-backbone", type=float, default=2.5e-4)
    ap.add_argument("--lr-head", type=float, default=2e-3)
    ap.add_argument("--max-seconds", type=float, default=1000)
    ap.add_argument("--ckpt", default="/tmp/rgfinetune/state.pt")
    args = ap.parse_args()

    torch.set_num_threads(1)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    manifest = str(DATA / os.environ.get("RG_MANIFEST", "ddr_manifest.csv"))
    train_rows = read_rows(manifest, "train")
    valid_rows = read_rows(manifest, "valid")

    model = build_model(hidden=0, dropout=0.2, pretrained=True)
    opt = torch.optim.AdamW([
        {"params": model.features.parameters(), "lr": args.lr_backbone},
        {"params": model.head.parameters(), "lr": args.lr_head},
    ], weight_decay=5e-4)
    labels_all = np.array([int(r["grade"]) for r in train_rows])
    lossf = nn.CrossEntropyLoss(weight=class_weights(labels_all), label_smoothing=0.05)

    state_path = Path(args.ckpt)
    start_epoch = 0
    start_step = 0
    history = []
    if state_path.exists():
        st = torch.load(state_path, map_location="cpu")
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        start_epoch = st["epoch"]
        start_step = st.get("step", -1) + 1
        history = st["history"]
        if start_step >= (len(train_rows) // args.batch):
            start_epoch, start_step = start_epoch + 1, 0
        print(f"resumed at epoch {start_epoch} step {start_step}", flush=True)

    ds = FundusSet(train_rows, train=True)
    steps_per_epoch = len(ds) // args.batch
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * steps_per_epoch)
    started = time.time()

    for epoch in range(start_epoch, args.epochs):
        model.train()
        set_bn_eval(model)
        order = np.random.default_rng(epoch).permutation(len(ds))
        run_loss, seen = 0.0, 0
        t_epoch = time.time()
        for step in range(start_step if epoch == start_epoch else 0, steps_per_epoch):
            idx = order[step * args.batch:(step + 1) * args.batch]
            x = torch.stack([ds[int(i)][0] for i in idx])
            y = torch.tensor([ds[int(i)][1] for i in idx])
            opt.zero_grad()
            out = model(x)
            loss = lossf(out, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            run_loss += float(loss) * len(idx)
            seen += len(idx)
            if step % 50 == 0:
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                            "epoch": epoch, "step": step - 1, "history": history}, state_path)
                print(f"  e{epoch} step {step}/{steps_per_epoch} loss {run_loss/max(1,seen):.4f} "
                      f"({(time.time()-t_epoch)/max(1,seen)*1000:.0f} ms/img)", flush=True)
            if time.time() - started > args.max_seconds:
                print("time budget reached mid-epoch, saving partial state", flush=True)
                break

        vlog, vlab = evaluate(model, valid_rows)
        T = 1.0
        probs = M.softmax(vlog)
        qwk = float(M.cohen_kappa_score(vlab, probs.argmax(1), weights="quadratic"))
        auc = float(M.roc_auc_score((vlab >= 2).astype(int), probs[:, 2:].sum(1)))
        history.append({"epoch": epoch, "loss": run_loss / max(1, seen), "val_qwk": qwk,
                        "val_auc": auc, "seconds": time.time() - t_epoch})
        print(f"epoch {epoch}: loss {run_loss/max(1,seen):.4f} valQWK {qwk:.4f} valAUC {auc:.4f} "
              f"({time.time()-t_epoch:.0f}s)", flush=True)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": epoch,
                    "step": steps_per_epoch - 1, "history": history}, state_path)
        with open(RES / "finetune_history.json", "w") as fh:
            json.dump(history, fh, indent=2)
        if time.time() - started > args.max_seconds:
            break


if __name__ == "__main__":
    main()
