"""Grad-CAM heat maps on the fine-tuned model.

The explained score is the model's referable score (log-sum-exp of the moderate,
severe and proliferative logits), because that is the decision a clinician would
act on. Heat maps are drawn over the preprocessed 288px image the network saw.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from model import build_model, eval_transform

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path("/tmp/rgcache/ddr")
FIG = ROOT / "results" / "figures"
GRADES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative"]

# simple perceptual ramp: deep blue -> cyan -> yellow -> red
_ANCHORS = np.array([
    [12, 20, 90], [20, 120, 190], [40, 190, 160], [250, 210, 60], [240, 70, 40],
], dtype=np.float32)


def colormap(cam: np.ndarray) -> np.ndarray:
    cam = np.clip(cam, 0, 1)
    pos = cam * (len(_ANCHORS) - 1)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, len(_ANCHORS) - 1)
    frac = (pos - lo)[..., None]
    return (_ANCHORS[lo] * (1 - frac) + _ANCHORS[hi] * frac).astype(np.uint8)


class GradCAM:
    def __init__(self, model):
        self.model = model
        self.acts = None
        self.grads = None
        target = model.features[-1]
        target.register_forward_hook(self._fwd)
        target.register_full_backward_hook(self._bwd)

    def _fwd(self, module, inp, out):
        self.acts = out

    def _bwd(self, module, grad_in, grad_out):
        self.grads = grad_out[0]

    def __call__(self, x):
        self.model.zero_grad()
        fmap = self.model.features(x)
        feat = torch.flatten(F.adaptive_avg_pool2d(fmap, 1), 1)
        logits = self.model.head(feat)
        referable_score = torch.logsumexp(logits[:, 2:], dim=1).sum()
        referable_score.backward()
        weights = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.acts).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam[0, 0].detach().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam, torch.softmax(logits, dim=1)[0].detach().numpy()


def denormalise(t: torch.Tensor) -> np.ndarray:
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img = t.permute(1, 2, 0).numpy() * std + mean
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


def panel(img: np.ndarray, cam: np.ndarray) -> Image.Image:
    overlay = (0.55 * img + 0.45 * colormap(cam)).astype(np.uint8)
    w = img.shape[1]
    canvas = Image.new("RGB", (w * 2 + 8, img.shape[0]), (255, 255, 255))
    canvas.paste(Image.fromarray(img), (0, 0))
    canvas.paste(Image.fromarray(overlay), (w + 8, 0))
    return canvas


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/tmp/rgfinetune_clean/state.pt")
    ap.add_argument("--n", type=int, default=6)
    args = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)

    model = build_model(hidden=0, dropout=0.0, pretrained=False)
    model.load_state_dict(torch.load(args.ckpt, map_location="cpu")["model"])
    model.eval()
    cam_tool = GradCAM(model)

    preds = list(csv.DictReader(open(ROOT / "results" / "finetuned_clean_test_predictions.csv")))
    buckets = {
        "true_positive": [r for r in preds if int(r["grade"]) >= 2 and float(r["p_referable"]) >= 0.8],
        "true_negative": [r for r in preds if int(r["grade"]) == 0 and float(r["p_referable"]) < 0.2],
        "false_negative": [r for r in preds if int(r["grade"]) >= 2 and float(r["p_referable"]) < 0.5],
        "false_positive": [r for r in preds if int(r["grade"]) < 2 and float(r["p_referable"]) >= 0.6],
    }
    picks = []
    for name, items in buckets.items():
        items.sort(key=lambda r: abs(float(r["p_referable"]) - 0.5), reverse=True)
        if items:
            picks.append((name, items[0]))

    tiles = []
    manifest_rows = []
    for name, r in picks[: args.n]:
        img = Image.open(CACHE / r["image"]).convert("RGB")
        x = eval_transform(img).unsqueeze(0)
        cam, probs = cam_tool(x)
        base = denormalise(x[0])
        p = panel(base, cam)
        draw = ImageDraw.Draw(p)
        label = (f"{name}: true {GRADES[int(r['grade'])]} | model {GRADES[int(probs.argmax())]} "
                 f"| referable {probs[2:].sum():.2f}")
        draw.rectangle([0, 0, p.width, 14], fill=(255, 255, 255))
        draw.text((3, 2), label, fill=(0, 0, 0))
        out = FIG / f"gradcam_{name}_{r['image'].replace('.jpg', '')}.png"
        p.save(out)
        tiles.append(p)
        manifest_rows.append({"case": name, "image": r["image"], "true_grade": int(r["grade"]),
                              "pred_grade": int(probs.argmax()), "p_referable": float(probs[2:].sum()),
                              "figure": str(out.relative_to(ROOT))})
        print(f"{name}: {r['image']} true={GRADES[int(r['grade'])]} pred={GRADES[int(probs.argmax())]} "
              f"p_ref={probs[2:].sum():.3f} -> {out.name}", flush=True)

    if tiles:
        w = max(t.width for t in tiles)
        h = sum(t.height for t in tiles) + 6 * (len(tiles) - 1)
        sheet = Image.new("RGB", (w, h), (255, 255, 255))
        y = 0
        for t in tiles:
            sheet.paste(t, (0, y))
            y += t.height + 6
        sheet.save(FIG / "gradcam_grid.png")
        print(f"wrote {FIG / 'gradcam_grid.png'}")
    with open(ROOT / "results" / "gradcam_cases.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["case", "image", "true_grade", "pred_grade", "p_referable", "figure"])
        w.writeheader()
        w.writerows(manifest_rows)


if __name__ == "__main__":
    main()
