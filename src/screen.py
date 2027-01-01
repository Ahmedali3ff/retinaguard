"""Screen a folder of retinal photographs from the command line, on CPU.

Uses the same shipped ONNX model and the same preprocessing as the browser demo
(disc crop, resize to 246, centre crop 224, ImageNet normalise), so a reading here
matches the reading on the demo page for the same file.

    python src/screen.py --images web/samples --out readings.csv

Writes one row per image: the five grade probabilities, the referable probability,
the predicted grade and the referral decision at the shipped threshold.
Requires only numpy, pillow and onnxruntime (no torch, no GPU, no network).
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
SIZE = 224
CACHE = 246
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
GRADES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative"]


def disc_box(im: Image.Image) -> tuple[int, int, int, int]:
    """Bounding box of the illuminated retinal disc, mirroring web/app.js discBox()."""
    a = 256
    s = min(1.0, a / max(im.width, im.height))
    w = max(1, round(im.width * s))
    h = max(1, round(im.height * s))
    small = im.convert("RGB").resize((w, h), Image.BILINEAR)
    d = np.asarray(small, dtype=np.float32)
    lum = 0.299 * d[:, :, 0] + 0.587 * d[:, :, 1] + 0.114 * d[:, :, 2]
    mask = lum > 12
    if mask.sum() < 0.02 * w * h:
        return 0, 0, im.width, im.height
    ys, xs = np.where(mask)
    k = 1.0 / s
    x0, x1 = xs.min() * k, (xs.max() + 1) * k
    y0, y1 = ys.min() * k, (ys.max() + 1) * k
    return int(x0), int(y0), int(max(1, x1 - x0)), int(max(1, y1 - y0))


def preprocess(path: Path) -> np.ndarray:
    im = Image.open(path).convert("RGB")
    box = disc_box(im)
    crop = im.crop((box[0], box[1], box[0] + box[2], box[1] + box[3])).resize(
        (CACHE, CACHE), Image.LANCZOS
    )
    off = (CACHE - SIZE) // 2
    crop = crop.crop((off, off, off + SIZE, off + SIZE))
    x = np.asarray(crop, dtype=np.float32) / 255.0
    x = (x - MEAN) / STD
    return np.transpose(x, (2, 0, 1))[None, ...].astype(np.float32)


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, help="folder of fundus photographs")
    ap.add_argument("--out", default="readings.csv")
    ap.add_argument("--model", default=str(WEB / "model" / "retinaguard.onnx"))
    ap.add_argument("--card", default=str(WEB / "model" / "model_card.json"))
    args = ap.parse_args()

    card = json.load(open(args.card))
    temperature = float(card["temperature"])
    threshold = float(card["referral_threshold"])

    sess = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    files = sorted(
        p for p in Path(args.images).iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    )
    if not files:
        raise SystemExit(f"no images found in {args.images}")

    rows = []
    for path in files:
        t0 = time.perf_counter()
        probs = softmax(sess.run(None, {"image": preprocess(path)})[1][0] / temperature)
        ms = (time.perf_counter() - t0) * 1000
        referable = float(probs[2:].sum())
        grade = int(probs.argmax())
        row = {
            "image": path.name,
            "pred_grade": grade,
            "pred_label": GRADES[grade],
            "p_referable": f"{referable:.5f}",
            "refer": int(referable >= threshold),
            "ms": f"{ms:.1f}",
        }
        for name, p in zip(GRADES, probs):
            row[f"p_{name.lower().replace(' ', '_')}"] = f"{p:.5f}"
        rows.append(row)
        print(f"{path.name:32s} {GRADES[grade]:14s} referable={referable:.3f} "
              f"{'REFER' if referable >= threshold else 'no referral':12s} {ms:.0f} ms")

    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nthreshold {threshold:.3f} · temperature {temperature:.3f} · "
          f"{len(rows)} images · wrote {args.out}")
    print("Research prototype, not a diagnostic device.")


if __name__ == "__main__":
    main()
