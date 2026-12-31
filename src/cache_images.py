"""Crop the black border off each fundus image and cache a 288px copy.

Fundus photographs carry a large black margin that varies by camera. Cropping to
the illuminated disc removes that nuisance variance before resizing. Uses PIL
draft mode (DCT-domain downscale) so decoding 2400px JPEGs stays cheap.

Skips work by globbing the output directories once instead of stat-ing every
target: the shared volume has high per-file metadata latency.
"""
import argparse
import csv
import os
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SIZE = 288


def crop_to_disc(im: Image.Image, pad: int = 8) -> Image.Image:
    g = np.asarray(im.convert("L"))
    mask = g > 12
    if mask.sum() < 0.02 * mask.size:
        return im
    ys, xs = np.where(mask)
    y0, y1 = ys.min(), ys.max()
    x0, x1 = xs.min(), xs.max()
    y0, x0 = max(0, y0 - pad), max(0, x0 - pad)
    y1, x1 = min(im.height, y1 + pad), min(im.width, x1 + pad)
    return im.crop((x0, y0, x1, y1))


def process(src: Path, dst: Path) -> None:
    im = Image.open(src)
    im.draft("RGB", (SIZE * 4, SIZE * 4))
    im = im.convert("RGB")
    im = crop_to_disc(im)
    im = im.resize((SIZE, SIZE), Image.BICUBIC)
    dst.parent.mkdir(parents=True, exist_ok=True)
    im.save(dst, "JPEG", quality=92, optimize=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(DATA / "ddr_manifest.csv"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--already", nargs="*", default=[])
    ap.add_argument("--max-seconds", type=float, default=100.0)
    args = ap.parse_args()

    import time
    have = set()
    for d in args.already:
        p = Path(d)
        if p.is_dir():
            have |= {f.name for f in p.iterdir() if f.suffix == ".jpg"}
    with open(args.manifest) as fh:
        rows = list(csv.DictReader(fh))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    have |= {f.name for f in out.iterdir() if f.suffix == ".jpg"}

    todo = [r for r in rows if r["image"] not in have]
    print(f"already={len(have)} todo={len(todo)} of {len(rows)}", flush=True)
    started = time.time()
    done = failed = 0
    for r in todo:
        if time.time() - started > args.max_seconds:
            break
        try:
            process(Path(r["path"]), out / r["image"])
            done += 1
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL {r['image']}: {exc}", flush=True)
    print(f"chunk done cached={done} failed={failed} remaining={len(todo)-done-failed}", flush=True)


if __name__ == "__main__":
    main()
