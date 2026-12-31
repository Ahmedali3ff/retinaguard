"""Pass every image once through the frozen ImageNet backbone and cache 576-d features.

Writes resumable shards so a single-core box can grind through the corpus across
several short runs: data/features/<tag>_<split>/<start>.npz
"""
import argparse
import csv
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from model import build_backbone, eval_transform

SIZE = 288


def crop_to_disc(im, pad=8):
    import numpy as np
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


def open_fundus(path):
    im = Image.open(path)
    im.draft("RGB", (SIZE * 4, SIZE * 4))
    im = im.convert("RGB")
    return crop_to_disc(im).resize((SIZE, SIZE), Image.BICUBIC)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CACHE_DIRS = [Path(d) for d in os.environ.get("RG_CACHE", "/tmp/rgcache").split(":") if d]
OUT = Path(os.environ.get("RG_FEAT", "/tmp/rgfeat"))


def load_batch(paths):
    return torch.stack([eval_transform(Image.open(p).convert("RGB")) for p in paths])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(DATA / "ddr_manifest.csv"))
    ap.add_argument("--tag", default="ddr")
    ap.add_argument("--split", required=True)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--chunk", type=int, default=480, help="images per saved shard")
    ap.add_argument("--max-seconds", type=float, default=90.0)
    ap.add_argument("--from-originals", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(1)
    outdir = OUT / f"{args.tag}_{args.split}"
    outdir.mkdir(parents=True, exist_ok=True)
    with open(args.manifest) as fh:
        rows = [r for r in csv.DictReader(fh) if r["split"] == args.split]

    cache_map = {}
    for d in CACHE_DIRS:
        if d.is_dir():
            cache_map |= {f.name: f for f in d.iterdir() if f.suffix == ".jpg"}
    print(f"cache files visible: {len(cache_map)}", flush=True)

    trunk = build_backbone(pretrained=True).eval()
    import time
    started = time.time()
    done = 0
    with torch.inference_mode():
        for start in range(0, len(rows), args.chunk):
            shard = outdir / f"{start:05d}.npz"
            if shard.exists():
                continue
            if time.time() - started > args.max_seconds:
                print(f"time budget reached at {done} new images", flush=True)
                break
            sub = rows[start:start + args.chunk]
            feats, labels, names = [], [], []
            for i in range(0, len(sub), args.batch_size):
                chunk = sub[i:i + args.batch_size]
                if args.from_originals:
                    x = torch.stack([eval_transform(open_fundus(r["path"])) for r in chunk])
                else:
                    x = load_batch([cache_map[r["image"]] for r in chunk])
                fmap = trunk(x)
                f = torch.flatten(torch.nn.functional.adaptive_avg_pool2d(fmap, 1), 1)
                feats.append(f.numpy().astype(np.float32))
                labels.extend(int(r["grade"]) for r in chunk)
                names.extend(r["image"] for r in chunk)
                done += len(chunk)
            np.savez(shard, features=np.concatenate(feats), labels=np.array(labels),
                     names=np.array(names))
            print(f"shard {shard.name} n={len(sub)} ({done} new)", flush=True)
    have = sum(len(np.load(p)["labels"]) for p in sorted(outdir.glob("*.npz")))
    print(f"{args.tag}/{args.split}: {have}/{len(rows)} features cached", flush=True)


if __name__ == "__main__":
    main()
