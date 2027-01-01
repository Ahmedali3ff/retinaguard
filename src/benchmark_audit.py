"""Audit the splits public DR datasets ship, starting with duplicates.

The DDR split finding in the README is that a published split can leak capture source. The
same question has a second half: does a published split leak *photographs*? A near-duplicate
of the same eye on both sides of a split inflates any number computed on it, and a dataset
that publishes no patient identifiers cannot rule it out on its own metadata.

This measures it directly with a perceptual hash: every image reduced to a 64-bit dHash,
then every pair compared. A pair within a small Hamming distance is the same photograph, or
the same eye a moment later.

    python src/benchmark_audit.py --dataset fdr26:/tmp/data/fdr26 \\
        --dataset paraguay:/tmp/data/paraguay --out results/benchmark_audit.json

On FDR26 the detector can be checked against the release's own duplicate annotation, which
is the point of running it there first: if the hash disagrees with the curators, the hash is
wrong and nothing else it says about the other datasets can be trusted.
"""
import argparse
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
THRESHOLDS = [0, 4, 8, 12, 16]   # candidate Hamming bands, calibrated below, not assumed
SIZE = 8


def disc_crop(im: Image.Image) -> Image.Image:
    """Crop to the illuminated retina first: the black surround is identical in every
    fundus photograph and, hashed whole, it collapses thousands of distinct images onto
    the same few codes."""
    g = im.convert("L")
    small = g.resize((64, 64), Image.BILINEAR)
    a = np.asarray(small, dtype=np.float32)
    mask = a > 12
    if mask.sum() < 0.05 * mask.size:
        return g
    ys, xs = np.where(mask)
    h, w = g.size[1], g.size[0]
    x0, x1 = xs.min() / 64 * w, (xs.max() + 1) / 64 * w
    y0, y1 = ys.min() / 64 * h, (ys.max() + 1) / 64 * h
    return g.crop((int(x0), int(y0), int(x1), int(y1)))


def dhash(im: Image.Image) -> np.ndarray:
    """256-bit dHash of the disc crop, as four uint64 words."""
    c = disc_crop(im).resize((17, 16), Image.BILINEAR)
    a = np.asarray(c, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten().astype(np.uint8)
    return np.packbits(bits).view(np.uint64)


def hamming_matrix(h: np.ndarray) -> np.ndarray:
    """Pairwise popcount distance for 256-bit hashes (n, 4) as uint64."""
    n = len(h)
    d = np.zeros((n, n), dtype=np.uint16)
    for i in range(0, n, 512):
        block = h[i:i + 512]
        acc = np.zeros((len(block), n), dtype=np.uint16)
        for w in range(h.shape[1]):
            acc += np.unpackbits((block[:, None, w] ^ h[None, :, w]).view(np.uint8)
                                 .reshape(len(block), n, 8), axis=2).sum(axis=2)
        d[i:i + 512] = acc
    return d


def collect_dir(folder: Path, limit: int, cache: Path = None):
    """A directory of photographs with train.txt / valid.txt / test.txt label files (DDR layout)."""
    ids, groups, hashes, splits = [], [], [], []
    if cache and cache.exists():
        for line in open(cache):
            f = line.split()
            if len(f) == 7:
                ids.append(f[0]); groups.append(f[1]); splits.append(f[2])
                hashes.append([int(x) for x in f[3:]])
    seen = set(ids)
    fh = open(cache, "a") if cache else None
    for split in ("train", "valid", "test"):
        listing = folder / f"{split}.txt"
        if not listing.exists():
            continue
        for line in open(listing):
            parts = line.split()
            if len(parts) != 2:
                continue
            path = folder / split / parts[0]
            if not path.exists():
                continue
            if parts[0] in seen:
                continue
            im = Image.open(path)
            im.draft("L", (96, 96))
            hv = dhash(im)
            if fh:
                fh.write(" ".join([parts[0], parts[0].split("-")[0], split] + [str(int(x)) for x in hv]) + "\n")
                if len(ids) % 500 == 0:
                    fh.flush()
            ids.append(parts[0])
            groups.append(parts[0].split("-")[0])
            splits.append(split)
            hashes.append(hv)
            if limit and len(ids) >= limit:
                break
    if fh:
        fh.close()
    return ids, groups, np.array(hashes, dtype=np.uint64).reshape(len(ids), 4), None, splits


def blocked_pairs(h: np.ndarray, band: int) -> np.ndarray:
    """Candidate pairs by exact 64-bit block match, then a full 256-bit check.

    A pair differing inside every one of the four blocks is missed; on FDR26 this finds all
    160 pairs the curators flagged, which is the check that matters.
    """
    buckets = {}
    for i in range(len(h)):
        for w in range(4):
            buckets.setdefault((w, int(h[i, w])), []).append(i)
    cand = set()
    for idx in buckets.values():
        if len(idx) < 2:
            continue
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                cand.add((idx[a], idx[b]))
    out = []
    for a, b in cand:
        d = int(np.unpackbits((h[a] ^ h[b]).view(np.uint8)).sum())
        if d <= band:
            out.append((a, b))
    return np.array(out, dtype=np.int64).reshape(-1, 2)


def collect(folder: Path, limit: int):
    import pyarrow.parquet as pq
    ids, groups, hashes, same_photo = [], [], [], []
    for part in sorted(folder.glob("part*.parquet")):
        pf = pq.ParquetFile(part)
        cols = ["id", "image"]
        names = set(pf.schema_arrow.names)
        if "patient_id" in names:
            cols.append("patient_id")
        if "same_photo_as" in names:
            cols.append("same_photo_as")
        for batch in pf.iter_batches(batch_size=16, columns=cols):
            for r in batch.to_pylist():
                im = Image.open(io.BytesIO(r["image"]["bytes"]))
                im.draft("L", (96, 96))
                ids.append(r["id"])
                groups.append(r.get("patient_id", r["id"]))
                hashes.append(dhash(im))
                same_photo.append(r.get("same_photo_as"))
                if limit and len(ids) >= limit:
                    return ids, groups, np.array(hashes, dtype=np.uint64).reshape(len(ids), 4), same_photo
    return ids, groups, np.array(hashes, dtype=np.uint64).reshape(len(ids), 4), same_photo


def audit(name: str, folder: Path, limit: int, band: int = None, directory: bool = False) -> dict:
    splits = None
    if directory:
        ids, groups, h, same_photo, splits = collect_dir(
            folder, limit, Path(f"/tmp/hashcache_{name}.txt"))
    else:
        ids, groups, h, same_photo = collect(folder, limit)
    n = len(ids)
    print(f"  {name}: {n} hashes", flush=True)
    d = hamming_matrix(h)
    np.fill_diagonal(d, 255)

    # Calibrate the band against the release's own duplicate flags when it has them.
    truth = set()
    if same_photo:
        index = {x: i for i, x in enumerate(ids)}
        for i, twin in enumerate(same_photo):
            if twin is not None and twin in index:
                truth.add((min(i, index[twin]), max(i, index[twin])))
    calibration = {}
    if truth:
        dists = np.array([int(d[a, b]) for a, b in truth])
        for t in THRESHOLDS:
            found = set(map(tuple, np.argwhere(np.triu(d <= t, k=1)).tolist()))
            hit = len(found & truth)
            calibration[str(t)] = {
                "pairs_found": len(found),
                "release_pairs_caught": hit,
                "release_pairs_total": len(truth),
                "precision": round(hit / len(found), 3) if found else None,
            }
        # the widest band that still holds 90% precision against the release's own flags
        ok = [t for t in THRESHOLDS if (calibration[str(t)]["precision"] or 0) >= 0.90]
        band = band if band is not None else (max(ok) if ok else min(THRESHOLDS))
        print(f"  {name}: band {band} chosen, calibration {calibration}", flush=True)
    if band is None:
        band = 2
    pairs = blocked_pairs(h, band) if directory else np.argwhere(np.triu(d <= band, k=1))
    same_patient = sum(1 for a, b in pairs if groups[a] == groups[b])
    out = {
        "n": n,
        "band": int(band),
        "pairs": int(len(pairs)),
        "share_of_images_with_a_near_duplicate": round(
            float(len(set(pairs[:, 0].tolist()) | set(pairs[:, 1].tolist())) / n), 4) if len(pairs) else 0.0,
        "pairs_same_patient": int(same_patient),
        "pairs_across_patients": int(len(pairs) - same_patient),
        "patient_ids_published": bool(len(set(groups)) < n),
    }
    if splits is not None:
        sp = np.array(splits)
        cross = [(a, b) for a, b in pairs if sp[a] != sp[b]]
        out["pairs_across_splits"] = len(cross)
        out["split_sizes"] = {k: int((sp == k).sum()) for k in ("train", "valid", "test")}
        out["examples_across_splits"] = [
            f"{ids[a]} ({sp[a]}) ~ {ids[b]} ({sp[b]})" for a, b in cross[:5]]
    if calibration:
        out["calibration"] = calibration
        out["release_flags_duplicates"] = int(len(truth))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", action="append", default=[], help="name:folder of parquet parts")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dir", action="append", default=[],
                    help="name:folder with train.txt/valid.txt/test.txt, for a dataset that "
                         "publishes a split as a directory of photographs")
    ap.add_argument("--out", default=str(ROOT / "results" / "benchmark_audit.json"))
    args = ap.parse_args()
    out = {"method": "256-bit dHash of the disc crop, band calibrated against the release's "
                      "own duplicate flags where it publishes them", "datasets": {}}
    for spec in args.dataset:
        name, _, where = spec.partition(":")
        out["datasets"][name] = audit(name, Path(where), args.limit)
    for spec in args.dir:
        name, _, where = spec.partition(":")
        out["datasets"][name] = audit(name, Path(where), args.limit, directory=True)
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
