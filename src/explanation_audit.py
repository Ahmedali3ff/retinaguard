"""Audit the heat map instead of asserting it.

The demo says the map shows where the referable score came from. This measures whether
that is true, on the shipped model, with no training and no new labels beyond the ones
the datasets already publish.

Three tests:

1. Pointing game (IDRiD, 81 images with MA / HE / EX / SE masks). Where the map peaks,
   is there a lesion? Reported against the area the lesions actually cover, which is the
   hit rate a map that ignored the image would get.

2. Insertion / deletion (IDRiD). Reveal the pixels the map ranks highest, one slice at a
   time, and watch the referable probability; then hide them. A map that means something
   climbs fast when its top pixels are revealed and drops fast when they are hidden. Both
   curves are compared with the same procedure on a random ordering.

3. Artefact attribution. Share of the map's mass that falls outside the illuminated retina,
   and whether that share tracks the model's false positives, on four cohorts from four
   cameras. This is the test behind the README's claim that one false positive was the
   model locking onto a bright artefact.

Everything is written to results/explanation_audit.json; the per-image pointing game is
written to results/explanation_pointing.csv so a reader can recheck the counts.

    python src/explanation_audit.py --idrid /tmp/data/idrid/ext \\
        --cohort ddr:results/finetuned_clean_test_predictions.csv \\
        --cohort fdr26:/tmp/data/fdr26 --cohort paraguay:/tmp/data/paraguay \\
        --out results/explanation_audit.json

IDRiD is CC BY 4.0 (the archive carries CC-BY-4.0.txt), Zenodo 10.5281/zenodo.4645403.
The copy used here came from the Hugging Face mirror of the release, unmodified.

MAPLES-DR was the other candidate and is not used: its archive holds masks and grades but
no photographs, and the photographs it annotates are Messidor, which is released on request
to ADCIS. Pairing the two would mean accepting Messidor's terms, so the audit stays on
IDRiD, where images and masks ship together under CC BY 4.0.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from screen import CACHE, MEAN, SIZE, STD, disc_box  # noqa: E402

GRADES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative"]
LESIONS = {"1. Microaneurysms": "MA", "2. Haemorrhages": "HE",
           "3. Hard Exudates": "EX", "4. Soft Exudates": "SE"}
STEPS = np.linspace(0.0, 1.0, 21)
DILATE = 2          # pixels of tolerance around a lesion, at 224
SEED = 42


# ---------------------------------------------------------------- model
class Model:
    def __init__(self) -> None:
        import onnxruntime as ort
        self.sess = ort.InferenceSession(
            str(ROOT / "web" / "model" / "retinaguard.onnx"),
            providers=["CPUExecutionProvider"],
        )
        card = json.load(open(ROOT / "web" / "model" / "model_card.json"))
        self.temperature = float(card["temperature"])
        self.threshold = float(card["referral_threshold"])
        head = json.load(open(ROOT / "web" / "model" / "head_weights.json"))
        w = np.zeros(len(head["W"][0]))
        for g in range(2, 5):
            w += np.asarray(head["W"][g], dtype=np.float32)
        self.w = w

    def run(self, x: np.ndarray):
        """x: (1,3,224,224) normalised. Returns (p_referable, cam 7x7)."""
        out = self.sess.run(None, {"image": x.astype(np.float32)})
        fmap, logits = out[0], out[1][0]
        z = logits / self.temperature
        p = np.exp(z - z.max())
        p /= p.sum()
        cam = np.tensordot(self.w, fmap[0], axes=(0, 0))       # (7,7)
        cam = np.maximum(cam, 0)
        return float(p[2:].sum()), cam


def to_input(img: Image.Image):
    """The demo's preprocessing: disc crop, 246, centre crop 224, ImageNet normalise."""
    box = disc_box(img)
    crop = img.crop((box[0], box[1], box[0] + box[2], box[1] + box[3])).resize(
        (CACHE, CACHE), Image.LANCZOS)
    off = (CACHE - SIZE) // 2
    crop = crop.crop((off, off, off + SIZE, off + SIZE))
    x = np.asarray(crop, dtype=np.float32) / 255.0
    x = (x - MEAN) / STD
    return np.transpose(x, (2, 0, 1))[None, ...].astype(np.float32), crop, box


def upsample(cam: np.ndarray) -> np.ndarray:
    """Bilinear to 224, the same way the demo draws it."""
    c = (cam - cam.min()) / (cam.max() - cam.min() + 1e-9)
    im = Image.fromarray((c * 255).astype(np.uint8))
    return np.asarray(im.resize((SIZE, SIZE), Image.BILINEAR), dtype=np.float32) / 255.0


def retinal_mask(crop: Image.Image) -> np.ndarray:
    """Illuminated retina inside the 224 crop, by the same luminance rule as disc_box."""
    d = np.asarray(crop.convert("RGB"), dtype=np.float32)
    lum = 0.299 * d[:, :, 0] + 0.587 * d[:, :, 1] + 0.114 * d[:, :, 2]
    return lum > 12


def mask_at(mask_img: Image.Image, box, orig_size) -> np.ndarray:
    """A full-resolution annotation mask, cropped and resized exactly like the photograph."""
    m = mask_img.convert("L").resize(orig_size, Image.NEAREST)
    m = m.crop((box[0], box[1], box[0] + box[2], box[1] + box[3])).resize((CACHE, CACHE), Image.NEAREST)
    off = (CACHE - SIZE) // 2
    m = m.crop((off, off, off + SIZE, off + SIZE))
    return np.asarray(m) > 0


def dilate(mask: np.ndarray, r: int) -> np.ndarray:
    out = mask.copy()
    for _ in range(r):
        grown = out.copy()
        grown[1:, :] |= out[:-1, :]
        grown[:-1, :] |= out[1:, :]
        grown[:, 1:] |= out[:, :-1]
        grown[:, :-1] |= out[:, 1:]
        out = grown
    return out


# ---------------------------------------------------------------- 1. pointing game
def idrid_images(root: Path):
    base = root / "A. Segmentation"
    truth = base / "2. All Segmentation Groundtruths"
    for split, sub in [("train", "a. Training Set"), ("test", "b. Testing Set")]:
        for img_path in sorted((base / "1. Original Images" / sub).glob("*.jpg")):
            stem = img_path.stem
            masks = {}
            for folder, suffix in LESIONS.items():
                p = truth / sub / folder / f"{stem}_{suffix}.tif"
                if p.exists():
                    masks[folder] = p
            yield split, stem, img_path, masks


def pointing(model: Model, root: Path, rows: list) -> dict:
    hits = {"raw": 0, "dilated": 0}
    chance, chance_d = [], []
    centre = []
    per_grade = {}
    for split, stem, img_path, masks in idrid_images(root):
        img = Image.open(img_path).convert("RGB")
        x, crop, box = to_input(img)
        p_ref, cam = model.run(x)
        cam224 = upsample(cam)
        y, x_ = np.unravel_index(int(np.argmax(cam224)), cam224.shape)

        union = np.zeros((SIZE, SIZE), dtype=bool)
        for name, path in masks.items():
            union |= mask_at(Image.open(path), box, img.size)
        if union.sum() == 0:
            continue
        union_d = dilate(union, DILATE)
        hit = bool(union[y, x_])
        hit_d = bool(union_d[y, x_])
        hits["raw"] += hit
        hits["dilated"] += hit_d
        chance.append(float(union.mean()))
        chance_d.append(float(union_d.mean()))
        centre.append(float((cam224[56:168, 56:168]).sum() / (cam224.sum() + 1e-9)))
        rows.append({
            "image": stem, "split": split, "p_referable": round(p_ref, 5),
            "peak_y": int(y), "peak_x": int(x_), "hit": int(hit), "hit_dilated": int(hit_d),
            "lesion_area": round(float(union.mean()), 5),
            "lesion_area_dilated": round(float(union_d.mean()), 5),
            "cam_centre_share": round(centre[-1], 4),
        })
    n = len(rows)
    return {
        "n": n,
        "hit_rate": round(hits["raw"] / n, 4),
        "hit_rate_dilated": round(hits["dilated"] / n, 4),
        "chance_rate": round(float(np.mean(chance)), 4),
        "chance_rate_dilated": round(float(np.mean(chance_d)), 4),
        "cam_centre_share_mean": round(float(np.mean(centre)), 4),
        "cam_centre_share_uniform": 0.25,
    }


# ---------------------------------------------------------------- 2. insertion / deletion
def curve(model: Model, x: np.ndarray, order: np.ndarray):
    """Reveal / hide pixels in the given order; return both curves."""
    flat = order.ravel()
    base = x.copy()
    ins, dele = [], []
    for frac in STEPS:
        k = int(round(frac * flat.size))
        keep = np.zeros(flat.size, dtype=bool)
        keep[flat[:k]] = True
        keep = keep.reshape(SIZE, SIZE)

        xi = base.copy()
        xi[0, :, ~keep] = 0.0        # 0 in normalised space is the ImageNet mean
        pi, _ = model.run(xi)
        ins.append(pi)

        xd = base.copy()
        xd[0, :, keep] = 0.0
        pd, _ = model.run(xd)
        dele.append(pd)
    return np.array(ins), np.array(dele)


def auc_of(y: np.ndarray) -> float:
    """Trapezoid over the 0..1 reveal fraction, so 0.5 is the trivial constant curve."""
    return float(np.trapezoid(y, STEPS))


def faithfulness(model: Model, root: Path, limit: int) -> dict:
    rng = np.random.default_rng(SEED)
    ins_c, del_c, ins_r, del_r = [], [], [], []
    for i, (split, stem, img_path, masks) in enumerate(idrid_images(root)):
        if limit and i >= limit:
            break
        img = Image.open(img_path).convert("RGB")
        x, crop, box = to_input(img)
        _, cam = model.run(x)
        cam224 = upsample(cam)
        order = np.argsort(-cam224, axis=None)
        ins, dele = curve(model, x, order)
        ins_c.append(ins); del_c.append(dele)
        rnd = np.argsort(rng.random(cam224.size))
        ins2, del2 = curve(model, x, rnd)
        ins_r.append(ins2); del_r.append(del2)
        print(f"  faithfulness {i + 1}", flush=True)
    n_images = len(ins_r)
    ins_c, del_c = np.mean(ins_c, axis=0), np.mean(del_c, axis=0)
    ins_r, del_r = np.mean(ins_r, axis=0), np.mean(del_r, axis=0)
    return {
        "n": n_images,
        "insertion_auc_cam": round(auc_of(ins_c), 4),
        "insertion_auc_random": round(auc_of(ins_r), 4),
        "deletion_auc_cam": round(auc_of(del_c), 4),
        "deletion_auc_random": round(auc_of(del_r), 4),
        "insertion_curve_cam": [round(v, 4) for v in ins_c],
        "insertion_curve_random": [round(v, 4) for v in ins_r],
        "deletion_curve_cam": [round(v, 4) for v in del_c],
        "deletion_curve_random": [round(v, 4) for v in del_r],
    }


# ---------------------------------------------------------------- 3. artefacts
def artefact_stats(model: Model, pairs) -> dict:
    """pairs yields (PIL image, label) with label None when the cohort has no grades."""
    outside, density, p_refs, ys, lums = [], [], [], [], []
    for img, y in pairs:
        x, crop, _ = to_input(img)
        p_ref, cam = model.run(x)
        cam224 = upsample(cam)
        retina = retinal_mask(crop)
        tot = cam224.sum() + 1e-9
        share = float(cam224[~retina].sum() / tot)
        outside.append(share)
        area_out = float((~retina).mean())
        # 1.0 means the map spreads over the border exactly in proportion to its area;
        # above 1 means the map is drawn to it.
        density.append((share / (area_out + 1e-9)) / ((1 - share) / (1 - area_out + 1e-9) + 1e-9))
        p_refs.append(p_ref)
        ys.append(y if y is not None else -1)
        lums.append(float(np.asarray(crop.convert("L"), dtype=np.float32).mean()))
    density = np.array(density)
    outside = np.array(outside); p_refs = np.array(p_refs); ys = np.array(ys); lums = np.array(lums)
    call = p_refs >= model.threshold
    out = {"n": int(len(ys)),
           "outside_share_mean": round(float(outside.mean()), 4),
           "outside_density_ratio_mean": round(float(np.median(density)), 3)}
    if (ys >= 0).all():
        for name, sel in [("tp", call & (ys == 1)), ("fp", call & (ys == 0)),
                          ("tn", ~call & (ys == 0)), ("fn", ~call & (ys == 1))]:
            if sel.sum():
                out[f"outside_share_{name}"] = round(float(outside[sel].mean()), 4)
                out[f"outside_density_{name}"] = round(float(np.median(density[sel])), 3)
                out[f"n_{name}"] = int(sel.sum())
        if 0 < (call & (ys == 0)).sum() < len(call):
            out["outside_share_fp_minus_others"] = round(
                float(outside[call & (ys == 0)].mean() - outside[~(call & (ys == 0))].mean()), 4)
    # Spearman between the artefact share and how wrong the model is, and with darkness
    def spearman(a, b):
        ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
        return float(np.corrcoef(ra, rb)[0, 1])
    if (ys >= 0).all():
        out["spearman_outside_vs_error"] = round(spearman(outside, p_refs - ys), 4)
        if call.sum() > 2 and (~call).sum() > 2:
            out["spearman_density_vs_error_referred_only"] = round(
                spearman(density[call], (p_refs - ys)[call]), 4)
    out["spearman_outside_vs_brightness"] = round(spearman(outside, lums), 4)
    return out


def bounded(paths, size: int = 1600):
    """Open big fundus JPEGs at a bounded decode size, one at a time.

    The full-resolution files are 4288x2848; decoding all of them at once exhausts the
    box. The disc crop lands on 246 px anyway, so a 1600 px draft decode changes the
    pixels far less than the resize that follows it.
    """
    import gc
    for i, p in enumerate(paths):
        im = Image.open(p)
        im.draft("RGB", (size, size))
        yield im.convert("RGB")
        im.close()
        if i % 10 == 9:
            gc.collect()


def parquet_images(folder: Path, limit: int):
    import pyarrow.parquet as pq
    seen = 0
    for part in sorted(folder.glob("part*.parquet")):
        pf = pq.ParquetFile(part)
        cols = ["image", "label"]
        for batch in pf.iter_batches(batch_size=16, columns=cols):
            for r in batch.to_pylist():
                import io
                im = Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB")
                yield im, 1 if int(r["label"]) >= 2 else 0
                seen += 1
                if limit and seen >= limit:
                    return


def csv_images(path: Path, limit: int, images_dir: Path):
    """DDR test predictions + the photographs, if they happen to be on disk."""
    rows = list(csv.DictReader(open(path)))
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(rows), size=min(limit, len(rows)), replace=False)
    for i in sorted(idx):
        r = rows[i]
        p = images_dir / r["image"]
        if not p.exists():
            continue
        yield Image.open(p).convert("RGB"), 1 if int(r["grade"]) >= 2 else 0


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--idrid", required=True, help="extracted 'A. Segmentation' parent")
    ap.add_argument("--cohort", action="append", default=[],
                    help="name:folder or name:predictions.csv")
    ap.add_argument("--ddr-images", default="", help="folder of DDR test photographs")
    ap.add_argument("--faithfulness-limit", type=int, default=0)
    ap.add_argument("--cohort-limit", type=int, default=200)
    ap.add_argument("--out", default=str(ROOT / "results" / "explanation_audit.json"))
    args = ap.parse_args()

    model = Model()
    root = Path(args.idrid)
    rows: list = []
    print("pointing game", flush=True)
    pg = pointing(model, root, rows)
    with open(ROOT / "results" / "explanation_pointing.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    print("insertion / deletion", flush=True)
    faith = faithfulness(model, root, args.faithfulness_limit)

    print("artefacts", flush=True)
    artefacts = {}
    artefacts["idrid"] = artefact_stats(
        model, ((im, None) for im in bounded([p for _, _, p, _ in idrid_images(root)])))
    for spec in args.cohort:
        name, _, where = spec.partition(":")
        path = Path(where)
        gen = parquet_images(path, args.cohort_limit) if path.is_dir() \
            else csv_images(path, args.cohort_limit, Path(args.ddr_images or "."))
        artefacts[name] = artefact_stats(model, gen)
        if artefacts[name]["n"] == 0:
            print(f"  {name}: no images found at {where}", flush=True)
            del artefacts[name]
            continue
        print(f"  {name}: n={artefacts[name]['n']}", flush=True)

    out = {
        "model": "retinaguard.onnx, temperature and threshold as shipped",
        "pointing_game": pg,
        "faithfulness": faith,
        "artefacts": artefacts,
        "notes": {
            "pointing": "hit = the map's peak pixel lies on a lesion annotation (MA/HE/EX/SE); "
                        "chance = the share of the crop those annotations cover",
            "faithfulness": "pixels ranked by the map, revealed or hidden in 5% slices, "
                            "occluded pixels set to the ImageNet mean; AUC over the slice axis, "
                            "0.5 being a flat curve",
            "artefacts": "share of the map's mass outside the illuminated retina in the 224 crop, "
                         "and the density ratio: (mass outside / area outside) / (mass inside / area inside), "
                         "median over images, where 1.0 means the map spreads over the border in "
                         "proportion to its area. Only interpretable where the map has signal: on an "
                         "image the model scores near zero the map is close to flat and the share is "
                         "noise, which is why the true-negative row is not evidence.",
        },
    }
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "notes"}, indent=2)[:2000])


if __name__ == "__main__":
    main()
