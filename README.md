# RetinaGuard

A retinal photograph goes in, a diabetic-retinopathy grade comes out with a calibrated
confidence and a heat map showing which part of the image drove the answer. It runs in a
browser tab on a CPU: no server, no GPU, no upload. The whole model is one 3.7 MB ONNX file.

![The demo](docs/demo.jpg)

Built for Egypt's 14th National Science and Engineering Fair. Research question: can a
transfer-learned convolutional network spot diabetic retinopathy in retinal images it has
never seen, flag the ones a doctor should review, and explain itself on limited hardware?

---

## Results

All numbers below are measured, saved to `results/*.json` by the scripts in `src/`, and
produced from a single pass over a held-out test set that was not used for any choice.

**Held-out test set, 1,878 images (never seen during training or tuning)**

| metric | value | 95% CI |
|---|---|---|
| Referable-DR AUC | **0.920** | 0.908 – 0.933 |
| Sensitivity (at 0.5) | 0.806 | 0.779 – 0.833 |
| Specificity (at 0.5) | 0.873 | 0.854 – 0.892 |
| Sensitivity (at the 0.295 operating point chosen on validation for 90% sensitivity) | 0.895 | — |
| Specificity at that point | 0.768 | — |
| Accuracy at that point | 0.825 | — |
| 5-grade accuracy | 0.746 | — |
| Quadratic weighted kappa | 0.772 | — |
| PPV / NPV (at 0.5) | 0.839 / 0.846 | — |
| Expected calibration error (top label, after temperature scaling) | 0.024 | — |

Confusion matrix, 5 grades, test set (rows = true, columns = predicted):

| true \ predicted | No DR | Mild | Moderate | Severe | Proliferative |
|---|---|---|---|---|---|
| **No DR** (940) | **782** | 33 | 120 | 0 | 5 |
| **Mild** (94) | 31 | **20** | 42 | 0 | 1 |
| **Moderate** (671) | 96 | 41 | **477** | 39 | 18 |
| **Severe** (36) | 0 | 0 | 13 | **19** | 4 |
| **Proliferative** (137) | 0 | 0 | 31 | 3 | **103** |

Per-grade sensitivity tells the honest story: No DR 0.77, Mild 0.07, Moderate 0.62,
Severe 0.39, Proliferative 0.72. The model is reliable at the two ends of the scale and
weak in the middle, which is exactly where human graders also disagree most.

**External validation, IDRiD (different country, different cameras, never trained on,
temperature and threshold carried over unchanged from DDR)**

| set | n | AUC | sensitivity | specificity |
|---|---|---|---|---|
| IDRiD official test | 103 | 0.852 (CI 0.767 – 0.930) | 0.906 | 0.385 |
| IDRiD remaining | 413 | 0.954 | 0.942 | 0.604 |

Ranking transfers across cameras; the operating point does not. On IDRiD the model refers
far too many healthy eyes. For a triage tool that is the safe direction to fail, and it is
the single most important limitation in this project (see below).

**Cost**

| | |
|---|---|
| Model file | 3.73 MB (fp32 ONNX, single file) |
| Parameters | 1.5 M (MobileNetV3-Small) |
| Inference, 1 CPU thread, native ONNX Runtime | 1.5 ms per image |
| Inference in the browser (WASM, headless Chromium on one core) | 30–75 ms end to end |
| Training | ~140 s per epoch on one CPU core, 5 epochs |

---

## The split matters more than the model

This is the finding I would most want a judge to ask about.

The DDR release ships its own train/validation/test split. Using it, the model scored 0.94
AUC on validation and 0.83 on test. That gap was not overfitting. DDR filenames come in two
forms: patient-style IDs (`007-0004-000.jpg`) and capture timestamps (`20170413102628830.jpg`).
Grouping by that, the released split looks like this:

| split | ID-style n | referable | timestamp n | referable |
|---|---|---|---|---|
| train | 5,002 | 0.56 | 1,258 | **0.00** |
| validation | 1,250 | 0.90 | 1,253 | **0.00** |
| test | 847 | 0.82 | 2,912 | **0.34** |

Every timestamp-named image in train and validation is grade 0 or 1, while the same group is
34% referable in test. A model trained on that split learns "this look means no DR" and
collapses on the test set (sensitivity 0.37 on that group versus 0.88 on the other). The
0.83 AUC was an artefact of the split, not a property of the model.

So this project rebuilds the split: stratified on (capture-source group, grade), fixed seed
42, 70/15/15. Every split now has the same referable rate, 0.449, and the same rate inside
each source group. The result is 8,765 train / 1,879 validation / 1,878 test, and validation
now matches test almost exactly (AUC 0.923 vs 0.920). The split is committed as
`data/ddr_split_clean.csv` so anyone can reproduce it.

A limitation stated plainly: DDR publishes no patient identifiers, so patient-level
disjointness cannot be proven from the released metadata. What I can show is that the split
is balanced per source and grade, and that the external cohort (IDRiD) shares no patients
with DDR by construction.

---

## Method

1. **Data.** DDR (OIA-DDR), 13,673 labelled images from 9,598 patients, four hospitals in
   China. 1,151 images labelled grade 5 ("cannot grade") are excluded because they carry no
   usable ground truth, leaving 12,522. Licence CC BY-NC-SA 4.0; see Credit below.
2. **Preprocessing.** Crop the black margin around the illuminated retinal disc (threshold
   on luminance, bounding box, small pad), resize to 288 px, then 246 px and centre-crop to
   224 px for the network. No CLAHE, no colour normalisation: kept deliberately plain so the
   pipeline is easy to inspect.
3. **Model.** MobileNetV3-Small, ImageNet weights, fine-tuned end to end; a single linear
   layer on the globally pooled 576-d feature vector. Batch norm kept in eval mode because a
   batch of 24 on one CPU core is too small to re-estimate running statistics safely.
4. **Training.** Class-weighted cross-entropy (inverse-frequency, square-root damped), label
   smoothing 0.05, AdamW with a 10× higher learning rate on the head, cosine schedule,
   gradient clipping. Augmentation: random resized crop (0.82–1.0), horizontal flip, ±15°
   rotation, brightness/contrast/saturation jitter.
5. **Calibration.** A single temperature fitted on validation logits by minimising NLL
   (T = 0.663) cuts the top-label expected calibration error to 0.024.
6. **Decision.** "Referable" means grade ≥ 2 (moderate or worse). The shipped threshold
   (0.295) is the highest threshold on validation that still reaches 90% sensitivity.
7. **Explanation.** Grad-CAM on the last convolutional block, explaining the referable score
   (log-sum-exp over moderate/severe/proliferative). Because the head is linear on pooled
   features, the Grad-CAM weights are the classifier weights themselves, so the browser can
   compute the same map exactly, without a backward pass.

A frozen-backbone baseline is included for comparison: 0.917 test AUC, 0.763 kappa. Fine-tuning
adds about 3 AUC points and 9 kappa points on this compute budget. Int8 quantisation was tried
and rejected: it cut test AUC from 0.920 to 0.611, recorded in `results/int8_test_metrics.json`.

---

## The demo

`web/` is a static site. Open `web/index.html` through any static server:

```bash
cd web && python3 -m http.server 8000   # then open http://localhost:8000
```

Everything happens client-side:

- the ONNX model (3.7 MB) and its 11 MB WASM runtime are served from `web/vendor/`, so the
  page works with no network after the first load;
- the same preprocessing runs in JavaScript (disc crop, resize, crop, ImageNet normalise);
- the model returns two tensors in one forward pass: the 7×7 feature map and the 5 logits;
- the heat map is `ReLU(Σ_k w_{c,k} · A_k)` with `w` read from `web/model/head_weights.json`,
  which is exactly the Grad-CAM weight for a linear head;
- the threshold slider shows the real operating-point trade-off, taken from the held-out
  test set (`web/model/operating_points.json`), so the user sees what moving it costs.

Screenshots of the running page: `docs/demo.jpg`, `results/figures/web_result.jpg`,
`results/figures/web_clear.jpg`.

---

## Reproducing

```bash
pip install -r requirements.txt          # torch, torchvision, numpy, pillow, scikit-learn, onnx, onnxruntime
# 1. get the data: DDR from https://github.com/nkicsl/DDR-dataset (Google Drive link, CC BY-NC-SA 4.0)
python src/prepare_data.py               # manifests (needs DDR_GRADING env var pointing at DR_grading/)
python src/cache_images.py --out /tmp/rgcache/ddr
python src/resplit.py                    # clean, stratified split + duplicate check
python src/extract_features.py --split train --from-originals     # frozen-feature baseline
python src/train_head.py                 # head on frozen features
python src/finetune.py --epochs 6 --ckpt /tmp/rgfinetune_clean/state.pt
python src/evaluate_finetuned.py         # test-set numbers -> results/
python src/evaluate_external.py          # IDRiD external numbers
python src/gradcam.py                    # heat-map figures
python src/export_onnx.py                # web/model/retinaguard.onnx + model card
```

Every script writes a JSON or CSV into `results/`; the README numbers come from those files.

## Repository layout

```
src/        data prep, split, features, training, evaluation, Grad-CAM, ONNX export
web/        the demo (static, no build step): index.html, app.js, styles.css, model/, vendor/
data/       manifests and the committed clean split
results/    metrics JSON, prediction CSVs, figures
docs/       screenshots, model card, science-fair writeup and the read-aloud script
```

---

## Limitations

- **Not a medical device.** No regulatory clearance, no clinical validation, never used on a
  real patient. A high score means "worth a clinician's look", never a diagnosis.
- **One dataset, one country.** Four hospitals in China. Performance on Egyptian patients,
  different cameras or different populations is unknown.
- **Thresholds do not travel.** Measured directly: the same threshold that gives 0.90
  sensitivity on DDR gives 0.39 specificity on IDRiD. Any real deployment needs
  recalibration on a sample from the target camera.
- **Mild and severe grades are weak** (sensitivity 0.07 and 0.39). The referral decision is
  much better than the five-grade decision, which is why the tool is framed as triage.
- **Image quality matters.** One of the false positives in `docs/gradcam.png` is a dark image
  with a bright artefact; the model locked onto the artefact. No quality gate is implemented.
- **No patient IDs in DDR**, so patient-level leakage cannot be proven absent, only bounded
  by the source-and-grade stratification described above.
- **Only DR.** No macular oedema grading, no glaucoma, no other pathology.

## What I would do next

1. Get patient-level identifiers or a second labelled cohort and prove leakage-free splits.
2. Per-camera recalibration: fit the temperature and threshold on a small labelled sample
   from each device, and show the sensitivity recover on IDRiD.
3. A quality gate that rejects ungradable images instead of answering confidently.
4. Train on the 1,151 "cannot grade" images as their own class, so the tool can say
   "I cannot read this" rather than guessing.
5. Distillation or a smaller backbone to see how far the size can drop without losing AUC,
   and a proper static-quantisation pass with a real calibration set.

## Credit and licence

Dataset: **OIA-DDR**, Li, Gao, Wang, Guo, Liu and Kang, *Diagnostic assessment of deep
learning algorithms for diabetic retinopathy screening*, Information Sciences 501 (2019)
511–522. Images and labels are licensed CC BY-NC-SA 4.0: non-commercial use, attribution,
share-alike. The only dataset images in this repository are the four demonstration
photographs in `web/samples/`, included under that licence with the credit above; everything
else is code, metrics and figures.

External set: **IDRiD**, Porwal, Pachade and Kokare, CC BY 4.0.

Code in this repository: MIT (see `LICENSE`). The trained weights inherit the non-commercial
terms of the DDR data they were fitted on.
