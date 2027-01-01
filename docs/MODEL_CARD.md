# Model card — RetinaGuard v1

## Model details

- **Architecture**: MobileNetV3-Small backbone, 0.92 M parameters in the exported graph,
  ImageNet-initialised, fine-tuned
  end to end, single linear layer on the 576-d globally pooled feature vector.
- **Input**: RGB retinal fundus photograph. The image is cropped to the illuminated disc,
  resized to 246 px and centre-cropped to 224 × 224, then normalised with ImageNet statistics.
- **Outputs**: five logits (No DR, Mild, Moderate, Severe, Proliferative), and the 7 × 7
  feature map from the last convolutional block, used to draw the Grad-CAM overlay.
- **Calibration**: single temperature T = 0.663, fitted on validation logits by minimising
  negative log-likelihood.
- **Decision rule**: referable if the summed probability of Moderate, Severe and
  Proliferative exceeds 0.295. That threshold is the highest value on the validation split
  that still reaches 90% sensitivity.
- **Artifacts**: `web/model/retinaguard.onnx` (3.73 MB, fp32), `artifacts/retinaguard_finetuned_clean.pt`
  (PyTorch state dict), `web/model/head_weights.json` (classifier weights for the browser heat map).

## Intended use

Screening triage research: given a retinal photograph, decide whether a human grader should
look at it sooner. Educational and research use, including science-fair demonstration.

**Not intended for**: diagnosis, treatment decisions, patient communication, or any clinical
workflow. There is no regulatory clearance of any kind. The model has never been evaluated
prospectively on real patients.

## Training data

DDR (OIA-DDR): 13,673 labelled fundus images from 9,598 patients, graded into six classes by
seven graders (Li et al., Information Sciences 2019), licensed CC BY-NC-SA 4.0. 1,151 images labelled grade 5 ("cannot grade") were excluded,
leaving 12,522. The project uses its own split, stratified on capture-source group and grade
(seed 42, 70/15/15), committed as `data/ddr_split_clean.csv`: 8,765 train, 1,879 validation,
1,878 test, 44.9% referable in each.

The published DDR split was deliberately **not** used: it is confounded by capture source
(all timestamp-named images in train/validation are non-referable, while 34% of the same
group in test are referable), which produces a spurious validation-to-test gap.

## Evaluation

Held-out test set (n = 1,878), read once with every choice already frozen:

| metric | value |
|---|---|
| Referable AUC | 0.920 (95% CI 0.908–0.933) |
| Sensitivity / specificity at 0.5 | 0.806 / 0.873 |
| Sensitivity / specificity at 0.295 | 0.895 / 0.768 |
| 5-grade accuracy | 0.746 |
| Quadratic weighted kappa | 0.772 |
| Expected calibration error (top label) | 0.024 |

External validation, IDRiD (never trained on, nothing fitted on it, threshold carried over):
AUC 0.852 on the official 103-image test split (95% CI 0.767–0.930), 0.954 on the remaining
413 images. Specificity at DDR's threshold falls to 0.385 on IDRiD, which measures the
cross-camera calibration failure directly.

Per-grade sensitivity on the test set: No DR 0.77, Mild 0.07, Moderate 0.62, Severe 0.39,
Proliferative 0.72.

Split by capture source on the test set (`results/finetuned_clean_by_source.json`): AUC 0.899
and sensitivity 0.953 at the shipped threshold on the ID-style group (n = 1,066), AUC 0.860 and
sensitivity 0.624 on the timestamp group (n = 812). The averaged 0.895 hides that gap.

## Known limitations and failure modes

1. **Cross-camera calibration.** The referral threshold does not transfer between datasets.
   Any deployment must recalibrate on labelled images from the target device.
2. **Intermediate grades.** Mild and severe grades are detected poorly. The five-grade output
   should not be used as a grading tool; only the binary referral decision is defensible.
3. **Image quality.** Dark images, reflections and artefacts can produce confident wrong
   answers. There is no quality gate. One documented false positive locks onto a bright
   reflection (`docs/gradcam.png`, bottom panel).
4. **Population.** Training data is from one country. Performance on other populations and
   skin/iris pigmentations is unmeasured.
5. **No patient identifiers in DDR**, so patient-level separation of the splits can be
   bounded (source-and-grade stratification) but not proven.
6. **Single pathology.** Diabetic retinopathy only. No macular oedema grading, no glaucoma,
   no other retinal disease.

## Ethical considerations

False negatives delay care; false positives cost a specialist appointment. The shipped
threshold deliberately favours sensitivity (90% target) at the cost of specificity, and the
interface says "refer to a clinician", never "you have diabetic retinopathy". A user-facing
statement of limits is on the demo page itself, not only in this card.

## Licence

Code MIT. Weights were fitted on CC BY-NC-SA 4.0 data and inherit its non-commercial,
share-alike terms. No dataset images are redistributed in this repository.
