# RetinaGuard — written summary (for the submission)

**Research question.** Can a transfer-learned convolutional network identify signs of
diabetic retinopathy in retinal photographs it has never seen, flag the eyes that need a
clinician, report a calibrated confidence, and explain its decision, on hardware without a
GPU?

**What was built.** A MobileNetV3-Small network, initialised from ImageNet weights and
fine-tuned end to end on 8,765 retinal photographs, with a linear classification head over
globally pooled features. A single temperature, fitted on validation data, calibrates the
probabilities. Grad-CAM produces the heat map. The trained model exports to a 3.7 MB ONNX
file that runs in a browser tab on one CPU thread, so an image never leaves the device.

**Data.** DDR (OIA-DDR), 13,673 labelled photographs from 9,598 patients across four Chinese
hospitals, licensed CC BY-NC-SA 4.0. 1,151 images labelled "cannot grade" were excluded,
leaving 12,522. External validation used IDRiD (516 images, India, CC BY 4.0), which was
never used for training or for any design choice.

**A finding about the data that changed the result.** The published DDR split produces a
large validation-to-test gap (AUC 0.94 to 0.83). Investigating it showed the split is
confounded by capture source: every timestamp-named image in the training and validation
splits is grade 0 or 1, while the same group is 34% referable in the test split. The model
learns a shortcut that does not hold on test. The project therefore rebuilds the split,
stratified on source group and grade with a fixed seed, giving 8,765 / 1,879 / 1,878 images
with an identical 44.9% referable rate in every split. Validation and test AUC then agree
(0.923 vs 0.920), which is the evidence that the evaluation is trustworthy.

**Results on the held-out test set (n = 1,878, never used for any choice).**
Referable-DR AUC 0.920 (95% CI 0.908–0.933). Sensitivity 0.806 and specificity 0.873 at a
0.5 threshold; at the operating point chosen on validation for 90% sensitivity, sensitivity
0.895, specificity 0.768 and accuracy 0.825. Five-grade accuracy 0.746, quadratic weighted
kappa 0.772. Expected calibration error 0.024 after temperature scaling. Per-grade
sensitivity is strong at the extremes (No DR 0.77, Proliferative 0.72) and weak in the middle
(Mild 0.07, Severe 0.39), which is stated openly.

**External validation.** On IDRiD the ranking transfers (AUC 0.852 on the official 103-image
test set, 0.954 on the remaining 413) but the operating point does not: specificity falls to
0.385 at DDR's threshold. This is a direct measurement of the cross-camera calibration
problem, not a guess, and it is the strongest argument for per-device recalibration before
any real use.

**Cost.** 3.73 MB model, 0.92 M parameters, 1.5 to 2 ms of model time per image on one CPU
thread natively, 30–75 ms end to end in a headless browser. Training took about 108 seconds
per epoch on a single CPU core, five epochs. Int8 quantisation was attempted and rejected because it reduced test AUC
from 0.920 to 0.611.

**Limitations.** Not a medical device, no regulatory clearance, never tested on a real
patient. One dataset from one country; no patient identifiers are published, so
patient-level separation can be bounded but not proven. Intermediate grades are weak.
Image artefacts can fool the model (one documented false positive locks onto a bright
reflection). Only diabetic retinopathy is detected; no macular oedema or other pathology.

**Next steps.** A labelled cohort with patient identifiers; per-camera recalibration with a
small labelled sample per device; an image-quality gate that refuses ungradable photographs;
training the 1,151 "cannot grade" images as an explicit class so the tool can say "I cannot
read this".
