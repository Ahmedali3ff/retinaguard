<p align="center">
  <img src="docs/banner.png" alt="RetinaGuard: on-device diabetic retinopathy triage" width="100%">
</p>

<p align="center">
  <a href="https://github.com/Ahmedali3ff/retinaguard/actions/workflows/check.yml"><img alt="check" src="https://github.com/Ahmedali3ff/retinaguard/actions/workflows/check.yml/badge.svg"></a>
  <a href="https://retinaguard-web.vercel.app"><img alt="live demo" src="https://img.shields.io/badge/demo-live-ffb257"></a>
  <img alt="licence" src="https://img.shields.io/badge/licence-MIT-4bd6a3">
  <img alt="model" src="https://img.shields.io/badge/model-0.92M%20params%20%C2%B7%203.73%20MB-8d96a3">
  <img alt="test AUC" src="https://img.shields.io/badge/test%20AUC-0.920-8d96a3">
</p>

**A retinal photograph in, a referral decision out, with the heat map that explains it.** The
whole model is one 3.7 MB ONNX file that runs in a browser tab on a CPU: no server, no GPU, no
upload.

**[Open the live demo](https://retinaguard-web.vercel.app)** and pick one of the four sample
photographs. Nothing is uploaded and no account is needed.

<p align="center">
  <img src="docs/demo.jpg" alt="The RetinaGuard demo: a retinal photograph on the left, the reading and the Grad-CAM heat map on the right" width="100%">
  <br>
  <sub>The demo on a held-out test image: referable probability 1.000, and the region that drove it.</sub>
</p>

Built for Egypt's 14th National Science and Engineering Fair. Research question: can a
transfer-learned convolutional network spot diabetic retinopathy in retinal images it has
never seen, flag the ones a doctor should review, and explain itself on limited hardware?

---

## What it does

- **Grades the photograph** on the international five-step scale, No DR, Mild, Moderate,
  Severe, Proliferative, and turns that into one triage question: does this eye need a
  clinician?
- **Gives a calibrated probability**, not a bare label. A single temperature fitted on
  validation data brings the top-label expected calibration error to 0.024, so a 0.8 means
  roughly 80 times out of 100.
- **Lets the threshold move**, and shows what moving it costs. The slider carries the real
  operating points measured on the held-out test set, so 0.30 tells you it refers 53% of
  eyes and catches 89% of the referable ones.
- **Screens several photographs at once.** Drop a folder on the demo and it reads every
  image in the tab, one row per photograph, and exports the table as CSV. Each row opens
  that image's own reading and heat map, and each has its own one-page report.
- **Shows what the threshold does on other cameras.** Pick a camera profile and the slider
  reads that cohort's measured operating curve, not DDR's. The Morocco and Paraguay
  profiles carry the numbers from the external runs below.
- **Shows what it looked at.** The heat map is Grad-CAM on the last convolutional block,
  computed exactly from the linear head weights, with no backward pass.
- **Runs where the photograph already is.** 3.7 MB, 0.92 M parameters, one CPU thread,
  about 1.5 ms of model time natively and 31 to 75 ms end to end in the browser tab.
- **Screens a folder from the command line.** `src/screen.py` runs the same model and the
  same preprocessing offline and writes one CSV row per image, for a clinic with a folder of
  photographs and no browser.
- **Reports what it cannot do.** Per-grade sensitivities, the external cohort where the
  operating point does not transfer, and the split that had to be rebuilt are all in the
  results below.

---

## Why this exists

Diabetic retinopathy is the leading cause of blindness in working-age adults, and it is
treatable when it is caught early: the World Health Organization lists early detection and
timely treatment for DR as crucial to avoiding irreversible vision loss, and counts
3.9 million people whose distance vision is impaired or lost to it
([WHO fact sheet, 2026](https://www.who.int/news-room/fact-sheets/detail/blindness-and-visual-impairment)).

The screening bottleneck is not the camera, it is the grader. Someone has to look at every
photograph, and there are far fewer graders than people with diabetes. Deep learning
answered that in the research literature a decade ago: Gulshan and colleagues reported an
AUC of 0.991 on EyePACS-1 and 0.990 on Messidor-2 for referable DR, with 90.3% sensitivity
at 98.1% specificity ([JAMA 2016](https://pubmed.ncbi.nlm.nih.gov/27898976)). One autonomous
system went through a prospective primary-care trial at 87.2% sensitivity and 90.7%
specificity and became the first FDA-authorized autonomous AI for this task
([npj Digital Medicine 2018](https://www.nature.com/articles/s41746-018-0040-6)).

Those numbers come with assumptions: a GPU somewhere, a curated multi-site training set, and
a regulatory pathway. Three things are missing for the setting this project is aimed at, and
they are what the work below is about.

1. **A benchmark split you can trust.** The usual public benchmark, DDR, ships its own
   train/test split, and that split leaks capture source: filenames reveal two capture
   groups, and one of them sits at grade 0 or 1 in train and validation while being 34%
   referable in test. A model trained on it learns the shortcut. This project rebuilds the
   split, stratified on source group and grade, and commits it, so a number here means
   something.
2. **Hardware that is already in the room.** A model that needs a GPU does not reach a
   clinic with a laptop. This one is 0.92 M parameters and runs inside a browser tab.
3. **Honest reporting.** Ranking transfers across cameras, the operating point does not, and
   the middle grades are weak. Those results are below, unrounded.

---

## Results

All numbers below are measured, saved to `results/*.json` by the scripts in `src/`, and
produced from a single pass over a held-out test set that was not used for any choice. Each
figure in this section can be recomputed from the committed prediction CSVs with numpy
alone.

**Held-out test set, 1,878 images (never seen during training or tuning)**

| metric | value | 95% CI |
|---|---|---|
| Referable-DR AUC | **0.920** | 0.908 - 0.933 |
| Sensitivity (at 0.5) | 0.806 | 0.779 - 0.833 |
| Specificity (at 0.5) | 0.873 | 0.854 - 0.892 |
| Sensitivity at the shipped threshold (0.295, chosen on validation for 90% sensitivity) | 0.895 | 0.872 - 0.914 |
| Specificity at that threshold | 0.768 | — |
| Accuracy at that threshold | 0.825 | — |
| 5-grade accuracy | 0.746 | — |
| Quadratic weighted kappa | 0.772 | — |
| PPV / NPV (at 0.5) | 0.839 / 0.846 | — |
| Expected calibration error (top label, after temperature scaling, 10 bins) | 0.024 | — |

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

**External validation, IDRiD** (different country, different cameras, never trained on,
temperature and threshold carried over unchanged from DDR; `results/idrid_external_metrics.json`)

| set | n | AUC | sensitivity | specificity |
|---|---|---|---|---|
| IDRiD official test | 103 | 0.852 (CI 0.767 - 0.930) | 0.906 | 0.385 |
| IDRiD remaining | 413 | 0.954 | 0.942 | 0.604 |

Ranking transfers across cameras; the operating point does not. On IDRiD the model refers
far too many healthy eyes. For a triage tool that is the safe direction to fail, and it is
the single most important limitation in this project (see below).

**Per-camera recalibration, two external cohorts** (`src/evaluate_recalibration.py`)

Ranking travels; the operating point travels on some cameras and not others, and the only
way to know which is to measure it. The protocol is the same for both cohorts and for both
runs: split the cohort in half, fit one threshold on half A for 90% sensitivity, then report
half B once at DDR's shipped 0.295 and once at the fitted threshold. The model, its
temperature and its weights are untouched. Only the decision moves.

| cohort | n | AUC (95% CI) | fitted threshold | half B at 0.295, sens / spec | half B at the fitted threshold, sens / spec |
|---|---|---|---|---|---|
| FDR26, Morocco (`results/fdr26_recalibration.json`) | 2,777 | 0.870 (0.857 - 0.881) | 0.325 | 0.917 / 0.527 | **0.905 / 0.598** |
| Paraguay (`results/paraguay_recalibration.json`) | 1,437 | 0.960 (0.951 - 0.968) | 0.275 | 0.928 / 0.858 | **0.931 / 0.835** |

Two different answers, and both are worth having. On the Moroccan cameras the threshold was
set too low: recalibration recovered seven points of specificity (0.527 to 0.598) for one
point of sensitivity. On the Paraguayan cameras the shipped threshold was already close to
right, and moving it to 0.275 bought nothing: specificity fell from 0.858 to 0.835 and
sensitivity rose by 0.3 points. A recalibration step that helps on one cohort and does
nothing on the next is exactly why this has to be measured per camera instead of assumed.

Which published stage gets flagged, at each cohort's fitted threshold:

| FDR26 stage | n | flagged | | Paraguay stage | n | flagged |
|---|---|---|---|---|---|---|
| none | 485 | 0.361 | | no DR | 711 | 0.155 |
| mild | 630 | 0.483 | | mild NPDR | 6 | 0.333 |
| moderate | 515 | 0.757 | | moderate NPDR | 110 | 0.700 |
| severe | 592 | 0.941 | | severe NPDR | 210 | 0.962 |
| proliferative | 555 | 0.996 | | very severe NPDR | 139 | 0.993 |
| | | | | PDR | 116 | 0.862 |
| | | | | advanced PDR | 145 | 0.986 |

The weakness is in the same place on all three cohorts: the mild end. Half of FDR26's mild
images are referred, which is the safe direction but it is not a reading anyone should trust.

Caveats, stated plainly. FDR26's split is patient-level. Paraguay publishes no patient
numbers, so its split is image-level and a photograph of the same eye can land in both
halves; its 0.960 AUC may therefore be optimistic, and its AUC does not depend on the split
while the fitted threshold does. Paraguay publishes seven stages, collapsed here to the same
binary question (moderate NPDR or worse is referable, exactly as DDR's grade 2 is). Neither
cohort was used to train, tune, calibrate or choose anything.

**Do public datasets leak photographs across their splits?** (`src/benchmark_audit.py`, `results/benchmark_audit.json`)

The split audit above found DDR's published split leaking capture source. The other half of
that question is whether a split leaks the same *photograph*. This measures it with a
256-bit perceptual hash of the retinal disc crop, compared pairwise.

The detector is calibrated before it is trusted: on FDR26, which publishes its own duplicate
flags, the band is set to the widest Hamming distance that still holds 90% precision against
the curators' 160 flagged pairs. At 8 bits it finds 173 pairs, catches all 160 the curators
flagged, and is 92.5% precise.

| dataset | images | band | pairs | images with a near duplicate | same patient | across patients | across the published split |
|---|---|---|---|---|---|---|---|
| DDR | 13,673 | 2 (strict) | 443 | 3.1% | 304 | 139 | **178** |
| FDR26 | 2,999 | 8 (calibrated) | 173 | 11.1% | 81 | 92 | — |
| Paraguay | 1,437 | 2 (strict) | 77 | 9.5% | — | — | — |

DDR's row is the one that matters for anyone quoting its benchmark numbers. Its published
train / valid / test split contains **178 near-duplicate pairs that straddle the boundary**,
so the same photograph, or the same eye a moment later, appears on both sides of the split.
The band there is the strict 2 bits because DDR publishes no duplicate flags to calibrate
against, so 178 is a lower bound; examples are in the results file, and they are ordinary
DDR filenames, not curated near-misses.

Two results worth having. On FDR26, 92 pairs the curators did not flag as the same
photograph link images carrying **different patient identifiers**, which is either a
metadata error or two photographs of one eye filed under two patients; either way a
patient-level split cannot see it. On Paraguay, which publishes no patient numbers at all,
9.5% of images have a near duplicate inside the set: that is the measured size of the
leakage risk behind the image-level-split caveat in the recalibration section, and it is the
reason the 0.960 AUC there is reported as possibly optimistic rather than as a result.

The band on Paraguay and DDR is the strictest value rather than a calibrated one, because
neither publishes duplicate flags to calibrate against, so both counts are floors.

This audit covers the three datasets whose images are reachable: DDR, FDR26 and Paraguay.
IDRiD is 81 + 103 images and carries no split worth auditing; APTOS, EyePACS and Messidor-2
are behind accounts or requests. The script takes either a folder of parquet parts or a
directory laid out the way DDR ships, so adding a dataset is one flag, not a rewrite.

**How many local photographs does a clinic need?** (`src/calibration_kit.py`, `results/calibration_kit.json`)

Recalibration works, but a clinic will not label 1,400 eyes. This fits the 90%-sensitivity
threshold on n local photographs and scores the rest of that cohort, 200 random draws per n,
so the spread below is the sampling noise a real clinic would face.

Sensitivity, median [2.5th - 97.5th percentile across draws], fitting on labels:

| cohort | n=10 | n=20 | n=50 | n=100 | n=200 | fit on everything |
|---|---|---|---|---|---|---|
| DDR test | 0.87 [0.31-0.99] | 0.87 [0.62-0.99] | 0.88 [0.73-0.98] | 0.90 [0.79-0.96] | 0.91 [0.83-0.96] | 0.90 |
| FDR26 | 0.88 [0.59-1.00] | 0.87 [0.62-0.99] | 0.90 [0.76-0.97] | 0.90 [0.80-0.96] | 0.90 [0.85-0.95] | 0.90 |
| Paraguay | 0.86 [0.43-0.99] | 0.86 [0.62-0.99] | 0.90 [0.74-0.98] | 0.90 [0.80-0.96] | 0.90 [0.81-0.95] | 0.90 |
| IDRiD | 0.89 [0.45-1.00] | 0.88 [0.62-1.00] | 0.90 [0.73-1.00] | — | — | 0.91 |

**Fifty labelled photographs is the practical floor.** At ten, the sensitivity you get is a
lottery: the interval runs from 0.31 to 0.99 on DDR. At fifty the median is already the
target and the interval is ±0.12; by two hundred it is ±0.06. Nothing is gained by going
past a few hundred, which is the point: the expensive part of per-camera calibration is
getting any local labels at all, not getting many.

A clinic with no labels at all can still fit, by setting the threshold so the local
photographs are referred at the rate the training cohort refers (0.588). It works, and it
buys specificity with sensitivity:

| cohort | labelled, n=100 (sens / spec) | label-free, n=100 (sens / spec) |
|---|---|---|
| FDR26 | 0.90 / 0.57 | 0.81 / 0.76 |
| Paraguay | 0.90 / 0.89 | 0.94 / 0.78 |

PPV and NPV are recomputed at the local prevalence rather than carried over from DDR, where
44.9% of the test set is referable and no clinic looks like that. At a clinic prevalence of
30%, PPV at n=200 is 0.61 on DDR, 0.47 on FDR26, 0.80 on Paraguay: the same model, the same
threshold rule, and a positive result that means something different on each camera.

Messidor-2 is not in the table. It is released on request to ADCIS, so using it would mean
accepting its terms, which is not mine to accept.

**Reader study: built, not run** (`src/reader_study.py`)

Every number above is the model's. None of it says whether the tool helps a person. That
needs readers, and this project has none, so what exists is the package and the analysis,
ready for the day it does.

Three arms over the same 120 cases, stratified on cohort and on referable so no arm gets an
easier set:

| arm | what the reader sees |
|---|---|
| `no_ai` | the photograph and the patient's age |
| `score` | the photograph, the referable score and the grade |
| `full` | the photograph, the score, the grade, the heat map and the quality flag |

`python src/reader_study.py build` writes the manifest and one blank sheet per arm;
`analyse` turns the completed sheets into accuracy, sensitivity and specificity with
bootstrap intervals, Cohen's kappa against the published grade, median reading time, the
paired delta against the no-AI arm, and the **over-reliance rate**: how often a reader
followed the model on a case the model got wrong.

Two limits stated up front. The reference is the published grade, which is a proxy for an
ophthalmologist and not a substitute; a real study wants a clinician reading the set first.
And the analysis has been run only on synthetic sheets, to prove the arithmetic, never on
people. `results/reader_study.json` is deliberately absent until there are readers, so no
one mistakes a template for a result.

**The ungradable class, learned instead of guessed** (`src/third_class.py`, `results/third_class.json`)

DDR ships 1,151 photographs its own graders marked "cannot grade". The shipped model never
saw them and the demo's quality gate is four hand-written rules that fire on 2.5% of FDR26
and on none of Paraguay or IDRiD. So the ungradable images were trained as a sixth class:
the same MobileNetV3-Small, three epochs, class-weighted loss, exported as
`web/model/ungradable.onnx`.

On DDR's own held-out test split (4,105 images, 346 of them ungradable):

| measure | value |
|---|---|
| ungradable detection AUC | **0.972** |
| share of ungradable photographs called ungradable | 0.870 |
| share of gradable photographs wrongly called ungradable | 0.020 |
| retake rate at a 0.5 threshold | 0.084 |
| ungradable recall at that threshold | 0.841 |

That answers the question the hand gate could not: the model can recognise a photograph it
cannot read, at 84% recall and 1.4% false retakes on its own cohort.

It does not transfer as a quality detector. On external cohorts, which contain no ungradable
photographs by construction, the learned gate flags 0.0% of FDR26, 5.5% of Paraguay and 0.0%
of IDRiD at 0.5. Conservative in the safe direction, but it was never shown a badly lit
Moroccan or Paraguayan photograph, so it cannot be credited with catching one.

Two consequences, both stated rather than assumed. The grade numbers in that run are on
DDR's *published* split, the leaking one audited above, which is why its referable AUC there
is 0.843 rather than 0.920; the run is reported for the ungradable question, not as a new
headline. And the model is exported and measured but **not wired into the demo**: at 0% on
two of three external cohorts it would change nothing a visitor sees, and it would add
another 3.6 MB to the page. Wiring it in is one line in `web/app.js` the day there is an
external cohort with real ungradable images to check it against.

The ungradable class comes from the same DDR release as the training data, so this model
inherits DDR's CC BY-NC-SA terms. The code licence, the shipped grading model and the
repository's visibility are unchanged.

**Three answers instead of one: refer, rescreen, retake** (`src/three_way.py`, `results/three_way.json`)

A screening tool that can only say yes or no has to answer on a photograph it cannot read.
This adds the third answer with a stated guarantee. A split-conformal rule is calibrated on
DDR's validation split: at error rate alpha the prediction set contains the true class with
probability at least 1 - alpha, and when the set holds both classes the tool is not entitled
to answer and asks for another photograph.

| alpha | refer if p >= | rescreen if p <= | retake band | coverage, DDR test | FDR26 | Paraguay | IDRiD |
|---|---|---|---|---|---|---|---|
| 0.05 | 0.237 | 0.763 | 0.237 - 0.763 | 0.938 | 0.940 | 0.956 | **0.845** |
| 0.10 | 0.371 | 0.629 | 0.371 - 0.629 | 0.888 | 0.878 | 0.930 | **0.796** |
| nominal | | | | 0.95 / 0.90 | | | |

The guarantee holds where the exchangeability assumption does. At alpha 0.10 it is met on
the training cohort and on two external ones, and it **breaks on IDRiD**, where coverage
falls to 0.796 against a promised 0.90. A different camera is enough to void the promise,
which is the honest reading: conformal coverage is not a property that travels by itself.

What the third answer costs, against the shipped single threshold of 0.295, at alpha 0.10:

| cohort | refer rate, shipped -> three-way | retake rate | missed referable per 1,000, shipped -> three-way |
|---|---|---|---|
| DDR test | 0.530 -> 0.488 | 0.109 | 47 -> 64 |
| FDR26 | 0.749 -> 0.664 | 0.195 | 50 -> 74 |
| Paraguay | 0.525 -> 0.487 | 0.070 | 43 -> 56 |
| IDRiD | 0.893 -> 0.864 | 0.146 | 39 -> 39 |

Read that table plainly: the conformal rule does **not** buy a better trade-off. It refers
fewer eyes and misses more referable ones, because its referral threshold sits at 1 - q
(0.371) rather than 0.295. What it buys is that the abstention is explicit and named, with a
coverage figure attached, instead of a probability the reader has to interpret. If the goal
is to miss as few referable eyes as possible at a fixed referral volume, the plain threshold
at 0.295 is better, and this project should say so.

Two limits, both measured. The demo's four-rule quality gate is close to inert on external
photographs: it flags 2.5% of FDR26 and none of Paraguay or IDRiD, so "confidently wrong on
low-quality images" cannot be measured with it. And the trained third class is not built:
that needs DDR's 1,151 ungradable photographs, which ship as ten multi-gigabyte chunks in a
Google Drive folder with no direct-download route from this machine. Until the gate is
learned rather than hand-written, the retake answer is a rule about the model's own
uncertainty, not about the photograph's quality.

**Does the heat map mean anything?** (`src/explanation_audit.py`, `results/explanation_audit.json`)

The demo claims the map shows where the referable score came from. That claim is now
measured, on the shipped model, with no training.

*Pointing game.* On IDRiD's 81 lesion-annotated photographs (microaneurysms, haemorrhages,
hard and soft exudates), where does the map peak?

| | hit rate | chance |
|---|---|---|
| peak pixel on an annotated lesion | **0.099** | 0.031 |
| with 2 px of tolerance around the lesion | **0.333** | 0.092 |

Three times better than chance, and still wrong two times out of three. The map is a hint,
not a lesion detector, and the demo should not be read as one. Its mass also leans to the
middle of the crop (34% of it in the central quarter of the frame, against 25% by area).

*Insertion and deletion.* Reveal the pixels the map ranks highest, 5% at a time, and watch
the referable probability; then hide them. A map that means something climbs faster and
falls faster than a random ordering.

| order | insertion AUC | deletion AUC |
|---|---|---|
| the map's ranking | **0.923** | **0.734** |
| a random ranking | 0.776 | 0.787 |

Both directions favour the map: its top pixels raise the score by more, and hiding them
costs more than hiding random pixels. The map is faithful; it is just not precise.

*Artefact attribution.* Share of the map's mass that lands outside the illuminated retina,
as a density ratio (1.0 means the map spreads over the border in proportion to its area):

| cohort | all images | true positives | false positives |
|---|---|---|---|
| IDRiD | 0.33 | — | — |
| FDR26, Morocco | 1.55 | 0.44 | **2.18** |
| Paraguay | 2.97 | 0.38 | **3.74** |

When the model is right, its map sits on the retina. When it is wrong on an external
camera, the map is five to ten times more concentrated on the border outside the
illuminated retina. That is the mechanism behind the false positive in `docs/gradcam.png`,
measured rather than asserted.

One caveat that keeps this honest: on an image the model scores near zero the map is almost
flat, so its share outside the retina is noise. The true-negative row of that table is not
evidence of anything, and only the referred images are interpretable.

MAPLES-DR was the second candidate for this audit and is not used. Its archive holds masks
and grades but no photographs, and the photographs it annotates are Messidor, which is
released on request to ADCIS. Pairing them would mean accepting Messidor's terms, so the
audit stays on IDRiD, where images and masks ship together under CC BY 4.0.

**By capture source, on the held-out test set** (`results/finetuned_clean_by_source.json`,
`src/evaluate_by_source.py`)

| source | n | referable rate | AUC | sensitivity at 0.295 | specificity at 0.295 |
|---|---|---|---|---|---|
| A (`NNN-NNNN-NNN.jpg`) | 1,066 | 0.652 | 0.899 | 0.953 | 0.569 |
| B (capture timestamp) | 812 | 0.184 | 0.860 | 0.624 | 0.879 |

The averaged 0.895 sensitivity hides a 0.953 / 0.624 split. The model is much better on the
capture group it saw more referable examples from, which is the same mechanism the split
audit found, only smaller. Any real deployment should be reported this way.

**Cost**

| | |
|---|---|
| Model file | 3.73 MB (fp32 ONNX, single file) |
| Parameters | 0.92 M (MobileNetV3-Small backbone with the original classifier replaced by one linear layer) |
| Inference, 1 CPU thread, native ONNX Runtime | 1.5 to 2 ms of model time per image |
| Inference in the browser (WASM, one core) | 31 to 75 ms end to end, preprocessing included |
| Training | about 108 s per epoch on one CPU core, 5 epochs, roughly 9 minutes |

---

## The split matters more than the model

This is the finding I would most want a judge to ask about.

The DDR release ships its own train/validation/test split. Using it, the model scored 0.94
AUC on validation and 0.83 on test. That gap was not overfitting. DDR filenames come in two
forms, patient-style IDs (`007-0004-000.jpg`) and capture timestamps
(`20170413102628830.jpg`), and grouping by that, the released split looks like this:

| split | ID-style n | referable | timestamp n | referable |
|---|---|---|---|---|
| train | 5,002 | 0.56 | 1,258 | **0.00** |
| validation | 1,250 | 0.90 | 1,253 | **0.00** |
| test | 847 | 0.82 | 2,912 | **0.34** |

Every timestamp-named image in train and validation is grade 0 or 1, while the same group is
34% referable in test. A model trained on that split learns "this look means no DR" and
collapses on the test set (sensitivity 0.37 on that group versus 0.88 on the other). The
0.83 AUC was an artefact of the split, not a property of the model. These counts come from
the split audit in `src/resplit.py`, which reads DDR's released directory layout; rerun
`python src/prepare_data.py` then `python src/resplit.py` on a DDR copy to reproduce them.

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

1. **Data.** DDR (OIA-DDR): 13,673 fundus images from 9,598 patients, graded into six
   classes by seven graders ([Li et al., Information Sciences 2019](https://doi.org/10.1016/j.ins.2019.06.011)).
   1,151 images labelled grade 5 ("cannot grade") are excluded because they carry no usable
   ground truth, leaving 12,522. Licence CC BY-NC-SA 4.0; see Credit below.
2. **Preprocessing.** Crop the black margin around the illuminated retinal disc (threshold
   on luminance, bounding box, small pad), resize to 288 px, then 246 px and centre-crop to
   224 px for the network. No CLAHE, no colour normalisation: kept deliberately plain so the
   pipeline is easy to inspect. The browser and `src/screen.py` implement the same steps.
3. **Model.** MobileNetV3-Small, ImageNet weights, fine-tuned end to end; a single linear
   layer on the globally pooled 576-d feature vector. Batch norm kept in eval mode because a
   batch of 24 on one CPU core is too small to re-estimate running statistics safely.
4. **Training.** Class-weighted cross-entropy (inverse-frequency, square-root damped), label
   smoothing 0.05, AdamW with a 10x higher learning rate on the head, cosine schedule,
   gradient clipping. Augmentation: random resized crop (0.82-1.0), horizontal flip, plus or
   minus 15 degrees rotation, brightness, contrast and saturation jitter.
5. **Calibration.** A single temperature fitted on validation logits by minimising NLL
   (T = 0.663) cuts the top-label expected calibration error to 0.024.
6. **Decision.** "Referable" means grade 2 or worse. The shipped threshold (0.295) is the
   highest threshold on validation that still reaches 90% sensitivity.
7. **Explanation.** Grad-CAM on the last convolutional block. Because the head is linear on
   pooled features, the Grad-CAM weights are the classifier weights themselves, so the
   browser computes the same map exactly, without a backward pass. The demo draws the map
   for the predicted grade.

A frozen-backbone baseline is included for comparison: 0.917 test AUC, 0.763 kappa. Fine-tuning
adds about 3 AUC points and 9 kappa points on this compute budget. Int8 quantisation was tried
and rejected: it cut test AUC from 0.920 to 0.611 and sensitivity at the shipped threshold to
0.07, recorded in `results/int8_test_metrics.json`.

---

## Run it

**In the browser.** Open the live demo, or serve the folder locally:

```bash
cd web && python3 -m http.server 8000   # then open http://localhost:8000
```

Everything happens client-side:

- the ONNX model (3.7 MB) and its 11 MB WASM runtime are served from `web/vendor/`, so the
  page works with no network after the first load;
- the same preprocessing runs in JavaScript (disc crop, resize, crop, ImageNet normalise);
- the model returns two tensors in one forward pass: the 7x7 feature map and the 5 logits;
- the heat map is `ReLU(sum_k w_{c,k} * A_k)` with `w` read from `web/model/head_weights.json`,
  which is exactly the Grad-CAM weight for a linear head;
- the threshold slider shows the real operating-point trade-off, taken from the held-out
  test set (`web/model/camera_profiles.json`), so the user sees what moving it costs, and
- picking another camera profile re-reads the curve measured on that cohort instead.

**From the command line, on a folder of photographs.** No torch, no GPU, no network:

```bash
pip install numpy pillow onnxruntime
python src/screen.py --images web/samples --out readings.csv
```

```
proliferative.jpg                Proliferative  referable=1.000 REFER         85 ms
moderate.jpg                     Proliferative  referable=0.999 REFER         96 ms
mild.jpg                         No DR          referable=0.029 no referral  198 ms
no_dr.jpg                        No DR          referable=0.009 no referral   83 ms
```

Those four readings agree with the values recorded for the same files by the browser demo
(`web/samples/samples.json`) to within 0.002 on the referable probability.

**Reproduce the training.** Every step writes the file named beside it.

```bash
pip install -r requirements.txt          # torch, torchvision, numpy, pillow, scikit-learn, onnx, onnxruntime, onnxscript
# 1. get the data: DDR from https://github.com/nkicsl/DDR-dataset (Google Drive link, CC BY-NC-SA 4.0)
python src/prepare_data.py               # data/ddr_manifest.csv (needs DDR_GRADING pointing at DR_grading/)
python src/cache_images.py --out /tmp/rgcache/ddr
python src/resplit.py                    # data/ddr_split_clean.csv
python src/extract_features.py --split train --from-originals   # frozen-feature shards
python src/train_head.py                 # results/ddr_clean_frozen_metrics.json
python src/finetune.py --epochs 6 --ckpt /tmp/rgfinetune_clean/state.pt
python src/evaluate_finetuned.py         # results/finetuned_clean_metrics.json + predictions
python src/evaluate_by_source.py         # results/finetuned_clean_by_source.json
python src/evaluate_external.py          # results/idrid_external_metrics.json
python src/gradcam.py                    # results/gradcam_cases.csv + figures
python src/export_onnx.py                # web/model/retinaguard.onnx + model card
python src/export_camera_profiles.py     # web/model/camera_profiles.json, from the committed results
```

**Retrain the ungradable class.** Needs the DDR archive; the cache step is resumable.

```bash
python src/third_class.py cache && python src/third_class.py train --epochs 3 \
    && python src/third_class.py eval && python src/third_class.py export
```

**Recheck the duplicate audit.** Needs the image archives; the hash is deterministic:

```bash
python src/benchmark_audit.py --dataset fdr26:/path/fdr26 --dataset paraguay:/path/paraguay
```

**Recheck the calibration curve.** Committed predictions only, a few seconds:

```bash
python src/calibration_kit.py --out /tmp/calibration_kit.json
```

**Recheck the three-way rule.** It reads committed predictions only, so it runs without any
photographs (the quality-gate line is skipped when a cohort's images are absent):

```bash
python src/three_way.py --out /tmp/three_way.json
```

**Recheck the explanation audit.** The per-image pointing game is committed, so its two
hit rates recompute without the 584 MB image archive:

```bash
python - <<'EOF'
import csv
rows = list(csv.DictReader(open("results/explanation_pointing.csv")))
for k in ("hit", "hit_dilated"):
    print(k, round(sum(int(r[k]) for r in rows) / len(rows), 4))
for k in ("lesion_area", "lesion_area_dilated"):
    print("chance", k, round(sum(float(r[k]) for r in rows) / len(rows), 4))
EOF
```

Rerunning the audit itself needs the IDRiD segmentation archive (CC BY 4.0):

```bash
python src/explanation_audit.py --idrid /path/to/idrid/extracted \
    --cohort fdr26:/path/to/fdr26 --cohort paraguay:/path/to/paraguay \
    --out results/explanation_audit.json
```

**Recheck an external number without downloading a dataset.** The prediction CSVs are
committed, so the reported numbers recompute in a second from numpy alone, which is what CI
does on every push:

```bash
python src/evaluate_recalibration.py --cohort fdr26 --predictions results/fdr26_predictions.csv \
    --out /tmp/fdr26.json
python src/evaluate_recalibration.py --cohort paraguay --predictions results/paraguay_predictions.csv \
    --out /tmp/paraguay.json
```

To rerun the photographs themselves, download either release (both CC BY 4.0, no account and
no agreement) into a folder of parquet parts and add `--data`:

```bash
# FDR26: Zenodo 10.5281/zenodo.23101200, mirrored at huggingface.co/datasets/dronefreak/FDR26-Diabetic-Retinopathy
# Paraguay: Zenodo 10.5281/zenodo.4891308, mirrored at huggingface.co/datasets/dronefreak/Paraguay-Diabetic-Retinopathy
python src/evaluate_recalibration.py --cohort fdr26 --data /path/to/fdr26 --predictions /tmp/p.csv
```

`evaluate_by_source.py` and `screen.py` read only committed files and run in seconds; the
rest need the DDR images and a CPU.

## Repository layout

```
src/        data prep, split, features, training, evaluation, Grad-CAM, ONNX export, CLI screening
web/        the demo (static, no build step): index.html, app.js, styles.css, model/, vendor/
data/       manifests and the committed clean split
results/    metrics JSON, prediction CSVs, figures
docs/       screenshots, model card, science-fair writeup and the read-aloud script
```

---

## Limitations

- **Not a medical device.** No regulatory clearance, no clinical validation, never used on a
  real patient. A high score means "worth a clinician's look", never a diagnosis.
- **One dataset, one population.** 13,673 images from 9,598 patients in a single cohort,
  DDR. Performance on Egyptian patients, different cameras or different populations is
  unknown.
- **Thresholds do not travel.** Measured directly: the same threshold that gives 0.90
  sensitivity on DDR gives 0.39 specificity on IDRiD. Any real deployment needs
  recalibration on a sample from the target camera.
- **Mild and severe grades are weak** (sensitivity 0.07 and 0.39). The referral decision is
  much better than the five-grade decision, which is why the tool is framed as triage.
- **Capture source still moves the result.** Sensitivity at the shipped threshold is 0.95 on
  one source group and 0.62 on the other (table above).
- **Image quality matters.** One of the false positives in `docs/gradcam.png` is a dark image
  with a bright artefact; the model locked onto the artefact. The demo's quality gate is a
  four-rule check on brightness, saturation and disc coverage, not a learned grader, so it
  catches the obvious failures and nothing subtle.
- **No patient IDs in DDR**, so patient-level leakage cannot be proven absent, only bounded
  by the source-and-grade stratification described above. Paraguay publishes no patient
  numbers at all, so its external split is image-level.
- **Only DR.** No macular oedema grading, no glaucoma, no other pathology.
- **Two languages, not many.** The interface is English and Arabic; the model has never seen
  Arabic-language anything, that part is only the interface.

## What I would do next

1. Get patient-level identifiers for the external cohorts, so their splits can be proven
   leakage-free rather than only stratified.
2. Fit the calibration temperature per camera as well as the threshold, and check whether
   that fixes the specificity loss on the Moroccan cohort.
3. Train on the 1,151 "cannot grade" images as their own class, so the tool can say
   "I cannot read this" rather than guessing.
4. Distillation or a smaller backbone to see how far the size can drop without losing AUC,
   and a proper static-quantisation pass with a real calibration set.
5. A third cohort from an Egyptian clinic, which is the population this is aimed at.

## Credit and licence

Dataset: **OIA-DDR**, Li, Gao, Wang, Guo, Liu and Kang, *Diagnostic assessment of deep
learning algorithms for diabetic retinopathy screening*, Information Sciences 501 (2019)
511-522, [doi:10.1016/j.ins.2019.06.011](https://doi.org/10.1016/j.ins.2019.06.011).
Images and labels are licensed CC BY-NC-SA 4.0: non-commercial use, attribution,
share-alike. The only dataset images in this repository are the four demonstration
photographs in `web/samples/`, included under that licence with the credit above; everything
else is code, metrics and figures.

External sets, all CC BY 4.0 and all used only for measurement, never for training or tuning:

- **IDRiD**, Porwal, Pachade and Kokare, *Indian Diabetic Retinopathy Image Dataset*,
  Data 3(3):25 (2018), [mdpi.com/2306-5729/3/3/25](https://www.mdpi.com/2306-5729/3/3/25);
  the lesion annotations used by the explanation audit are its segmentation release,
  [doi:10.5281/zenodo.4645403](https://doi.org/10.5281/zenodo.4645403).
- **FDR26**, Oujda, Morocco, [doi:10.5281/zenodo.23101200](https://doi.org/10.5281/zenodo.23101200).
- **Paraguay**, Castillo Benítez, Castro Matto, Mello Román, Vázquez Noguera, García-Torres,
  Ayala, Pinto-Roa, Gardel-Sotomayor, Facon and Grillo, *Dataset from fundus images for the
  study of diabetic retinopathy*, Data in Brief 36:107068 (2021),
  [doi:10.1016/j.dib.2021.107068](https://doi.org/10.1016/j.dib.2021.107068), images at
  [doi:10.5281/zenodo.4891308](https://doi.org/10.5281/zenodo.4891308).

No dataset images are committed except the four demonstration photographs.

Background references: [WHO blindness and vision impairment fact sheet](https://www.who.int/news-room/fact-sheets/detail/blindness-and-visual-impairment);
Gulshan et al., *Development and validation of a deep learning algorithm for detection of
diabetic retinopathy in retinal fundus photographs*, JAMA 316(22):2402-2410 (2016),
[PubMed 27898976](https://pubmed.ncbi.nlm.nih.gov/27898976); Abràmoff et al., *Pivotal trial
of an autonomous AI-based diagnostic system for detection of diabetic retinopathy in primary
care offices*, npj Digital Medicine 1:39 (2018),
[nature.com/articles/s41746-018-0040-6](https://www.nature.com/articles/s41746-018-0040-6).

Code in this repository: MIT (see `LICENSE`). The trained weights inherit the non-commercial
terms of the DDR data they were fitted on.
