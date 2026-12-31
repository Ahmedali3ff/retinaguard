# Build notes

Short record of the decisions behind the numbers, so the work can be checked or continued.

## Why the split was rebuilt

The DDR release ships its own train/valid/test split. With it, the fine-tuned model scored
0.94 AUC on validation and 0.83 on test. Diagnosing that gap: DDR filenames come in two
forms, patient-style IDs (`007-0004-000.jpg`) and capture timestamps
(`20170413102628830.jpg`). Grouping by that form showed every timestamp-named image in the
released train and validation splits is grade 0 or 1 (0% referable), while 34% of the same
group in the released test split is referable. A model trained on that split learns a
shortcut that does not hold on test.

`src/resplit.py` rebuilds the split stratified on (source group, grade) with seed 42,
70/15/15. All three splits then have a 0.449 referable rate, identical within each source
group. Validation and test AUC agree (0.923 vs 0.920).

## Decisions worth recording

- **Grade 5 excluded.** 1,151 images are labelled grade 5, which in DDR means "cannot be
  graded". Training on them or scoring against them would both be wrong.
- **Frozen features vs fine-tuning.** A frozen ImageNet backbone with a trained MLP head
  reaches 0.917 test AUC; fine-tuning the backbone end to end reaches 0.920. On a single
  CPU core, that is 3 AUC points for about 15 minutes of training. Both are reported.
- **Int8 quantisation rejected.** Static QDQ quantisation shrank the model to 1.13 MB but
  dropped test AUC from 0.920 to 0.611 (kappa 0.03). `results/int8_test_metrics.json` keeps
  the measurement. The shipped model is fp32 at 3.73 MB.
- **IDRiD extraction.** IDRiD's training and testing folders reuse the same image numbers
  (`IDRiD_001.jpg` exists in both). The first extraction silently overwrote one set with the
  other and produced a nonsense 0.60 AUC. Files are now namespaced per split; the reported
  numbers are after the fix.
- **Batch norm in eval mode** during fine-tuning: batch 24 on one CPU core is too small to
  re-estimate running statistics safely.

## Environment notes

- Everything runs on one CPU core, 1 GB RAM. Feature extraction is about 11 images/s from
  original JPEGs, fine-tuning about 22 ms per image per epoch.
- The shared volume in this environment has very slow per-file metadata operations, so the
  image cache lives on local disk and scripts build a name-to-path map with one directory
  listing instead of stat-ing every file. Worth knowing if the scripts are moved elsewhere.
