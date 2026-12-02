# Dataset setup

**Dataset files are intentionally not included**. The experiment used a steel surface
collection placed locally under `data/raw/NEU-CLS/`, with **YOLO detection** `.txt`
annotations. This is not a guarantee that another download named `NEU-CLS` has
matching annotations or directory layout.

Expected layout:

```text
data/raw/NEU-CLS/
├── train/train/
│   ├── images/         # e.g. crazing_104.jpg
│   └── labels/         # e.g. crazing_104.txt
└── valid/valid/
    ├── images/
    └── labels/
```

Each `.txt` annotation row is expected to contain:

```text
class_id x_center y_center box_width box_height
```

All coordinates are normalized to the range `[0, 1]`. The original experiment
used filename-derived labels, verified against annotation class IDs, and excluded
123 images with mixed/mismatched class IDs. This produces **1,677** images:
**1,341** train, **168** validation, **168** test. The original source `train`
(1,770 images) and source `valid` (30 images) were **pooled and re-split** into
stratified 80/10/10 sets (`random_state=42`). The source provider's split was
*not* used unchanged.

**Before publishing or distributing any images:** Locate and cite the exact
original dataset download URL and verify its license/terms. No dataset source URL
was provided with this review, so one is deliberately not invented here.

After downloading, run the notebook from the repository root. The prediction
script works directly with the shipped `.pth` checkpoints **without any dataset**.
