# Model card: steel surface defect classification

## Intended use
Educational image-level classification of six steel-surface defect categories:
`crazing`, `inclusion`, `patches`, `pitted_surface`, `rolled-in_scale`, and `scratches`.
**Not** a defect-localization model: it does not output bounding boxes, damage
measurements, or a safety/quality-control decision.

## Artifacts

| File | Model | Setup |
|---|---|---|
| `models/best_custom_cnn.pth` | Three-block CNN; 32/64/128 channels, GAP, 6 outputs | Trained from scratch |
| `models/best_resnet18.pth` | ResNet18; frozen ImageNet feature extractor, new 6-class head | Feature extraction transfer learning |

Custom CNN input: RGB 224×224, scaled to `[0,1]`.
ResNet18 input: `ResNet18_Weights.DEFAULT.transforms()` preprocessing.
Grayscale source images are converted to three identical RGB channels.

## Recorded experimental results

| Model | Validation loss | Validation accuracy | Test accuracy |
|---|---:|---:|---:|
| Custom CNN | 0.1263 | 95.83% | Not reported |
| ResNet18 | 0.0100 | 100% (168/168) | **98.81% (166/168)** |

ResNet18 test loss: **0.0334**. Errors: two `scratches` images classified
as `inclusion`; see `assets/test_confusion_matrix.webp`.
These are **results reported in the supplied notebook and user-provided run**,
not fresh scores from a rerun; raw data was not included for independent verification.

## Data and limitations

- Pooling the original train/valid folders and re-splitting may leave related
  source images across splits; no source-level or production-line group IDs
  were available. The test set is held out only within this pooled collection.
- SHA-256 duplicate checks found no byte-identical images. A limited pHash/SSIM
  candidate check did not prove independence of different captures/crops.
- 123 multi-class/mismatched-label images were filtered for single-label training;
  this does not make them necessarily corrupted examples.
- 168 test samples is small, particularly for claims about real manufacturing data.
- A softmax score is not calibrated confidence and is not a guarantee of correctness.
- Accuracy outside the studied dataset, especially on independent factories,
  cameras, materials, and lighting, remains **unverified**.
- No claim of safe autonomous industrial inspection is made.
