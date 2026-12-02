# Industrial Steel Defect Classification with PyTorch

An end-to-end **image classification** project comparing a custom convolutional
neural network with **ResNet18 transfer learning** for six steel-surface defects.
The project includes a reproducible data-preparation/training notebook, saved
model weights, and a command-line inference tool.

## Results

| Metric | Custom CNN | ResNet18 |
|---|---:|---:|
| Validation accuracy | 95.83% | **100.00%** |
| Validation loss | 0.1263 | **0.0100** |
| Final test accuracy | Not measured | **98.81% (166/168)** |
| Final test loss | Not measured | **0.0334** |

*Results are from the supplied experiment, not independently recomputed without
its raw dataset. The 100% validation score does not imply flawless operation
in real factories; see [MODEL_CARD.md](MODEL_CARD.md).* 

![ResNet18 held-out test confusion matrix](assets/test_confusion_matrix.webp)

Two test `scratches` images were predicted as `inclusion`.

## Classes

`crazing` · `inclusion` · `patches` · `pitted_surface` · `rolled-in_scale` · `scratches`

## Quick start: predict from an image

Python **3.10+** is recommended. Install a compatible PyTorch and Torchvision
pair for your CPU or GPU from [the official instructions](https://pytorch.org/get-started/locally/),
then install the remaining dependencies:

```bash
python -m venv .venv
# Activate .venv using your operating system's instructions
pip install -r requirements.txt
```

Run inference (the supplied model checkpoints do **not** require the raw dataset):

```bash
python scripts/predict.py --image path/to/steel_photo.jpg
python scripts/predict.py --model custom_cnn --image path/to/steel_photo.jpg
```

Sample output format (illustrative, not an actual prediction):

```text
Model: resnet18
Predicted defect: scratches
Softmax confidence: 95.00%
```

The model predicts **one class for the entire image**, not defect bounding boxes.
Its softmax confidence is not a calibrated probability of correctness.

## Reproduce the training/evaluation workflow

1. Obtain the **same YOLO-annotated dataset** and place it in
   `data/raw/NEU-CLS/` as described in [DATASET.md](DATASET.md). The dataset
   itself is **not distributed** in this repository.
2. Open `notebooks/steel_defect_classification.ipynb` from the project root
   (for example by running `jupyter lab` in the repository root).
3. Run the notebook in order. With `RETRAIN_MODELS=False` (default), it loads
   the included checkpoints rather than retraining or overwriting them.
4. Set `RETRAIN_MODELS=True` only if you want to train from scratch; outputs are
   saved under the ignored `models/experiments/` folder.
5. The notebook checks annotation consistency, performs a stratified split,
   checks exact duplicate images, trains/loads both models, selects on
   validation only, and reports a final test evaluation and confusion matrix.

**Important split detail:** The experiment pooled 1,770 source train and 30
source validation images, filtered 123 mixed/mismatched-class annotations, then
re-split 1,677 images into **1,341/168/168** (train/val/test) with seed 42.
This does not establish independence by source surface or acquisition group.
For prospective deployment, evaluate on an *independent* manufacturing source.

## Method

- **Custom CNN:** 3 blocks × 2 conv layers; 32 → 64 → 128 feature channels,
  ReLU, MaxPooling, global average pooling, six-class linear classifier.
- **ResNet18:** ImageNet-pretrained backbone frozen for feature extraction,
  replaced by a six-output fully connected layer; frozen BatchNorm running
  statistics preserved during head training.
- **Optimization:** Adam, learning rate 0.001; CrossEntropyLoss; max 30 epochs;
  early stopping patience 5 based on validation loss; save best checkpoint.
- **Preprocessing:** Separate transforms for custom CNN and pretrained ResNet18.

## Project structure

```text
industrial-steel-defect-classification/
├── README.md
├── DATASET.md
├── MODEL_CARD.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── steel_defect_classification.ipynb
├── src/steel_defects/
│   ├── config.py
│   ├── data.py
│   ├── models.py
│   ├── training.py
│   └── inference.py
├── scripts/
│   ├── predict.py
│   └── smoke_test.py
├── models/
│   ├── best_custom_cnn.pth
│   └── best_resnet18.pth
├── assets/test_confusion_matrix.webp
└── data/              # Not tracked; add your own licensed dataset
```

## Offline smoke test

```bash
python scripts/smoke_test.py
```

This checks that both saved checkpoints load with the shipped architectures and
produce six-class predictions. A synthetic test image only checks functionality,
not prediction accuracy.

## Reproducibility & responsible reporting

- Set Python, NumPy, and PyTorch random seeds before initialization.
- Record the selected train/validation split and keep the test set untouched
  until after model selection.
- Exact hashes rule out byte-identical files, **not** cropped, related, or
  near-duplicate captures.
- Validate on an independent external dataset before making industrial claims.
- Dataset source link and distribution rights remain to be verified before publication.
- Choose a code license after reviewing the dataset and pretrained-weight licenses.

See [MODEL_CARD.md](MODEL_CARD.md) for a concise description of limitations.

## Publishing

Follow [GITHUB_PUBLISH.md](GITHUB_PUBLISH.md) to upload this folder to GitHub.
Use Git or GitHub Desktop for the ~44.8 MB ResNet18 checkpoint.

