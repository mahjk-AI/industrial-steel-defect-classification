"""Dataset preparation for the YOLO-annotated image collection used here."""
import hashlib
from math import isfinite
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from torchvision import models, transforms

from .config import CLASS_TO_ID, SEED, IMAGE_SIZE


def build_image_table(data_root):
    """Build one record per image across the source train and valid folders."""
    root = Path(data_root)
    locations = {
        "train": (root / "train/train/images", root / "train/train/labels"),
        "valid": (root / "valid/valid/images", root / "valid/valid/labels"),
    }
    records = []
    for split, (image_dir, label_dir) in locations.items():
        if not image_dir.is_dir() or not label_dir.is_dir():
            raise FileNotFoundError(
                f"Expected image/label folders under {root}. See DATASET.md. Missing: {image_dir} or {label_dir}"
            )
        for path in sorted(image_dir.glob("*.jpg")):
            defect_name = path.stem.rsplit("_", 1)[0]  # e.g. crazing_104 -> crazing
            if defect_name not in CLASS_TO_ID:
                raise ValueError(f"Unknown class in filename: {path.name}")
            records.append({
                "image_path": str(path),
                "defect_name": defect_name,
                "class_id": CLASS_TO_ID[defect_name],
                "original_split": split,
                "label_path": str(label_dir / f"{path.stem}.txt"),
            })
    if not records:
        raise ValueError(f"No .jpg images found under {root}")
    return pd.DataFrame(records)


def validate_annotations(df):
    """Exclude images whose YOLO label IDs conflict with single-label targets.

    Excluded images are not deleted. Valid multi-class annotations are *not*
    necessarily errors; they're outside this image-classification task.
    """
    issues = []
    for _, row in df.iterrows():
        label_path = Path(row["label_path"])
        issue = None
        if not label_path.is_file():
            issue = "Missing annotation"
        else:
            lines = [line.split() for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            if not lines:
                issue = "Empty annotation"
            else:
                try:
                    ids = set()
                    for fields in lines:
                        if len(fields) != 5:
                            raise ValueError("Expected class_id x_center y_center width height")
                        class_id = int(fields[0])
                        xywh = [float(value) for value in fields[1:]]
                        if not all(isfinite(n) and 0 <= n <= 1 for n in xywh):
                            raise ValueError("Invalid normalized bounding box")
                        if xywh[2] <= 0 or xywh[3] <= 0:
                            raise ValueError("Invalid width or height")
                        ids.add(class_id)
                    if ids != {int(row["class_id"])}:
                        issue = f"Multiple/mismatched class IDs: {sorted(ids)}"
                except ValueError as exc:
                    issue = str(exc)
        if issue:
            issues.append({"image_path": row["image_path"], "issue": issue})
    issues_df = pd.DataFrame(issues, columns=["image_path", "issue"])
    clean_df = df.loc[~df["image_path"].isin(issues_df["image_path"])].copy()
    return clean_df, issues_df


def stratified_splits(clean_df, seed=SEED):
    """Match the original 80/10/10 stratified split after pooling source folders."""
    X = clean_df[["image_path"]]
    y = clean_df["class_id"]
    X_train, X_rest, y_train, y_rest = train_test_split(
        X, y, test_size=0.20, random_state=seed, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_rest, y_rest, test_size=0.50, random_state=seed, stratify=y_rest
    )
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)


def assert_no_exact_overlap(*splits):
    """Raise if any byte-identical files appear in more than one split."""
    hashes = [
        {hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in X["image_path"]}
        for X, _ in splits
    ]
    for a in range(len(hashes)):
        for b in range(a+1, len(hashes)):
            overlap = hashes[a] & hashes[b]
            if overlap:
                raise ValueError(f"Found {len(overlap)} exact duplicate files across splits {a} and {b}")


class DefectDataset(Dataset):
    """Read a single image and integer class ID on demand."""
    def __init__(self, X, y, transform):
        self.paths = X["image_path"].reset_index(drop=True)
        self.labels = y.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths.iloc[index]) as image:
            image = image.convert("RGB")  # Grayscale data repeated across 3 channels
        return self.transform(image), torch.tensor(int(self.labels.iloc[index]), dtype=torch.long)


def cnn_transform():
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
    ])


def resnet18_transform():
    # Normalization matches the pretrained ImageNet weights, even when loading
    # our saved weights without downloading the ImageNet weights again.
    return models.ResNet18_Weights.DEFAULT.transforms()
