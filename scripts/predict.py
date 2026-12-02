"""Run from the repository root: python scripts/predict.py --image path/to/photo.jpg"""
import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from steel_defects.inference import load_model, predict_image


def main():
    parser = argparse.ArgumentParser(description="Predict the steel defect class in one image")
    parser.add_argument("--image", type=Path, required=True, help="Path to a JPG or PNG image")
    parser.add_argument("--model", choices=["resnet18", "custom_cnn"], default="resnet18")
    parser.add_argument("--checkpoint", type=Path, help="Optional custom model checkpoint")
    args = parser.parse_args()

    if not args.image.is_file():
        parser.error(f"Image not found: {args.image}")
    default_checkpoint = ROOT / "models" / (
        "best_resnet18.pth" if args.model == "resnet18" else "best_custom_cnn.pth"
    )
    checkpoint = args.checkpoint or default_checkpoint
    if not checkpoint.is_file():
        parser.error(f"Checkpoint not found: {checkpoint}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, transform = load_model(args.model, checkpoint, device)
    prediction = predict_image(args.image, model, transform, device)
    print(f"Model: {args.model}")
    print(f"Predicted defect: {prediction['label']}")
    print(f"Softmax confidence: {prediction['confidence']:.2%}")
    print("Note: softmax confidence is not a calibrated probability of correctness.")


if __name__ == "__main__":
    main()
