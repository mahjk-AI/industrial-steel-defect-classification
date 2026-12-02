"""Quick offline test using both shipped checkpoints (no dataset needed)."""
import sys
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from steel_defects.inference import load_model, predict_image


def main():
    device = torch.device("cpu")
    tmp = ROOT / "_smoke_test_image.png"
    Image.new("RGB", (224, 224), (128, 128, 128)).save(tmp)
    try:
        for name, file in [
            ("custom_cnn", "best_custom_cnn.pth"),
            ("resnet18", "best_resnet18.pth"),
        ]:
            model, transform = load_model(name, ROOT / "models" / file, device)
            result = predict_image(tmp, model, transform, device)
            assert 0 <= result["class_id"] < 6
            assert 0 <= result["confidence"] <= 1
            print(f"PASS {name}: {result['label']} (smoke-test synthetic image)")
    finally:
        tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
