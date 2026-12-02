"""Predict a defect using either saved image-classification model."""
from pathlib import Path

import torch
from PIL import Image

from .config import ID_TO_NAME
from .data import cnn_transform, resnet18_transform
from .models import DefectCNN, build_resnet18


def load_model(model_name, checkpoint, device):
    """Build architecture and strictly load a trusted local state_dict."""
    if model_name == "resnet18":
        model, transform = build_resnet18(pretrained=False), resnet18_transform()
    elif model_name == "custom_cnn":
        model, transform = DefectCNN(), cnn_transform()
    else:
        raise ValueError(f"Unknown model '{model_name}'")
    model.load_state_dict(torch.load(Path(checkpoint), map_location=device, weights_only=True), strict=True)
    model.to(device).eval()
    return model, transform


def predict_image(image_path, model, transform, device):
    """Return defect label and model-assigned softmax confidence."""
    with Image.open(image_path) as img:
        img = img.convert("RGB")
        image_tensor = transform(img).unsqueeze(0).to(device)  # [C,H,W] -> [1,C,H,W]
    model.eval()
    with torch.inference_mode():
        logits = model(image_tensor)
        probabilities = torch.softmax(logits, dim=1)[0]
        class_id = int(probabilities.argmax().item())
        confidence = float(probabilities[class_id].item())
    return {"class_id": class_id, "label": ID_TO_NAME[class_id], "confidence": confidence}
