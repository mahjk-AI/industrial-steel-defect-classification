"""The exact architectures used by the uploaded trained checkpoints."""
from torch import nn
from torchvision import models
from .config import NUM_CLASSES


class DefectCNN(nn.Module):
    """Three two-convolution blocks with global average pooling."""

    def __init__(self, in_shape=3, hidden_units=(32, 64, 128), out_shape=NUM_CLASSES):
        super().__init__()
        h1, h2, h3 = hidden_units
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_shape, h1, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(h1, h1, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(h1, h2, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(h2, h2, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(h2, h3, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(h3, h3, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),  # N×128×28×28 -> N×128×1×1
            nn.Flatten(),             # N×128×1×1 -> N×128
            nn.Linear(h3, out_shape), # N×128 -> N×6 logits
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        return self.classifier(self.conv3(x))


def build_resnet18(pretrained=False, freeze_backbone=True, num_classes=NUM_CLASSES):
    """Build ResNet18 with a six-class head; pretrained=True for fresh training.

    pretrained=False avoids an ImageNet download when restoring a complete
    model state_dict from models/best_resnet18.pth.
    """
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    if freeze_backbone:
        for parameter in model.parameters():
            parameter.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, num_classes)  # Trainable new head
    return model
