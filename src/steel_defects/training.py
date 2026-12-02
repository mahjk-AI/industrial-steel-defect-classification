"""Training, validation, and checkpoint selection shared by both models."""
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def run_epoch(model, loader, device, optimizer=None, freeze_bn=False):
    """One epoch. Passing optimizer=None performs read-only evaluation."""
    is_training = optimizer is not None
    model.train(is_training)
    if is_training and freeze_bn:
        # Freezing gradients doesn't prevent BatchNorm running-stat updates.
        for module in model.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()

    loss_fn = nn.CrossEntropyLoss()
    total_loss = correct = total = 0
    y_true, y_pred = [], []
    context = torch.enable_grad() if is_training else torch.inference_mode()
    with context:
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if is_training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = loss_fn(logits, labels)
            if is_training:
                loss.backward()
                optimizer.step()
            predictions = logits.argmax(dim=1)
            n = labels.size(0)
            total_loss += loss.item() * n  # Correctly weight the last, smaller batch
            correct += (predictions == labels).sum().item()
            total += n
            if not is_training:
                y_true.extend(labels.cpu().tolist())
                y_pred.extend(predictions.cpu().tolist())
    return {
        "loss": total_loss / total,
        "accuracy": correct / total,
        "y_true": y_true,
        "y_pred": y_pred,
    }


def fit(model, train_loader, val_loader, optimizer, checkpoint_path, device,
        epochs=30, patience=5, freeze_bn=False):
    """Train; save only when validation loss improves; restore best weights."""
    checkpoint = Path(checkpoint_path)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    best_loss, best_epoch, strikes, history = float("inf"), 0, 0, []
    for epoch in range(1, epochs+1):
        train = run_epoch(model, train_loader, device, optimizer, freeze_bn)
        val = run_epoch(model, val_loader, device)
        history.append({"epoch": epoch, "train_loss": train["loss"],
                        "train_acc": train["accuracy"], "val_loss": val["loss"],
                        "val_acc": val["accuracy"]})
        print(f"Epoch {epoch:02d} | train {train['loss']:.4f}/{train['accuracy']:.2%}"
              f" | val {val['loss']:.4f}/{val['accuracy']:.2%}")
        if val["loss"] < best_loss:
            best_loss, best_epoch, strikes = val["loss"], epoch, 0
            torch.save(model.state_dict(), checkpoint)  # Save weights, not whole model object
        else:
            strikes += 1
            if strikes >= patience:
                print(f"Early stopping at epoch {epoch}; best epoch was {best_epoch}")
                break
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    model.eval()
    return history, best_epoch, best_loss
