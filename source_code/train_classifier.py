import os
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
import numpy as np
from tqdm import tqdm
import albumentations as A

from source_code.config import Config
from source_code.dataset import ClassificationDataset
from source_code.models import PneumoniaClassifier
from source_code.utils import set_seed, save_training_plots


def get_transforms(img_size):
    train_transform = A.Compose([
        A.Resize(img_size, img_size),
        A.RandomRotate90(p=0.5),
        A.HorizontalFlip(p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
        A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.05, rotate_limit=15, p=0.3),
    ])
    val_transform = A.Compose([
        A.Resize(img_size, img_size),
    ])
    return train_transform, val_transform


def compute_class_weights(dataset):
    labels = [dataset.labels[i] for i in range(len(dataset))]
    class_counts = np.bincount(labels)
    total = len(labels)
    weights = total / (len(class_counts) * class_counts)
    sample_weights = [weights[label] for label in labels]
    return torch.DoubleTensor(sample_weights)


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for images, labels in tqdm(loader, desc="Training"):
        images, labels = images.to(device), labels.to(device).unsqueeze(1)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        preds = (torch.sigmoid(outputs) > 0.5).float()
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total


def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in tqdm(loader, desc="Validation"):
            images, labels = images.to(device), labels.to(device).unsqueeze(1)
            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)
            preds = (torch.sigmoid(outputs) > 0.5).float()
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    return total_loss / total, correct / total


def main():
    set_seed(Config.SEED)
    device = torch.device(Config.DEVICE)
    print(f"Using device: {device}")

    train_transform, val_transform = get_transforms(Config.IMG_SIZE_CLASSIFICATION)

    train_dir = Config.CLASSIFICATION_DATA_DIR / "train"
    val_dir = Config.CLASSIFICATION_DATA_DIR / "val"

    train_dataset = ClassificationDataset(train_dir, transform=train_transform, img_size=Config.IMG_SIZE_CLASSIFICATION)
    val_dataset = ClassificationDataset(val_dir, transform=val_transform, img_size=Config.IMG_SIZE_CLASSIFICATION)

    print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")

    sample_weights = compute_class_weights(train_dataset)
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)
    train_loader = DataLoader(train_dataset, batch_size=Config.BATCH_SIZE, sampler=sampler, num_workers=Config.NUM_WORKERS)
    val_loader = DataLoader(val_dataset, batch_size=Config.BATCH_SIZE, shuffle=False, num_workers=Config.NUM_WORKERS)

    model = PneumoniaClassifier(num_classes=1, backbone="resnet50", pretrained=True).to(device)

    for param in model.backbone.parameters():
        param.requires_grad = False

    for param in model.backbone.layer4.parameters():
        param.requires_grad = True

    pos_weight = torch.tensor([len(train_dataset.labels) / max(sum(train_dataset.labels), 1)]).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.Adam(model.parameters(), lr=Config.LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_loss = float("inf")

    for epoch in range(Config.EPOCHS):
        print(f"\nEpoch {epoch + 1}/{Config.EPOCHS}")

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        scheduler.step(val_loss)

        history["train_loss"].append(round(train_loss, 4))
        history["train_acc"].append(round(train_acc, 4))
        history["val_loss"].append(round(val_loss, 4))
        history["val_acc"].append(round(val_acc, 4))

        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            Config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), Config.CLASSIFIER_MODEL_PATH)
            print(f"Saved best model to {Config.CLASSIFIER_MODEL_PATH}")

    save_training_plots(history, Config.PLOTS_DIR)
    print(f"Training curves saved to {Config.PLOTS_DIR}")

    with open(Config.OUTPUT_DIR / "classifier_history.json", "w") as f:
        json.dump(history, f)

    print("Classification training complete!")


if __name__ == "__main__":
    main()
