import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
import albumentations as A

from source_code.config import Config
from source_code.dataset import SegmentationDataset
from source_code.models import UNet
from source_code.utils import set_seed, dice_coefficient, save_training_plots


def get_transforms(img_size):
    train_transform = A.Compose([
        A.Resize(img_size, img_size),
        A.RandomRotate90(p=0.5),
        A.HorizontalFlip(p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.3),
        A.GaussianBlur(blur_limit=(3, 5), p=0.2),
    ])
    val_transform = A.Compose([
        A.Resize(img_size, img_size),
    ])
    return train_transform, val_transform


class DiceBCELoss(nn.Module):
    def __init__(self, weight_dice=0.5, weight_bce=0.5):
        super().__init__()
        self.weight_dice = weight_dice
        self.weight_bce = weight_bce
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits, targets):
        bce_loss = self.bce(logits, targets)
        probs = torch.sigmoid(logits)
        smooth = 1e-6
        intersection = (probs * targets).sum()
        dice_loss = 1 - (2.0 * intersection + smooth) / (probs.sum() + targets.sum() + smooth)
        return self.weight_dice * dice_loss + self.weight_bce * bce_loss


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    total_dice = 0
    total = 0

    for images, masks in tqdm(loader, desc="Training"):
        images, masks = images.to(device), masks.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, masks)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        probs = torch.sigmoid(outputs)
        batch_dice = sum(
            dice_coefficient((probs[i] > 0.5).float(), masks[i]).item()
            for i in range(images.size(0))
        )
        total_dice += batch_dice
        total += images.size(0)

    return total_loss / total, total_dice / total


def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    total_dice = 0
    total = 0

    with torch.no_grad():
        for images, masks in tqdm(loader, desc="Validation"):
            images, masks = images.to(device), masks.to(device)
            outputs = model(images)
            loss = criterion(outputs, masks)

            total_loss += loss.item() * images.size(0)
            probs = torch.sigmoid(outputs)
            batch_dice = sum(
                dice_coefficient((probs[i] > 0.5).float(), masks[i]).item()
                for i in range(images.size(0))
            )
            total_dice += batch_dice
            total += images.size(0)

    return total_loss / total, total_dice / total


def main():
    set_seed(Config.SEED)
    device = torch.device(Config.DEVICE)
    print(f"Using device: {device}")

    train_transform, val_transform = get_transforms(Config.IMG_SIZE_SEGMENTATION)

    train_img_dir = Config.SEGMENTATION_DATA_DIR / "train" / "images"
    train_mask_dir = Config.SEGMENTATION_DATA_DIR / "train" / "masks"
    val_img_dir = Config.SEGMENTATION_DATA_DIR / "val" / "images"
    val_mask_dir = Config.SEGMENTATION_DATA_DIR / "val" / "masks"

    train_dataset = SegmentationDataset(train_img_dir, mask_dir=train_mask_dir, transform=train_transform, img_size=Config.IMG_SIZE_SEGMENTATION)
    val_dataset = SegmentationDataset(val_img_dir, mask_dir=val_mask_dir, transform=val_transform, img_size=Config.IMG_SIZE_SEGMENTATION)

    print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")

    train_loader = DataLoader(train_dataset, batch_size=Config.BATCH_SIZE, shuffle=True, num_workers=Config.NUM_WORKERS)
    val_loader = DataLoader(val_dataset, batch_size=Config.BATCH_SIZE, shuffle=False, num_workers=Config.NUM_WORKERS)

    model = UNet(in_channels=1, out_channels=1).to(device)

    criterion = DiceBCELoss(weight_dice=0.5, weight_bce=0.5)
    optimizer = optim.Adam(model.parameters(), lr=Config.LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    history = {"train_loss": [], "train_dice": [], "val_loss": [], "val_dice": []}
    best_val_loss = float("inf")

    for epoch in range(Config.EPOCHS):
        print(f"\nEpoch {epoch + 1}/{Config.EPOCHS}")

        train_loss, train_dice = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_dice = validate(model, val_loader, criterion, device)
        scheduler.step(val_loss)

        history["train_loss"].append(round(train_loss, 4))
        history["train_dice"].append(round(train_dice, 4))
        history["val_loss"].append(round(val_loss, 4))
        history["val_dice"].append(round(val_dice, 4))

        print(f"Train Loss: {train_loss:.4f}, Train Dice: {train_dice:.4f}")
        print(f"Val Loss: {val_loss:.4f}, Val Dice: {val_dice:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            Config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), Config.SEGMENTATION_MODEL_PATH)
            print(f"Saved best model to {Config.SEGMENTATION_MODEL_PATH}")

    save_training_plots(history, Config.PLOTS_DIR)
    print(f"Training curves saved to {Config.PLOTS_DIR}")

    with open(Config.OUTPUT_DIR / "segmentation_history.json", "w") as f:
        json.dump(history, f)

    print("Segmentation training complete!")


if __name__ == "__main__":
    main()
