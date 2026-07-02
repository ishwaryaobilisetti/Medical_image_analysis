import os
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


class ClassificationDataset(Dataset):
    def __init__(self, data_dir, transform=None, img_size=224):
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.img_size = img_size
        self.samples = []
        self.labels = []

        for label_name, label_idx in [("NORMAL", 0), ("PNEUMONIA", 1)]:
            class_dir = self.data_dir / label_name
            if class_dir.exists():
                for fname in os.listdir(class_dir):
                    if fname.lower().endswith((".png", ".jpg", ".jpeg")):
                        self.samples.append(str(class_dir / fname))
                        self.labels.append(label_idx)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path = self.samples[idx]
        image = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if image is None:
            image = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (self.img_size, self.img_size))

        if self.transform:
            augmented = self.transform(image=image)
            image = augmented["image"]

        image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        image = (image - mean) / std

        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        return image, label


class SegmentationDataset(Dataset):
    def __init__(self, image_dir, mask_dir=None, transform=None, img_size=256):
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir) if mask_dir else Path(image_dir.replace("images", "masks"))
        self.transform = transform
        self.img_size = img_size
        self.samples = sorted([
            f for f in os.listdir(self.image_dir)
            if f.lower().endswith((".png", ".jpg", ".jpeg"))
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        fname = self.samples[idx]
        img_path = self.image_dir / fname
        mask_path = self.mask_dir / fname

        image = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            image = np.zeros((self.img_size, self.img_size), dtype=np.uint8)
        image = cv2.resize(image, (self.img_size, self.img_size))

        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            mask = np.zeros((self.img_size, self.img_size), dtype=np.uint8)
        mask = cv2.resize(mask, (self.img_size, self.img_size))
        _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented["image"]
            mask = augmented["mask"]

        image = torch.from_numpy(image).float().unsqueeze(0) / 255.0
        mask = torch.from_numpy(mask).float().unsqueeze(0) / 255.0

        return image, mask
