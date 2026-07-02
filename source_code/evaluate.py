import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from source_code.config import Config
from source_code.dataset import ClassificationDataset, SegmentationDataset
from source_code.models import PneumoniaClassifier, UNet
from source_code.utils import (
    set_seed, compute_classification_metrics,
    compute_segmentation_metrics, save_training_plots, GradCAM
)


def load_classifier(model_path, device):
    model = PneumoniaClassifier(num_classes=1, backbone="resnet50", pretrained=False)
    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def load_segmentation_model(model_path, device):
    model = UNet(in_channels=1, out_channels=1)
    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def evaluate_classification(model, device):
    test_dir = Config.CLASSIFICATION_DATA_DIR / "test"
    import albumentations as A
    test_transform = A.Compose([
        A.Resize(Config.IMG_SIZE_CLASSIFICATION, Config.IMG_SIZE_CLASSIFICATION),
    ])
    test_dataset = ClassificationDataset(test_dir, transform=test_transform, img_size=Config.IMG_SIZE_CLASSIFICATION)
    test_loader = DataLoader(test_dataset, batch_size=Config.BATCH_SIZE, shuffle=False, num_workers=Config.NUM_WORKERS)

    all_labels = []
    all_preds = []
    all_probs = []
    all_image_ids = []
    all_true_labels = []

    label_map = {0: "NORMAL", 1: "PNEUMONIA"}

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            probs = torch.sigmoid(outputs).squeeze()
            preds = (probs > 0.5).float()

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    metrics = compute_classification_metrics(all_labels, all_preds, all_probs)

    Config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(Config.CLASSIFICATION_METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Classification metrics saved to {Config.CLASSIFICATION_METRICS_PATH}")

    # Generate sample predictions CSV (10 samples)
    test_images = sorted(test_dataset.samples)
    np.random.seed(Config.SEED)
    if len(test_images) >= 10:
        sample_indices = np.random.choice(len(test_images), 10, replace=False)
    else:
        sample_indices = list(range(len(test_images)))

    rows = []
    for idx in sample_indices:
        fname = Path(test_images[idx]).name
        true_lbl = label_map[test_dataset.labels[idx]]
        pred_lbl = label_map[int(all_preds[idx])]
        conf = float(all_probs[idx]) if int(all_preds[idx]) == 1 else float(1 - all_probs[idx])
        rows.append({
            "image_id": fname,
            "true_label": true_lbl,
            "predicted_label": pred_lbl,
            "confidence_score": round(conf, 4)
        })

    df = pd.DataFrame(rows)
    df.to_csv(Config.CLASSIFICATION_PREDICTIONS_PATH, index=False)
    print(f"Classification predictions saved to {Config.CLASSIFICATION_PREDICTIONS_PATH}")

    return test_dataset, test_loader


def evaluate_segmentation(model, device):
    test_img_dir = Config.SEGMENTATION_DATA_DIR / "test" / "images"
    test_mask_dir = Config.SEGMENTATION_DATA_DIR / "test" / "masks"
    import albumentations as A
    test_transform = A.Compose([
        A.Resize(Config.IMG_SIZE_SEGMENTATION, Config.IMG_SIZE_SEGMENTATION),
    ])
    test_dataset = SegmentationDataset(test_img_dir, mask_dir=test_mask_dir, transform=test_transform, img_size=Config.IMG_SIZE_SEGMENTATION)
    test_loader = DataLoader(test_dataset, batch_size=Config.BATCH_SIZE, shuffle=False, num_workers=Config.NUM_WORKERS)

    all_pred_masks = []
    all_true_masks = []

    with torch.no_grad():
        for images, masks in test_loader:
            images = images.to(device)
            outputs = model(images)
            probs = torch.sigmoid(outputs)
            preds = (probs > 0.5).float()
            all_pred_masks.append(preds.cpu())
            all_true_masks.append(masks)

    pred_masks = torch.cat(all_pred_masks, dim=0)
    true_masks = torch.cat(all_true_masks, dim=0)

    metrics = compute_segmentation_metrics(pred_masks, true_masks)

    with open(Config.SEGMENTATION_METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Segmentation metrics saved to {Config.SEGMENTATION_METRICS_PATH}")

    return test_dataset, test_loader, pred_masks, true_masks


def save_segmentation_predictions(test_dataset, pred_masks, true_masks):
    output_dir = Config.SEGMENTATION_PREDICTIONS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    n_samples = min(5, len(test_dataset))
    np.random.seed(Config.SEED)
    indices = np.random.choice(len(test_dataset), n_samples, replace=False)

    for i, idx in enumerate(indices):
        sample = test_dataset[idx]
        img = sample[0].squeeze().cpu().numpy()
        true_mask = sample[1].squeeze().cpu().numpy()
        pred_mask = pred_masks[idx].squeeze().cpu().numpy()

        img_uint8 = (img * 255).astype(np.uint8)
        true_mask_uint8 = (true_mask * 255).astype(np.uint8)
        pred_mask_uint8 = (pred_mask * 255).astype(np.uint8)

        fname_base = f"image_{i + 1:02d}"
        cv2.imwrite(str(output_dir / f"{fname_base}_original.png"), img_uint8)
        cv2.imwrite(str(output_dir / f"{fname_base}_ground_truth.png"), true_mask_uint8)

        img_color = cv2.cvtColor(img_uint8, cv2.COLOR_GRAY2BGR)
        overlay = img_color.copy()
        mask_colored = np.zeros_like(img_color)
        mask_colored[:, :, 2] = pred_mask_uint8
        overlay = cv2.addWeighted(img_color, 0.7, mask_colored, 0.3, 0)
        cv2.imwrite(str(output_dir / f"{fname_base}_predicted_overlay.png"), overlay)

    print(f"Saved {n_samples} segmentation predictions to {output_dir}")


def save_grad_cam(model, test_dataset, device):
    output_dir = Config.GRAD_CAM_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    target_layer = model.backbone.layer4[-1].conv3

    model.eval()
    n_samples = min(5, len(test_dataset))
    np.random.seed(Config.SEED)
    indices = np.random.choice(len(test_dataset), n_samples, replace=False)

    for i, idx in enumerate(indices):
        img_tensor, label = test_dataset[idx]
        img_tensor = img_tensor.unsqueeze(0).to(device)

        grad_cam = GradCAM(model, target_layer)
        cam = grad_cam.generate(img_tensor)

        img_disp = img_tensor.squeeze().cpu().permute(1, 2, 0).numpy()
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        img_disp = np.clip(img_disp * std + mean, 0, 1)

        fname_base = f"image_{i + 1:02d}"

        plt.imsave(str(output_dir / f"{fname_base}_original.png"), img_disp)

        fig, ax = plt.subplots(1, 1, figsize=(6, 6))
        ax.imshow(img_disp)
        ax.imshow(cam, cmap="jet", alpha=0.5)
        ax.axis("off")
        plt.tight_layout()
        plt.savefig(str(output_dir / f"{fname_base}_gradcam.png"), dpi=150, bbox_inches="tight")
        plt.close()

    print(f"Saved {n_samples} Grad-CAM visualizations to {output_dir}")


def plot_training_history():
    history_dir = Config.OUTPUT_DIR

    for history_name in ["classifier_history.json", "segmentation_history.json"]:
        history_path = history_dir / history_name
        if history_path.exists():
            with open(history_path) as f:
                history = json.load(f)
            save_training_plots(history, Config.PLOTS_DIR)
            print(f"Plots generated from {history_name}")
            return

    print("No training history found; plots will be generated after training.")


def main():
    set_seed(Config.SEED)
    device = torch.device(Config.DEVICE)
    print(f"Using device: {device}")

    # Classification evaluation
    print("\n=== Evaluating Classification Model ===")
    if Config.CLASSIFIER_MODEL_PATH.exists():
        classifier = load_classifier(Config.CLASSIFIER_MODEL_PATH, device)
        cls_dataset, cls_loader = evaluate_classification(classifier, device)
        save_grad_cam(classifier, cls_dataset, device)
    else:
        print(f"Classifier model not found at {Config.CLASSIFIER_MODEL_PATH}")

    # Segmentation evaluation
    print("\n=== Evaluating Segmentation Model ===")
    if Config.SEGMENTATION_MODEL_PATH.exists():
        segmenter = load_segmentation_model(Config.SEGMENTATION_MODEL_PATH, device)
        seg_dataset, seg_loader, pred_masks, true_masks = evaluate_segmentation(segmenter, device)
        save_segmentation_predictions(seg_dataset, pred_masks, true_masks)
    else:
        print(f"Segmentation model not found at {Config.SEGMENTATION_MODEL_PATH}")

    # Generate training plots
    print("\n=== Generating Training Plots ===")
    plot_training_history()

    print("\n=== Evaluation Complete ===")


if __name__ == "__main__":
    main()
