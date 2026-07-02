import json
import random
import cv2
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix
)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_classification_metrics(y_true, y_pred, y_prob):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "confusion_matrix": {
            "tn": int(tn), "fp": int(fp),
            "fn": int(fn), "tp": int(tp)
        }
    }


def dice_coefficient(pred, target, smooth=1e-6):
    pred = pred.contiguous().view(-1)
    target = target.contiguous().view(-1)
    intersection = (pred * target).sum()
    return (2.0 * intersection + smooth) / (pred.sum() + target.sum() + smooth)


def iou_score(pred, target, smooth=1e-6):
    pred = pred.contiguous().view(-1)
    target = target.contiguous().view(-1)
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum() - intersection
    return (intersection + smooth) / (union + smooth)


def pixel_accuracy(pred, target):
    pred = pred.contiguous().view(-1)
    target = target.contiguous().view(-1)
    correct = (pred == target).sum().float()
    return correct / pred.numel()


def compute_segmentation_metrics(pred_masks, true_masks):
    pred_bin = (pred_masks > 0.5).float()
    true_bin = (true_masks > 0.5).float()

    dices = []
    ious = []
    accs = []

    for i in range(pred_bin.shape[0]):
        dices.append(dice_coefficient(pred_bin[i], true_bin[i]).item())
        ious.append(iou_score(pred_bin[i], true_bin[i]).item())
        accs.append(pixel_accuracy(pred_bin[i], true_bin[i]).item())

    return {
        "dice_coefficient": round(float(np.mean(dices)), 4),
        "intersection_over_union": round(float(np.mean(ious)), 4),
        "pixel_accuracy": round(float(np.mean(accs)), 4)
    }


def save_training_plots(history, output_dir):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history["train_loss"], label="Train Loss")
    axes[0].plot(history["val_loss"], label="Val Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].set_title("Training and Validation Loss")

    metric_key = "val_acc" if "val_acc" in history else "val_dice"
    train_metric_key = "train_acc" if "train_acc" in history else "train_dice"
    metric_label = "Accuracy" if "val_acc" in history else "Dice Score"

    axes[1].plot(history[train_metric_key], label=f"Train {metric_label}")
    axes[1].plot(history[metric_key], label=f"Val {metric_label}")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel(metric_label)
    axes[1].legend()
    axes[1].set_title(f"Training and Validation {metric_label}")

    plt.tight_layout()
    plt.savefig(str(output_dir / "training_loss_curve.png"), dpi=150, bbox_inches="tight")
    plt.savefig(str(output_dir / "training_accuracy_curve.png"), dpi=150, bbox_inches="tight")
    plt.close()


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0]

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate(self, input_tensor):
        self.model.eval()
        output = self.model(input_tensor)
        if output.ndim == 2 and output.shape[1] == 1:
            score = output.squeeze()
        else:
            score = output.max()
        self.model.zero_grad()
        score.backward(retain_graph=True)

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = torch.relu(cam)

        cam = cam.squeeze().detach().cpu().numpy()
        cam = cv2.resize(cam, (input_tensor.shape[3], input_tensor.shape[2]))
        cam = np.maximum(cam, 0)
        if cam.max() > 0:
            cam = cam / cam.max()
        return cam
