
"""
evaluate.py  –  Evaluate a trained checkpoint on the test split.

Outputs:
  · Accuracy, Precision, Recall, F1, AUC-ROC
  · Confusion matrix plot  →  logs/confusion_matrix.png
  · ROC curve plot         →  logs/roc_curve.png
  · Training curves plot   →  logs/training_curves.png  (if history.json exists)
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve,
)
from tqdm import tqdm

import config
from dataset import build_splits
from model import build_model
from utils import load_checkpoint, setup_logging
from torch.utils.data import DataLoader

logger = setup_logging(config.LOG_DIR / "evaluate.log")


# ─── Inference pass ───────────────────────────────────────────────────────────

@torch.no_grad()
def run_inference(model, loader):
    model.eval()
    all_preds, all_probs, all_labels = [], [], []

    for frames, labels in tqdm(loader, desc="Testing", ncols=80):
        frames = frames.to(config.DEVICE, non_blocking=True)
        labels = labels.to(config.DEVICE, non_blocking=True)

        logits = model(frames)
        probs = torch.softmax(logits, dim=1)[:, 1]  # P(Violence)

        preds = (probs >= config.INFERENCE_THRESHOLD).long()

        all_probs.extend(probs.cpu().numpy())
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    return np.array(all_preds), np.array(all_probs), np.array(all_labels)


# ─── Plot helpers ─────────────────────────────────────────────────────────────

def plot_confusion_matrix(y_true, y_pred, save_path):
    cm = confusion_matrix(y_true, y_pred)
    class_names = [config.CLASSES[i] for i in range(config.NUM_CLASSES)]

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Reds",
        xticklabels=class_names, yticklabels=class_names,
        linewidths=0.5, ax=ax,
    )
    ax.set_title("Confusion Matrix", fontsize=14, fontweight="bold")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()

    logger.info(f"Confusion matrix saved → {save_path}")


def plot_roc_curve(y_true, y_probs, auc, save_path):
    fpr, tpr, _ = roc_curve(y_true, y_probs)

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(fpr, tpr, lw=2, label=f"AUC = {auc:.4f}")
    ax.plot([0, 1], [0, 1], "--", lw=1)

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend(loc="lower right")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()

    logger.info(f"ROC curve saved → {save_path}")


def plot_training_curves(history_path, save_path):
    with open(history_path) as f:
        h = json.load(f)

    epochs = range(1, len(h["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epochs, h["train_loss"], label="Train")
    axes[0].plot(epochs, h["val_loss"], label="Val")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(epochs, h["train_acc"], label="Train")
    axes[1].plot(epochs, h["val_acc"], label="Val")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()

    logger.info(f"Training curves saved → {save_path}")


# ─── Main ─────────────────────────────────────────────────────────────────────

def evaluate(checkpoint_path: str):
    config.LOG_DIR.mkdir(parents=True, exist_ok=True)

    # ✅ Build only test dataset
    _, _, test_ds = build_splits()

    # ✅ Create test loader directly (no None issues)
    test_loader = DataLoader(
        test_ds,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=(config.DEVICE == "cuda"),
    )

    # Load model
    model = build_model()
    load_checkpoint(model, checkpoint_path)
    model.to(config.DEVICE)

    # Run inference
    y_pred, y_probs, y_true = run_inference(model, test_loader)

    # Metrics
    auc = roc_auc_score(y_true, y_probs)
    report = classification_report(
        y_true, y_pred,
        target_names=[config.CLASSES[i] for i in range(config.NUM_CLASSES)],
    )

    # Logging
    logger.info("\n" + "=" * 60)
    logger.info("TEST SET RESULTS")
    logger.info("=" * 60)
    logger.info(report)
    logger.info(f"AUC-ROC: {auc:.4f}")
    logger.info("=" * 60)

    print(report)
    print(f"AUC-ROC: {auc:.4f}")

    # Plots
    plot_confusion_matrix(y_true, y_pred, config.LOG_DIR / "confusion_matrix.png")
    plot_roc_curve(y_true, y_probs, auc, config.LOG_DIR / "roc_curve.png")

    history_path = config.LOG_DIR / "history.json"
    if history_path.exists():
        plot_training_curves(history_path, config.LOG_DIR / "training_curves.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        default=str(config.CHECKPOINT_DIR / "best_model.pt"),
        help="Path to .pt checkpoint file",
    )
    args = parser.parse_args()

    evaluate(args.checkpoint)