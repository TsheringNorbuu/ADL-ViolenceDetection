"""
train.py  –  Training loop with:
  · Cosine-annealing LR schedule (warm restarts)
  · Class-weighted cross-entropy for imbalanced data
  · Gradient clipping
  · Early stopping
  · Best-model checkpointing
"""

import time
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from tqdm import tqdm

import config
from dataset import build_splits, build_loaders
from model import build_model
from utils import AverageMeter, save_checkpoint, setup_logging

# ─── Setup ───────────────────────────────────────────────────────────────────

config.CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
config.LOG_DIR.mkdir(parents=True, exist_ok=True)
logger = setup_logging(config.LOG_DIR / "train.log")


# ─── Helpers ─────────────────────────────────────────────────────────────────

def compute_class_weights(labels):
    """Inverse-frequency class weights for imbalanced datasets."""
    from collections import Counter
    counts = Counter(labels)
    total = sum(counts.values())
    weights = [total / (len(counts) * counts[i]) for i in range(len(counts))]
    return torch.tensor(weights, dtype=torch.float32)


def run_epoch(model, loader, criterion, optimizer=None, phase="train"):
    """Run one epoch of training or validation."""
    is_train = phase == "train"
    model.train() if is_train else model.eval()

    loss_meter = AverageMeter("Loss")
    acc_meter = AverageMeter("Acc")

    with torch.set_grad_enabled(is_train):
        bar = tqdm(loader, desc=f"  {phase:>5}", leave=False, ncols=90)
        for frames, labels in bar:
            frames = frames.to(config.DEVICE, non_blocking=True)   # (B, T, C, H, W)
            labels = labels.to(config.DEVICE, non_blocking=True)

            logits = model(frames)
            loss = criterion(logits, labels)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP)
                optimizer.step()

            preds = logits.argmax(dim=1)
            acc = (preds == labels).float().mean().item()

            loss_meter.update(loss.item(), frames.size(0))
            acc_meter.update(acc, frames.size(0))
            bar.set_postfix(loss=f"{loss_meter.avg:.4f}", acc=f"{acc_meter.avg:.4f}")

    return loss_meter.avg, acc_meter.avg


# ─── Main training loop ───────────────────────────────────────────────────────

def train():
    logger.info(f"Device: {config.DEVICE}  |  Model: {config.MODEL}")

    # Build data
    train_ds, val_ds, test_ds = build_splits()
    train_loader, val_loader, test_loader = build_loaders(train_ds, val_ds, test_ds)

    # Class weights
    class_weights = compute_class_weights(train_ds.labels).to(config.DEVICE)
    logger.info(f"Class weights: {class_weights.tolist()}")

    # Model / loss / optimizer / scheduler
    model = build_model()
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)

    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY,
    )
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)

    # Log param count
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Trainable parameters: {n_params:,}")

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = 0.0
    patience_counter = 0

    for epoch in range(1, config.NUM_EPOCHS + 1):
        t0 = time.time()

        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, phase="train")
        val_loss, val_acc = run_epoch(model, val_loader, criterion, phase="val")

        scheduler.step()
        elapsed = time.time() - t0

        logger.info(
            f"Epoch [{epoch:02d}/{config.NUM_EPOCHS}]  "
            f"train_loss={train_loss:.4f}  train_acc={train_acc:.4f}  "
            f"val_loss={val_loss:.4f}  val_acc={val_acc:.4f}  "
            f"lr={scheduler.get_last_lr()[0]:.2e}  t={elapsed:.1f}s"
        )

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        # Checkpoint
        is_best = val_acc > best_val_acc
        if is_best:
            best_val_acc = val_acc
            patience_counter = 0
            save_checkpoint(
                model, optimizer, epoch, val_acc,
                config.CHECKPOINT_DIR / "best_model.pt"
            )
            logger.info(f"  ✓ New best val_acc={best_val_acc:.4f} — checkpoint saved.")
        else:
            patience_counter += 1
            save_checkpoint(
                model, optimizer, epoch, val_acc,
                config.CHECKPOINT_DIR / "latest_model.pt"
            )

        # Early stopping
        if patience_counter >= config.EARLY_STOP_PATIENCE:
            logger.info(f"Early stopping triggered after {epoch} epochs.")
            break

    # Save training history
    with open(config.LOG_DIR / "history.json", "w") as f:
        json.dump(history, f, indent=2)

    logger.info(f"\nTraining complete. Best val_acc={best_val_acc:.4f}")
    logger.info("Run  python evaluate.py  to test on the held-out test set.")


if __name__ == "__main__":
    train()
