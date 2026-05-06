"""
utils.py  –  Shared utility functions used across the pipeline.
"""

import logging
from pathlib import Path

import torch
import torch.nn as nn


# ─── Logging ─────────────────────────────────────────────────────────────────

def setup_logging(log_file: Path) -> logging.Logger:
    """Configure console + file logging, return logger."""
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("violence_detection")
    logger.setLevel(logging.INFO)

    fmt = logging.Formatter("%(asctime)s  %(levelname)-7s  %(message)s", "%H:%M:%S")

    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    fh = logging.FileHandler(str(log_file))
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger


# ─── Metric helper ───────────────────────────────────────────────────────────

class AverageMeter:
    """Computes and stores the running average of a scalar metric."""

    def __init__(self, name: str = ""):
        self.name = name
        self.reset()

    def reset(self):
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def __repr__(self):
        return f"{self.name}: {self.avg:.4f}"


# ─── Checkpointing ───────────────────────────────────────────────────────────

def save_checkpoint(model: nn.Module, optimizer, epoch: int, val_acc: float, path: Path):
    """Save model weights + optimiser state to disk."""
    torch.save(
        {
            "epoch": epoch,
            "val_acc": val_acc,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        },
        str(path),
    )


def load_checkpoint(model: nn.Module, path: str, strict: bool = True):
    """
    Load weights from a checkpoint into `model`.
    Works for both full checkpoints (dict with 'model_state_dict') and
    raw state-dicts saved with torch.save(model.state_dict(), ...).
    """
    import config
    ckpt = torch.load(str(path), map_location=config.DEVICE)

    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"], strict=strict)
        epoch = ckpt.get("epoch", "?")
        val_acc = ckpt.get("val_acc", float("nan"))
        print(f"[INFO] Loaded checkpoint: epoch={epoch}  val_acc={val_acc:.4f}  ({path})")
    else:
        # Raw state-dict
        model.load_state_dict(ckpt, strict=strict)
        print(f"[INFO] Loaded state-dict from {path}")

    model.eval()
