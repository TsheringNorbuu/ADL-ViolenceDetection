"""
dataset.py  –  Video dataset loader for the Real-Life Violence Situations dataset.

Each video is represented as a fixed-length sequence of frames sampled
uniformly (or randomly during training) across the clip duration.
"""

import os
import random
from pathlib import Path
from typing import Tuple, List, Optional

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split

import config


# ─── Frame sampling helpers ──────────────────────────────────────────────────

def sample_frames(video_path: str, num_frames: int, random_sample: bool = False) -> Optional[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        return None

    indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)

    if random_sample and total_frames > num_frames:
        jitter = np.random.randint(-3, 4, size=num_frames)
        indices = np.clip(indices + jitter, 0, total_frames - 1)

    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if not ret:
            frame = np.zeros((config.IMG_SIZE, config.IMG_SIZE, 3), dtype=np.uint8)
        else:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, (config.IMG_SIZE, config.IMG_SIZE))
        frames.append(frame)

    cap.release()
    return np.array(frames, dtype=np.uint8)


# ─── Transforms ──────────────────────────────────────────────────────────────

def build_transforms(training: bool) -> transforms.Compose:
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]

    if training:
        return transforms.Compose([
            transforms.ToPILImage(),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
            transforms.RandomGrayscale(p=0.05),
            transforms.RandomAffine(degrees=10, translate=(0.05, 0.05)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
    else:
        return transforms.Compose([
            transforms.ToPILImage(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])


# ─── Dataset ─────────────────────────────────────────────────────────────────

class ViolenceDataset(Dataset):
    def __init__(self, video_paths: List[str], labels: List[int], training: bool = False):
        self.video_paths = video_paths
        self.labels      = labels
        self.training    = training
        self.transform   = build_transforms(training)

    def __len__(self) -> int:
        return len(self.video_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        frames = sample_frames(
            self.video_paths[idx],
            num_frames=config.SEQUENCE_LENGTH,
            random_sample=self.training,
        )

        if frames is None:
            frames = np.zeros(
                (config.SEQUENCE_LENGTH, config.IMG_SIZE, config.IMG_SIZE, 3), dtype=np.uint8
            )

        tensor_frames = torch.stack([self.transform(f) for f in frames])
        return tensor_frames, self.labels[idx]


# ─── Data splits ─────────────────────────────────────────────────────────────

def build_splits() -> Tuple[ViolenceDataset, ViolenceDataset, ViolenceDataset]:
    all_paths, all_labels = [], []

    violence_dir     = Path(config.VIOLENCE_DIR)
    non_violence_dir = Path(config.NON_VIOLENCE_DIR)

    if not violence_dir.exists() or not non_violence_dir.exists():
        raise FileNotFoundError(
            f"Dataset not found at {config.DATA_DIR}.\n"
            "Expected sub-folders: Violence/ and NonViolence/"
        )

    for p in sorted(violence_dir.glob("*.mp4")):
        all_paths.append(str(p))
        all_labels.append(1)

    for p in sorted(non_violence_dir.glob("*.mp4")):
        all_paths.append(str(p))
        all_labels.append(0)

    assert len(all_paths) > 0, "No .mp4 files found. Check DATA_DIR in config.py."

    X_train, X_temp, y_train, y_temp = train_test_split(
        all_paths, all_labels,
        test_size=(1 - config.TRAIN_SPLIT),
        stratify=all_labels,
        random_state=config.RANDOM_SEED,
    )

    val_ratio = config.VAL_SPLIT / (config.VAL_SPLIT + config.TEST_SPLIT)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=(1 - val_ratio),
        stratify=y_temp,
        random_state=config.RANDOM_SEED,
    )

    print(f"Dataset split  —  train: {len(X_train)}  val: {len(X_val)}  test: {len(X_test)}")

    train_ds = ViolenceDataset(X_train, y_train, training=True)
    val_ds   = ViolenceDataset(X_val,   y_val,   training=False)
    test_ds  = ViolenceDataset(X_test,  y_test,  training=False)

    return train_ds, val_ds, test_ds


# ─── Data loaders ────────────────────────────────────────────────────────────

def build_loaders(
    train_ds: ViolenceDataset,
    val_ds:   ViolenceDataset,
    test_ds:  ViolenceDataset,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Wrap datasets in DataLoaders. Accepts None for unused splits."""

    train_loader = DataLoader(
        train_ds,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        pin_memory=(config.DEVICE == "cuda"),
        drop_last=True,
    ) if train_ds is not None else None

    val_loader = DataLoader(
        val_ds,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=(config.DEVICE == "cuda"),
    ) if val_ds is not None else None

    test_loader = DataLoader(
        test_ds,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=(config.DEVICE == "cuda"),
    ) if test_ds is not None else None

    return train_loader, val_loader, test_loader