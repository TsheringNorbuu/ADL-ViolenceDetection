"""
config.py  –  Central configuration for the violence detection pipeline.
Edit these values before training / inference.
"""

import os
from pathlib import Path

# ─── Paths ──────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent
DATA_DIR = Path(r"C:\Users\CTT\Desktop\ViolenceDetection\data\Real Life Violence Dataset")
CHECKPOINT_DIR = ROOT / "checkpoints"
LOG_DIR = ROOT / "logs"

VIOLENCE_DIR = DATA_DIR / "Violence"
NON_VIOLENCE_DIR = DATA_DIR / "NonViolence"

# ─── Dataset ────────────────────────────────────────────────────────────────
SEQUENCE_LENGTH = 16        # frames sampled per video clip
IMG_SIZE = 224              # spatial resolution fed to CNN backbone
TRAIN_SPLIT = 0.80
VAL_SPLIT = 0.10
TEST_SPLIT = 0.10
RANDOM_SEED = 42

# ─── Model ──────────────────────────────────────────────────────────────────
MODEL = "cnn_lstm"          # "cnn_lstm" | "slowfast"
NUM_CLASSES = 2             # Violence, NonViolence
HIDDEN_SIZE = 256           # LSTM hidden units (cnn_lstm only)
NUM_LSTM_LAYERS = 2         # stacked LSTM layers
DROPOUT = 0.5

# ─── Training ───────────────────────────────────────────────────────────────
BATCH_SIZE = 16              # reduce to 4 if GPU OOM
NUM_EPOCHS = 50
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-5
LR_STEP_SIZE = 10           # StepLR: decay every N epochs
LR_GAMMA = 0.5
GRAD_CLIP = 1.0             # gradient clipping max norm
EARLY_STOP_PATIENCE = 8     # epochs without val improvement

# ─── Inference ──────────────────────────────────────────────────────────────
INFERENCE_THRESHOLD = 0.55  # probability cutoff for "Violence" label
WINDOW_SMOOTHING = 5        # rolling average over N consecutive windows
DISPLAY_FPS = True

# ─── Hardware ───────────────────────────────────────────────────────────────
import torch
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_WORKERS = 8             # DataLoader workers (set 0 on Windows)

# ─── Class mapping ──────────────────────────────────────────────────────────
CLASSES = {0: "NonViolence", 1: "Violence"}
CLASS_COLORS = {0: (0, 200, 0), 1: (0, 0, 220)}    # BGR for OpenCV overlay
