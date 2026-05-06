"""
model.py  –  Violence detection model architectures.

Two options (set MODEL in config.py):

1. cnn_lstm  : MobileNetV2 (spatial) + Bidirectional LSTM (temporal)
               Fast, lightweight, good for edge / CPU inference.

2. slowfast  : EfficientNet-B0 slow pathway + lightweight fast pathway.
               Higher accuracy, more GPU memory required.
"""

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import MobileNet_V2_Weights, EfficientNet_B0_Weights

import config


# ─── 1. CNN-LSTM ─────────────────────────────────────────────────────────────

class SpatialEncoder(nn.Module):
    """
    MobileNetV2 backbone with the classifier head removed.
    Outputs a feature vector per frame.
    """

    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = MobileNet_V2_Weights.DEFAULT if pretrained else None
        backbone = models.mobilenet_v2(weights=weights)

        # Drop the final classifier; keep everything up to the global avg pool
        self.features = backbone.features            # (B, 1280, 7, 7) for 224px input
        self.pool = nn.AdaptiveAvgPool2d(1)         # (B, 1280, 1, 1)
        self.out_features = 1280

        # Freeze early layers to retain ImageNet knowledge
        for i, layer in enumerate(self.features):
            if i < 10:
                for p in layer.parameters():
                    p.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W)
        x = self.features(x)        # (B, 1280, 7, 7)
        x = self.pool(x)            # (B, 1280, 1, 1)
        x = x.flatten(1)            # (B, 1280)
        return x


class CnnLstmModel(nn.Module):
    """
    Encodes each frame independently with MobileNetV2,
    then models temporal dynamics with a Bidirectional LSTM.
    """

    def __init__(self):
        super().__init__()
        self.encoder = SpatialEncoder(pretrained=True)

        self.lstm = nn.LSTM(
            input_size=self.encoder.out_features,
            hidden_size=config.HIDDEN_SIZE,
            num_layers=config.NUM_LSTM_LAYERS,
            batch_first=True,
            bidirectional=True,
            dropout=config.DROPOUT if config.NUM_LSTM_LAYERS > 1 else 0.0,
        )

        # Attention over LSTM outputs
        self.attention = nn.Linear(config.HIDDEN_SIZE * 2, 1)

        self.classifier = nn.Sequential(
            nn.Dropout(config.DROPOUT),
            nn.Linear(config.HIDDEN_SIZE * 2, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(config.DROPOUT / 2),
            nn.Linear(128, config.NUM_CLASSES),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T, C, H, W)   B=batch, T=sequence, C/H/W=spatial

        Returns:
            logits: (B, num_classes)
        """
        B, T, C, H, W = x.shape
        # Encode each frame
        x = x.view(B * T, C, H, W)
        feats = self.encoder(x)             # (B*T, 1280)
        feats = feats.view(B, T, -1)       # (B, T, 1280)

        # Temporal modelling
        lstm_out, _ = self.lstm(feats)      # (B, T, hidden*2)

        # Temporal attention pooling
        attn_weights = torch.softmax(self.attention(lstm_out), dim=1)  # (B, T, 1)
        context = (attn_weights * lstm_out).sum(dim=1)                  # (B, hidden*2)

        return self.classifier(context)     # (B, num_classes)


# ─── 2. Two-Stream EfficientNet (SlowFast-lite) ───────────────────────────────

class SlowFastLiteModel(nn.Module):
    """
    Lightweight two-pathway model:
      · Slow path: EfficientNet-B0 on every 4th frame (semantics / appearance)
      · Fast path: Small 3D-CNN on all frames (motion / dynamics)
    Fused and classified with an MLP.
    """

    def __init__(self):
        super().__init__()

        # ─ Slow pathway: EfficientNet-B0 ─
        weights = EfficientNet_B0_Weights.DEFAULT
        eff = models.efficientnet_b0(weights=weights)
        self.slow_features = eff.features       # (B, 1280, 7, 7)
        self.slow_pool = nn.AdaptiveAvgPool2d(1)
        slow_dim = 1280

        # Freeze all but the last 3 blocks
        for i, block in enumerate(self.slow_features):
            if i < 6:
                for p in block.parameters():
                    p.requires_grad = False

        # ─ Fast pathway: lightweight 3D CNN ─
        self.fast_branch = nn.Sequential(
            nn.Conv3d(3, 16, kernel_size=(3, 3, 3), padding=1, bias=False),
            nn.BatchNorm3d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2)),

            nn.Conv3d(16, 32, kernel_size=(3, 3, 3), padding=1, bias=False),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2)),

            nn.Conv3d(32, 64, kernel_size=(3, 3, 3), padding=1, bias=False),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool3d(1),
        )
        fast_dim = 64

        # ─ Fusion head ─
        fused_dim = slow_dim + fast_dim
        self.classifier = nn.Sequential(
            nn.Dropout(config.DROPOUT),
            nn.Linear(fused_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(config.DROPOUT / 2),
            nn.Linear(256, config.NUM_CLASSES),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T, C, H, W)
        """
        B, T, C, H, W = x.shape

        # ── Slow pathway: sample every 4th frame ──────────────────────────
        slow_indices = list(range(0, T, 4)) or [0]
        slow_frames = x[:, slow_indices]            # (B, T_s, C, H, W)
        B_s, T_s, C_s, H_s, W_s = slow_frames.shape
        slow_in = slow_frames.view(B_s * T_s, C_s, H_s, W_s)
        slow_feats = self.slow_features(slow_in)    # (B*T_s, 1280, 7, 7)
        slow_feats = self.slow_pool(slow_feats)     # (B*T_s, 1280, 1, 1)
        slow_feats = slow_feats.view(B_s, T_s, -1).mean(dim=1)  # (B, 1280)

        # ── Fast pathway: all frames as 3D volume ─────────────────────────
        fast_in = x.permute(0, 2, 1, 3, 4)         # (B, C, T, H, W)
        fast_feats = self.fast_branch(fast_in)      # (B, 64, 1, 1, 1)
        fast_feats = fast_feats.flatten(1)          # (B, 64)

        # ── Fuse & classify ───────────────────────────────────────────────
        fused = torch.cat([slow_feats, fast_feats], dim=1)  # (B, 1344)
        return self.classifier(fused)


# ─── Factory ─────────────────────────────────────────────────────────────────

def build_model() -> nn.Module:
    """Return the model specified in config.MODEL, moved to the target device."""
    if config.MODEL == "cnn_lstm":
        model = CnnLstmModel()
    elif config.MODEL == "slowfast":
        model = SlowFastLiteModel()
    else:
        raise ValueError(f"Unknown MODEL '{config.MODEL}'. Choose 'cnn_lstm' or 'slowfast'.")

    return model.to(config.DEVICE)
