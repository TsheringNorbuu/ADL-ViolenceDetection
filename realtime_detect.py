"""
realtime_detect.py  –  Real-time violence detection from webcam, video file,
                        or RTSP camera stream.

Usage:
    python realtime_detect.py --source 0                          # webcam
    python realtime_detect.py --source path/to/video.mp4         # video file
    python realtime_detect.py --source rtsp://user:pass@ip/stream # IP camera

Controls:
    Q  –  quit
    S  –  save a screenshot
    P  –  pause / resume
"""

import argparse
import collections
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision import transforms

import config
from model import build_model
from utils import load_checkpoint

# ─── Frame preprocessing ─────────────────────────────────────────────────────

INFER_TRANSFORM = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def preprocess_frame(frame_bgr: np.ndarray) -> torch.Tensor:
    """Convert a BGR OpenCV frame to a normalised tensor."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return INFER_TRANSFORM(rgb)


# ─── Overlay helpers ─────────────────────────────────────────────────────────

def draw_overlay(
    frame: np.ndarray,
    label: str,
    prob: float,
    fps: float,
    smoothed_prob: float,
) -> np.ndarray:
    """Render prediction overlay on the frame."""
    H, W = frame.shape[:2]
    color = config.CLASS_COLORS[1] if label == "Violence" else config.CLASS_COLORS[0]

    # Semi-transparent banner at the top
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (W, 70), (20, 20, 20), -1)
    frame = cv2.addWeighted(overlay, 0.55, frame, 0.45, 0)

    # Label text
    cv2.putText(
        frame, f"{label}  ({prob * 100:.1f}%)",
        (12, 42), cv2.FONT_HERSHEY_DUPLEX, 1.1, color, 2, cv2.LINE_AA
    )

    # FPS indicator
    if config.DISPLAY_FPS:
        cv2.putText(
            frame, f"FPS: {fps:.1f}",
            (W - 120, 30), cv2.FONT_HERSHEY_PLAIN, 1.2, (200, 200, 200), 1, cv2.LINE_AA
        )

    # Probability bar (bottom strip)
    bar_w = int(W * smoothed_prob)
    cv2.rectangle(frame, (0, H - 10), (bar_w, H), color, -1)
    cv2.rectangle(frame, (bar_w, H - 10), (W, H), (50, 50, 50), -1)

    # Alert flash for high-confidence violence
    if label == "Violence" and prob > 0.80:
        border = frame.copy()
        cv2.rectangle(border, (0, 0), (W - 1, H - 1), (0, 0, 220), 6)
        frame = cv2.addWeighted(border, 0.6, frame, 0.4, 0)

    return frame


# ─── Main loop ───────────────────────────────────────────────────────────────

def run(source, checkpoint: str):
    # ── Load model ──────────────────────────────────────────────────────────
    model = build_model()
    load_checkpoint(model, checkpoint)
    model.eval()
    print(f"[INFO] Model loaded from {checkpoint}")
    print(f"[INFO] Device: {config.DEVICE}")
    print(f"[INFO] Threshold: {config.INFERENCE_THRESHOLD}  |  Smoothing: {config.WINDOW_SMOOTHING}")

    # ── Open video source ───────────────────────────────────────────────────
    src = int(source) if str(source).isdigit() else source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video source: {source}")

    print(f"[INFO] Streaming from: {source}  (press Q to quit, S to screenshot, P to pause)")

    # Rolling buffer of frames
    frame_buffer: collections.deque = collections.deque(maxlen=config.SEQUENCE_LENGTH)

    # Smoothing queue of recent probabilities
    prob_history: collections.deque = collections.deque(maxlen=config.WINDOW_SMOOTHING)

    # State
    label, prob, smoothed_prob = "Initializing...", 0.0, 0.0
    paused = False
    fps_counter = collections.deque(maxlen=30)
    screenshot_dir = Path("screenshots")
    screenshot_dir.mkdir(exist_ok=True)

    while True:
        t_start = time.time()

        if not paused:
            ret, frame = cap.read()
            if not ret:
                print("[INFO] End of stream or connection lost.")
                break

            # Add frame to rolling buffer
            frame_buffer.append(preprocess_frame(frame))

            # Run inference once we have a full buffer
            if len(frame_buffer) == config.SEQUENCE_LENGTH:
                seq = torch.stack(list(frame_buffer))       # (T, C, H, W)
                seq = seq.unsqueeze(0).to(config.DEVICE)    # (1, T, C, H, W)

                with torch.no_grad():
                    logits = model(seq)
                    probs = torch.softmax(logits, dim=1)[0]

                prob = probs[1].item()                       # P(Violence)
                prob_history.append(prob)
                smoothed_prob = float(np.mean(prob_history))

                pred_class = int(smoothed_prob >= config.INFERENCE_THRESHOLD)
                label = config.CLASSES[pred_class]

        # FPS
        fps_counter.append(time.time() - t_start)
        fps = 1.0 / (sum(fps_counter) / len(fps_counter) + 1e-9)

        # Draw overlay
        display = draw_overlay(frame.copy(), label, prob, fps, smoothed_prob)

        if paused:
            cv2.putText(
                display, "PAUSED", (20, display.shape[0] // 2),
                cv2.FONT_HERSHEY_DUPLEX, 2.5, (0, 255, 255), 3
            )

        cv2.imshow("Violence Detection  [Q=quit | S=screenshot | P=pause]", display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("p"):
            paused = not paused
        elif key == ord("s"):
            ts = int(time.time())
            path = screenshot_dir / f"screenshot_{ts}.jpg"
            cv2.imwrite(str(path), display)
            print(f"[INFO] Screenshot saved → {path}")

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Stream closed.")


# ─── Entry point ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Real-time violence detection")
    parser.add_argument(
        "--source",
        default="0",
        help="Video source: 0=webcam, path to video file, or RTSP URL",
    )
    parser.add_argument(
        "--checkpoint",
        default=str(config.CHECKPOINT_DIR / "best_model.pt"),
        help="Path to trained model checkpoint",
    )
    args = parser.parse_args()
    run(args.source, args.checkpoint)
