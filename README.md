# Real-Time Violence Detection System

A deep learning pipeline for detecting violence in video streams using the
Real-Life Violence Situations Dataset (Kaggle).

## Project Structure

```
violence_detection/
├── README.md
├── requirements.txt
├── config.py                  # Hyperparameters & paths
├── dataset.py                 # Dataset loader & augmentation
├── model.py                   # MobileNetV2 + LSTM / 3D-CNN model
├── train.py                   # Training loop with validation
├── evaluate.py                # Metrics, confusion matrix, GradCAM
├── realtime_detect.py         # Webcam / RTSP real-time inference
└── utils.py                   # Helpers (video frames, logging)
```

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set dataset path in config.py (default: ./data/RealLifeViolenceDataset)
#    Expected layout:
#      data/RealLifeViolenceDataset/Violence/*.mp4
#      data/RealLifeViolenceDataset/NonViolence/*.mp4

# 3. Train
python train.py

# 4. Evaluate on test split
python evaluate.py --checkpoint checkpoints/best_model.pt

# 5. Real-time detection (webcam)
python realtime_detect.py --source 0

# 5b. Real-time detection (video file)
python realtime_detect.py --source path/to/video.mp4

# 5c. Real-time detection (RTSP stream)
python realtime_detect.py --source rtsp://user:pass@ip:port/stream
```

## Model Architecture

Two interchangeable backbones (set `MODEL` in config.py):

| Model       | Params | Accuracy (typical) | Speed (GPU) |
|-------------|--------|--------------------|-------------|
| `cnn_lstm`  | ~4M    | ~93-95%            | ~30 FPS     |
| `slowfast`  | ~32M   | ~95-97%            | ~15 FPS     |

Default: `cnn_lstm` — MobileNetV2 spatial encoder + bidirectional LSTM.
