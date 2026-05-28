# SchoolBus State Detection

A computer vision pipeline that classifies school bus stop-arm states (`stop_arm_extended`, `stop_arm_deploying`, `flashing_lights`) from video using ResNet18 + YOLOv8 + a CNN-LSTM temporal model.

## Project layout

```
.
├── SchoolBus_State.ipynb            # Working notebook (clean)
├── SchoolBus_State_completed.ipynb  # Completed notebook with outputs
├── outputs/                         # CSV result files from inference runs
├── data/                            # (gitignored) raw video, frames, classification dataset
├── models/                          # (gitignored) trained .pth checkpoints
└── classification_dataset/          # (gitignored) per-class image folders
```

## Pipeline

1. **Frame extraction** from raw stop-arm videos.
2. **YOLOv8** for school bus detection / cropping.
3. **ResNet18** image classifier over three states.
4. **CNN-LSTM** for temporal smoothing across frame windows.

## Data & model artifacts

`data/`, `classification_dataset/`, and `models/` are excluded from the repo because they are large (~683 MB and ~87 MB respectively). To reproduce:

- Place raw videos under `data/raw/` and extracted frames under `data/frames/`.
- Place curated per-class images under `classification_dataset/{stop_arm_extended, stop_arm_deploying, flashing_lights}/`.
- Trained checkpoints expected at:
  - `models/resnet18_clean_bus_state_model.pth`
  - `models/cnn_lstm_bus_state.pth`

## Results

Inference outputs are tracked in [`outputs/`](outputs/):

- `frame_test_results.csv` — per-frame classifier predictions
- `sampled_video_predictions.csv` — sampled-frame video predictions
- `short_video_temporal_results.csv` — CNN-LSTM temporal predictions
- `lstm_short_video_results.csv` — LSTM-only short-video predictions

## Running

Open either notebook in Jupyter or Google Colab and run top-to-bottom. The completed notebook contains saved outputs from the last full run.
