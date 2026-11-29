# Audio Deepfake Detection

A 2D CNN that labels an audio clip as bonafide or spoofed from LFCC spectral features. Course project for Deep Learning and Text Processing.

## Task

Binary anti-spoofing: each utterance is bonafide (genuine speech) or deepfake (synthetic or converted). This follows the ASVspoof setup, and the evaluation metric is Equal Error Rate (EER), the operating point where the false-acceptance rate equals the false-rejection rate. Lower is better: 0% is perfect, 50% is chance.

## Features

Inputs are pre-extracted LFCCs (Linear Frequency Cepstral Coefficients) with their delta and delta-delta coefficients, shaped `[180, 321]` (180 time frames by 321 feature dimensions) and treated as single-channel images.

## Model (`AudioCNN`)

- Conv2d(1→16, 3×3) → BatchNorm → ReLU → MaxPool2d(2×2)
- Conv2d(16→32, 3×3) → BatchNorm → ReLU → MaxPool2d(2×2)
- AdaptiveAvgPool2d(4×4) → Linear(512→1)

Loss `BCEWithLogitsLoss`, Adam (lr 0.001), 12 epochs. The model trains on CPU; no GPU is required.

## Results

Training loss fell from 0.311 to 0.060 over 12 epochs. The test split was distributed without labels and graded by an autograder, so the test EER is not reproduced in this repo. `evaluation.py` computes EER from a prediction file and a labels file, so the score is reproducible on any labeled split:

```bash
python evaluation.py prediction.pkl data/dev/labels.pkl
```

The EER implementation in `evaluation.py` sorts the scores, builds the false-accept and false-reject curves, and reads off the crossover, with no dependency on an external metrics library.

## Data

<!-- TODO: cite the exact dataset. Course-provided, almost certainly an ASVspoof 2019 LA subset. Confirm before publishing. -->

Pre-extracted LFCC features for a bonafide-vs-spoof anti-spoofing task, provided for the course. The feature files are not redistributed here. Features and labels are pickled Pandas DataFrames:

| File | Columns | Notes |
|---|---|---|
| `features.pkl` | `uttid`, `features` | `features` is a `torch.Tensor` of shape `[180, 321]` |
| `labels.pkl` | `uttid`, `label` | `label` is `1` (bonafide) or `0` (deepfake) |

Expected layout:

```
data/
├── train/
│   ├── features.pkl
│   └── labels.pkl
└── test/
    └── features.pkl
```

## Usage

Install dependencies:

```bash
pip install -r requirements.txt
```

Open `deepfake_detection.ipynb`, set your data directory in the configuration cell near the top, and run the notebook top to bottom. It trains the model and writes `prediction.pkl`. Score a labeled split with `evaluation.py` as shown above.
