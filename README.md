# Multimodal Audio-Visual Name Recognition

Coursework-style multimodal recognition system that combines an audio branch, a visual branch, and late/early fusion strategies to identify spoken names from audio-video samples.

## Highlights

- Built the end-to-end pipeline for audio preprocessing, visual ROI extraction, feature engineering, model training, and fusion evaluation.
- Implemented audio CNN inference, visual DCT feature extraction, classifier comparison, early fusion, and late fusion demo scripts.
- Produced reproducible evaluation artifacts including confusion matrix, stability plot, and JSON result summaries.
- Internal evaluation reached 98.75% on the visual branch and 100% with late fusion on the project test split.

## Repository Contents

- `AV_000_*.py` to `AV_009_*.py` - main audio-visual preprocessing, modeling, evaluation, and demo scripts.
- `audio_pipeline/` - audio feature extraction, acoustic modeling, and audio inference interface.
- `utils/` - OpenCV face detection resources used by the visual pipeline.
- `fusion_*.png` - result visualizations.
- `results_*.json` - saved evaluation summaries.
- `requirements.txt` - Python dependencies.

Large datasets, trained model weights, virtual environments, and private media samples are intentionally excluded from this public version.

## Quick Start

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
python AV_007_fusion_evaluation.py
```

Some scripts expect local datasets or model artifacts that are not included in this repository. They are kept as reproducible pipeline code and can be rerun after preparing the same directory structure locally.

## Tech Stack

Python, NumPy, scikit-learn, TensorFlow/Keras, OpenCV, Librosa, Matplotlib.
