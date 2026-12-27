# Explainable Lightweight Deep Learning Framework for Skin Lesion Classification

> **IEEE EMBS Internship Project** — Using the HAM10000 Dataset

## Overview

This project develops an explainable AI system for skin lesion classification using
lightweight deep learning models (MobileNetV3, EfficientNetB0) with Grad-CAM
visualization and confidence-aware prediction.

## Research Contributions

1. **Lightweight model comparison** — MobileNetV3 vs EfficientNetB0
2. **Explainable AI** — Grad-CAM heatmap visualizations
3. **Confidence-aware predictions** — Uncertainty quantification
4. **Efficiency vs accuracy analysis** — Model size, inference speed, accuracy tradeoffs

## Dataset

**HAM10000** (Human Against Machine with 10000 training images)
- 10,015 dermatoscopic images
- 7 diagnostic categories
- Located at: `D:\SkinDS\SkinDataSet`

## Setup

```bash
# 1. Create virtual environment
python -m venv venv
venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt
```

## Project Phases

| Phase | Description | Status |
|-------|-------------|--------|
| 1 | Dataset Analysis | 🔄 In Progress |
| 2 | Data Preprocessing | ⏳ Pending |
| 3 | MobileNetV3 Training | ⏳ Pending |
| 4 | EfficientNetB0 + Comparison | ⏳ Pending |
| 5 | Grad-CAM Explainability | ⏳ Pending |
| 6 | Confidence-Aware Prediction | ⏳ Pending |
| 7 | Streamlit Application | ⏳ Pending |
| 8 | Research Results | ⏳ Pending |
| 9 | IEEE Paper Support | ⏳ Pending |

## Usage

```bash
# Phase 1: Dataset Analysis
python src/dataset_analysis.py
```

## System Requirements

- Windows 11
- NVIDIA RTX 3050 GPU
- Python 3.11+
- TensorFlow/Keras

## Project Structure

```
SkinPrj/
├── src/                 # Source scripts
├── app/                 # Streamlit application
├── models/              # Saved model weights
├── results/             # Metrics, reports, class weights
├── figures/             # Publication-ready charts
├── paper/               # IEEE paper support files
├── notebooks/           # Jupyter notebooks
├── requirements.txt     # Python dependencies
└── README.md            # This file
```

## Team

- 1 Primary Developer
- 2 Members (Literature Review, Documentation, Paper Writing)

## License

This project is developed for academic research purposes.
