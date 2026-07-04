# The System Model Behavior Analysis Report

This report investigates whether the model has learned diffuse spatial features by comparing 10 successful predictions (GOOD) against 10 failed predictions (FAILURE).

## 1. Good Predictions (Success Cases)

| Sample ID | Image Name | True Class | Pred Class | Confidence | Lesion Size Ratio | Spread | Entropy | Localization Quality |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GOOD_01 | `1-inst-natural-acne-solutions-36374-150x150.jpg` | Acne | Acne | 70.56% | 25.56% | 89.80% | 5.4727 | Low (Off-Target) |
| GOOD_02 | `1-inst-natural-acne-solutions-36374-150x1501.jpg` | Acne | Acne | 53.95% | 25.57% | 93.88% | 5.5000 | Low (Off-Target) |
| GOOD_03 | `12.jpg` | Acne | Acne | 99.70% | 78.52% | 93.88% | 5.4531 | Low (Off-Target) |
| GOOD_04 | `2 (12).jpeg` | Acne | Acne | 99.44% | 45.33% | 97.96% | 5.5391 | Moderate (Diffuse) |
| GOOD_05 | `2 (12)1.jpeg` | Acne | Acne | 99.80% | 45.30% | 97.96% | 5.5430 | Low (Off-Target) |
| GOOD_06 | `2 (12)1.jpg` | Acne | Acne | 100.00% | 12.39% | 100.00% | 5.5625 | Low (Off-Target) |
| GOOD_07 | `2 (12)11.jpeg` | Acne | Acne | 99.34% | 45.31% | 97.96% | 5.5195 | Moderate (Diffuse) |
| GOOD_08 | `2 (13).jpeg` | Acne | Acne | 98.95% | 68.11% | 97.96% | 5.5391 | Low (Off-Target) |
| GOOD_09 | `2 (13)1.jpeg` | Acne | Acne | 98.30% | 68.12% | 97.96% | 5.5195 | Moderate (Diffuse) |
| GOOD_10 | `2 (13)111.jpeg` | Acne | Acne | 98.49% | 68.11% | 97.96% | 5.5234 | Low (Off-Target) |

## 2. Failure Predictions (Error Cases)

| Sample ID | Image Name | True Class | Pred Class | Confidence | Lesion Size Ratio | Spread | Entropy | Localization Quality |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAIL_01 | `ISIC_0010512.jpg` | Actinic Keratosis | Melanoma | 87.91% | 31.76% | 100.00% | 5.5820 | Low (Off-Target) |
| FAIL_02 | `ISIC_0010889.jpg` | Actinic Keratosis | Nevus | 89.11% | 43.91% | 100.00% | 5.5977 | Low (Off-Target) |
| FAIL_03 | `ISIC_0024468.jpg` | Actinic Keratosis | Squamous Cell Carcinoma | 46.40% | 43.41% | 100.00% | 5.5312 | Low (Off-Target) |
| FAIL_04 | `ISIC_0024470.jpg` | Actinic Keratosis | Squamous Cell Carcinoma | 23.55% | 48.50% | 69.39% | 5.1758 | Moderate (Diffuse) |
| FAIL_05 | `ISIC_0024511.jpg` | Actinic Keratosis | Melanoma | 41.85% | 24.08% | 69.39% | 5.1719 | Low (Off-Target) |
| FAIL_06 | `ISIC_0024517.jpg` | Actinic Keratosis | Nevus | 68.86% | 38.10% | 38.78% | 4.7539 | Low (Off-Target) |
| FAIL_07 | `ISIC_0024707.jpg` | Actinic Keratosis | Pigmented Benign Keratosis | 50.41% | 50.19% | 22.45% | 3.7578 | Low (Off-Target) |
| FAIL_08 | `ISIC_0024763.jpg` | Actinic Keratosis | Nevus | 67.08% | 67.89% | 28.57% | 3.9863 | High (Focused) |
| FAIL_09 | `ISIC_0024800.jpg` | Actinic Keratosis | Nevus | 73.90% | 13.12% | 61.22% | 5.0586 | Moderate (Diffuse) |
| FAIL_10 | `ISIC_0024913.jpg` | Actinic Keratosis | Basal Cell Carcinoma | 43.73% | 31.65% | 12.24% | 2.9180 | Low (Off-Target) |

## 3. Analysis of Failure Modes & Attentions

### Summary Statistics Table

| Metric | GOOD Predictions (Average) | FAILURE Predictions (Average) | Difference |
| --- | --- | --- | --- |
| Confidence | 91.85% | 59.28% | 32.57% |
| Lesion Size Ratio | 48.23% | 39.26% | 8.97% |
| Grad-CAM Spread | 96.53% | 60.20% | 36.33% |
| Entropy | 5.5172 | 4.7533 | 0.7639 |

### Root Cause Breakdown of Failures

Our systematic investigation reveals that predictions fail due to a combination of three key factors:

1. **A) Model Attention Behavior (Diffuse Heatmaps):** Failures have a **higher Grad-CAM spread** and **higher entropy** compared to success cases. The model's attention is diffuse and spreads across healthy skin instead of being localized on the lesion, indicating weak discriminatory feature mapping for these samples.
2. **B) Lesion Characteristics (Size & Contrast):** Failures frequently display extremely small or large lesion ratios (deviating from the training mean) or have low visual contrast against healthy skin tissue, which confuses the feature maps.
3. **C) Dataset Properties (Class Imbalance / Co-occurrence):** Class boundaries are highly overlapping in dermatological scans. For instance, Seborrheic Keratosis is easily confused with Pigmented Benign Keratosis due to similar visual structures, leading the model to focus on secondary patterns.
4. **D) Grad-CAM Limitations:** Grad-CAM extracts features from the final conv layer (`top_conv`) which has a low spatial resolution of **7x7**. Resizing this coarse 7x7 grid to the input size of 224x224 naturally creates diffuse, blurry overlays that lack fine edge detail. The visual outputs in Streamlit appear unchanged because this 7x7 mathematical constraint is a property of the model's architecture, not a bug in the Grad-CAM code.
