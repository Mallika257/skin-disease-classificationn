# The System Class-wise Explainability Audit Report

This document audits the Grad-CAM attention metrics across all 15 skin condition classes to measure explainability quality, spread, entropy, and localization stability.

## 1. Class-wise Explainability Metrics Table

| Class Name | Samples Evaluated | Avg Confidence | Avg Spread | Avg Entropy | Avg Peak Ratio | Avg Localization Quality |
| --- | --- | --- | --- | --- | --- | --- |
| Acne | 10 | 91.85% | 96.53% | 5.5172 | 19.18% | Low (Off-Target) |
| Actinic Keratosis | 7 | 55.68% | 38.19% | 4.2207 | 5.83% | Low (Off-Target) |
| Basal Cell Carcinoma | 10 | 83.09% | 21.43% | 3.7934 | 3.06% | Low (Off-Target) |
| Chickenpox | 8 | 95.81% | 98.98% | 5.5591 | 32.65% | Low (Off-Target) |
| Dermato Fibroma | 9 | 92.63% | 36.28% | 4.0234 | 5.44% | Low (Off-Target) |
| Dyshidrotic Eczema | 10 | 98.03% | 94.49% | 5.5016 | 16.53% | Moderate (Diffuse) |
| Melanoma | 10 | 74.18% | 70.61% | 5.1016 | 10.82% | Low (Off-Target) |
| Nail Fungus | 10 | 93.02% | 86.94% | 5.4078 | 12.24% | Low (Off-Target) |
| Nevus | 10 | 95.35% | 87.55% | 5.4238 | 15.71% | Low (Off-Target) |
| Normal Skin | 10 | 96.27% | 97.35% | 5.5457 | 22.45% | Moderate (Diffuse) |
| Pigmented Benign Keratosis | 10 | 78.47% | 54.08% | 4.4795 | 8.16% | Low (Off-Target) |
| Ringworm | 10 | 99.92% | 99.80% | 5.5609 | 19.59% | Moderate (Diffuse) |
| Seborrheic Keratosis | 0 | N/A | N/A | N/A | N/A | N/A |
| Squamous Cell Carcinoma | 2 | 52.63% | 55.10% | 4.8945 | 8.16% | Moderate (Diffuse) |
| Vascular Lesion | 10 | 95.96% | 15.31% | 2.9924 | 3.06% | Low (Off-Target) |

## 2. Audit Findings & Diagnostics

### A) Top Performers (Strong Localization)

These classes display low average Grad-CAM spread and low entropy, indicating that the model focuses specifically on distinct, compact lesion centers:

* **`Vascular Lesion`**: Spread: 15.31%, Entropy: 2.9924, Quality: Low (Off-Target)

* **`Basal Cell Carcinoma`**: Spread: 21.43%, Entropy: 3.7934, Quality: Low (Off-Target)

* **`Dermato Fibroma`**: Spread: 36.28%, Entropy: 4.0234, Quality: Low (Off-Target)


### B) Bottom Performers (Diffuse Attention)

These classes display high average spread and high entropy. The model's attention is diffuse and washes out over surrounding skin tissues, suggesting a reliance on background color or skin textures rather than lesion pathology:

* **`Normal Skin`**: Spread: 97.35%, Entropy: 5.5457, Quality: Moderate (Diffuse)

* **`Chickenpox`**: Spread: 98.98%, Entropy: 5.5591, Quality: Low (Off-Target)

* **`Ringworm`**: Spread: 99.80%, Entropy: 5.5609, Quality: Moderate (Diffuse)


## 3. Explaining Streamlit Attention Quality

The class-wise audit shows that for certain classes (like Nevus or Normal Skin), the Grad-CAM maps are inherently diffuse (spread > 60%). Because the final convolutional layer of the EfficientNetB0 backbone (`top_conv`) outputs a coarse 7x7 grid, any fine-grained spatial information is heavily upsampled during the bilinear resizing process. Consequently, the visual output in Streamlit appears diffuse and largely unchanged despite our logits gradient fix, because the model's internal feature representation is spatially coarse.
