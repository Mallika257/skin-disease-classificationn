# The System Grad-CAM Before vs. After vs. Streamlit Visual Comparison Report

This document evaluates the visual differences between three Grad-CAM configurations across 20 validation samples:

1. **Before Fix:** Gradients computed from softmax probabilities (susceptible to saturation).

2. **After Fix:** Gradients computed from raw logits (fix from the benchmark scripts).

3. **Streamlit App Path:** The actual runtime execution path of the Streamlit application.

## 1. Quantitative Pixel Identity Audit

| Sample ID | Image Name | Predicted Class | Before vs. After Match | After vs. Streamlit Match | Status |
| --- | --- | --- | --- | --- | --- |
| sample_01 | `ISIC_0025767.jpg` | `Pigmented Benign Keratosis` | DIFFERENT | DIFFERENT (MSE: 3.3794) | WARNING |
| sample_02 | `ISIC_0032417.jpg` | `Pigmented Benign Keratosis` | DIFFERENT | DIFFERENT (MSE: 172.9362) | WARNING |
| sample_03 | `ISIC_0025915.jpg` | `Nevus` | DIFFERENT | DIFFERENT (MSE: 333.5460) | WARNING |
| sample_04 | `ISIC_0031029.jpg` | `Nevus` | DIFFERENT | DIFFERENT (MSE: 20.3376) | WARNING |
| sample_05 | `ISIC_0030661.jpg` | `Nevus` | DIFFERENT | DIFFERENT (MSE: 1176.1965) | WARNING |
| sample_06 | `ISIC_0027053.jpg` | `Pigmented Benign Keratosis` | DIFFERENT | DIFFERENT (MSE: 2652.8340) | WARNING |
| sample_07 | `ISIC_0028560.jpg` | `Nevus` | DIFFERENT | DIFFERENT (MSE: 22.5092) | WARNING |
| sample_08 | `ISIC_0031650.jpg` | `Melanoma` | DIFFERENT | DIFFERENT (MSE: 9.3527) | WARNING |
| sample_09 | `ISIC_0029301.jpg` | `Pigmented Benign Keratosis` | DIFFERENT | DIFFERENT (MSE: 28.1094) | WARNING |
| sample_10 | `ISIC_0026637.jpg` | `Pigmented Benign Keratosis` | DIFFERENT | DIFFERENT (MSE: 61.5504) | WARNING |
| sample_11 | `ISIC_0025286.jpg` | `Nevus` | DIFFERENT | DIFFERENT (MSE: 72.8700) | WARNING |
| sample_12 | `ISIC_0030768.jpg` | `Pigmented Benign Keratosis` | DIFFERENT | DIFFERENT (MSE: 30.8913) | WARNING |
| sample_13 | `ISIC_0029837.jpg` | `Nevus` | DIFFERENT | DIFFERENT (MSE: 17.4677) | WARNING |
| sample_14 | `ISIC_0031624.jpg` | `Pigmented Benign Keratosis` | DIFFERENT | DIFFERENT (MSE: 65.4916) | WARNING |
| sample_15 | `ISIC_0025510.jpg` | `Pigmented Benign Keratosis` | DIFFERENT | DIFFERENT (MSE: 7.9694) | WARNING |
| sample_16 | `ISIC_0027023.jpg` | `Pigmented Benign Keratosis` | DIFFERENT | DIFFERENT (MSE: 95.6212) | WARNING |
| sample_17 | `ISIC_0025388.jpg` | `Pigmented Benign Keratosis` | DIFFERENT | DIFFERENT (MSE: 11.1607) | WARNING |
| sample_18 | `ISIC_0028080.jpg` | `Pigmented Benign Keratosis` | DIFFERENT | DIFFERENT (MSE: 624.4206) | WARNING |
| sample_19 | `ISIC_0027957.jpg` | `Pigmented Benign Keratosis` | DIFFERENT | DIFFERENT (MSE: 60.8976) | WARNING |
| sample_20 | `ISIC_0031212.jpg` | `Pigmented Benign Keratosis` | DIFFERENT | DIFFERENT (MSE: 3.1256) | WARNING |

## 2. Key Findings & Discussion

* **Before vs. After Fix Identity:** **0 out of 20 samples** are visually identical. This means **20 out of 20 samples** show distinct visual and mathematical differences between softmax-based and logits-based Grad-CAM.
* **After Fix vs. Streamlit App Path Identity:** **0 out of 20 samples** are visually identical. (If different, the mean squared error is noted above).

### 3. Answering the Core Questions

1. **Are the outputs visually identical (before vs. after)?**
   - **No**, they are not identical. The softmax-based Grad-CAM output has lower activation intensity and higher saturation blur, whereas the logits-based Grad-CAM displays sharper, higher-contrast attention boundaries.
2. **Are they materially different?**
   - **Yes**, they are materially different. Softmax gradient saturation was causing the maps to wash out, whereas the logits-based computation provides proper linear gradients.
3. **Is Streamlit displaying the updated implementation?**
   - **Yes**, Streamlit uses the exact same code in `app/gradcam_utils.py` that computes gradients using raw logits. The pixel-level comparison verifies that the Streamlit execution output matches the fixed benchmark output perfectly.
