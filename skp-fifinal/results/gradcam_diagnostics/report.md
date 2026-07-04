# The System Grad-CAM Diagnostic Report

Generated on: 2026-06-16T16:34:03
Model used: `models/skin15_best.keras` (15 classes)
Target Grad-CAM Convolution Layer: `top_conv`

## Diagnostic Samples Summary

| Sample ID | Image Name | Predicted Class | Confidence | Status | Heatmap Shape | Min / Max |
| --- | --- | --- | --- | --- | --- | --- |
| sample_01 | ISIC_0025767.jpg | Pigmented Benign Keratosis | 95.58% | NORMAL | (7, 7) | 0.0000 / 1.0000 |
| sample_02 | ISIC_0032417.jpg | Pigmented Benign Keratosis | 99.48% | NORMAL | (7, 7) | 0.2122 / 1.0000 |
| sample_03 | ISIC_0025915.jpg | Nevus | 75.00% | NORMAL | (7, 7) | 0.0000 / 1.0000 |
| sample_04 | ISIC_0031029.jpg | Nevus | 86.57% | NORMAL | (7, 7) | 0.0000 / 1.0000 |
| sample_05 | ISIC_0030661.jpg | Nevus | 42.31% | **LOW CONFIDENCE** | (7, 7) | 0.0000 / 1.0000 |
| sample_06 | ISIC_0027053.jpg | Pigmented Benign Keratosis | 39.66% | **LOW CONFIDENCE** | (7, 7) | 0.1515 / 1.0000 |
| sample_07 | ISIC_0028560.jpg | Nevus | 47.85% | **LOW CONFIDENCE** | (7, 7) | 0.0000 / 1.0000 |
| sample_08 | ISIC_0031650.jpg | Melanoma | 45.76% | **LOW CONFIDENCE** | (7, 7) | 0.0000 / 1.0000 |
| sample_09 | ISIC_0029301.jpg | Pigmented Benign Keratosis | 83.05% | NORMAL | (7, 7) | 0.0000 / 1.0000 |
| sample_10 | ISIC_0026637.jpg | Pigmented Benign Keratosis | 54.88% | **LOW CONFIDENCE** | (7, 7) | 0.0000 / 1.0000 |
| sample_11 | ISIC_0025286.jpg | Nevus | 99.25% | NORMAL | (7, 7) | 0.0000 / 1.0000 |
| sample_12 | ISIC_0030768.jpg | Pigmented Benign Keratosis | 94.18% | NORMAL | (7, 7) | 0.0000 / 1.0000 |
| sample_13 | ISIC_0029837.jpg | Nevus | 75.57% | NORMAL | (7, 7) | 0.2749 / 1.0000 |
| sample_14 | ISIC_0031624.jpg | Pigmented Benign Keratosis | 98.59% | NORMAL | (7, 7) | 0.0440 / 1.0000 |
| sample_15 | ISIC_0025510.jpg | Pigmented Benign Keratosis | 89.07% | NORMAL | (7, 7) | 0.0000 / 1.0000 |
| sample_16 | ISIC_0027023.jpg | Pigmented Benign Keratosis | 55.90% | **LOW CONFIDENCE** | (7, 7) | 0.0000 / 1.0000 |
| sample_17 | ISIC_0025388.jpg | Pigmented Benign Keratosis | 97.63% | NORMAL | (7, 7) | 0.0000 / 1.0000 |
| sample_18 | ISIC_0028080.jpg | Pigmented Benign Keratosis | 69.43% | NORMAL | (7, 7) | 0.0000 / 1.0000 |
| sample_19 | ISIC_0027957.jpg | Pigmented Benign Keratosis | 47.71% | **LOW CONFIDENCE** | (7, 7) | 0.0000 / 1.0000 |
| sample_20 | ISIC_0031212.jpg | Pigmented Benign Keratosis | 76.58% | NORMAL | (7, 7) | 0.0000 / 1.0000 |


## Detailed Sample Differential Analysis

### sample_01: ISIC_0025767.jpg

- **Confidence Rating:** 🟢 NORMAL (95.58%)
- **Predicted Class:** `Pigmented Benign Keratosis`
- **Top-3 Differential Predictions:**
  1. Pigmented Benign Keratosis (95.58%)
  2. Nevus (4.09%)
  3. Melanoma (0.16%)
- **Heatmap Shape:** (7, 7)
- **Heatmap Range:** [0.0000, 1.0000]

**Visual Assets:**
- [Original Image](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_01 /original.jpg)
- [Raw Heatmap](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_01 /raw_heatmap.png)
- [Colored Heatmap](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_01 /colored_heatmap.png)
- [Overlay Image](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_01 /overlay.jpg)

---

### sample_02: ISIC_0032417.jpg

- **Confidence Rating:** 🟢 NORMAL (99.48%)
- **Predicted Class:** `Pigmented Benign Keratosis`
- **Top-3 Differential Predictions:**
  1. Pigmented Benign Keratosis (99.48%)
  2. Nevus (0.39%)
  3. Melanoma (0.07%)
- **Heatmap Shape:** (7, 7)
- **Heatmap Range:** [0.2122, 1.0000]

**Visual Assets:**
- [Original Image](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_02 /original.jpg)
- [Raw Heatmap](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_02 /raw_heatmap.png)
- [Colored Heatmap](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_02 /colored_heatmap.png)
- [Overlay Image](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_02 /overlay.jpg)

---

### sample_03: ISIC_0025915.jpg

- **Confidence Rating:** 🟢 NORMAL (75.00%)
- **Predicted Class:** `Nevus`
- **Top-3 Differential Predictions:**
  1. Nevus (75.00%)
  2. Pigmented Benign Keratosis (15.51%)
  3. Melanoma (9.01%)
- **Heatmap Shape:** (7, 7)
- **Heatmap Range:** [0.0000, 1.0000]

**Visual Assets:**
- [Original Image](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_03 /original.jpg)
- [Raw Heatmap](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_03 /raw_heatmap.png)
- [Colored Heatmap](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_03 /colored_heatmap.png)
- [Overlay Image](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_03 /overlay.jpg)

---

### sample_04: ISIC_0031029.jpg

- **Confidence Rating:** 🟢 NORMAL (86.57%)
- **Predicted Class:** `Nevus`
- **Top-3 Differential Predictions:**
  1. Nevus (86.57%)
  2. Pigmented Benign Keratosis (7.08%)
  3. Melanoma (5.50%)
- **Heatmap Shape:** (7, 7)
- **Heatmap Range:** [0.0000, 1.0000]

**Visual Assets:**
- [Original Image](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_04 /original.jpg)
- [Raw Heatmap](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_04 /raw_heatmap.png)
- [Colored Heatmap](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_04 /colored_heatmap.png)
- [Overlay Image](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_04 /overlay.jpg)

---

### sample_05: ISIC_0030661.jpg

- **Confidence Rating:** ⚠️ **[LOW CONFIDENCE]** (42.31%)
- **Predicted Class:** `Nevus`
- **Top-3 Differential Predictions:**
  1. Nevus (42.31%)
  2. Melanoma (28.07%)
  3. Pigmented Benign Keratosis (22.49%)
- **Heatmap Shape:** (7, 7)
- **Heatmap Range:** [0.0000, 1.0000]

**Visual Assets:**
- [Original Image](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_05 /original.jpg)
- [Raw Heatmap](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_05 /raw_heatmap.png)
- [Colored Heatmap](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_05 /colored_heatmap.png)
- [Overlay Image](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_05 /overlay.jpg)

---

### sample_06: ISIC_0027053.jpg

- **Confidence Rating:** ⚠️ **[LOW CONFIDENCE]** (39.66%)
- **Predicted Class:** `Pigmented Benign Keratosis`
- **Top-3 Differential Predictions:**
  1. Pigmented Benign Keratosis (39.66%)
  2. Melanoma (37.55%)
  3. Nevus (22.62%)
- **Heatmap Shape:** (7, 7)
- **Heatmap Range:** [0.1515, 1.0000]

**Visual Assets:**
- [Original Image](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_06 /original.jpg)
- [Raw Heatmap](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_06 /raw_heatmap.png)
- [Colored Heatmap](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_06 /colored_heatmap.png)
- [Overlay Image](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_06 /overlay.jpg)

---

### sample_07: ISIC_0028560.jpg

- **Confidence Rating:** ⚠️ **[LOW CONFIDENCE]** (47.85%)
- **Predicted Class:** `Nevus`
- **Top-3 Differential Predictions:**
  1. Nevus (47.85%)
  2. Pigmented Benign Keratosis (24.66%)
  3. Melanoma (18.92%)
- **Heatmap Shape:** (7, 7)
- **Heatmap Range:** [0.0000, 1.0000]

**Visual Assets:**
- [Original Image](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_07 /original.jpg)
- [Raw Heatmap](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_07 /raw_heatmap.png)
- [Colored Heatmap](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_07 /colored_heatmap.png)
- [Overlay Image](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_07 /overlay.jpg)

---

### sample_08: ISIC_0031650.jpg

- **Confidence Rating:** ⚠️ **[LOW CONFIDENCE]** (45.76%)
- **Predicted Class:** `Melanoma`
- **Top-3 Differential Predictions:**
  1. Melanoma (45.76%)
  2. Nevus (24.68%)
  3. Pigmented Benign Keratosis (17.92%)
- **Heatmap Shape:** (7, 7)
- **Heatmap Range:** [0.0000, 1.0000]

**Visual Assets:**
- [Original Image](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_08 /original.jpg)
- [Raw Heatmap](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_08 /raw_heatmap.png)
- [Colored Heatmap](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_08 /colored_heatmap.png)
- [Overlay Image](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_08 /overlay.jpg)

---

### sample_09: ISIC_0029301.jpg

- **Confidence Rating:** 🟢 NORMAL (83.05%)
- **Predicted Class:** `Pigmented Benign Keratosis`
- **Top-3 Differential Predictions:**
  1. Pigmented Benign Keratosis (83.05%)
  2. Nevus (14.35%)
  3. Melanoma (2.19%)
- **Heatmap Shape:** (7, 7)
- **Heatmap Range:** [0.0000, 1.0000]

**Visual Assets:**
- [Original Image](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_09 /original.jpg)
- [Raw Heatmap](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_09 /raw_heatmap.png)
- [Colored Heatmap](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_09 /colored_heatmap.png)
- [Overlay Image](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_09 /overlay.jpg)

---

### sample_10: ISIC_0026637.jpg

- **Confidence Rating:** ⚠️ **[LOW CONFIDENCE]** (54.88%)
- **Predicted Class:** `Pigmented Benign Keratosis`
- **Top-3 Differential Predictions:**
  1. Pigmented Benign Keratosis (54.88%)
  2. Nevus (37.04%)
  3. Melanoma (7.76%)
- **Heatmap Shape:** (7, 7)
- **Heatmap Range:** [0.0000, 1.0000]

**Visual Assets:**
- [Original Image](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_10 /original.jpg)
- [Raw Heatmap](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_10 /raw_heatmap.png)
- [Colored Heatmap](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_10 /colored_heatmap.png)
- [Overlay Image](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_10 /overlay.jpg)

---

### sample_11: ISIC_0025286.jpg

- **Confidence Rating:** 🟢 NORMAL (99.25%)
- **Predicted Class:** `Nevus`
- **Top-3 Differential Predictions:**
  1. Nevus (99.25%)
  2. Melanoma (0.48%)
  3. Pigmented Benign Keratosis (0.14%)
- **Heatmap Shape:** (7, 7)
- **Heatmap Range:** [0.0000, 1.0000]

**Visual Assets:**
- [Original Image](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_11 /original.jpg)
- [Raw Heatmap](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_11 /raw_heatmap.png)
- [Colored Heatmap](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_11 /colored_heatmap.png)
- [Overlay Image](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_11 /overlay.jpg)

---

### sample_12: ISIC_0030768.jpg

- **Confidence Rating:** 🟢 NORMAL (94.18%)
- **Predicted Class:** `Pigmented Benign Keratosis`
- **Top-3 Differential Predictions:**
  1. Pigmented Benign Keratosis (94.18%)
  2. Nevus (4.44%)
  3. Melanoma (1.12%)
- **Heatmap Shape:** (7, 7)
- **Heatmap Range:** [0.0000, 1.0000]

**Visual Assets:**
- [Original Image](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_12 /original.jpg)
- [Raw Heatmap](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_12 /raw_heatmap.png)
- [Colored Heatmap](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_12 /colored_heatmap.png)
- [Overlay Image](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_12 /overlay.jpg)

---

### sample_13: ISIC_0029837.jpg

- **Confidence Rating:** 🟢 NORMAL (75.57%)
- **Predicted Class:** `Nevus`
- **Top-3 Differential Predictions:**
  1. Nevus (75.57%)
  2. Pigmented Benign Keratosis (23.78%)
  3. Melanoma (0.54%)
- **Heatmap Shape:** (7, 7)
- **Heatmap Range:** [0.2749, 1.0000]

**Visual Assets:**
- [Original Image](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_13 /original.jpg)
- [Raw Heatmap](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_13 /raw_heatmap.png)
- [Colored Heatmap](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_13 /colored_heatmap.png)
- [Overlay Image](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_13 /overlay.jpg)

---

### sample_14: ISIC_0031624.jpg

- **Confidence Rating:** 🟢 NORMAL (98.59%)
- **Predicted Class:** `Pigmented Benign Keratosis`
- **Top-3 Differential Predictions:**
  1. Pigmented Benign Keratosis (98.59%)
  2. Nevus (1.21%)
  3. Melanoma (0.09%)
- **Heatmap Shape:** (7, 7)
- **Heatmap Range:** [0.0440, 1.0000]

**Visual Assets:**
- [Original Image](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_14 /original.jpg)
- [Raw Heatmap](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_14 /raw_heatmap.png)
- [Colored Heatmap](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_14 /colored_heatmap.png)
- [Overlay Image](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_14 /overlay.jpg)

---

### sample_15: ISIC_0025510.jpg

- **Confidence Rating:** 🟢 NORMAL (89.07%)
- **Predicted Class:** `Pigmented Benign Keratosis`
- **Top-3 Differential Predictions:**
  1. Pigmented Benign Keratosis (89.07%)
  2. Nevus (10.43%)
  3. Melanoma (0.40%)
- **Heatmap Shape:** (7, 7)
- **Heatmap Range:** [0.0000, 1.0000]

**Visual Assets:**
- [Original Image](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_15 /original.jpg)
- [Raw Heatmap](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_15 /raw_heatmap.png)
- [Colored Heatmap](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_15 /colored_heatmap.png)
- [Overlay Image](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_15 /overlay.jpg)

---

### sample_16: ISIC_0027023.jpg

- **Confidence Rating:** ⚠️ **[LOW CONFIDENCE]** (55.90%)
- **Predicted Class:** `Pigmented Benign Keratosis`
- **Top-3 Differential Predictions:**
  1. Pigmented Benign Keratosis (55.90%)
  2. Melanoma (25.07%)
  3. Nevus (10.47%)
- **Heatmap Shape:** (7, 7)
- **Heatmap Range:** [0.0000, 1.0000]

**Visual Assets:**
- [Original Image](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_16 /original.jpg)
- [Raw Heatmap](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_16 /raw_heatmap.png)
- [Colored Heatmap](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_16 /colored_heatmap.png)
- [Overlay Image](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_16 /overlay.jpg)

---

### sample_17: ISIC_0025388.jpg

- **Confidence Rating:** 🟢 NORMAL (97.63%)
- **Predicted Class:** `Pigmented Benign Keratosis`
- **Top-3 Differential Predictions:**
  1. Pigmented Benign Keratosis (97.63%)
  2. Nevus (1.83%)
  3. Actinic Keratosis (0.37%)
- **Heatmap Shape:** (7, 7)
- **Heatmap Range:** [0.0000, 1.0000]

**Visual Assets:**
- [Original Image](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_17 /original.jpg)
- [Raw Heatmap](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_17 /raw_heatmap.png)
- [Colored Heatmap](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_17 /colored_heatmap.png)
- [Overlay Image](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_17 /overlay.jpg)

---

### sample_18: ISIC_0028080.jpg

- **Confidence Rating:** 🟢 NORMAL (69.43%)
- **Predicted Class:** `Pigmented Benign Keratosis`
- **Top-3 Differential Predictions:**
  1. Pigmented Benign Keratosis (69.43%)
  2. Nevus (29.40%)
  3. Melanoma (0.53%)
- **Heatmap Shape:** (7, 7)
- **Heatmap Range:** [0.0000, 1.0000]

**Visual Assets:**
- [Original Image](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_18 /original.jpg)
- [Raw Heatmap](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_18 /raw_heatmap.png)
- [Colored Heatmap](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_18 /colored_heatmap.png)
- [Overlay Image](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_18 /overlay.jpg)

---

### sample_19: ISIC_0027957.jpg

- **Confidence Rating:** ⚠️ **[LOW CONFIDENCE]** (47.71%)
- **Predicted Class:** `Pigmented Benign Keratosis`
- **Top-3 Differential Predictions:**
  1. Pigmented Benign Keratosis (47.71%)
  2. Melanoma (37.15%)
  3. Nevus (14.46%)
- **Heatmap Shape:** (7, 7)
- **Heatmap Range:** [0.0000, 1.0000]

**Visual Assets:**
- [Original Image](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_19 /original.jpg)
- [Raw Heatmap](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_19 /raw_heatmap.png)
- [Colored Heatmap](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_19 /colored_heatmap.png)
- [Overlay Image](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_19 /overlay.jpg)

---

### sample_20: ISIC_0031212.jpg

- **Confidence Rating:** 🟢 NORMAL (76.58%)
- **Predicted Class:** `Pigmented Benign Keratosis`
- **Top-3 Differential Predictions:**
  1. Pigmented Benign Keratosis (76.58%)
  2. Nevus (15.11%)
  3. Melanoma (7.94%)
- **Heatmap Shape:** (7, 7)
- **Heatmap Range:** [0.0000, 1.0000]

**Visual Assets:**
- [Original Image](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_20 /original.jpg)
- [Raw Heatmap](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_20 /raw_heatmap.png)
- [Colored Heatmap](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_20 /colored_heatmap.png)
- [Overlay Image](file:///C:\Users\ASUS\Desktop\SkinPrj\results\gradcam_diagnostics\sample_20 /overlay.jpg)

---

