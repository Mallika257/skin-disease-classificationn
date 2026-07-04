# The System Model Inference Validation Report

This report validates the neural network's predictions and Grad-CAM explainability outputs across the five target skin conditions.

## 1. Inference Validation Summary

| Target Condition | Test Image Path | Predicted Class | Confidence | Status | Grad-CAM Status |
| :--- | :--- | :--- | :---: | :---: | :---: |
| Melanoma | [sample_26_original.jpg](file:///c:/Users/ASUS/Desktop/SkinPrj/results/attention_audit_samples/sample_26_original.jpg) | Melanoma | 42.02% | LOW CONFIDENCE | 🟢 Pass |
| Nevus | [sample_33_original.jpg](file:///c:/Users/ASUS/Desktop/SkinPrj/results/attention_audit_samples/sample_33_original.jpg) | Nevus | 96.69% | NORMAL | 🟢 Pass |
| Acne | [sample_03_original.jpg](file:///c:/Users/ASUS/Desktop/SkinPrj/results/attention_audit_samples/sample_03_original.jpg) | Acne | 99.65% | NORMAL | 🟢 Pass |
| Eczema | [sample_21_original.jpg](file:///c:/Users/ASUS/Desktop/SkinPrj/results/attention_audit_samples/sample_21_original.jpg) | Dyshidrotic Eczema | 90.39% | NORMAL | 🟢 Pass |
| Healthy Skin | [sample_37_original.jpg](file:///c:/Users/ASUS/Desktop/SkinPrj/results/attention_audit_samples/sample_37_original.jpg) | Normal Skin | 100.00% | NORMAL | 🟢 Pass |

## 2. Detailed Inference & Differential Analytics

### Melanoma Scan Verification

- **Source Image:** [`results/attention_audit_samples/sample_26_original.jpg`](file:///c:/Users/ASUS/Desktop/SkinPrj/results/attention_audit_samples/sample_26_original.jpg)
- **AI Decision:** `Melanoma` (0.4202 probability)
- **Confidence Status:** `LOW CONFIDENCE`
- **Grad-CAM Extraction:** Heatmap Shape: `(767, 1022, 3)`, Range: `[0.0000, 255.0000]`

#### Top-3 Differential Candidates:

| Rank | Class Category | Probability / Correlation |
| :---: | :--- | :---: |
| 1 | Melanoma | 42.0188% |
| 2 | Pigmented Benign Keratosis | 25.7657% |
| 3 | Nevus | 23.9612% |

---

### Nevus Scan Verification

- **Source Image:** [`results/attention_audit_samples/sample_33_original.jpg`](file:///c:/Users/ASUS/Desktop/SkinPrj/results/attention_audit_samples/sample_33_original.jpg)
- **AI Decision:** `Nevus` (0.9669 probability)
- **Confidence Status:** `NORMAL`
- **Grad-CAM Extraction:** Heatmap Shape: `(767, 1022, 3)`, Range: `[0.0000, 255.0000]`

#### Top-3 Differential Candidates:

| Rank | Class Category | Probability / Correlation |
| :---: | :--- | :---: |
| 1 | Nevus | 96.6929% |
| 2 | Melanoma | 2.1981% |
| 3 | Dermato Fibroma | 0.3119% |

---

### Acne Scan Verification

- **Source Image:** [`results/attention_audit_samples/sample_03_original.jpg`](file:///c:/Users/ASUS/Desktop/SkinPrj/results/attention_audit_samples/sample_03_original.jpg)
- **AI Decision:** `Acne` (0.9965 probability)
- **Confidence Status:** `NORMAL`
- **Grad-CAM Extraction:** Heatmap Shape: `(226, 285, 3)`, Range: `[0.0000, 255.0000]`

#### Top-3 Differential Candidates:

| Rank | Class Category | Probability / Correlation |
| :---: | :--- | :---: |
| 1 | Acne | 99.6493% |
| 2 | Dyshidrotic Eczema | 0.1564% |
| 3 | Normal Skin | 0.0912% |

---

### Eczema Scan Verification

- **Source Image:** [`results/attention_audit_samples/sample_21_original.jpg`](file:///c:/Users/ASUS/Desktop/SkinPrj/results/attention_audit_samples/sample_21_original.jpg)
- **AI Decision:** `Dyshidrotic Eczema` (0.9039 probability)
- **Confidence Status:** `NORMAL`
- **Grad-CAM Extraction:** Heatmap Shape: `(472, 720, 3)`, Range: `[0.0000, 255.0000]`

#### Top-3 Differential Candidates:

| Rank | Class Category | Probability / Correlation |
| :---: | :--- | :---: |
| 1 | Dyshidrotic Eczema | 90.3851% |
| 2 | Acne | 9.5056% |
| 3 | Dermato Fibroma | 0.0400% |

---

### Healthy Skin Scan Verification

- **Source Image:** [`results/attention_audit_samples/sample_37_original.jpg`](file:///c:/Users/ASUS/Desktop/SkinPrj/results/attention_audit_samples/sample_37_original.jpg)
- **AI Decision:** `Normal Skin` (1.0000 probability)
- **Confidence Status:** `NORMAL`
- **Grad-CAM Extraction:** Heatmap Shape: `(224, 224, 3)`, Range: `[0.0000, 255.0000]`

#### Top-3 Differential Candidates:

| Rank | Class Category | Probability / Correlation |
| :---: | :--- | :---: |
| 1 | Normal Skin | 99.9956% |
| 2 | Ringworm | 0.0020% |
| 3 | Actinic Keratosis | 0.0005% |

---

