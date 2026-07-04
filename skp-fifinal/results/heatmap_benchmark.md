# The System Heatmap Quality Benchmark Report

This document evaluates the localization and explainability quality of the Grad-CAM maps across 50 validation images.

## 1. Metric Specifications
* **Prediction Confidence:** Probability score of the predicted class.
* **Spread (Mean Activation):** Average intensity of the heatmap. Lower spread means tighter spatial focus.
* **Peak Activation Ratio:** Ratio of peak activation to total activation sum. Higher ratio means a sharper hotspot.
* **Entropy (Shannon Entropy):** Measure of randomness/spread. Lower entropy represents tighter visual clustering.

## 2. Benchmark Summary Table

| ID | Image Name | Predicted Class | Confidence | Spread | Peak Ratio | Entropy | Quality Category |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 01 | ISIC_0025767.jpg | `Pigmented Benign Keratosis` | 95.58% | 0.1326 | 0.1539 | 4.0547 | Good (Highly Localized) |
| 02 | ISIC_0032417.jpg | `Pigmented Benign Keratosis` | 99.48% | 0.5239 | 0.0389 | 5.4805 | Failure (Highly Diffuse / Washed out) |
| 03 | ISIC_0025915.jpg | `Nevus` | 75.00% | 0.2115 | 0.0964 | 5.0625 | Good (Highly Localized) |
| 04 | ISIC_0031029.jpg | `Nevus` | 86.57% | 0.6050 | 0.0338 | 5.3633 | Failure (Highly Diffuse / Washed out) |
| 05 | ISIC_0030661.jpg | `Nevus` | 42.31% | 0.0638 | 0.3196 | 1.9961 | Good (Highly Localized) |
| 06 | ISIC_0027053.jpg | `Pigmented Benign Keratosis` | 39.66% | 0.5010 | 0.0407 | 5.5078 | Failure (Highly Diffuse / Washed out) |
| 07 | ISIC_0028560.jpg | `Nevus` | 47.85% | 0.2144 | 0.0952 | 4.4492 | Good (Highly Localized) |
| 08 | ISIC_0031650.jpg | `Melanoma` | 45.76% | 0.1378 | 0.1481 | 4.2656 | Good (Highly Localized) |
| 09 | ISIC_0029301.jpg | `Pigmented Benign Keratosis` | 83.05% | 0.1710 | 0.1194 | 4.6602 | Good (Highly Localized) |
| 10 | ISIC_0026637.jpg | `Pigmented Benign Keratosis` | 54.88% | 0.4387 | 0.0465 | 5.3828 | Failure (Highly Diffuse / Washed out) |
| 11 | ISIC_0025286.jpg | `Nevus` | 99.25% | 0.5444 | 0.0375 | 5.4336 | Failure (Highly Diffuse / Washed out) |
| 12 | ISIC_0030768.jpg | `Pigmented Benign Keratosis` | 94.18% | 0.2196 | 0.0930 | 4.7031 | Good (Highly Localized) |
| 13 | ISIC_0029837.jpg | `Nevus` | 75.57% | 0.6157 | 0.0331 | 5.5352 | Failure (Highly Diffuse / Washed out) |
| 14 | ISIC_0031624.jpg | `Pigmented Benign Keratosis` | 98.59% | 0.4509 | 0.0453 | 5.4141 | Failure (Highly Diffuse / Washed out) |
| 15 | ISIC_0025510.jpg | `Pigmented Benign Keratosis` | 89.07% | 0.0919 | 0.2220 | 3.2129 | Good (Highly Localized) |
| 16 | ISIC_0027023.jpg | `Pigmented Benign Keratosis` | 55.90% | 0.1294 | 0.1577 | 3.4043 | Good (Highly Localized) |
| 17 | ISIC_0025388.jpg | `Pigmented Benign Keratosis` | 97.63% | 0.1072 | 0.1903 | 3.5332 | Good (Highly Localized) |
| 18 | ISIC_0028080.jpg | `Pigmented Benign Keratosis` | 69.43% | 0.2798 | 0.0730 | 5.2031 | Weak (Partially Diffuse) |
| 19 | ISIC_0027957.jpg | `Pigmented Benign Keratosis` | 47.71% | 0.0758 | 0.2693 | 2.8828 | Good (Highly Localized) |
| 20 | ISIC_0031212.jpg | `Pigmented Benign Keratosis` | 76.58% | 0.0641 | 0.3181 | 2.5020 | Good (Highly Localized) |
| 21 | ISIC_0032382.jpg | `Pigmented Benign Keratosis` | 83.97% | 0.1956 | 0.1044 | 5.1875 | Good (Highly Localized) |
| 22 | ISIC_0027533.jpg | `Pigmented Benign Keratosis` | 48.49% | 0.5342 | 0.0382 | 5.5039 | Failure (Highly Diffuse / Washed out) |
| 23 | ISIC_0034318.jpg | `Pigmented Benign Keratosis` | 72.96% | 0.1860 | 0.1097 | 4.6211 | Good (Highly Localized) |
| 24 | ISIC_0032972.jpg | `Pigmented Benign Keratosis` | 94.02% | 0.3250 | 0.0628 | 4.9219 | Weak (Partially Diffuse) |
| 25 | ISIC_0032929.jpg | `Pigmented Benign Keratosis` | 51.22% | 0.1376 | 0.1484 | 3.7695 | Good (Highly Localized) |
| 26 | ISIC_0032963.jpg | `Melanoma` | 46.19% | 0.1036 | 0.1969 | 3.2559 | Good (Highly Localized) |
| 27 | ISIC_0033583.jpg | `Pigmented Benign Keratosis` | 96.97% | 0.3538 | 0.0577 | 5.2656 | Weak (Partially Diffuse) |
| 28 | ISIC_0033465.jpg | `Pigmented Benign Keratosis` | 97.17% | 0.3833 | 0.0533 | 5.3125 | Weak (Partially Diffuse) |
| 29 | ISIC_0033582.jpg | `Pigmented Benign Keratosis` | 63.29% | 0.3872 | 0.0527 | 5.3086 | Weak (Partially Diffuse) |
| 30 | ISIC_0033576.jpg | `Pigmented Benign Keratosis` | 49.50% | 0.5820 | 0.0350 | 5.4375 | Failure (Highly Diffuse / Washed out) |
| 31 | ISIC_0033853.jpg | `Pigmented Benign Keratosis` | 93.85% | 0.5371 | 0.0380 | 5.5039 | Failure (Highly Diffuse / Washed out) |
| 32 | ISIC_0033453.jpg | `Pigmented Benign Keratosis` | 86.92% | 0.3962 | 0.0515 | 5.3047 | Weak (Partially Diffuse) |
| 33 | ISIC_0034126.jpg | `Pigmented Benign Keratosis` | 99.28% | 0.4692 | 0.0435 | 5.5312 | Failure (Highly Diffuse / Washed out) |
| 34 | ISIC_0034235.jpg | `Nevus` | 46.94% | 0.3081 | 0.0662 | 4.7812 | Weak (Partially Diffuse) |
| 35 | ISIC_0034007.jpg | `Pigmented Benign Keratosis` | 93.56% | 0.3906 | 0.0522 | 5.1797 | Weak (Partially Diffuse) |
| 36 | ISIC_0032099.jpg | `Pigmented Benign Keratosis` | 45.35% | 0.1093 | 0.1869 | 3.4805 | Good (Highly Localized) |
| 37 | ISIC_0025157.jpg | `Pigmented Benign Keratosis` | 97.30% | 0.5244 | 0.0389 | 5.4414 | Failure (Highly Diffuse / Washed out) |
| 38 | ISIC_0029600.jpg | `Nevus` | 93.54% | 0.2686 | 0.0760 | 5.3008 | Weak (Partially Diffuse) |
| 39 | ISIC_0032325.jpg | `Nevus` | 66.05% | 0.4482 | 0.0456 | 5.1758 | Failure (Highly Diffuse / Washed out) |
| 40 | ISIC_0026298.jpg | `Pigmented Benign Keratosis` | 97.28% | 0.7622 | 0.0268 | 5.5977 | Failure (Highly Diffuse / Washed out) |
| 41 | ISIC_0029394.jpg | `Nevus` | 66.94% | 0.2808 | 0.0728 | 4.5938 | Weak (Partially Diffuse) |
| 42 | ISIC_0024672.jpg | `Nevus` | 74.30% | 0.3958 | 0.0516 | 5.3320 | Weak (Partially Diffuse) |
| 43 | ISIC_0032168.jpg | `Pigmented Benign Keratosis` | 93.16% | 0.3477 | 0.0587 | 5.2070 | Weak (Partially Diffuse) |
| 44 | ISIC_0025743.jpg | `Pigmented Benign Keratosis` | 97.37% | 0.4192 | 0.0487 | 5.1602 | Failure (Highly Diffuse / Washed out) |
| 45 | ISIC_0027584.jpg | `Pigmented Benign Keratosis` | 99.05% | 0.4263 | 0.0479 | 5.3984 | Failure (Highly Diffuse / Washed out) |
| 46 | ISIC_0028496.jpg | `Pigmented Benign Keratosis` | 98.10% | 0.5142 | 0.0397 | 5.3984 | Failure (Highly Diffuse / Washed out) |
| 47 | ISIC_0031593.jpg | `Pigmented Benign Keratosis` | 36.19% | 0.0407 | 0.5010 | 1.7900 | Good (Highly Localized) |
| 48 | ISIC_0032200.jpg | `Nevus` | 42.27% | 0.1498 | 0.1364 | 4.2383 | Good (Highly Localized) |
| 49 | ISIC_0030744.jpg | `Pigmented Benign Keratosis` | 85.85% | 0.4358 | 0.0468 | 5.3516 | Failure (Highly Diffuse / Washed out) |
| 50 | ISIC_0028846.jpg | `Pigmented Benign Keratosis` | 94.14% | 0.5796 | 0.0352 | 5.5195 | Failure (Highly Diffuse / Washed out) |

## 3. Statistical Summary
* **Good Heatmaps (Highly Localized):** 19 (38.0%)
* **Weak Heatmaps (Partially Diffuse):** 12 (24.0%)
* **Failure Cases (Highly Diffuse):** 19 (38.0%)

## 4. Correlation and Findings

* **Confidence vs Spread Correlation:** **0.4128**
  * A positive correlation indicates that higher prediction confidence in this dataset tends to align with a slightly wider activation spread (e.g. mapping the entire lesion area including boundaries), whereas low-confidence predictions often have smaller, localized, or fragmented activations.
  * Low confidence predictions (< 60%) can correlate with a lower spread (e.g. ID 05 with spread 0.0638), representing highly focal but potentially unstable predictions on localized features.
  * Background artifacts (skin hairs, dark corners) cause a slight increase in spread as the model processes clinical features, but the main activation peak remains centered on the lesion.
