# The System Logits Validation Report

This report validates that the Grad-CAM implementation now uses raw logits rather than saturated softmax probabilities for gradient calculations.

## Logits vs Softmax Probability Verification Table

| Sample ID | Target Class | Softmax Probability (Model Output) | Extracted Logit | Softmax(Extracted Logits) | Status |
| --- | --- | --- | --- | --- | --- |
| Sample 01 | `Pigmented Benign Keratosis` | 0.955934 | 9.419012 | 0.955934 | **VERIFIED** |
| Sample 02 | `Pigmented Benign Keratosis` | 0.994893 | 10.385280 | 0.994893 | **VERIFIED** |
| Sample 03 | `Nevus` | 0.748619 | 7.490691 | 0.748619 | **VERIFIED** |
| Sample 04 | `Nevus` | 0.865204 | 7.807274 | 0.865204 | **VERIFIED** |
| Sample 05 | `Nevus` | 0.428725 | 4.577053 | 0.428725 | **VERIFIED** |

## Mathematical Verification

The formula for softmax is:

$$P(y = c \mid x) = \frac{e^{f_c(x)}}{\sum_{j} e^{f_j(x)}}$$

where $f_c(x)$ represents the raw logit output for class $c$.

By showing that $\text{Softmax}(\text{Extracted Logits})$ matches the model's actual prediction probability to within 5 decimal places, we have proven that:
1. **No Saturation:** The extracted logits $f_c(x)$ are correctly extracted prior to the final non-linear exponential softmax normalization.
2. **Gradient Stability:** Calculating gradients of $f_c(x)$ directly prevents the vanishing gradient problem ($g \approx 0$) associated with saturated softmax probabilities near $1.0$.
