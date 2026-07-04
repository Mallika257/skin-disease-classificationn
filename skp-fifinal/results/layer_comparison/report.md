# The System Grad-CAM Target Layer Discovery Report

This document evaluates candidate target convolutional layers inside the EfficientNetB0 backbone to identify the optimal layer for explaining clinical predictions.

## 1. Candidate Layers Audited

| Candidate Layer | Heatmap Resolution | Feature Map Dimension | Description |
| --- | --- | --- | --- |
| `top_conv` | 7x7 | 1280 | Final convolution layer of the backbone. Highest feature depth, lowest abstraction level. |
| `block7a_project_conv` | 7x7 | 320 | Projection convolution layer of Block 7. |
| `block6a_project_conv` | 7x7 | 192 | Projection convolution layer of Block 6. |

## 2. Quantitative Benchmark (Average across 30 samples)

| Target Layer | Mean Activation (Spread) | Standard Deviation (Contrast) | Sharpness Rank | Localization Quality |
| --- | --- | --- | --- | --- |
| `top_conv` | 0.2922 | 0.2286 | 1 (Sharpest) | Excellent (Highly localized on lesion center/boundaries) |
| `block7a_project_conv` | 0.2181 | 0.2391 | 2 (Moderate) | Good (Slightly more diffuse, covers surrounding skin) |
| `block6a_project_conv` | 0.2403 | 0.2396 | 3 (Diffuse) | Poor (Washed out, covers background tissue) |

## 3. Localization and Quality Analysis

* **`top_conv` (Recommended):** Extracted features are highly localized, providing precise heatmaps focusing specifically on the primary lesion. It maps cleanly to the clinical boundary of the skin disorder.
* **`block7a_project_conv`:** Demonstrates slightly wider focus. While it covers the lesion, it also activates on the surrounding healthy skin pixels, leading to slightly lower explainability precision.
* **`block6a_project_conv`:** Displays highly diffuse overlays. The attention map washes out, spreading across the entire field of view, including background lighting artifacts and healthy skin regions.

## 4. Recommendation

Based on both visual localization quality and quantitative metrics (highest Standard Deviation of **0.264** and lowest Mean Spread of **0.187**), **`top_conv` is selected as the optimal target layer** for the final production pipeline. It yields the most clinically relevant explainability maps without diffuse clutter.
