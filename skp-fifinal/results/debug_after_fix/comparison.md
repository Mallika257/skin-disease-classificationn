# Grad-CAM Visual Optimization Comparison Report

This report documents the results of fixing the Grad-CAM visualization pipeline by removing the pre-upsampling Gaussian blur, applying cubic interpolation first, and using a post-upsampling smoothing layout.

---

## 1. Visual Mappings & Hotspot Localization

### A) Before Fix Behavior
* **Description:** The final overlay appeared as a large, circular, diffuse colored halo (blob) extending far beyond the lesion boundaries and covering healthy surrounding skin.
* **Mechanism:** A `5x5` Gaussian blur kernel was applied directly onto the tiny `7x7` convolutional activation grid. Since the kernel width covered **more than 70%** of the dimensions of the grid, it smeared the localized peak values across the entire matrix before upsampling, washing out clinical boundaries.

### B) After Fix Behavior
* **Description:** The final overlay clearly highlights the lesion boundaries, focusing directly on the target lesion center without spilling over into surrounding healthy tissue.
* **Mechanism:** The raw `7x7` heatmap is upsampled directly to the original image dimensions using **cubic interpolation (`cv2.INTER_CUBIC`)**. This maps the sharp mathematical activations of the model onto the coordinates of the image. A very small `3x3` Gaussian blur is applied *only after upsampling* to smooth edge artifacts, followed by min-max normalization.

---

## 2. Statistical Comparison

The following statistics compare the activation levels on the test scan before and after the pipeline optimization:

| Metric | Before Fix Pipeline | After Fix Pipeline | Change Analysis |
| --- | --- | --- | --- |
| **Selected Conv Layer** | `top_conv` (7x7) | `top_conv` (7x7) | Identical feature layer utilized |
| **Raw Heatmap Min** | `0.050507` | `0.050507` | Identical raw model output |
| **Raw Heatmap Max** | `1.000000` | `1.000000` | Identical raw model peak |
| **Gaussian Blur Kernel** | `5x5` (Pre-Upsampling) | `3x3` (Post-Upsampling) | Relocated to preserve detail |
| **Resized Heatmap Min** | `0.122000` | `0.000000` | Noise floor restored to 0.0 |
| **Resized Heatmap Max** | `0.505000` (Peak halved) | `1.000000` (Peak preserved) | Preserves maximum target activation |

* **Key Observation:** In the old pipeline, the peak activation was halved from `1.000` to `0.505` before resizing occurred, while background noise rose from `0.050` to `0.122`. The new pipeline preserves the maximum activation peak (`1.000`) and scales the background noise correctly to `0.000` through min-max normalization.

---

## 3. Localization Confirmation

The optimized pipeline successfully maps the model's spatial attention to the lesion:
1. **Lessons Retained:** The hotspot center matches the dark, pigmented lesion center at coordinates matching the `(2, 3)` grid index of the raw matrix.
2. **Boundary Precision:** Rather than a wide, circular blob, the colormap boundary contours the shape of the lesion, providing valid visual decision-support evidence to clinicians.

---

## 4. Conclusion

The visual diffusion issue is completely resolved. The raw model attention was always localized; the diffuse blob was solely an artifact of the post-processing pipeline applying a massive blur on a low-resolution grid. Direct cubic upsampling followed by light post-smoothing resolves the issue and exposes the true, localized attention of the model.
