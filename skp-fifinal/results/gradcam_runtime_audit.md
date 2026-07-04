# The System Grad-CAM Pipeline Runtime Audit

This audit documents the runtime configuration and mathematical steps executed in the explainability pipeline.

## 1. Traced Execution Path & Code Links

The application processes user scans from Streamlit upload to visual overlays using this code pipeline:
1. **App Entrypoint:** [`app/app.py`](file:///c:/Users/ASUS/Desktop/SkinPrj/app/app.py) handles file uploads and routes the preprocessed data to the model.
2. **High-Level Wrapper:** [`gradcam_utils.py:generate_gradcam`](file:///c:/Users/ASUS/Desktop/SkinPrj/app/gradcam_utils.py#L350-L469) acts as the coordinator. It maps string class names to integer indexes and chooses standard Grad-CAM vs. Grad-CAM++.
3. **Layer Discovery:** [`gradcam_utils.py:find_last_conv_layer`](file:///c:/Users/ASUS/Desktop/SkinPrj/app/gradcam_utils.py#L12-L40) locates the target convolution layer.
4. **Logit Heatmap Calculation:** [`gradcam_utils.py:generate_gradcam_heatmap`](file:///c:/Users/ASUS/Desktop/SkinPrj/app/gradcam_utils.py#L42-L161) runs backpropagation under a GradientTape.
5. **Overlay Superimposition:** [`gradcam_utils.py:create_overlay`](file:///c:/Users/ASUS/Desktop/SkinPrj/app/gradcam_utils.py#L163-L223) upsamples, filters, colors, and blends the matrix with the source image.

## 2. Runtime Pipeline Details

### A. Target Layer
- **Layer Name:** `top_conv`
- **Location:** Inside the `efficientnetb0` backbone model container.
- **Backbone Input shape:** `(None, 224, 224, 3)`
- **`top_conv` Output shape:** `(None, 7, 7, 1280)` (resulting in a raw `(7, 7)` activation heatmap).

### B. Gradient Source
- **Method:** **Raw Logits** (Linear Activations)
- **Rationale:** Standard softmax layers suffer from mathematical gradient saturation when predictions are high-confidence (probabilities near 1.0). To counter this, `gradcam_utils.py` (lines 79-102) dynamically replaces the final softmax layer with a linear activation layer (`head_predictions_logits`) to extract raw gradients.

### C. Mathematics & Pooling
- **Gradients Calculation:** `grads = tape.gradient(class_channel, conv_outputs)`
- **Spatially Averaging (Global Average Pooling):** `pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))`
- **Weighted Sum & ReLU:**
  `heatmap = tf.maximum(tf.reduce_sum(conv_outputs[0] * pooled_grads, axis=-1), 0.0)`

### D. Overlay Blending & OpenCV Interpolation
- **Input Heatmap Dimensions:** `(7, 7)`
- **Target Dimensions:** Match source image (e.g. `224x224` or original uploaded resolution).
- **Interpolation Method:** `cv2.INTER_CUBIC` (bicubic interpolation, line 198) which produces smoother contours than standard bilinear or nearest-neighbor.
- **Blur Method:** `cv2.GaussianBlur` with a kernel size of `(3, 3)` (line 203) applied to post-resized heatmap to smooth jagged boundary boundaries.
- **Colormap:** `cv2.COLORMAP_JET` (BGR output, converted to RGB via `cv2.cvtColor`, lines 215-218).
- **Overlay Blending Coefficients:** `cv2.addWeighted` with:
  - $\alpha = 0.6$ (weight of original image)
  - $\beta = 0.4$ (weight of colored heatmap)
  - $\gamma = 0$
  - Equation: $I_{\text{overlay}} = 0.6 \times I_{\text{original}} + 0.4 \times I_{\text{heatmap\_rgb}}$

## 3. Actual Validation Runtime Values
From our live execution of the deployment validation script at timestamp `2026-06-17 10:55:44`:

| Metric | Measured Value | Status / Alignment |
| :--- | :--- | :--- |
| **Model Path** | `models/skin15_best.keras` | Correct |
| **Model Input Shape** | `(None, 224, 224, 3)` | Aligned |
| **Model Output Shape** | `(None, 15)` | Aligned |
| **Selected Grad-CAM Layer** | `top_conv` | Verified |
| **Raw Logits Value** | `3.666254` | Extracted successfully |
| **Softmax Probability** | `47.4048%` | Aligned with dummy prediction |
| **Heatmap Matrix shape** | `(7, 7)` | Expected size for EfficientNetB0 |
| **Heatmap Range** | `Min: 0.399658` / `Max: 1.000000` | Normalized correctly |
