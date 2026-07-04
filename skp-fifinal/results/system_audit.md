# The System System Stabilization Audit

This document provides a comprehensive technical audit of the **The System** 15-class skin condition classification and explainability system.

## 1. Current Architecture
* **Backbone:** EfficientNetB0 (functional backbone `efficientnetb0` inside a main outer functional model `Skin15_EfficientNetB0`).
* **Classification Head:** 
  * `head_gap`: `GlobalAveragePooling2D`
  * `head_dense1`: `Dense` (256 units, ReLU)
  * `head_bn1`: `BatchNormalization`
  * `head_dropout1`: `Dropout` (0.4)
  * `head_dense2`: `Dense` (128 units, ReLU)
  * `head_bn2`: `BatchNormalization`
  * `head_dropout2`: `Dropout` (0.3)
  * `head_predictions`: `Dense` (15 units, Softmax activation, explicit float32 output for mixed-precision compliance).

## 2. Current Model Loading Flow
* Handled in `app/predictor.py` -> `load_skin_model()`.
* Default model path: `models/skin15_best.keras`.
* Safe fallback paths checked.
* Dynamic Class Count Safety Checks:
  * Ensures `CLASS_NAMES` list length is exactly 15.
  * Verifies model final output shape is 15.
* Prints environmental context (TensorFlow version, input/output shape, classes count).
* Runs a dummy inference on startup using `tf.zeros((1, 224, 224, 3))` to log shapes and output probabilities.
* Loaded once and cached using `@st.cache_resource` in Streamlit.

## 3. Current Preprocessing Flow
* Handled in `app/predictor.py` -> `preprocess_image()`.
* Takes raw image bytes, decodes using `cv2.imdecode(nparr, cv2.IMREAD_UNCHANGED)`.
* Color channel standardization logic:
  * Grayscale (2D tensor): converts to RGB using `cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)`.
  * 4 Channels (RGBA/BGRA): converts to RGB using `cv2.COLOR_BGRA2RGB`.
  * 3 Channels (BGR): converts to RGB using `cv2.COLOR_BGR2RGB`.
* Image Resizing:
  * Resized to `(224, 224)` using `cv2.resize` with bilinear interpolation (`cv2.INTER_LINEAR`).
* Verification:
  * Asserts shape matches `(224, 224, 3)`.
* Batching & Scaling:
  * Casts to `float32` and expands dimensions to `(1, 224, 224, 3)`.
  * Runs `preprocess_input` from `tensorflow.keras.applications.efficientnet`.
* Returns the raw original RGB image (for visualization overlays) and the preprocessed tensor.

## 4. Current Grad-CAM Flow
* Handled in `app/gradcam_utils.py` -> `generate_gradcam()`.
* Dynamically locates target convolution layer using `find_last_conv_layer()`. Finds `top_conv` in backbone, falling back to last Conv2D in model.
* Splits the model into a backbone submodel (`backbone_grad_model`) and a classification head model (`head_model`).
* Rebuilds the head model to output raw logits (linear activation) instead of softmax probabilities to prevent gradient vanishing on high-confidence predictions.
* Computes gradients of the target class logit with respect to the `top_conv` layer's output using `tf.GradientTape()`.
* Spatially averages gradients, performs a weighted sum of activation maps, applies ReLU, and scales the result to `[0, 1]`.
* Superimposes heatmap on the original image:
  * Heatmap is smoothed using a Gaussian filter (`cv2.GaussianBlur`).
  * Heatmap is resized to match the original image dimensions.
  * Colormap `cv2.COLORMAP_JET` is applied.
  * Original and colormap images are blended using `cv2.addWeighted` with `alpha=0.6` (original) and `beta=0.4` (heatmap).

## 5. Current Report Generation Flow
* Handled in `app/report_generator.py` -> `generate_pdf_report()`.
* Compiles predictions, probabilities, timestamps, original image, and Grad-CAM attention overlay into a PDF document.
* Utilizes `reportlab` to design a structured clinical decision support sheet containing:
  * Header band with medical branding.
  * Section 1: Classification metadata (timestamp, file name, engine).
  * Section 2: Confidence analysis (High/Moderate/Low rating based on thresholds).
  * Section 3: Top differential predictions table.
  * Section 4: AI Attention Visualization side-by-side layout (Original Image and Grad-CAM overlay).
  * Section 5: System limitations statement.
  * Section 6: Standard legal/medical disclaimer.

## 6. Existing Risks & Technical Debt
* **Logits vs Softmax Fallback Bug:** 
  * In the fallback path of `generate_gradcam_heatmap()` (lines 113-128), it modifies `model.layers[-1].activation = tf.keras.activations.linear` on the loaded model. This does **not** dynamically change the output of `model.output` because the functional graph has already been built statically. Thus, fallback Grad-CAM runs on softmax probabilities, suffering from severe gradient saturation (vanishing gradients).
* **OpenCV Resize Assertion Vulnerability:**
  * If a corrupted/invalid heatmap or empty image array is passed, `cv2.resize` will crash the Streamlit server or throw a backend exception. Safeguards are needed to catch size/shape mismatches before resize calls.
* **Hardcoded WSL to Windows Paths:**
  * `scripts/generate_diagnostics.py` contains `win_path = wsl_path.replace("/mnt/d/", "D:/")` which is hardcoded and may fail on other machines if paths differ or the drive is mapped to another letter. We should make path resolution robust.
* **Grad-CAM++ Explainability Missing:**
  * Standard Grad-CAM averages gradients, which can lead to poor localization or diffuse maps when multiple instances of a lesion exist or when features are fine-grained. Grad-CAM++ (using second and third-order partial gradients) needs to be implemented.
* **No Heatmap Quality Metrics:**
  * Heatmaps are currently only visually inspected. We lack objective quantitative metrics (entropy, heatmap spread, peak activation ratio) to score explanation quality.
