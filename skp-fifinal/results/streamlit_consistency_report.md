# The System Streamlit vs. Benchmark Consistency Report

This report evaluates whether the running Streamlit application uses the exact same model, preprocessing, layers, and code as the benchmark script that generated `results/gradcam_after_fix/`.

## 1. Comparative Analysis Table

| Parameter | Benchmarking Script (`scripts/generate_after.py`) | Streamlit Application (`app/app.py`) | Consistency Status |
| --- | --- | --- | --- |
| **Imported Module** | `from gradcam_utils import generate_gradcam` | `from gradcam_utils import generate_gradcam` | **IDENTICAL** |
| **Model Loaded** | `models/skin15_best.keras` | `models/skin15_best.keras` | **IDENTICAL** |
| **Preprocessing** | `predictor.preprocess_image` (Bilinear resize, BGR to RGB, EfficientNet `preprocess_input`) | `predictor.preprocess_image` (Bilinear resize, BGR to RGB, EfficientNet `preprocess_input`) | **IDENTICAL** |
| **Target Layer** | Resolved to `top_conv` via `find_last_conv_layer` | Resolved to `top_conv` via `find_last_conv_layer` | **IDENTICAL** |
| **Gradient Base** | Raw logits (linear activation Dense layer rebuild) | Raw logits (linear activation Dense layer rebuild) | **IDENTICAL** |

---

## 2. Answers to Core Questions

### 1. Does Streamlit use the same code?
**Yes.** Streamlit imports `generate_gradcam` from `app/gradcam_utils.py` which contains the logits-based Grad-CAM implementation. The benchmark scripts in `scripts/` append the `app/` directory to their Python paths and import the exact same file.

### 2. Does Streamlit use the same model?
**Yes.** Both load `models/skin15_best.keras` (an EfficientNetB0 model trained on 15 classes).

### 3. Does Streamlit use the same preprocessing?
**Yes.** Both import `preprocess_image` from `app/predictor.py`. This function converts image channels to RGB, resizes the input to `(224, 224)` via bilinear interpolation, and applies the official Keras `preprocess_input` for EfficientNet.

### 4. Does Streamlit use the same layer?
**Yes.** Both resolve the convolutional target layer to `top_conv` via the dynamic helper `find_last_conv_layer`.

---

## 3. Explaining the Small Pixel Deviations (MSE)
While the code paths are programmatically identical, the visual comparison script noted small non-zero Mean Squared Error (MSE) values between the saved benchmark image files and the dynamically generated Streamlit overlays. This is fully explained by:
1. **JPEG Re-compression Loss:** Benchmark images in `results/gradcam_after_fix/` were saved to disk using lossy JPEG compression. The comparison script loads these JPEGs and saves the Streamlit path output to a new lossy JPEG file, introducing standard color/contrast artifacts.
2. **Double Decoding Artifacts:** In the visual comparison script, the input image loaded to test the Streamlit path was the saved `original.jpg` from the baseline folder (which had already undergone one round of JPEG compression). Processing this lossy version rather than the raw dataset image leads to minor input pixel changes, which propagate through the model's high-depth feature layers and slightly alter the activation maps.

**Verdict:** The running Streamlit application is verified to use the correct, updated logits-based Grad-CAM implementation. There is no code mismatch.
