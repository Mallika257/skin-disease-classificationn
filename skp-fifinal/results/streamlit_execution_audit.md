# The System Streamlit Execution Path Audit

This document traces the exact execution path of the Streamlit application to audit its Grad-CAM integration.

## 1. Trace Overview
The execution flow is structured as follows:
`app/app.py` → `app/predictor.py` → `app/gradcam_utils.py`

### Step-by-Step Path
1. **Model Loading:** `app/app.py` calls `load_skin_model("models/skin15_best.keras")` from `app/predictor.py`.
2. **Inference Preprocessing:** `app/app.py` calls `preprocess_image(image_bytes)` from `app/predictor.py` when an image is uploaded.
3. **Prediction:** `app/app.py` calls `predict(model, preprocessed_tensor)` from `app/predictor.py` to get the predicted class and confidence.
4. **Grad-CAM Generation:** `app/app.py` calls `generate_gradcam(model, preprocessed_img, original_image, predicted_class_name)` from `app/gradcam_utils.py`.

---

## 2. Audit Details & Evidence

### A. Grad-CAM Function Called
* **Called Function:** [generate_gradcam](file:///c:/Users/ASUS/Desktop/SkinPrj/app/gradcam_utils.py#L344-L382) in `app/gradcam_utils.py`.
* **Execution details:** `generate_gradcam` takes a `method` parameter which defaults to `"standard"`. In `app/app.py` (lines 105 and 279), the call is:
  ```python
  gradcam_res = generate_gradcam(
      model=model,
      preprocessed_img=preprocessed_img,
      original_image=original_image,
      predicted_class_name=prediction_result["predicted_class"]
  )
  ```
  Since no `method` argument is supplied, it defaults to `"standard"`, which routes the request to [generate_gradcam_heatmap](file:///c:/Users/ASUS/Desktop/SkinPrj/app/gradcam_utils.py#L42-L161).

### B. Target Layer Used
* **Target Layer:** `top_conv` (inside the `efficientnetb0` backbone sub-model).
* **Discovery Logic:** [find_last_conv_layer](file:///c:/Users/ASUS/Desktop/SkinPrj/app/gradcam_utils.py#L12-L40) searches the model's layers for a sub-model (the backbone) and fetches the layer named `"top_conv"`.
* **Evidence:** The startup logs from running `scripts/validate_deployment.py` output:
  ```
  Locating Grad-CAM target layer 'top_conv'...
  [OK] Target Grad-CAM layer 'top_conv' found in backbone submodel.
  ```

### C. Gradient Source: Logits vs. Softmax
* **Source:** **Raw Logits**.
* **Evidence:** In `app/gradcam_utils.py` lines 79-101:
  ```python
  head_input = tf.keras.Input(shape=base_model.output_shape[1:])
  x = head_input
  base_idx = model.layers.index(base_model)
  for i in range(base_idx + 1, len(model.layers)):
      layer = model.layers[i]
      if i == len(model.layers) - 1:
          dense_layer = tf.keras.layers.Dense(
              units=layer.units,
              activation="linear", # Raw linear activations (Logits)
              dtype="float32",
              name="head_predictions_logits"
          )
          x = dense_layer(x)
          dense_layer.set_weights(layer.get_weights())
      else:
          ...
  head_model = tf.keras.Model(inputs=head_input, outputs=x)
  ```
  This dynamically replaces the final softmax dense layer with a linear activation dense layer, ensuring that the backpropagated gradients are computed directly from the class logits. This prevents gradient saturation near 100% confidence.

### D. Model Loaded
* **Model File:** `models/skin15_best.keras`.
* **Evidence:** In `app/app.py` lines 87-89:
  ```python
  model_path = os.path.join(workspace_dir, "models", "skin15_best.keras")
  model = load_skin_model(model_path)
  ```

### E. Preprocessing Applied
* **Preprocessing Function:** [preprocess_image](file:///c:/Users/ASUS/Desktop/SkinPrj/app/predictor.py#L112-L167) in `app/predictor.py`.
* **Execution Details:**
  1. Decodes raw bytes using `cv2.imdecode` into BGR.
  2. Converts BGR to RGB via `cv2.cvtColor(image, cv2.COLOR_BGR2RGB)` (retaining original grayscale and alpha safeguards).
  3. Resizes the RGB image to `(224, 224)` via `cv2.resize` using `cv2.INTER_LINEAR` (bilinear interpolation).
  4. Casts the image array to `float32`, expands the batch dimension to shape `(1, 224, 224, 3)`.
  5. Passes the batched array to `tensorflow.keras.applications.efficientnet.preprocess_input` (which is a scaling/pass-through identity function matching the training phase).

### F. Class List Loaded
* **Class List File:** `results/class_names.txt`.
* **Loaded Classes:**
  ```python
  ['Acne', 'Actinic Keratosis', 'Basal Cell Carcinoma', 'Chickenpox', 'Dermato Fibroma', 'Dyshidrotic Eczema', 'Melanoma', 'Nail Fungus', 'Nevus', 'Normal Skin', 'Pigmented Benign Keratosis', 'Ringworm', 'Seborrheic Keratosis', 'Squamous Cell Carcinoma', 'Vascular Lesion']
  ```
* **Evidence:** The deployment validation output logs class names list matches `results/class_names.txt` which has exactly 15 classes.
