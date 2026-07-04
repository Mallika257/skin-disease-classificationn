# The System Grad-CAM Math Validation

This document verifies the mathematical formulation of the Grad-CAM implementation in the The System project against the original Grad-CAM paper (*Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*, Selvaraju et al.).

## 1. Standard Grad-CAM Mathematical Steps

According to the original paper, the Grad-CAM heatmap $L^c_{\text{Grad-CAM}}$ for a target class $c$ is computed as:

1. **Target Score ($y^c$):** The class score (logit) before softmax.
2. **Feature Maps ($A^k$):** The activations of the target convolutional layer.
3. **Partial Gradients ($\frac{\partial y^c}{\partial A^k}$):** The gradients of the class score $y^c$ with respect to the activations $A^k$.
4. **Neuron Importance Weights ($\alpha^c_k$):** Spatial average pooling of the gradients:
   $$\alpha^c_k = \frac{1}{Z} \sum_{i} \sum_{j} \frac{\partial y^c}{\partial A^k_{i, j}}$$
   where $Z = H \times W$ is the spatial dimension.
5. **Weighted Combination & ReLU:**
   $$L^c_{\text{Grad-CAM}} = \text{ReLU}\left(\sum_{k} \alpha^c_k A^k\right)$$
6. **Normalization:** Map to $[0, 1]$ for visualization.

---

## 2. Verification of Implementation Code

We audited the math execution in `app/gradcam_utils.py`:

### Step 2.1: Target Score ($y^c$)
* **Standard:** Score must be the logit (pre-softmax) to prevent vanishing gradients.
* **Code verification:** 
  * Main path uses a reconstructed `head_model` with a custom `Dense` layer having `activation="linear"`. Logit score is retrieved via `class_channel = predictions[:, predicted_class_idx]`. **Verification: PASS.**
  * Fallback path attempts to set `model.layers[-1].activation = tf.keras.activations.linear` on a built graph, which does not affect the outputs. **Verification: FAIL (uses softmax instead of logits).**
  * Training evaluation script `src/train_skin15.py` uses the model output directly (softmax activation). **Verification: FAIL (uses softmax instead of logits).**

### Step 2.2: Gradient Computation
* **Standard:** $\frac{\partial y^c}{\partial A^k}$
* **Code verification:**
  ```python
  with tf.GradientTape() as tape:
      ...
  grads = tape.gradient(class_channel, conv_outputs)
  ```
  Gradients are computed using Autodiff on the target channel. **Verification: PASS.**

### Step 2.3: Global Average Pooling ($\alpha^c_k$)
* **Standard:** Spatially average the gradients over height and width.
* **Code verification:**
  ```python
  pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
  ```
  Since the batch size is 1, axis 0 is the batch dimension, and axes 1 and 2 are height and width. Averages are computed correctly. **Verification: PASS.**

### Step 2.4: Weighted Feature Map Combination & ReLU
* **Standard:** $\text{ReLU}\left(\sum_k \alpha^c_k A^k\right)$
* **Code verification:**
  ```python
  conv_outputs_0 = conv_outputs[0]
  heatmap = tf.reduce_sum(conv_outputs_0 * pooled_grads, axis=-1)
  heatmap = tf.maximum(heatmap, 0.0)
  ```
  The activation tensor `conv_outputs_0` (shape `H, W, C`) is multiplied by `pooled_grads` (shape `C`), summed over channels (axis -1), and clipped below zero. **Verification: PASS.**

### Step 2.5: Normalization
* **Standard:** Scale to $[0, 1]$.
* **Code verification:**
  ```python
  heatmap_np = heatmap.numpy()
  heatmap_max = np.max(heatmap_np)
  if heatmap_max > 0.0:
      heatmap_np = heatmap_np / heatmap_max
  ```
  Normalizes correctly. **Verification: PASS.**

---

## 3. Deviations and Impact Summary

| Code Component | Deviation Found | Rationale | Expected Impact |
| --- | --- | --- | --- |
| `app/gradcam_utils.py` (Fallback path) | Computes gradients from softmax instead of raw logits. | Attribute mutation on a built functional Keras model does not reconstruct the graph. | Grad-CAM gradients vanish when model is highly confident ($\ge 99\%$), resulting in blank/noisy overlays. |
| `src/train_skin15.py` (Validation plots) | Computes validation sample heatmaps from softmax. | Uses final prediction layers directly, which are configured with softmax. | Generated validation outputs have poorer explanation quality and lower localization accuracy. |
