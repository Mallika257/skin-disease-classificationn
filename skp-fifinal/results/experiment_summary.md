# The System Skin Condition Classification Experiment Summary

This document summarizes the development, training stages, and evaluation performance of the **The System** 15-class skin condition classification system using the **EfficientNetB0** architecture on 224x224 input images.

## 1. Model Architecture
* **Backbone:** EfficientNetB0 (pre-trained on ImageNet).
* **Mixed Precision:** Enabled with `mixed_float16` policy. Softmax layer cast to `float32`.
* **Classification Head:**
  * Global Average Pooling (base model output)
  * Dense (256 units, ReLU activation)
  * Batch Normalization
  * Dropout (rate = 0.4)
  * Dense (128 units, ReLU activation)
  * Batch Normalization
  * Dropout (rate = 0.3)
  * Softmax Output Classifier (15 channels, float32)

## 2. Dataset Information
* **Total Training Images:** 46,334
* **Total Validation Images:** 1,899
* **Diagnostic Classes:** 15 (Acne, Actinic Keratosis, Basal Cell Carcinoma, Chickenpox, Dermato Fibroma, Dyshidrotic Eczema, Melanoma, Nail Fungus, Nevus, Normal Skin, Pigmented Benign Keratosis, Ringworm, Seborrheic Keratosis, Squamous Cell Carcinoma, Vascular Lesion)
* **Balanced Dataset:** Yes, standard cross-entropy optimization applied. No weights or SMOTE applied.

## 3. Two-Stage Training Strategy
* **Stage 1 (Feature Extraction):** Backbone frozen (`base_model.trainable = False`). Head trained for 5 epochs. Learning Rate = 1e-4 (Adam).
* **Stage 2 (Fine-Tuning):** Backbone unfrozen (`base_model.trainable = True` with `BatchNormalization` layers forced to frozen state). Trained for 25 epochs. Learning Rate = 1e-5 (Adam).
* **Early Stopping:** Monitored `val_loss` with patience of 5 epochs (restores best weights).
* **Learning Rate Scheduler:** ReduceLROnPlateau (factor = 0.5, patience = 3).

## 4. Training Execution Times
* **Stage 1 Duration:** 30 minutes 16 seconds
* **Stage 2 Duration:** 46 minutes 53 seconds
* **Total Training Duration:** 1 hour 17 minutes 9 seconds

## 5. Performance Metrics Summary

### Validation Set Performance
* **Top-1 Validation Accuracy (Best Checkpoint):** 92.2591%
* **Top-3 Validation Accuracy:** 97.2617%
* **Macro Precision:** 0.7687
* **Macro Recall:** 0.7195
* **Macro F1-Score:** 0.7187
* **Weighted Precision:** 0.9161
* **Weighted Recall:** 0.9163
* **Weighted F1-Score:** 0.9106

## 6. Explainability Visualization
* Gradient-weighted Class Activation Mapping (Grad-CAM) was run on the best model checkpoint.
* Up to 5 correct predictions and 5 incorrect predictions were exported for clinical auditing.
* Artifacts saved in `results/gradcam/correct/` and `results/gradcam/incorrect/`.

---

## Model Scope and Limitations

This AI system was trained using publicly available skin image datasets collected from multiple sources. Prediction performance may vary depending on image quality, lighting conditions, camera characteristics, skin tone diversity, image resolution, and conditions not represented in the training data. The system is intended for educational, research, and decision-support purposes only.

---
*Document compiled dynamically on 2026-06-17 under TensorFlow 2.19.0.*
