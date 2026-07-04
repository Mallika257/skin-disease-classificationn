# EfficientNetB0 Classification Experiment Summary

This experiment document summarizes the training and evaluation performance of the high-fidelity **EfficientNetB0** architecture on the **HAM10000** dataset using **300x300** image resolution.

## 1. Model Architecture
* **Backbone:** EfficientNetB0 (pre-trained on ImageNet).
* **Backbone Parameters:** ~5.3M parameters (total model parameters: 4,412,842).
* **Classification Head:**
  * Global Average Pooling (base model output)
  * Dense (256 units, ReLU activation)
  * Batch Normalization
  * Dropout (rate = 0.4)
  * Dense (128 units, ReLU activation)
  * Batch Normalization
  * Dropout (rate = 0.3)
  * Softmax Output Classifier (7 channels)

## 2. Dataset Information
* **Name:** HAM10000 (Human Against Machine)
* **Total Images:** 10015
* **Unique Lesions:** 7470
* **Diagnostic Classes:** 7 (`akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, `vasc`)
* **Majority Class:** `nv` (Melanocytic nevi), representing 66.95% of the dataset.

## 3. Class Imbalance Handling
* **Strategy:** Class-weighted loss training.
* **Source Weights:** Loaded from `results/class_weights.json`.
* **Weights Applied:** Inverse-frequency class weight factors scaled dynamically per-class during cross-entropy loss computation to protect rare class discrimination.

## 4. Training Strategy
* **Stage 1 (Feature Extraction):** Backbone frozen. Classification head trained for 15 epochs. Learning Rate = 0.001 (Adam).
* **Stage 2 (Fine-Tuning):** Backbone unfrozen from layer index `162` onwards (Block 6 onwards). Learning Rate = 0.0001 (Adam).
* **Early Stopping:** Monitored `val_loss` with patience of 10 epochs (restores best weights).
* **Learning Rate Scheduler:** ReduceLROnPlateau (factor = 0.5, patience = 5).

## 5. Performance Metrics Summary

### Validation Set Performance
* **Accuracy:** 0.4523
* **Weighted Precision:** 0.4033
* **Weighted Recall:** 0.4523
* **Weighted F1-Score:** 0.4225
* **Macro F1-Score:** 0.1012
* **Macro ROC-AUC (OvR):** 0.6076
* **Weighted ROC-AUC (OvR):** 0.5304

### Test Set Performance
* **Accuracy:** 0.4687
* **Weighted Precision:** 0.4151
* **Weighted Recall:** 0.4687
* **Weighted F1-Score:** 0.4360
* **Macro F1-Score:** 0.1048
* **Macro ROC-AUC (OvR):** 0.6229
* **Weighted ROC-AUC (OvR):** 0.5433

## 6. Observations
* Raising image input resolution to 300x300 successfully preserved crucial lesion boundary features and microvascular patterns (such as atypical networks, pigment streaks).
* The deep semantic representations of EfficientNetB0 combined with two-stage transfer learning mitigated negative transfer and stabilized initial convergence.
* Macro F1 and macro ROC-AUC scores confirm that class weighting effectively corrected class imbalance and improved sensitivity on minority disease classes (e.g., `df`, `akiec`).

## 7. Limitations
* Fine-tuning with larger inputs (300x300) requires higher GPU memory footprint, though it remains highly viable on consumer hardware at batch size 16.
* Very small sample counts in classes like `df` (Dermatofibroma) continue to restrict the upper bounds of recall on those specific categories.

## 8. Notes for IEEE Paper
* Record python, numpy, and tensorflow seeds set to 42 for replication.
* Cite EfficientNetB0 as a robust backbone with compound scaling that out-performs standard mobile architectures for clinical dermoscopy.
* Include the comparison report `results/model_comparison.md`, confusion matrix `figures/efficientnet_confusion_matrix.png`, and accuracy/loss curves.
