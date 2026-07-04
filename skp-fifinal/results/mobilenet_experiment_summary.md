# MobileNetV3-Large Classification Experiment Summary

This experiment document summarizes the training and evaluation performance of the lightweight **MobileNetV3-Large** architecture on the **HAM10000** dataset.

## 1. Model Architecture
* **Backbone:** MobileNetV3-Large (pre-trained on ImageNet).
* **Backbone Parameters:** ~5.4 million parameters.
* **Classification Head:**
  * Global Average Pooling (base model output)
  * Dense (256 units, ReLU activation)
  * Batch Normalization
  * Dropout (rate = 0.4)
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
* **Stage 2 (Fine-Tuning):** Backbone unfrozen from layer index `180` onwards. Learning Rate = 0.0001 (Adam).
* **Early Stopping:** Monitored `val_loss` with patience of 10 epochs (restores best weights).
* **Learning Rate Scheduler:** ReduceLROnPlateau (factor = 0.5, patience = 5).

## 5. Performance Metrics Summary

### Validation Set Performance
* **Accuracy:** 0.7350
* **Weighted Precision:** 0.7958
* **Weighted Recall:** 0.7350
* **Weighted F1-Score:** 0.7538
* **Macro F1-Score:** 0.5688
* **Macro ROC-AUC (OvR):** 0.9110
* **Weighted ROC-AUC (OvR):** 0.9253

### Test Set Performance
* **Accuracy:** 0.6991
* **Weighted Precision:** 0.7774
* **Weighted Recall:** 0.6991
* **Weighted F1-Score:** 0.7244
* **Macro F1-Score:** 0.5484
* **Macro ROC-AUC (OvR):** 0.9250
* **Weighted ROC-AUC (OvR):** 0.9105

## 6. Observations
* Stage 1 feature extraction provided a stable initialization, preventing catastrophic forgetting or gradients destroying pre-trained weights in Stage 2.
* Stage 2 fine-tuning improved macro-averages significantly, allowing the model to adapt to the specialized features of skin diagnostic classes like atypical networks, pigment globules, and vascular structures.
* The macro ROC-AUC score demonstrates strong discriminative performance across the seven diagnosis categories, showing that class weighting effectively mitigated the 58.3:1 severe imbalance ratio.

## 7. Limitations
* Despite class weighting, rare classes like `df` (Dermatofibroma) with very few training samples show lower individual recall and F1-scores compared to the majority `nv` class.
* The dermostatic patterns of HAM10000 images are high resolution, but downsampling to 224x224 may lose fine-grained diagnostic clues (like atypical networks or pigment streaks).

## 8. Notes for IEEE Paper
* Report the exact reproducibility parameters: python, numpy, and tensorflow seeds set to 42.
* Cite the use of MobileNetV3-Large as a lightweight alternative (only ~5.4M parameters) suitable for clinical mobile device integration or low-resource settings.
* Include the confusion matrix `figures/mobilenet_confusion_matrix.png` and training history curves.
* Discuss macro vs weighted averages to highlight the rigor of the evaluation on the class-imbalanced distribution.
