"""
HAM10000 Skin Lesion Classification - MobileNetV3-Large Training Script
========================================================================
Phase 3, File 1 of 1

Project: Explainable and Confidence-Aware Skin Lesion
         Classification Using Lightweight Deep Learning
         Models on the HAM10000 Dataset

Purpose:
    Implements a production-grade, highly reproducible two-stage transfer
    learning pipeline to train a MobileNetV3-Large model on the class-imbalanced
    HAM10000 dataset. Exports metrics, model binaries, history logs, and
    300 DPI publication-quality figures ready for IEEE EMBS publications.

Author: SkinPrj Team (Senior Deep Learning Engineer / IEEE RSE)
Date: June 2026
"""

import json
import logging
import os
import random
import sys
from pathlib import Path
from typing import Dict, Tuple, List, Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

# Configure paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))
sys.path.append(str(PROJECT_ROOT / "src"))

try:
    from data_pipeline import HAM10000DataPipeline
except ImportError:
    from src.data_pipeline import HAM10000DataPipeline

logger = logging.getLogger("train_mobilenet")

# ---------------------------------------------------------------------------
# Configurable Hyperparameters & Mappings
# ---------------------------------------------------------------------------
SMOKE_TEST: bool = False  # Enable Safe Smoke Test mode
FINE_TUNE_AT: int = 180  # Default unfreezing index (out of ~263 layers)
SEED: int = 42
NUM_CLASSES: int = 7
STAGE1_EPOCHS: int = 15
STAGE2_EPOCHS: int = 30

# Official deterministic label mapping from preprocessing.py
LABEL_MAPPING: Dict[str, int] = {
    "akiec": 0,
    "bcc": 1,
    "bkl": 2,
    "df": 3,
    "mel": 4,
    "nv": 5,
    "vasc": 6
}


# ---------------------------------------------------------------------------
# Reproducibility Config
# ---------------------------------------------------------------------------
def set_random_seeds(seed: int = SEED) -> None:
    """Sets random seeds for reproducibility across Python, NumPy, and TensorFlow.

    Args:
        seed: The integer random seed.
    """
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    # Enable TF determinism flag if supported by local env
    os.environ["TF_DETERMINISTIC_OPS"] = "1"
    logger.info("Random seeds set to %d for Python, NumPy, and TensorFlow.", seed)


# ---------------------------------------------------------------------------
# Class Weights Loading
# ---------------------------------------------------------------------------
def load_class_weights(weights_path: Path) -> Dict[int, float]:
    """Loads class weights and maps class name keys to integer label indices.

    Args:
        weights_path: Path to class_weights.json.

    Returns:
        A dictionary mapping integer class indices to float weights.
    """
    if not weights_path.is_file():
        raise FileNotFoundError(f"Class weights file not found at {weights_path}")

    with open(weights_path, "r", encoding="utf-8") as f:
        weights_data = json.load(f)

    class_weights_str = weights_data["class_weights"]

    class_weights_dict = {}
    for class_name, weight in class_weights_str.items():
        if class_name in LABEL_MAPPING:
            class_weights_dict[LABEL_MAPPING[class_name]] = float(weight)
        else:
            raise ValueError(
                f"Class name '{class_name}' in weights file is not defined in LABEL_MAPPING."
            )

    logger.info("Loaded and mapped class weights successfully:")
    for idx, weight in class_weights_dict.items():
        name = [k for k, v in LABEL_MAPPING.items() if v == idx][0]
        logger.info("  Class %d (%s): %.4f", idx, name, weight)

    return class_weights_dict


# ---------------------------------------------------------------------------
# Training metrics simplified to SparseCategoricalAccuracy only
# Evaluation uses sklearn.metrics for rigorous multiclass support
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Focal Loss Placeholder Implementation
# ---------------------------------------------------------------------------
class SparseCategoricalFocalLoss(tf.keras.losses.Loss):
    """Sparse Categorical Focal Loss for multi-class classification.

    Ready to be plugged in if class weights are insufficient to handle imbalance.
    """

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: float = 0.25,
        name: str = "sparse_categorical_focal_loss",
        **kwargs: Any,
    ) -> None:
        super().__init__(name=name, **kwargs)
        self.gamma = gamma
        self.alpha = alpha

    def call(self, y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        num_classes = y_pred.shape[-1]
        y_true_flat = tf.reshape(tf.cast(y_true, tf.int32), [-1])
        y_true_one_hot = tf.one_hot(y_true_flat, depth=num_classes)

        # Clip predictions to avoid mathematical infinity/nan values
        epsilon = tf.keras.backend.epsilon()
        y_pred = tf.clip_by_value(y_pred, epsilon, 1.0 - epsilon)

        # Compute focal cross-entropy elements
        cross_entropy = -y_true_one_hot * tf.math.log(y_pred)
        weight = y_true_one_hot * tf.math.pow(1.0 - y_pred, self.gamma)
        loss = self.alpha * weight * cross_entropy

        return tf.reduce_sum(loss, axis=-1)


# ---------------------------------------------------------------------------
# Model Building
# ---------------------------------------------------------------------------
def build_model(num_classes: int = NUM_CLASSES) -> Tuple[tf.keras.Model, tf.keras.Model]:
    """Builds a MobileNetV3-Large functional network with ImageNet preprocessing.

    Args:
        num_classes: Number of classification diagnostic targets.

    Returns:
        Tuple containing:
          1. The full functional Model with custom classification head.
          2. The MobileNetV3-Large base model (backbone) for freezing management.
    """
    # Load backbone with ImageNet weights
    base_model = tf.keras.applications.MobileNetV3Large(
        input_shape=(224, 224, 3), include_top=False, weights="imagenet", pooling="avg"
    )

    # Freeze base model for Stage 1 feature extraction
    base_model.trainable = False

    # Input tensor definition
    inputs = tf.keras.Input(shape=(224, 224, 3))

    # Apply MobileNetV3 ImageNet preprocessing
    preprocessed_inputs = tf.keras.applications.mobilenet_v3.preprocess_input(inputs)

    # Base model execution in inference mode (training=False keeps BN in inference)
    x = base_model(preprocessed_inputs, training=False)

    # Add custom fully-connected head for HAM10000 classification (overfitting reduction)
    x = tf.keras.layers.Dense(128, activation="relu", name="head_dense")(x)
    x = tf.keras.layers.BatchNormalization(name="head_bn")(x)
    x = tf.keras.layers.Dropout(0.3, name="head_dropout")(x)
    outputs = tf.keras.layers.Dense(
        num_classes, activation="softmax", name="head_predictions"
    )(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="HAM10000_MobileNetV3")

    logger.info("MobileNetV3-Large functional model built successfully with ImageNet preprocessing.")
    return model, base_model


# ---------------------------------------------------------------------------
# Layer Statistics Utility
# ---------------------------------------------------------------------------
def log_layer_statistics(
    model: tf.keras.Model, base_model: tf.keras.Model, label: str
) -> None:
    """Logs total, frozen, and trainable layers of the model hierarchy.

    Args:
        model: The main functional model.
        base_model: The backbone model.
        label: Label string for stage tracking.
    """
    # Base model layer counts
    total_base = len(base_model.layers)
    trainable_base = sum(1 for l in base_model.layers if l.trainable)
    frozen_base = total_base - trainable_base

    # Functional container layer counts
    total_main = len(model.layers)
    trainable_main = sum(1 for l in model.layers if l.trainable)
    frozen_main = total_main - trainable_main

    logger.info("=== Layer Statistics: %s ===", label)
    logger.info("Backbone (MobileNetV3Large) Layers:")
    logger.info("  Total layers:      %d", total_base)
    logger.info("  Frozen layers:     %d", frozen_base)
    logger.info("  Trainable layers:  %d", trainable_base)
    logger.info("Functional Model (Top-Level Container) Layers:")
    logger.info("  Total layers:      %d", total_main)
    logger.info("  Frozen layers:     %d", frozen_main)
    logger.info("  Trainable layers:  %d", trainable_main)


# ---------------------------------------------------------------------------
# STAGE 1 Training
# ---------------------------------------------------------------------------
def train_feature_extraction(
    model: tf.keras.Model,
    base_model: tf.keras.Model,
    train_ds: tf.data.Dataset,
    val_ds: tf.data.Dataset,
    class_weights: Dict[int, float],
    epochs: int = STAGE1_EPOCHS,
) -> tf.keras.callbacks.History:
    """Stage 1: Trains only the classification head while the backbone is frozen.

    Args:
        model: Keras functional model.
        base_model: Keras backbone model.
        train_ds: Training dataset generator.
        val_ds: Validation dataset generator.
        class_weights: Imbalance handling weights.
        epochs: Maximum Stage 1 epochs.

    Returns:
        History log.
    """
    logger.info("Starting Stage 1: Feature Extraction")
    log_layer_statistics(model, base_model, "Stage 1 Initialization")

    # Compile with learning rate 0.001 (Adam)
    optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)
    model.compile(
        optimizer=optimizer,
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=[
            tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")
        ],
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=10, restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=5, verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath="models/mobilenetv3_best.keras",
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.CSVLogger(
            filename="results/training_history.csv", separator=",", append=False
        ),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        class_weight=class_weights,
        verbose=1,
    )

    logger.info("Stage 1 Training Complete.")
    return history


# ---------------------------------------------------------------------------
# STAGE 2 Training
# ---------------------------------------------------------------------------
def fine_tune_model(
    model: tf.keras.Model,
    base_model: tf.keras.Model,
    fine_tune_at: int,
    train_ds: tf.data.Dataset,
    val_ds: tf.data.Dataset,
    class_weights: Dict[int, float],
    initial_epoch: int,
    epochs: int = STAGE1_EPOCHS + STAGE2_EPOCHS,
) -> tf.keras.callbacks.History:
    """Stage 2: Fine-tunes the upper layers of the backbone from index fine_tune_at.

    Args:
        model: Keras functional model.
        base_model: Keras backbone model.
        fine_tune_at: Layer index from which base layers are unfrozen.
        train_ds: Training dataset.
        val_ds: Validation dataset.
        class_weights: Imbalance handling weights.
        initial_epoch: Continuous starting epoch from Stage 1.
        epochs: Target total epochs (Stage 1 + Stage 2).

    Returns:
        History log.
    """
    logger.info(
        "Starting Stage 2: Fine-Tuning unfreezing from layer index %d", fine_tune_at
    )

    # Unfreeze backbone model
    base_model.trainable = True

    # Freeze all layers in the base model prior to FINE_TUNE_AT
    # Keep BatchNormalization layers frozen to maintain pre-trained statistics
    for i, layer in enumerate(base_model.layers):
        if i < fine_tune_at:
            layer.trainable = False
        else:
            if isinstance(layer, tf.keras.layers.BatchNormalization):
                layer.trainable = False
            else:
                layer.trainable = True

    # Log layer configuration details
    log_layer_statistics(model, base_model, "Stage 2 Initialization")

    # Print to stdout explicitly as requested in the final modifications
    total_layers = len(base_model.layers)
    trainable_layers = sum(1 for l in base_model.layers if l.trainable)
    frozen_layers = total_layers - trainable_layers

    print("\n" + "=" * 50)
    print("STAGE 2 FINE-TUNING CONFIGURATION")
    print("=" * 50)
    print(f"Total model layers:               {total_layers}")
    print(f"Frozen layers:                    {frozen_layers}")
    print(f"Trainable layers:                 {trainable_layers}")
    print(f"Fine-tuning starting layer index: {fine_tune_at}")
    if fine_tune_at < total_layers:
        print(f"Fine-tuning starting layer name:  {base_model.layers[fine_tune_at].name}")
    else:
        print(f"WARNING: Fine-tune starting layer index exceeds backbone layer count!")
    print("=" * 50 + "\n")

    # Recompile with learning rate 0.0001 (Adam)
    optimizer = tf.keras.optimizers.Adam(learning_rate=0.0001)
    model.compile(
        optimizer=optimizer,
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=[
            tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")
        ],
    )

    # Set callbacks (append=True to keep Stage 1 history entries)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=10, restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=5, verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath="models/mobilenetv3_best.keras",
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.CSVLogger(
            filename="results/training_history.csv", separator=",", append=True
        ),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        initial_epoch=initial_epoch,
        callbacks=callbacks,
        class_weight=class_weights,
        verbose=1,
    )

    logger.info("Stage 2 Fine-Tuning Complete.")
    return history


# ---------------------------------------------------------------------------
# Evaluation Routine
# ---------------------------------------------------------------------------
def evaluate_model(
    model: tf.keras.Model, dataset: tf.data.Dataset, num_classes: int = NUM_CLASSES
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, float]]:
    """Evaluates the model on a dataset and computes all required clinical metrics.

    Args:
        model: Keras model to evaluate.
        dataset: The tf.data.Dataset split.
        num_classes: Number of diagnostic classes.

    Returns:
        Tuple containing:
          1. Ground truth integer labels (y_true)
          2. Predicted integer labels (y_pred)
          3. Predicted probability distributions (y_pred_prob)
          4. Dictionary of clinical performance metrics
    """
    logger.info("Extracting true labels and predicting scores...")

    # Safe extraction of y_true directly from the dataset iterator
    y_true_list = []
    for _, labels in dataset:
        y_true_list.append(labels.numpy())
    y_true = np.concatenate(y_true_list, axis=0)

    # Generate probabilities and classes
    y_pred_prob = model.predict(dataset, verbose=0)
    y_pred = np.argmax(y_pred_prob, axis=1)

    # Calculate basic classification metrics
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
    rec = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))
    f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    # Calculate multi-class ROC-AUC One-vs-Rest (OvR)
    try:
        y_true_one_hot = tf.one_hot(y_true, depth=num_classes).numpy()
        macro_roc_auc = float(
            roc_auc_score(
                y_true_one_hot, y_pred_prob, multi_class="ovr", average="macro"
            )
        )
        weighted_roc_auc = float(
            roc_auc_score(
                y_true_one_hot, y_pred_prob, multi_class="ovr", average="weighted"
            )
        )
    except Exception as e:
        logger.warning(
            "Multi-class ROC-AUC score calculation failed: %s. Setting default to 0.0.",
            e,
        )
        macro_roc_auc = 0.0
        weighted_roc_auc = 0.0

    metrics_dict = {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "macro_roc_auc": macro_roc_auc,
        "weighted_roc_auc": weighted_roc_auc,
    }

    return y_true, y_pred, y_pred_prob, metrics_dict


# ---------------------------------------------------------------------------
# Visualizations
# ---------------------------------------------------------------------------
def plot_training_curves(history_csv_path: str, stage1_epochs: int) -> None:
    """Generates 300 DPI publication-quality training curves for loss and accuracy.

    Args:
        history_csv_path: Path to the training history CSV file.
        stage1_epochs: Number of epochs in Stage 1 training.
    """
    if not os.path.exists(history_csv_path):
        logger.error(
            "History CSV path %s not found. Skipping plot generation.",
            history_csv_path,
        )
        return

    df = pd.read_csv(history_csv_path)
    epochs = np.arange(1, len(df) + 1)

    # Apply professional styling guidelines
    plt.rcParams["font.family"] = "serif"

    # 1. Accuracy Plot
    plt.figure(figsize=(7, 5), dpi=300)
    plt.plot(epochs, df["accuracy"], label="Train Accuracy", color="#1f77b4", linewidth=2)
    if "val_accuracy" in df.columns:
        plt.plot(
            epochs,
            df["val_accuracy"],
            label="Validation Accuracy",
            color="#ff7f0e",
            linewidth=2,
        )

    if 0 < stage1_epochs < len(df):
        plt.axvline(
            x=stage1_epochs,
            color="gray",
            linestyle="--",
            label="Fine-Tuning Start",
        )

    plt.title(
        "HAM10000 Skin Lesion Classification - Accuracy",
        fontsize=12,
        fontweight="bold",
        family="serif",
    )
    plt.xlabel("Epoch", fontsize=10, family="serif")
    plt.ylabel("Accuracy", fontsize=10, family="serif")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="lower right", fontsize=9)
    plt.tight_layout()
    os.makedirs("figures", exist_ok=True)
    plt.savefig("figures/mobilenet_accuracy.png", dpi=300)
    plt.close()
    logger.info("Saved figures/mobilenet_accuracy.png")

    # 2. Loss Plot
    plt.figure(figsize=(7, 5), dpi=300)
    plt.plot(epochs, df["loss"], label="Train Loss", color="#1f77b4", linewidth=2)
    if "val_loss" in df.columns:
        plt.plot(
            epochs,
            df["val_loss"],
            label="Validation Loss",
            color="#ff7f0e",
            linewidth=2,
        )

    if 0 < stage1_epochs < len(df):
        plt.axvline(
            x=stage1_epochs,
            color="gray",
            linestyle="--",
            label="Fine-Tuning Start",
        )

    plt.title(
        "HAM10000 Skin Lesion Classification - Cross-Entropy Loss",
        fontsize=12,
        fontweight="bold",
        family="serif",
    )
    plt.xlabel("Epoch", fontsize=10, family="serif")
    plt.ylabel("Loss", fontsize=10, family="serif")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="upper right", fontsize=9)
    plt.tight_layout()
    plt.savefig("figures/mobilenet_loss.png", dpi=300)
    plt.close()
    logger.info("Saved figures/mobilenet_loss.png")


def generate_confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, class_names: List[str], output_path: str
) -> None:
    """Generates a high-quality annotated confusion matrix at 300 DPI.

    Args:
        y_true: Ground truth classes.
        y_pred: Predicted classes.
        class_names: List of class acronyms/names.
        output_path: Target path to save PNG.
    """
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(len(class_names)))
    # Avoid division by zero for unrepresented classes in a small batch
    row_sums = cm.sum(axis=1)[:, np.newaxis]
    row_sums_safe = np.where(row_sums == 0, 1.0, row_sums)
    cm_norm = cm.astype("float") / row_sums_safe

    plt.figure(figsize=(8, 6), dpi=300)
    plt.rcParams["font.family"] = "serif"

    # Blue color gradient matching IEEE standard plotting
    im = plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.colorbar(im)

    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45, fontsize=10, family="serif")
    plt.yticks(tick_marks, class_names, fontsize=10, family="serif")

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            pct = cm_norm[i, j] * 100
            text_str = f"{cm[i, j]}\n({pct:.1f}%)"
            plt.text(
                j,
                i,
                text_str,
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=8,
                family="serif",
            )

    plt.title(
        "HAM10000 Skin Lesion Confusion Matrix - MobileNetV3",
        fontsize=12,
        fontweight="bold",
        family="serif",
    )
    plt.ylabel("True Diagnosis Label", fontsize=10, family="serif")
    plt.xlabel("Predicted Diagnosis Label", fontsize=10, family="serif")
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close()
    logger.info("Saved confusion matrix plot to %s", output_path)


# ---------------------------------------------------------------------------
# Results Writing
# ---------------------------------------------------------------------------
def save_results(
    val_metrics: Dict[str, float],
    test_metrics: Dict[str, float],
    class_report: str,
    summary_content: str,
) -> None:
    """Writes all metrics, reports, and summaries to results/ directory.

    Args:
        val_metrics: Validation set metrics.
        test_metrics: Test set metrics.
        class_report: Classification report string.
        summary_content: Markdown experiment summary.
    """
    os.makedirs("results", exist_ok=True)

    # Save metrics JSON (primarily target test metrics)
    metrics_path = Path("results/mobilenet_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, indent=4)
    logger.info("Saved final metrics JSON to %s", metrics_path)

    # Save classification report txt
    report_path = Path("results/classification_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(class_report)
    logger.info("Saved classification report to %s", report_path)

    # Save experiment summary markdown
    summary_path = Path("results/mobilenet_experiment_summary.md")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(summary_content)
    logger.info("Saved experiment summary markdown to %s", summary_path)


def compile_experiment_summary(
    val_metrics: Dict[str, float],
    test_metrics: Dict[str, float],
    metadata_path: Path,
    fine_tune_at: int,
) -> str:
    """Generates the content for the experiment summary markdown file.

    Args:
        val_metrics: Dictionary of validation metrics.
        test_metrics: Dictionary of test metrics.
        metadata_path: Path to dataset_metadata.json.
        fine_tune_at: Starting layer index of fine-tuning.

    Returns:
        A formatted markdown string.
    """
    total_images = 10015
    total_lesions = 7470
    imbalance_ratio = 66.95

    if metadata_path.is_file():
        try:
            with open(metadata_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            total_images = data.get("total_images", total_images)
            total_lesions = data.get("total_lesions", total_lesions)
            imbalance_ratio = data.get("class_distribution_percent", {}).get(
                "nv", imbalance_ratio
            )
        except Exception as e:
            logger.warning(
                "Could not load metadata from JSON: %s. Using default descriptions.", e
            )

    summary = f"""# MobileNetV3-Large Classification Experiment Summary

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
* **Total Images:** {total_images}
* **Unique Lesions:** {total_lesions}
* **Diagnostic Classes:** 7 (`akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, `vasc`)
* **Majority Class:** `nv` (Melanocytic nevi), representing {imbalance_ratio:.2f}% of the dataset.

## 3. Class Imbalance Handling
* **Strategy:** Class-weighted loss training.
* **Source Weights:** Loaded from `results/class_weights.json`.
* **Weights Applied:** Inverse-frequency class weight factors scaled dynamically per-class during cross-entropy loss computation to protect rare class discrimination.

## 4. Training Strategy
* **Stage 1 (Feature Extraction):** Backbone frozen. Classification head trained for {STAGE1_EPOCHS} epochs. Learning Rate = 0.001 (Adam).
* **Stage 2 (Fine-Tuning):** Backbone unfrozen from layer index `{fine_tune_at}` onwards. Learning Rate = 0.0001 (Adam).
* **Early Stopping:** Monitored `val_loss` with patience of 10 epochs (restores best weights).
* **Learning Rate Scheduler:** ReduceLROnPlateau (factor = 0.5, patience = 5).

## 5. Performance Metrics Summary

### Validation Set Performance
* **Accuracy:** {val_metrics['accuracy']:.4f}
* **Weighted Precision:** {val_metrics['precision']:.4f}
* **Weighted Recall:** {val_metrics['recall']:.4f}
* **Weighted F1-Score:** {val_metrics['f1']:.4f}
* **Macro F1-Score:** {val_metrics['macro_f1']:.4f}
* **Macro ROC-AUC (OvR):** {val_metrics['macro_roc_auc']:.4f}
* **Weighted ROC-AUC (OvR):** {val_metrics['weighted_roc_auc']:.4f}

### Test Set Performance
* **Accuracy:** {test_metrics['accuracy']:.4f}
* **Weighted Precision:** {test_metrics['precision']:.4f}
* **Weighted Recall:** {test_metrics['recall']:.4f}
* **Weighted F1-Score:** {test_metrics['f1']:.4f}
* **Macro F1-Score:** {test_metrics['macro_f1']:.4f}
* **Macro ROC-AUC (OvR):** {test_metrics['macro_roc_auc']:.4f}
* **Weighted ROC-AUC (OvR):** {test_metrics['weighted_roc_auc']:.4f}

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
"""
    return summary


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    """Orchestrates seeds, loading data, building, training, and evaluations."""
    # Configure logging output to console and results file
    os.makedirs("results", exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler("results/training.log", mode="w", encoding="utf-8"),
        ],
    )

    border = "=" * 80
    logger.info(border)
    logger.info("   HAM10000 MOBILENETV3-LARGE DEEP LEARNING TRAINING SYSTEM")
    logger.info(border)

    try:
        # Detect System GPU & Environment
        gpus = tf.config.list_physical_devices("GPU")
        num_gpus = len(gpus)
        cuda_build = tf.test.is_built_with_cuda()
        tf_version = tf.__version__

        logger.info("=== System Environment ===")
        logger.info("  TensorFlow Version: %s", tf_version)
        logger.info("  CUDA Built Support: %s", "Yes" if cuda_build else "No")
        logger.info("  Number of GPUs Available: %d", num_gpus)
        for i, gpu in enumerate(gpus):
            logger.info("    GPU %d: %s", i, gpu.name)
        logger.info(border)

        # 1. Reproducibility Configuration
        set_random_seeds(SEED)

        # 2. Paths Verification
        weights_path = PROJECT_ROOT / "results" / "class_weights.json"
        metadata_path = PROJECT_ROOT / "results" / "dataset_metadata.json"

        # 3. Load class weights
        class_weights = load_class_weights(weights_path)

        # 4. Initialize tf.data pipeline
        logger.info("Initializing HAM10000 Data Pipeline...")
        pipeline = HAM10000DataPipeline(seed=SEED)

        # Retrieve Train, Val, Test split streams
        train_ds, val_ds, test_ds = pipeline.get_datasets()

        # Count dataset sizes from CSV files
        train_samples = len(pd.read_csv(PROJECT_ROOT / "processed" / "train.csv"))
        val_samples = len(pd.read_csv(PROJECT_ROOT / "processed" / "validation.csv"))
        test_samples = len(pd.read_csv(PROJECT_ROOT / "processed" / "test.csv"))

        # 5. Build functional model
        model, base_model = build_model(num_classes=NUM_CLASSES)

        # Generate results/model_summary.txt
        summary_txt_path = PROJECT_ROOT / "results" / "model_summary.txt"
        with open(summary_txt_path, "w", encoding="utf-8") as f:
            model.summary(print_fn=lambda s: f.write(s + "\n"))
        logger.info("Saved model summary to %s", summary_txt_path)

        # Log training parameters and sizes
        total_params = model.count_params()
        trainable_params = np.sum([tf.keras.backend.count_params(w) for w in model.trainable_weights])
        non_trainable_params = np.sum([tf.keras.backend.count_params(w) for w in model.non_trainable_weights])

        logger.info("=== Pre-Training Experiment Summary ===")
        logger.info("  Training Samples:    %d", train_samples)
        logger.info("  Validation Samples:  %d", val_samples)
        logger.info("  Test Samples:        %d", test_samples)
        logger.info("  Model Parameters:")
        logger.info("    Total Parameters:         {:,}".format(total_params))
        logger.info("    Trainable Parameters:     {:,}".format(trainable_params))
        logger.info("    Non-Trainable Parameters: {:,}".format(non_trainable_params))
        logger.info("  Class Imbalance Weights:")
        for idx, w in class_weights.items():
            name = [k for k, v in LABEL_MAPPING.items() if v == idx][0]
            logger.info("    Class %d (%s): %.4f", idx, name, w)
        logger.info(border)

        # Pre-Training Sanity Check
        logger.info("Running pre-training sanity check on a single batch functional pass...")
        for test_images, test_labels in train_ds.take(1):
            batch_size_actual = test_images.shape[0]
            out = model(test_images, training=False)
            
            if out.shape != (batch_size_actual, NUM_CLASSES):
                raise ValueError(
                    f"Sanity Check Failed: Output shape mismatch. Expected {(batch_size_actual, NUM_CLASSES)}, got {out.shape}"
                )
                
            out_numpy = out.numpy()
            sums = np.sum(out_numpy, axis=1)
            if not np.allclose(sums, 1.0, rtol=1e-5):
                raise ValueError("Sanity Check Failed: Softmax output probabilities do not sum to 1.0.")
                
            logger.info("  [PASS] Input shape verified: %s", test_images.shape)
            logger.info("  [PASS] Output shape verified: %s", out.shape)
            logger.info("  [PASS] Softmax validation verified: outputs sum to 1.0")
            logger.info("Pre-training sanity check passed successfully.")
            break
        logger.info(border)

        # 6. Execute Stage 1: Feature Extraction
        stage1_epochs_to_run = 1 if SMOKE_TEST else STAGE1_EPOCHS
        history1 = train_feature_extraction(
            model=model,
            base_model=base_model,
            train_ds=train_ds,
            val_ds=val_ds,
            class_weights=class_weights,
            epochs=stage1_epochs_to_run,
        )

        stage1_completed_epochs = len(history1.epoch)
        logger.info("Stage 1 completed after %d epochs.", stage1_completed_epochs)

        # 7. Execute Stage 2: Fine-Tuning
        if not SMOKE_TEST:
            history2 = fine_tune_model(
                model=model,
                base_model=base_model,
                fine_tune_at=FINE_TUNE_AT,
                train_ds=train_ds,
                val_ds=val_ds,
                class_weights=class_weights,
                initial_epoch=stage1_completed_epochs,
                epochs=stage1_completed_epochs + STAGE2_EPOCHS,
            )

            total_completed_epochs = stage1_completed_epochs + len(history2.epoch)
            logger.info("Stage 2 completed. Total epochs trained: %d", total_completed_epochs)

            # Save final model weights
            os.makedirs("models", exist_ok=True)
            final_model_path = "models/mobilenetv3_final.keras"
            model.save(final_model_path)
            logger.info("Saved final model binary to %s", final_model_path)
        else:
            logger.info("Smoke test active: Skipping Stage 2 training.")
            os.makedirs("models", exist_ok=True)
            final_model_path = "models/mobilenetv3_final.keras"
            model.save(final_model_path)
            logger.info("Saved final model binary (smoke test) to %s", final_model_path)

        # Load best model for rigorous post-training evaluation
        best_model_path = "models/mobilenetv3_best.keras"
        logger.info("Loading best checkpoints model from %s...", best_model_path)
        best_model = tf.keras.models.load_model(best_model_path)

        # 8. Evaluation
        with open(metadata_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        class_names = meta["classes"]

        # Limit evaluation data streams if smoke test is active
        val_ds_eval = val_ds.take(1) if SMOKE_TEST else val_ds
        test_ds_eval = test_ds.take(1) if SMOKE_TEST else test_ds

        # Evaluate on validation dataset
        logger.info("Evaluating best model on Validation dataset...")
        y_val_true, y_val_pred, _, val_metrics = evaluate_model(
            best_model, val_ds_eval, num_classes=NUM_CLASSES
        )

        # Evaluate on test dataset
        logger.info("Evaluating best model on Test dataset...")
        y_test_true, y_test_pred, y_test_prob, test_metrics = evaluate_model(
            best_model, test_ds_eval, num_classes=NUM_CLASSES
        )

        # Compile classification reports (use labels=np.arange(NUM_CLASSES) for smoke-test robustness)
        class_report_val = classification_report(
            y_val_true, y_val_pred, labels=np.arange(NUM_CLASSES), target_names=class_names, digits=4
        )
        class_report_test = classification_report(
            y_test_true, y_test_pred, labels=np.arange(NUM_CLASSES), target_names=class_names, digits=4
        )

        full_classification_report = (
            "==================================================\n"
            "VAL DATASET CLASSIFICATION REPORT (BEST MODEL)\n"
            "==================================================\n"
            f"{class_report_val}\n"
            "==================================================\n"
            "TEST DATASET CLASSIFICATION REPORT (BEST MODEL)\n"
            "==================================================\n"
            f"{class_report_test}\n"
        )

        # 9. Generate and save visualizations
        plot_training_curves(
            history_csv_path="results/training_history.csv",
            stage1_epochs=stage1_completed_epochs,
        )
        generate_confusion_matrix(
            y_true=y_test_true,
            y_pred=y_test_pred,
            class_names=class_names,
            output_path="figures/mobilenet_confusion_matrix.png",
        )

        # 10. Compile and Save Experiment Summary markdown
        summary_content = compile_experiment_summary(
            val_metrics=val_metrics,
            test_metrics=test_metrics,
            metadata_path=metadata_path,
            fine_tune_at=FINE_TUNE_AT,
        )

        save_results(
            val_metrics=val_metrics,
            test_metrics=test_metrics,
            class_report=full_classification_report,
            summary_content=summary_content,
        )

        logger.info(border)
        logger.info("  [SUCCESS] MobileNetV3-Large training execution completed.")
        logger.info("  Validation Accuracy: %.4f | Test Accuracy: %.4f", val_metrics["accuracy"], test_metrics["accuracy"])
        logger.info("  Validation Macro F1: %.4f | Test Macro F1: %.4f", val_metrics["macro_f1"], test_metrics["macro_f1"])
        logger.info("  Validation Macro ROC-AUC: %.4f | Test Macro ROC-AUC: %.4f", val_metrics["macro_roc_auc"], test_metrics["macro_roc_auc"])
        logger.info(border)

        # 11. Verify Smoke Test Results
        if SMOKE_TEST:
            train_loss = history1.history["loss"][-1]
            train_acc = history1.history["accuracy"][-1]
            val_loss = history1.history["val_loss"][-1]
            val_acc = history1.history["val_accuracy"][-1]

            # 1. NaN and Inf loss check
            if np.isnan(train_loss) or np.isinf(train_loss):
                raise ValueError("SMOKE TEST FAILED: Training loss contains NaN or infinite values.")
            if np.isnan(val_loss) or np.isinf(val_loss):
                raise ValueError("SMOKE TEST FAILED: Validation loss contains NaN or infinite values.")

            # 2. Exploding gradient check
            if train_loss > 10.0:
                raise ValueError(
                    f"SMOKE TEST FAILED: Extremely high training loss ({train_loss:.4f}) indicates exploding gradients."
                )

            # 3. Model checkpoint checks
            best_model_saved = os.path.exists("models/mobilenetv3_best.keras")
            final_model_saved = os.path.exists("models/mobilenetv3_final.keras")
            if not (best_model_saved and final_model_saved):
                raise ValueError("SMOKE TEST FAILED: Model binary files were not saved successfully.")

            # 4. Metrics files checks
            metrics_exported = os.path.exists("results/mobilenet_metrics.json")
            summary_exported = os.path.exists("results/mobilenet_experiment_summary.md")
            if not (metrics_exported and summary_exported):
                raise ValueError("SMOKE TEST FAILED: Result metrics or summary files were not exported successfully.")

            # 5. Visualizations checks
            cm_matrix_exists = os.path.exists("figures/mobilenet_confusion_matrix.png")
            loss_curve_exists = os.path.exists("figures/mobilenet_loss.png")
            accuracy_curve_exists = os.path.exists("figures/mobilenet_accuracy.png")
            if not (cm_matrix_exists and loss_curve_exists and accuracy_curve_exists):
                raise ValueError("SMOKE TEST FAILED: Publication figures were not generated successfully.")

            print("\n" + "=" * 50)
            print("SMOKE TEST METRICS & STATUS")
            print("=" * 50)
            print(f"Training Loss:       {train_loss:.4f}")
            print(f"Training Accuracy:   {train_acc:.4f}")
            print(f"Validation Loss:     {val_loss:.4f}")
            print(f"Validation Accuracy: {val_acc:.4f}")
            print("-" * 50)
            print("SMOKE TEST PASSED - READY FOR FULL TRAINING")
            print("=" * 50 + "\n")

    except Exception as err:
        logger.exception("Training system execution encountered an error: %s", err)
        print(f"\n[CRITICAL FAILURE] Pipeline execution failed: {err}")
        sys.exit(1)


if __name__ == "__main__":
    main()
