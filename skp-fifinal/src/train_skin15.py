"""
XDerma - Production-Ready 15-Class Skin Condition Classification System
========================================================================

Model: EfficientNetB0
Dataset: 15-Class Skin Conditions (Acne, Melanoma, Nevus, etc.)
Explainability: Grad-CAM Visualization

This script implements:
1. GPU growth detection and mixed precision configuration.
2. Moderate data augmentation and EfficientNet preprocessing.
3. tf.data pipeline loading directly from folders (no cache memory overflow).
4. Stage 1: Feature Extraction (5 epochs, frozen backbone, learning rate 1e-4).
5. Stage 2: Fine-Tuning (25 epochs, unfrozen backbone, learning rate 1e-5).
6. Post-training evaluation using sklearn metrics (Precision, Recall, F1, Confusion Matrix).
7. Top-1 and Top-3 accuracy calculations.
8. Generation of 5 correct and 5 incorrect prediction Grad-CAM examples.
9. Auto-generation of model metadata, metrics, class names, and experiment summary.
"""

import argparse
import datetime
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Tuple, Dict, List, Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import mixed_precision
from tensorflow.keras.applications.efficientnet import preprocess_input

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

# Setup Logger
logger = logging.getLogger("train_skin15")

# Set random seed for reproducibility
SEED = 42

def setup_environment() -> Tuple[bool, str]:
    """Detects GPUs, configures memory growth, and prints system information.
    
    Returns:
        A tuple of (cuda_enabled, gpu_name).
    """
    tf_version = tf.__version__
    gpus = tf.config.list_physical_devices("GPU")
    num_gpus = len(gpus)
    cuda_build = tf.test.is_built_with_cuda()
    cuda_enabled = cuda_build and num_gpus > 0
    gpu_name = gpus[0].name if num_gpus > 0 else "None"

    print("\n" + "=" * 80)
    print("   XDERMA - SYSTEM ENVIRONMENT INITIALIZATION")
    print("=" * 80)
    print(f"TensorFlow Version:       {tf_version}")
    print(f"CUDA Build Support:       {'Yes' if cuda_build else 'No'}")
    print(f"Number of GPUs Detected:  {num_gpus}")

    for i, gpu in enumerate(gpus):
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
            print(f"  GPU {i}: {gpu.name} (Memory Growth Enabled)")
        except Exception as e:
            print(f"  GPU {i}: {gpu.name} (Error setting memory growth: {e})")
    print("=" * 80 + "\n")

    # Set mixed precision policy
    policy = mixed_precision.Policy("mixed_float16")
    mixed_precision.set_global_policy(policy)
    print(f"Mixed Precision Policy: {policy.name} enabled.\n")
    
    return cuda_enabled, gpu_name

def count_images_in_dir(directory: str) -> int:
    """Counts the total number of images (PNG, JPG, JPEG) in a directory recursively."""
    try:
        total = 0
        for root, _, files in os.walk(directory):
            for f in files:
                if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                    total += 1
        return total
    except Exception as e:
        logger.warning(f"Could not count files in {directory}: {e}")
        return 0

def format_duration(seconds: float) -> str:
    """Formats a duration in seconds into a human-readable string."""
    seconds = int(seconds)
    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    secs = seconds % 60
    parts = []
    if hours > 0:
        parts.append(f"{hours} hour{'s' if hours > 1 else ''}")
    if minutes > 0 or hours > 0:
        parts.append(f"{minutes} minute{'s' if minutes > 1 else ''}")
    parts.append(f"{secs} second{'s' if secs != 1 else ''}")
    return " ".join(parts)

def get_datasets(
    train_dir: str, 
    val_dir: str, 
    image_size: Tuple[int, int] = (224, 224), 
    batch_size: int = 8,
    smoke_test: bool = False
) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset, List[str]]:
    """Loads dataset directly from directories and applies preprocessing/augmentation.
    
    Args:
        train_dir: Path to the training dataset folder.
        val_dir: Path to the validation dataset folder.
        image_size: Target image size for model input.
        batch_size: Batch size.
        smoke_test: If True, loads only a small subset of data.
        
    Returns:
        A tuple of (train_ds, val_ds, val_ds_gradcam, class_names).
    """
    logger.info("Loading training dataset from %s", train_dir)
    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        label_mode="int",
        image_size=image_size,
        batch_size=batch_size,
        shuffle=True,
        seed=SEED
    )
    
    logger.info("Loading validation dataset from %s", val_dir)
    raw_val_ds = tf.keras.utils.image_dataset_from_directory(
        val_dir,
        label_mode="int",
        image_size=image_size,
        batch_size=batch_size,
        shuffle=False,
        seed=SEED
    )

    class_names = train_ds.class_names
    logger.info("Found %d classes: %s", len(class_names), class_names)

    # Save class names to results/class_names.txt
    os.makedirs("results", exist_ok=True)
    with open("results/class_names.txt", "w", encoding="utf-8") as f:
        for name in class_names:
            f.write(f"{name}\n")
    logger.info("Saved discovered class names to results/class_names.txt")

    # Limit dataset sizes if smoke test is active
    if smoke_test:
        logger.info("Smoke test active: Limiting dataset sizes to 2 batches.")
        train_ds = train_ds.take(2)
        raw_val_ds = raw_val_ds.take(2)

    # Moderate data augmentation layers
    aug_layers = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal", seed=SEED, name="aug_flip"),
        tf.keras.layers.RandomRotation(0.1, seed=SEED, name="aug_rotation"),
        tf.keras.layers.RandomZoom(0.1, seed=SEED, name="aug_zoom"),
        tf.keras.layers.RandomContrast(0.1, seed=SEED, name="aug_contrast")
    ], name="data_augmentation")

    # Prefetch and Map Preprocessing Functions
    # Train pipeline maps augmentation then EfficientNet preprocessing
    def preprocess_train_batch(x, y):
        x = aug_layers(x, training=True)
        x = preprocess_input(x)
        return x, y

    # Validation pipeline maps only EfficientNet preprocessing for inference
    def preprocess_val_batch(x, y):
        x_prep = preprocess_input(x)
        return x_prep, y

    # Grad-CAM pipeline maps both preprocessed inputs and raw original uint8 images
    def preprocess_val_gradcam_batch(x, y):
        x_prep = preprocess_input(x)
        x_orig = tf.cast(x, tf.uint8)
        return x_prep, x_orig, y

    train_ds = train_ds.map(preprocess_train_batch, num_parallel_calls=tf.data.AUTOTUNE)
    val_ds = raw_val_ds.map(preprocess_val_batch, num_parallel_calls=tf.data.AUTOTUNE)
    val_ds_gradcam = raw_val_ds.map(preprocess_val_gradcam_batch, num_parallel_calls=tf.data.AUTOTUNE)

    # Add prefetch autotuning (Never use dataset.cache() without a file path)
    train_ds = train_ds.prefetch(buffer_size=tf.data.AUTOTUNE)
    val_ds = val_ds.prefetch(buffer_size=tf.data.AUTOTUNE)
    val_ds_gradcam = val_ds_gradcam.prefetch(buffer_size=tf.data.AUTOTUNE)

    return train_ds, val_ds, val_ds_gradcam, class_names

def build_model(num_classes: int) -> Tuple[tf.keras.Model, tf.keras.Model]:
    """Builds EfficientNetB0 classification model with functional API.
    
    Args:
        num_classes: Number of target categories.
        
    Returns:
        A tuple of (full_model, base_model).
    """
    logger.info("Initializing EfficientNetB0 model backbone with weights='imagenet'...")
    base_model = tf.keras.applications.EfficientNetB0(
        input_shape=(224, 224, 3),
        include_top=False,
        weights="imagenet"
    )

    inputs = tf.keras.Input(shape=(224, 224, 3), name="model_input")
    x = base_model(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D(name="head_gap")(x)
    
    x = tf.keras.layers.Dense(256, activation="relu", name="head_dense1")(x)
    x = tf.keras.layers.BatchNormalization(name="head_bn1")(x)
    x = tf.keras.layers.Dropout(0.4, name="head_dropout1")(x)
    
    x = tf.keras.layers.Dense(128, activation="relu", name="head_dense2")(x)
    x = tf.keras.layers.BatchNormalization(name="head_bn2")(x)
    x = tf.keras.layers.Dropout(0.3, name="head_dropout2")(x)
    
    # Softmax output layer must cast explicitly to float32 for mixed precision stability
    outputs = tf.keras.layers.Dense(
        num_classes, 
        activation="softmax", 
        dtype="float32", 
        name="head_predictions"
    )(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="Skin15_EfficientNetB0")
    logger.info("Functional classification model built successfully.")
    return model, base_model

def build_gradcam_helper_models(model: tf.keras.Model) -> Tuple[tf.keras.Model, tf.keras.Model]:
    """Builds helper models to extract activations and propagate classification head cleanly."""
    base_model = None
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model) or (hasattr(layer, "layers") and "efficientnet" in layer.name):
            base_model = layer
            break
            
    if base_model is None:
        raise ValueError("Could not locate EfficientNetB0 backbone inside model.")

    # Target final convolutional layer of EfficientNetB0
    conv_layer = base_model.get_layer("top_conv")
    
    # 1. Backbone grad model (inputs -> top_conv output, base output)
    backbone_grad_model = tf.keras.Model(
        inputs=base_model.inputs,
        outputs=[conv_layer.output, base_model.output]
    )

    # 2. Classification head model (base output shape -> predictions)
    head_input = tf.keras.Input(shape=base_model.output_shape[1:])
    x = head_input
    
    base_idx = model.layers.index(base_model)
    for i in range(base_idx + 1, len(model.layers)):
        layer = model.layers[i]
        if i == len(model.layers) - 1:
            dense_layer = tf.keras.layers.Dense(
                units=layer.units,
                activation="linear",
                dtype="float32",
                name="head_predictions_logits"
            )
            x = dense_layer(x)
            dense_layer.set_weights(layer.get_weights())
        else:
            if 'bn' in layer.name.lower() or 'batch_normalization' in layer.name.lower() or 'dropout' in layer.name.lower():
                x = layer(x, training=False)
            else:
                x = layer(x)
        
    head_model = tf.keras.Model(inputs=head_input, outputs=x)
    return backbone_grad_model, head_model

def get_gradcam_overlay(
    backbone_grad_model: tf.keras.Model,
    head_model: tf.keras.Model,
    preprocessed_img: tf.Tensor,
    original_img: np.ndarray,
    class_idx: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Generates the Grad-CAM color heatmap and superimposed overlay for a single image.
    
    Args:
        backbone_grad_model: Model mapping backbone inputs to [top_conv_output, backbone_output].
        head_model: Model mapping backbone outputs to final predictions.
        preprocessed_img: Preprocessed input tensor of shape (1, 224, 224, 3).
        original_img: Unnormalized original RGB image array of shape (H, W, 3) (uint8).
        class_idx: Target index to explain.
        
    Returns:
        A tuple of (heatmap_rgb, overlay_rgb) containing the visual arrays.
    """
    with tf.GradientTape() as tape:
        conv_outputs, base_outputs = backbone_grad_model(preprocessed_img, training=False)
        tape.watch(conv_outputs)
        predictions = head_model(base_outputs, training=False)
        loss = predictions[:, class_idx]

    # Get gradients of loss with respect to top conv activation outputs
    grads = tape.gradient(loss, conv_outputs)
    
    # Average gradients spatially (neuron importance weights)
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))
    
    # Compute weighted sum of forward activation maps
    cam = tf.reduce_sum(tf.multiply(weights, conv_outputs[0]), axis=-1)
    
    # Apply ReLU to focus on positive influences
    cam = tf.maximum(cam, 0.0)
    
    # Scale to [0, 1] range
    cam_max = tf.reduce_max(cam)
    if cam_max > 0.0:
        cam = cam / cam_max
        
    cam = tf.cast(cam, tf.float32).numpy()

    # Build blended overlay and colorized heatmap using OpenCV
    h, w = original_img.shape[:2]
    heatmap = cv2.resize(cam, (w, h), interpolation=cv2.INTER_LINEAR)
    heatmap_uint8 = np.uint8(255 * heatmap)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
    
    overlay = cv2.addWeighted(original_img, 0.6, heatmap_rgb, 0.4, 0)
    return heatmap_rgb, overlay

def run_gradcam_generation(
    model: tf.keras.Model, 
    val_ds_gradcam: tf.data.Dataset, 
    class_names: List[str], 
    num_correct_target: int = 5, 
    num_incorrect_target: int = 5
) -> Tuple[int, int]:
    """Extracts predictions and generates up to 5 correct and 5 incorrect Grad-CAM samples.
    
    Args:
        model: Best checkpoint model.
        val_ds_gradcam: Grad-CAM validation dataset containing preprocessed and original images.
        class_names: List of class labels.
        num_correct_target: Target count of correct predictions to save.
        num_incorrect_target: Target count of incorrect predictions to save.
        
    Returns:
        A tuple of (correct_saved, incorrect_saved).
    """
    logger.info("Executing Grad-CAM sample generation on validation dataset...")
    
    # Create output directories
    correct_dir = Path("results/gradcam/correct")
    incorrect_dir = Path("results/gradcam/incorrect")
    correct_dir.mkdir(parents=True, exist_ok=True)
    incorrect_dir.mkdir(parents=True, exist_ok=True)

    # Build helper models once to avoid rebuilding inside the loop
    backbone_grad_model, head_model = build_gradcam_helper_models(model)

    correct_count = 0
    incorrect_count = 0

    for x_prep_batch, x_orig_batch, y_batch in val_ds_gradcam:
        preds_batch = model.predict(x_prep_batch, verbose=0)
        y_pred_batch = np.argmax(preds_batch, axis=1)
        y_true_batch = y_batch.numpy().astype(int)

        for i in range(len(y_true_batch)):
            true_idx = y_true_batch[i]
            pred_idx = y_pred_batch[i]
            
            original_img = x_orig_batch[i].numpy()
            preprocessed_single = tf.expand_dims(x_prep_batch[i], axis=0)

            # Generate and save correct examples
            if true_idx == pred_idx and correct_count < num_correct_target:
                try:
                    heatmap, overlay = get_gradcam_overlay(
                        backbone_grad_model, head_model, preprocessed_single, original_img, true_idx
                    )
                    
                    idx_str = f"sample_{correct_count + 1}"
                    cv2.imwrite(str(correct_dir / f"{idx_str}_original.png"), cv2.cvtColor(original_img, cv2.COLOR_RGB2BGR))
                    cv2.imwrite(str(correct_dir / f"{idx_str}_heatmap.png"), cv2.cvtColor(heatmap, cv2.COLOR_RGB2BGR))
                    cv2.imwrite(str(correct_dir / f"{idx_str}_overlay.png"), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
                    
                    with open(correct_dir / f"{idx_str}_details.json", "w", encoding="utf-8") as f:
                        json.dump({
                            "class": class_names[true_idx],
                            "probability": float(preds_batch[i][true_idx])
                        }, f, indent=4)
                        
                    correct_count += 1
                    logger.info("Saved correct Grad-CAM prediction example %d", correct_count)
                except Exception as e:
                    logger.warning("Failed to generate correct Grad-CAM example: %s", e)

            # Generate and save incorrect examples
            elif true_idx != pred_idx and incorrect_count < num_incorrect_target:
                try:
                    heatmap, overlay = get_gradcam_overlay(
                        backbone_grad_model, head_model, preprocessed_single, original_img, pred_idx
                    )
                    
                    idx_str = f"sample_{incorrect_count + 1}"
                    cv2.imwrite(str(incorrect_dir / f"{idx_str}_original.png"), cv2.cvtColor(original_img, cv2.COLOR_RGB2BGR))
                    cv2.imwrite(str(incorrect_dir / f"{idx_str}_heatmap.png"), cv2.cvtColor(heatmap, cv2.COLOR_RGB2BGR))
                    cv2.imwrite(str(incorrect_dir / f"{idx_str}_overlay.png"), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
                    
                    with open(incorrect_dir / f"{idx_str}_details.json", "w", encoding="utf-8") as f:
                        json.dump({
                            "true_class": class_names[true_idx],
                            "predicted_class": class_names[pred_idx],
                            "probability": float(preds_batch[i][pred_idx])
                        }, f, indent=4)
                        
                    incorrect_count += 1
                    logger.info("Saved incorrect Grad-CAM prediction example %d", incorrect_count)
                except Exception as e:
                    logger.warning("Failed to generate incorrect Grad-CAM example: %s", e)

        # Break early if targets are met
        if correct_count >= num_correct_target and incorrect_count >= num_incorrect_target:
            break

    logger.info("Grad-CAM generation completed.")
    logger.info("Correct saved: %d", correct_count)
    logger.info("Incorrect saved: %d", incorrect_count)
    return correct_count, incorrect_count

def plot_and_save_history(history_csv_path: str) -> Tuple[float, float, float, float]:
    """Plots validation and training metrics and returns best/final metrics.
    
    Returns:
        Tuple of (best_val_acc, best_val_loss, final_val_acc, final_val_loss)
    """
    df = pd.read_csv(history_csv_path)
    epochs = np.arange(1, len(df) + 1)
    
    plt.rcParams["font.family"] = "serif"
    
    # Plot Accuracy
    plt.figure(figsize=(7, 5), dpi=300)
    plt.plot(epochs, df["accuracy"], label="Train Accuracy", color="#1f77b4", linewidth=2)
    if "val_accuracy" in df.columns:
        plt.plot(epochs, df["val_accuracy"], label="Val Accuracy", color="#ff7f0e", linewidth=2)
    plt.title("XDerma Skin Classification - Model Accuracy", fontsize=12, fontweight="bold")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig("figures/accuracy.png", dpi=300)
    plt.close()
    
    # Plot Loss
    plt.figure(figsize=(7, 5), dpi=300)
    plt.plot(epochs, df["loss"], label="Train Loss", color="#1f77b4", linewidth=2)
    if "val_loss" in df.columns:
        plt.plot(epochs, df["val_loss"], label="Val Loss", color="#ff7f0e", linewidth=2)
    plt.title("XDerma Skin Classification - Loss Curve", fontsize=12, fontweight="bold")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig("figures/loss.png", dpi=300)
    plt.close()
    
    best_val_acc = float(df["val_accuracy"].max()) if "val_accuracy" in df.columns else 0.0
    best_val_loss = float(df["val_loss"].min()) if "val_loss" in df.columns else 0.0
    final_val_acc = float(df["val_accuracy"].iloc[-1]) if "val_accuracy" in df.columns else 0.0
    final_val_loss = float(df["val_loss"].iloc[-1]) if "val_loss" in df.columns else 0.0
    
    return best_val_acc, best_val_loss, final_val_acc, final_val_loss

def evaluate_model_metrics(
    model: tf.keras.Model, 
    val_ds: tf.data.Dataset, 
    class_names: List[str]
) -> Dict[str, Any]:
    """Evaluates the model on validation set using sklearn and computes accuracies."""
    logger.info("Evaluating model metrics on the validation dataset...")
    
    y_true_list = []
    y_prob_list = []
    
    for x_batch, y_batch in val_ds:
        preds = model.predict(x_batch, verbose=0)
        y_prob_list.append(preds)
        y_true_list.append(y_batch.numpy())
        
    y_true = np.concatenate(y_true_list, axis=0).astype(int)
    y_prob = np.concatenate(y_prob_list, axis=0)
    y_pred = np.argmax(y_prob, axis=1)

    top1_accuracy = float(accuracy_score(y_true, y_pred))
    
    top_3_preds = np.argsort(y_prob, axis=1)[:, -3:]
    top3_correct = [y_true[i] in top_3_preds[i] for i in range(len(y_true))]
    top3_accuracy = float(np.mean(top3_correct))

    # Metric safety: use zero_division=0 to prevent warning spams
    macro_precision = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    macro_recall = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    weighted_precision = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
    weighted_recall = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    cm = confusion_matrix(y_true, y_pred, labels=np.arange(len(class_names)))
    
    plt.figure(figsize=(10, 8), dpi=300)
    plt.rcParams["font.family"] = "serif"
    
    row_sums = cm.sum(axis=1)[:, np.newaxis]
    row_sums_safe = np.where(row_sums == 0, 1.0, row_sums)
    cm_norm = cm.astype("float") / row_sums_safe
    
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.colorbar()
    
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=90, fontsize=8)
    plt.yticks(tick_marks, class_names, fontsize=8)
    
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            pct = cm_norm[i, j] * 100
            text_str = f"{cm[i, j]}\n({pct:.1f}%)"
            plt.text(
                j, i, text_str,
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=6
            )
            
    plt.title("XDerma 15-Class Confusion Matrix - EfficientNetB0", fontsize=12, fontweight="bold")
    plt.ylabel("True Skin Condition", fontsize=10)
    plt.xlabel("Predicted Skin Condition", fontsize=10)
    plt.tight_layout()
    plt.savefig("figures/confusion_matrix.png", dpi=300)
    plt.close()
    logger.info("Saved confusion matrix to figures/confusion_matrix.png")

    report_str = classification_report(
        y_true, y_pred, 
        labels=np.arange(len(class_names)), 
        target_names=class_names, 
        digits=4,
        zero_division=0
    )
    
    with open("results/classification_report.txt", "w", encoding="utf-8") as f:
        f.write("==================================================\n")
        f.write("XDERMA 15-CLASS VALIDATION DATASET CLASSIFICATION REPORT\n")
        f.write("==================================================\n")
        f.write(report_str)
    logger.info("Saved classification report to results/classification_report.txt")

    metrics_results = {
        "num_classes": len(class_names),
        "class_names": class_names,
        "top1_accuracy": top1_accuracy,
        "top3_accuracy": top3_accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "weighted_precision": weighted_precision,
        "weighted_recall": weighted_recall,
        "weighted_f1": weighted_f1
    }
    
    with open("results/metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_results, f, indent=4)
    logger.info("Saved metrics JSON to results/metrics.json")

    return metrics_results

def compile_and_write_summary(
    metrics: Dict[str, Any], 
    best_val_accuracy: float,
    tensorflow_version: str,
    s1_seconds: float,
    s2_seconds: float,
    total_seconds: float
) -> None:
    """Compiles the final markdown experiment summary file."""
    limitations_section = (
        "## Model Scope and Limitations\n\n"
        "This AI system was trained using publicly available skin image datasets collected from multiple sources. "
        "Prediction performance may vary depending on image quality, lighting conditions, camera characteristics, "
        "skin tone diversity, image resolution, and conditions not represented in the training data. "
        "The system is intended for educational, research, and decision-support purposes only."
    )

    summary_content = f"""# XDerma Skin Condition Classification Experiment Summary

This document summarizes the development, training stages, and evaluation performance of the **XDerma** 15-class skin condition classification system using the **EfficientNetB0** architecture on 224x224 input images.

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
* **Diagnostic Classes:** 15 ({', '.join(metrics['class_names'])})
* **Balanced Dataset:** Yes, standard cross-entropy optimization applied. No weights or SMOTE applied.

## 3. Two-Stage Training Strategy
* **Stage 1 (Feature Extraction):** Backbone frozen (`base_model.trainable = False`). Head trained for 5 epochs. Learning Rate = 1e-4 (Adam).
* **Stage 2 (Fine-Tuning):** Backbone unfrozen (`base_model.trainable = True` with `BatchNormalization` layers forced to frozen state). Trained for 25 epochs. Learning Rate = 1e-5 (Adam).
* **Early Stopping:** Monitored `val_loss` with patience of 5 epochs (restores best weights).
* **Learning Rate Scheduler:** ReduceLROnPlateau (factor = 0.5, patience = 3).

## 4. Training Execution Times
* **Stage 1 Duration:** {format_duration(s1_seconds)}
* **Stage 2 Duration:** {format_duration(s2_seconds)}
* **Total Training Duration:** {format_duration(total_seconds)}

## 5. Performance Metrics Summary

### Validation Set Performance
* **Top-1 Validation Accuracy (Best Checkpoint):** {best_val_accuracy:.4%}
* **Top-3 Validation Accuracy:** {metrics['top3_accuracy']:.4%}
* **Macro Precision:** {metrics['macro_precision']:.4f}
* **Macro Recall:** {metrics['macro_recall']:.4f}
* **Macro F1-Score:** {metrics['macro_f1']:.4f}
* **Weighted Precision:** {metrics['weighted_precision']:.4f}
* **Weighted Recall:** {metrics['weighted_recall']:.4f}
* **Weighted F1-Score:** {metrics['weighted_f1']:.4f}

## 6. Explainability Visualization
* Gradient-weighted Class Activation Mapping (Grad-CAM) was run on the best model checkpoint.
* Up to 5 correct predictions and 5 incorrect predictions were exported for clinical auditing.
* Artifacts saved in `results/gradcam/correct/` and `results/gradcam/incorrect/`.

---

{limitations_section}

---
*Document compiled dynamically on {datetime.date.today().isoformat()} under TensorFlow {tensorflow_version}.*
"""
    with open("results/experiment_summary.md", "w", encoding="utf-8") as f:
        f.write(summary_content)
    logger.info("Saved experiment summary to results/experiment_summary.md")

def train_pipeline(args, batch_size: int) -> Dict[str, Any]:
    """Runs the two-stage training pipeline with the specified batch size."""
    checkpoint_path = "models/skin15_best.keras"

    # Set up datasets
    train_ds, val_ds, val_ds_gradcam, class_names = get_datasets(
        train_dir=args.train_dir,
        val_dir=args.val_dir,
        image_size=(224, 224),
        batch_size=batch_size,
        smoke_test=args.smoke_test
    )

    # Build model
    model, base_model = build_model(num_classes=len(class_names))

    # Set up callbacks
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
        verbose=1
    )
    lr_decay = tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        verbose=1
    )
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        filepath=checkpoint_path,
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    )

    stage1_epochs = 1 if args.smoke_test else 5
    stage2_epochs = 1 if args.smoke_test else 25

    # =======================================================================
    # STAGE 1: FEATURE EXTRACTION
    # =======================================================================
    logger.info("=== STAGE 1: FEATURE EXTRACTION (FREEZING BACKBONE) ===")
    base_model.trainable = False
    
    csv_logger_s1 = tf.keras.callbacks.CSVLogger(
        filename="logs/training_history.csv", 
        separator=",", 
        append=False
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"]
    )

    start_s1 = time.time()
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=stage1_epochs,
        callbacks=[early_stop, lr_decay, checkpoint, csv_logger_s1],
        verbose=1
    )
    s1_seconds = time.time() - start_s1
    logger.info("Stage 1 completed in %.2f seconds.", s1_seconds)

    # =======================================================================
    # STAGE 2: FINE-TUNING
    # =======================================================================
    logger.info("=== STAGE 2: FINE-TUNING (UNFREEZING BACKBONE) ===")
    base_model.trainable = True
    
    for layer in base_model.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"]
    )

    csv_logger_s2 = tf.keras.callbacks.CSVLogger(
        filename="logs/training_history.csv", 
        separator=",", 
        append=True
    )

    start_s2 = time.time()
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=stage1_epochs + stage2_epochs,
        initial_epoch=stage1_epochs,
        callbacks=[early_stop, lr_decay, checkpoint, csv_logger_s2],
        verbose=1
    )
    s2_seconds = time.time() - start_s2
    logger.info("Stage 2 completed in %.2f seconds.", s2_seconds)

    # Save final model weights
    final_model_path = "models/skin15_final.keras"
    model.save(final_model_path)
    logger.info("Saved final model weights to %s", final_model_path)

    return {
        "model": model,
        "val_ds": val_ds,
        "val_ds_gradcam": val_ds_gradcam,
        "class_names": class_names,
        "checkpoint_path": checkpoint_path,
        "stage1_seconds": s1_seconds,
        "stage2_seconds": s2_seconds,
        "total_seconds": s1_seconds + s2_seconds
    }

def main() -> None:
    """Orchestrates directory setups, datasets loading, training, evaluations, and Grad-CAM generation."""
    parser = argparse.ArgumentParser(description="XDerma 15-Class Skin Classifier Training System")
    parser.add_argument("--train_dir", type=str, required=True, help="Path to training dataset folder")
    parser.add_argument("--val_dir", type=str, required=True, help="Path to validation dataset folder")
    parser.add_argument("--smoke-test", action="store_true", help="Run a quick 2-batch sanity check training")
    args = parser.parse_args()

    # Automatically create output directories
    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    os.makedirs("figures", exist_ok=True)
    os.makedirs("logs", exist_ok=True)

    # Setup Logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler("logs/training.log", mode="w", encoding="utf-8")
        ]
    )

    border = "=" * 80
    logger.info(border)
    logger.info("       XDERMA - 15-CLASS SKIN CLASSIFICATION TRAINING SYSTEM")
    logger.info(border)

    # Verify input paths exist
    if not os.path.exists(args.train_dir):
        logger.error(f"Training directory not found at: {args.train_dir}")
        sys.exit(1)
    if not os.path.exists(args.val_dir):
        logger.error(f"Validation directory not found at: {args.val_dir}")
        sys.exit(1)

    cuda_enabled, gpu_name = setup_environment()

    # Automatic OOM Fallback Logic
    batch_size = 8
    try:
        results = train_pipeline(args, batch_size=batch_size)
    except Exception as err:
        err_msg = str(err)
        is_oom = (
            isinstance(err, tf.errors.ResourceExhaustedError) or 
            "OOM" in err_msg or 
            "Resource exhausted" in err_msg or 
            "out of memory" in err_msg.lower()
        )
        if is_oom and batch_size == 8:
            logger.warning("GPU OOM encountered with batch size 8. Automatic fallback to batch size 4. Error: %s", err)
            batch_size = 4
            tf.keras.backend.clear_session()
            results = train_pipeline(args, batch_size=batch_size)
        else:
            logger.error("Training execution failed: %s", err)
            raise err

    model = results["model"]
    val_ds = results["val_ds"]
    val_ds_gradcam = results["val_ds_gradcam"]
    class_names = results["class_names"]
    checkpoint_path = results["checkpoint_path"]
    s1_seconds = results["stage1_seconds"]
    s2_seconds = results["stage2_seconds"]
    total_seconds = results["total_seconds"]

    # =======================================================================
    # EVALUATIONS & METRICS
    # =======================================================================
    if os.path.exists(checkpoint_path):
        logger.info("Loading best model weights from %s for evaluation...", checkpoint_path)
        best_model = tf.keras.models.load_model(checkpoint_path)
    else:
        logger.warning("No checkpoint file found at %s. Evaluating active model weights.", checkpoint_path)
        best_model = model

    best_val_accuracy, best_val_loss, final_val_accuracy, final_val_loss = plot_and_save_history("logs/training_history.csv")
    metrics = evaluate_model_metrics(best_model, val_ds, class_names)

    # Count dataset sizes dynamically
    training_images = count_images_in_dir(args.train_dir)
    validation_images = count_images_in_dir(args.val_dir)

    metadata = {
        "tensorflow_version": tf.__version__,
        "cuda_enabled": cuda_enabled,
        "gpu_name": gpu_name,
        "num_classes": len(class_names),
        "class_names": class_names,
        "image_size": 224,
        "batch_size": batch_size,
        "stage1_epochs": 1 if args.smoke_test else 5,
        "stage2_epochs": 1 if args.smoke_test else 25,
        "best_validation_accuracy": best_val_accuracy,
        "best_validation_loss": best_val_loss,
        "top1_accuracy": metrics["top1_accuracy"],
        "top3_accuracy": metrics["top3_accuracy"],
        "macro_precision": metrics["macro_precision"],
        "macro_recall": metrics["macro_recall"],
        "macro_f1": metrics["macro_f1"],
        "weighted_precision": metrics["weighted_precision"],
        "weighted_recall": metrics["weighted_recall"],
        "weighted_f1": metrics["weighted_f1"],
        "stage1_training_seconds": s1_seconds,
        "stage2_training_seconds": s2_seconds,
        "total_training_seconds": total_seconds,
        "training_images": training_images,
        "validation_images": validation_images
    }
    
    with open("results/model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)
    logger.info("Saved model metadata to results/model_metadata.json")

    compile_and_write_summary(
        metrics=metrics, 
        best_val_accuracy=best_val_accuracy, 
        tensorflow_version=tf.__version__,
        s1_seconds=s1_seconds,
        s2_seconds=s2_seconds,
        total_seconds=total_seconds
    )

    # =======================================================================
    # GRAD-CAM PRESENTATIONS
    # =======================================================================
    run_gradcam_generation(
        model=best_model,
        val_ds_gradcam=val_ds_gradcam,
        class_names=class_names,
        num_correct_target=5,
        num_incorrect_target=5
    )

    logger.info(border)
    logger.info(" [SUCCESS] XDERMA TRAINING AND EVALUATION PIPELINE COMPLETED SUCCESSFULLY.")
    logger.info(border)

if __name__ == "__main__":
    main()
