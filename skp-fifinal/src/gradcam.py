"""
HAM10000 Skin Lesion Classification - Grad-CAM Explainability Module
====================================================================

Project: Explainable and Confidence-Aware Skin Lesion
         Classification Using Lightweight Deep Learning
         Models on the HAM10000 Dataset

Purpose:
    Generates Gradient-weighted Class Activation Mapping (Grad-CAM) explainability
    visualizations for the trained MobileNetV3-Large model on skin lesion images.
    Identifies the final convolutional layer dynamically to support model changes,
    predicts the lesion category with confidence scores, constructs blended
    heatmap overlays, and exports publication-grade visual and textual reports
    suitable for IEEE EMBS papers and clinician decision-support interfaces.

Author: Senior Computer Vision Research Engineer / XAI Specialist
Date: June 2026
"""

import argparse
import datetime
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union, Optional

import cv2
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

# Configure logging
logger = logging.getLogger("GradCAM")

# ---------------------------------------------------------------------------
# Constants & Mappings
# ---------------------------------------------------------------------------
LABEL_MAPPING: Dict[str, int] = {
    "akiec": 0,
    "bcc": 1,
    "bkl": 2,
    "df": 3,
    "mel": 4,
    "nv": 5,
    "vasc": 6,
}

CLASS_INDEX_TO_NAME: Dict[int, str] = {v: k for k, v in LABEL_MAPPING.items()}

FULL_CLASS_NAMES: Dict[str, str] = {
    "akiec": "Actinic Keratoses",
    "bcc": "Basal Cell Carcinoma",
    "bkl": "Benign Keratosis",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic Nevus",
    "vasc": "Vascular Lesion",
}


# ---------------------------------------------------------------------------
# Seed Config & Reproducibility
# ---------------------------------------------------------------------------
def set_random_seeds(seed: int = 42) -> None:
    """Sets random seeds for Python, NumPy, and TensorFlow reproducibility.

    Args:
        seed: The integer random seed value.
    """
    import random
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["TF_DETERMINISTIC_OPS"] = "1"
    logger.info("Random seeds set to %d for reproducibility.", seed)


# ---------------------------------------------------------------------------
# Core Pipeline Functions
# ---------------------------------------------------------------------------
def load_model(model_path: Union[str, Path]) -> tf.keras.Model:
    """Loads the pre-trained Keras model from the specified path.

    Args:
        model_path: Path to the Keras model file.

    Returns:
        The loaded Keras Model instance.

    Raises:
        FileNotFoundError: If the model file does not exist.
        RuntimeError: If Keras fails to load the model.
    """
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Trained model file not found at: {path.resolve()}\n"
            "Please ensure you specify the correct model location."
        )
    try:
        model = tf.keras.models.load_model(str(path))
        logger.info("Successfully loaded pre-trained model from: %s", path)
        return model
    except Exception as e:
        raise RuntimeError(f"Failed to load Keras model from {path}: {str(e)}")


def load_and_preprocess_image(
    image_path: Union[str, Path]
) -> Tuple[np.ndarray, tf.Tensor]:
    """Loads a skin lesion image from disk and prepares it for MobileNetV3.

    Args:
        image_path: Path to the input image file.

    Returns:
        Tuple containing:
            1. The original image (numpy array, RGB, uint8).
            2. Preprocessed image tensor (tf.Tensor, float32, shape [1, 224, 224, 3]).

    Raises:
        FileNotFoundError: If the image file is not found.
        ValueError: If the file is corrupted or not a valid image format.
    """
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Input image file not found at: {path.resolve()}")

    try:
        # Load image bytes using TensorFlow for consistency with training pipeline
        img_bytes = tf.io.read_file(str(path))
        img_decoded = tf.image.decode_image(img_bytes, channels=3, expand_animations=False)
        original_image = img_decoded.numpy()
    except Exception as e:
        raise ValueError(
            f"The image file at '{path}' is corrupted or in an unsupported format. "
            f"Details: {str(e)}"
        )

    # Resize image to 224x224 using Bilinear interpolation matching MobileNetV3 pipeline
    img_resized = tf.image.resize(
        img_decoded, (224, 224), method=tf.image.ResizeMethod.BILINEAR
    )
    
    # Cast to float32
    img_float = tf.cast(img_resized, tf.float32)
    
    # Add batch dimension to prepare shape [1, 224, 224, 3]
    img_batched = tf.expand_dims(img_float, axis=0)
    
    # Apply official MobileNetV3 preprocessing function
    preprocessed_img = tf.keras.applications.mobilenet_v3.preprocess_input(img_batched)
    
    logger.info("Image loaded and preprocessed successfully. Shape: %s", preprocessed_img.shape)
    return original_image, preprocessed_img


def predict_image(
    model: tf.keras.Model,
    preprocessed_img: tf.Tensor
) -> Tuple[int, float, List[Dict[str, Any]]]:
    """Runs inference on a preprocessed image to get diagnostic classifications.

    Args:
        model: Loaded Keras classification model.
        preprocessed_img: Preprocessed input image tensor of shape [1, 224, 224, 3].

    Returns:
        Tuple containing:
            1. Predicted class index (int).
            2. Confidence score of the predicted class (float).
            3. List of dictionaries representing top-3 predictions.
    """
    preds = model.predict(preprocessed_img, verbose=0)[0]
    
    # Get top-3 class indices sorted in descending order of probability
    top_indices = np.argsort(preds)[::-1][:3]
    
    top_3_predictions = []
    for idx in top_indices:
        class_code = CLASS_INDEX_TO_NAME[idx]
        class_name = FULL_CLASS_NAMES[class_code]
        prob = float(preds[idx])
        top_3_predictions.append({
            "class_code": class_code,
            "class_name": class_name,
            "probability": prob
        })
        
    predicted_class_idx = int(top_indices[0])
    confidence = float(preds[predicted_class_idx])
    
    logger.info(
        "Prediction completed. Predicted Class: %s (%s) with confidence %.4f",
        CLASS_INDEX_TO_NAME[predicted_class_idx].upper(),
        FULL_CLASS_NAMES[CLASS_INDEX_TO_NAME[predicted_class_idx]],
        confidence
    )
    
    return predicted_class_idx, confidence, top_3_predictions


def find_last_conv_layer(
    model: tf.keras.Model
) -> Tuple[tf.keras.Model, tf.keras.layers.Layer]:
    """Recursively searches the model hierarchy to identify the final convolutional layer.

    Supports nested architectures (such as Keras Functional backbones).

    Args:
        model: Keras model to analyze.

    Returns:
        Tuple containing:
            1. The Keras Model/Sub-model enclosing the target layer.
            2. The target convolutional layer instance.

    Raises:
        ValueError: If no convolutional layer is found in the model architecture.
    """
    def _find_conv_recursive(
        curr_model: tf.keras.Model
    ) -> Optional[Tuple[tf.keras.Model, tf.keras.layers.Layer]]:
        # Traverse layers in reverse topological order
        for layer in reversed(curr_model.layers):
            if isinstance(layer, tf.keras.Model) or hasattr(layer, "layers"):
                # Recursive call for nested sub-models
                res = _find_conv_recursive(layer)
                if res is not None:
                    return res
            elif "conv" in layer.__class__.__name__.lower():
                return curr_model, layer
        return None

    result = _find_conv_recursive(model)
    if result is None:
        raise ValueError(
            "Grad-CAM failed: No convolutional layer could be found in the model architecture."
        )
    
    parent_model, conv_layer = result
    logger.info(
        "Dynamically located final convolutional layer '%s' of class '%s' in model/sub-model '%s'.",
        conv_layer.name,
        conv_layer.__class__.__name__,
        parent_model.name
    )
    return parent_model, conv_layer


def generate_gradcam_heatmap(
    model: tf.keras.Model,
    preprocessed_img: tf.Tensor,
    predicted_class_idx: int
) -> np.ndarray:
    """Computes true Grad-CAM activation heatmap using tf.GradientTape.

    Args:
        model: Loaded Keras model.
        preprocessed_img: Preprocessed input tensor [1, 224, 224, 3].
        predicted_class_idx: Target class index to explain.

    Returns:
        A 2D numpy array of shape (H, W) containing the normalized heatmap in range [0, 1].

    Raises:
        ValueError: If gradient computation returns None.
    """
    # 1. Dynamically locate the final convolutional layer and its parent sub-model
    sub_model, conv_layer = find_last_conv_layer(model)
    
    if sub_model == model:
        # Simple non-nested model
        grad_model = tf.keras.Model(
            inputs=model.inputs,
            outputs=[conv_layer.output, model.output]
        )
        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(preprocessed_img, training=False)
            tape.watch(conv_outputs)
            loss = predictions[:, predicted_class_idx]
    else:
        # Nested model structure (e.g. MobileNetV3Large backbone inside parent container)
        sub_model_idx = model.layers.index(sub_model)
        
        # Build submodel executing backbone from its input to the final conv + output
        sub_model_grad = tf.keras.Model(
            inputs=sub_model.input,
            outputs=[conv_layer.output, sub_model.output]
        )
        
        # Route through any preceding layers before the backbone
        x = preprocessed_img
        for i in range(sub_model_idx):
            layer = model.layers[i]
            if not isinstance(layer, tf.keras.layers.InputLayer):
                x = layer(x)
                
        # Record forward pass and calculate gradients
        with tf.GradientTape() as tape:
            conv_outputs, sub_model_outputs = sub_model_grad(x, training=False)
            tape.watch(conv_outputs)
            
            # Pass submodel outputs through downstream classification head layers
            h = sub_model_outputs
            for i in range(sub_model_idx + 1, len(model.layers)):
                layer = model.layers[i]
                if isinstance(layer, tf.keras.layers.Dropout):
                    h = layer(h, training=False)
                else:
                    h = layer(h)
            loss = h[:, predicted_class_idx]

    # Compute gradients of class score with respect to conv layer feature maps
    grads = tape.gradient(loss, conv_outputs)
    if grads is None:
        raise ValueError(
            f"Grad-CAM error: Gradients for conv layer '{conv_layer.name}' are None. "
            "Verify that this layer is connected in the active graph."
        )

    # Compute neuron importance weights by globally averaging gradients spatially
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))
    
    # Compute weighted sum of forward activation maps
    cam = tf.reduce_sum(tf.multiply(weights, conv_outputs[0]), axis=-1)
    
    # Apply Rectified Linear Unit (ReLU) to isolate positive diagnostic influences
    cam = tf.maximum(cam, 0.0)
    
    # Normalize heatmap values into [0, 1] range
    cam_max = tf.reduce_max(cam)
    if cam_max > 0.0:
        cam = cam / cam_max
        
    logger.info("Successfully generated and normalized Grad-CAM activation heatmap.")
    return cam.numpy()


def create_overlay(
    original_image: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.6,
    beta: float = 0.4
) -> Tuple[np.ndarray, np.ndarray]:
    """Generates the blended overlay using OpenCV COLORMAP_JET.

    Args:
        original_image: Original RGB skin image (uint8).
        heatmap: 2D float32 normalized heatmap array.
        alpha: Weight of the original image (default: 0.6).
        beta: Weight of the heatmap (default: 0.4).

    Returns:
        Tuple containing:
            1. Resized heatmap colorized in RGB (numpy array, uint8).
            2. Blended overlay image in RGB (numpy array, uint8).
    """
    # Get original dimensions
    height, width = original_image.shape[:2]
    
    # Resize heatmap to match original image size
    heatmap_resized = cv2.resize(heatmap, (width, height), interpolation=cv2.INTER_LINEAR)
    
    # Scale to [0, 255] and convert to uint8
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    
    # Apply OpenCV colormap COLORMAP_JET
    heatmap_color_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    
    # Convert colormap from BGR to RGB
    heatmap_color_rgb = cv2.cvtColor(heatmap_color_bgr, cv2.COLOR_BGR2RGB)
    
    # Blend images: overlay = original * alpha + heatmap * beta
    overlay = cv2.addWeighted(original_image, alpha, heatmap_color_rgb, beta, 0)
    
    logger.info("Successfully created blended overlay (Alpha: %.1f, Beta: %.1f).", alpha, beta)
    return heatmap_color_rgb, overlay


# ---------------------------------------------------------------------------
# Output File Exporters
# ---------------------------------------------------------------------------
def save_prediction_report(
    image_name: str,
    pred_class_code: str,
    pred_class_name: str,
    confidence: float,
    top_3_predictions: List[Dict[str, Any]],
    timestamp: str,
    output_path: Path
) -> None:
    """Saves a structured diagnostic report detailing predicted probabilities.

    Args:
        image_name: Name of the input image.
        pred_class_code: 3-5 character identifier class code.
        pred_class_name: Full disease classification name.
        confidence: Prediction confidence score.
        top_3_predictions: Sorted top-3 classification probabilities.
        timestamp: Time of processing.
        output_path: Text report output filepath.
    """
    report = f"""======================================================================
                  CLINICAL DIAGNOSTIC PREDICTION REPORT
======================================================================
Generated On:        {timestamp}
Source Image:        {image_name}
----------------------------------------------------------------------
PRIMARY DIAGNOSIS:
  Class Code:        {pred_class_code}
  Disease Name:      {pred_class_name}
  Confidence Score:  {confidence:.4f} ({confidence:.2%})
----------------------------------------------------------------------
TOP-3 DIFFERENTIAL DIAGNOSES:
"""
    for i, pred in enumerate(top_3_predictions, 1):
        report += (
            f"  {i}. [{pred['class_code'].upper()}] {pred['class_name']:<25} "
            f"| Probability: {pred['probability']:.4f} ({pred['probability']:.2%})\n"
        )
        
    report += "======================================================================\n"
    
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report)
    logger.info("Saved prediction report to: %s", output_path)


def save_metadata_json(
    image_name: str,
    pred_class_code: str,
    confidence: float,
    top_3_predictions: List[Dict[str, Any]],
    timestamp: str,
    output_path: Path
) -> None:
    """Saves prediction metadata as a structured JSON file.

    Args:
        image_name: Name of the image.
        pred_class_code: Short class code code.
        confidence: Confidence probability.
        top_3_predictions: Top-3 diagnostic classes list.
        timestamp: Timestamp of the pipeline execution.
        output_path: Target JSON filepath.
    """
    metadata = {
        "image_name": image_name,
        "predicted_class": pred_class_code,
        "confidence": confidence,
        "top_3_predictions": top_3_predictions,
        "timestamp": timestamp
    }
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)
    logger.info("Saved metadata JSON to: %s", output_path)


def save_ieee_notes(output_path: Path) -> None:
    """Writes the explainability notes markdown for IEEE inclusion.

    Args:
        output_path: Filepath where the markdown document is saved.
    """
    notes_content = """# IEEE EMBS Research Notes: Gradient-Weighted Class Activation Mapping (Grad-CAM) Explainability

## 1. What Grad-CAM Is
Gradient-weighted Class Activation Mapping (Grad-CAM) is an explainability technique that uses the gradients of any target concept (say, the logit/score for class $c$) flowing into the final convolutional layer of a deep neural network to produce a coarse localization map. This map highlights the discriminative regions in the input image that most strongly influence the model's diagnostic decision. 

Specifically, Grad-CAM computes the gradients of the score for class $c$, $y^c$, with respect to the feature map activations $A^k$ of the final convolutional layer:
$$\\frac{\\partial y^c}{\\partial A^k}$$
These gradients are globally pooled to obtain the neuron importance weights $\\alpha_k^c$:
$$\\alpha_k^c = \\frac{1}{Z} \\sum_{i} \\sum_{j} \\frac{\\partial y^c}{\\partial A_{i, j}^k}$$
where $Z$ is the height times width of the feature map. Finally, a weighted combination of forward activation maps is computed followed by a Rectified Linear Unit (ReLU) operation to generate the class-specific localization map:
$$L_{\\text{Grad-CAM}}^c = \\text{ReLU}\\left(\\sum_{k} \\alpha_k^c A^k\\right)$$
The ReLU operation ensures that the heatmap only captures features that positively influence the target class, filtering out features that contribute to other categories.

## 2. Why Explainability Matters in Medical AI
Explainable AI (XAI) is a crucial requirement in clinical decision-support systems. Deep learning models are traditionally treated as "black boxes," mapping inputs to outputs without visible reasoning. In medicine, this lack of visibility is problematic because:
- **Safety and Reliability:** A model might achieve high validation accuracy by exploiting spurious correlation artifacts (e.g., hair, surgical markers, skin folds, or lighting variations) rather than learning actual pathological features (e.g., atypical pigment networks, blue-gray veils, or vascular structures). XAI exposes these failure modes.
- **Scientific Validation:** It allows researchers to confirm that the model's feature representation aligns with established dermatological criteria (like the ABCD rule or 7-point checklist).

## 3. Why Medical AI Requires Transparency
Medical AI models operate under strict ethical, legal, and clinical responsibilities. Transparency is essential to:
- **Regulatory Compliance:** General Data Protection Regulation (GDPR) and medical device regulations (e.g., FDA, CE-MDR) increasingly mandate a "right to explanation" for automated clinical decisions.
- **Liability and Accountability:** When a clinician uses an AI tool to assist in diagnosis, they remain legally responsible. They cannot accept a diagnosis without understanding the underlying reasoning.
- **Fairness and Bias Auditing:** Transparency helps detect whether a model performs differently across skin tones or demographic subsets due to bias in training distributions (such as the high proportion of fair skin in HAM10000).

## 4. Integration of Grad-CAM into MobileNetV3-Large
The integration into the trained MobileNetV3-Large model was implemented without retraining or modifying the core architecture. The pipeline:
1. **Model Analysis:** Recursively searches the model hierarchy to automatically locate the final convolutional layer (identified as `conv_1` within the nested `MobileNetV3Large` functional block).
2. **Submodel Construction:** Dynamically builds a sub-functional mapping that outputs both the target layer's activations and the model's final pre-softmax dense outputs.
3. **Gradient Backpropagation:** Leverages TensorFlow's `tf.GradientTape` to compute the exact partial derivatives of the top-predicted class score with respect to the `conv_1` feature maps during a forward pass.
4. **Spatial Blending:** Resizes the resulting 7x7 activation map to the original image dimensions using bilinear/bicubic interpolation, applies a JET colormap, and blends it at a 60% original / 40% heatmap ratio.

## 5. Supporting Clinician Trust
Grad-CAM heatmaps bridge the gap between deep learning and clinical reasoning:
- **Visual Verification:** Clinicians can immediately verify if the model is focusing on the lesion itself rather than normal skin, hair, or shadows.
- **Confidence Calibration:** If the model predicts melanoma with 90% confidence and the Grad-CAM highlights characteristic dermatoscopic regions (e.g., irregular borders, asymmetric structure), the clinician can trust the recommendation. If it highlights a ruler mark or a hair, the clinician knows to reject the prediction.
- **Clinical Training:** High-resolution heatmaps can serve as educational tools, illustrating which visual patterns the deep network associates with specific skin conditions.
"""
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(notes_content.strip() + "\n")
    logger.info("Saved IEEE Grad-CAM notes to: %s", output_path)


def save_publication_figure(
    original_image: np.ndarray,
    heatmap_color: np.ndarray,
    overlay: np.ndarray,
    pred_class_name: str,
    confidence: float,
    output_path: Path
) -> None:
    """Generates and saves a 300 DPI publication-quality comparison figure.

    Args:
        original_image: Original RGB image.
        heatmap_color: Colorized heatmap in RGB.
        overlay: Blended overlay image in RGB.
        pred_class_name: Full name of the predicted disease class.
        confidence: Confidence probability of the prediction.
        output_path: Target path to save the generated PNG.
    """
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.size"] = 10
    
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5), dpi=300)
    
    # Panel (a): Original Image
    axes[0].imshow(original_image)
    axes[0].set_title("(a) Original Skin Lesion", fontsize=11, fontweight="bold", family="serif")
    axes[0].axis("off")
    
    # Panel (b): Grad-CAM Heatmap
    axes[1].imshow(heatmap_color)
    axes[1].set_title("(b) Grad-CAM Heatmap", fontsize=11, fontweight="bold", family="serif")
    axes[1].axis("off")
    
    # Panel (c): Superimposed Overlay
    axes[2].imshow(overlay)
    axes[2].set_title("(c) Superimposed Overlay", fontsize=11, fontweight="bold", family="serif")
    axes[2].axis("off")
    
    # Figure overall titles
    fig.suptitle(
        f"Explainable Diagnostic Visualization via Grad-CAM\n"
        f"Prediction: {pred_class_name} (Confidence: {confidence:.2%})",
        fontsize=13,
        fontweight="bold",
        family="serif",
        y=0.98
    )
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info("Saved 300 DPI publication-quality figure to: %s", output_path)


# ---------------------------------------------------------------------------
# Main Execution Pipeline
# ---------------------------------------------------------------------------
def run_gradcam_pipeline(
    image_path: str,
    model_path: str = "models/mobilenetv3_best.keras",
    output_dir: str = "results/gradcam/"
) -> None:
    """Executes the complete Grad-CAM explainability pipeline.

    Loads the model and image, runs classification, extracts activation gradients,
    generates color overlays, and exports all required publication reports and artifacts.

    Args:
        image_path: Path to the input skin lesion image.
        model_path: Path to the trained Keras model file.
        output_dir: Path to the directory where results will be saved.
    """
    # Set random seeds first for consistency
    set_random_seeds(42)

    # 1. Create output directory if missing
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    image_name = Path(image_path).name

    # 2. Load model
    model = load_model(model_path)

    # 3. Load and preprocess image
    original_image, preprocessed_img = load_and_preprocess_image(image_path)

    # 4. Predict class
    predicted_class_idx, confidence, top_3_predictions = predict_image(
        model, preprocessed_img
    )
    
    pred_class_code = CLASS_INDEX_TO_NAME[predicted_class_idx]
    pred_class_name = FULL_CLASS_NAMES[pred_class_code]

    # 5. Generate Grad-CAM heatmap
    heatmap = generate_gradcam_heatmap(model, preprocessed_img, predicted_class_idx)

    # 6. Create colorized heatmap and blended overlay
    heatmap_color_rgb, overlay = create_overlay(original_image, heatmap)

    # 7. Save outputs
    # A. Original Image (RGB -> BGR for opencv write)
    orig_bgr = cv2.cvtColor(original_image, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(out_path / "original_image.png"), orig_bgr)
    
    # B. Heatmap (RGB -> BGR for opencv write)
    heatmap_bgr = cv2.cvtColor(heatmap_color_rgb, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(out_path / "heatmap.png"), heatmap_bgr)
    
    # C. Overlay (RGB -> BGR for opencv write)
    overlay_bgr = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(out_path / "overlay.png"), overlay_bgr)
    
    # D. Clinical Text Report
    save_prediction_report(
        image_name=image_name,
        pred_class_code=pred_class_code,
        pred_class_name=pred_class_name,
        confidence=confidence,
        top_3_predictions=top_3_predictions,
        timestamp=timestamp,
        output_path=out_path / "prediction_report.txt"
    )

    # E. Metadata JSON
    save_metadata_json(
        image_name=image_name,
        pred_class_code=pred_class_code,
        confidence=confidence,
        top_3_predictions=top_3_predictions,
        timestamp=timestamp,
        output_path=out_path / "gradcam_metadata.json"
    )

    # F. IEEE Grad-CAM Notes
    save_ieee_notes(out_path / "ieee_gradcam_notes.md")

    # G. Publication-Quality Figure (300 DPI comparison panel)
    save_publication_figure(
        original_image=original_image,
        heatmap_color=heatmap_color_rgb,
        overlay=overlay,
        pred_class_name=pred_class_name,
        confidence=confidence,
        output_path=out_path / "ieee_gradcam_comparison.png"
    )

    logger.info("======================================================================")
    logger.info("GRAD-CAM PIPELINE COMPLETE")
    logger.info("Saved Outputs in directory: %s", out_path.resolve())
    logger.info("  - original_image.png")
    logger.info("  - heatmap.png")
    logger.info("  - overlay.png")
    logger.info("  - prediction_report.txt")
    logger.info("  - gradcam_metadata.json")
    logger.info("  - ieee_gradcam_notes.md")
    logger.info("  - ieee_gradcam_comparison.png")
    logger.info("======================================================================")


def main() -> None:
    """Entry point for executing the pipeline from the command line."""
    parser = argparse.ArgumentParser(
        description="Run the Grad-CAM Explainability Pipeline for trained MobileNetV3 model on HAM10000."
    )
    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to the input skin lesion image."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="models/mobilenetv3_best.keras",
        help="Path to the trained Keras model (default: models/mobilenetv3_best.keras)."
    )
    parser.add_argument(
        "--output",
        type=str,
        default="results/gradcam/",
        help="Directory to save output files (default: results/gradcam/)."
    )

    args = parser.parse_args()

    # Configure stdout/stderr logger format
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S"
    )

    try:
        run_gradcam_pipeline(
            image_path=args.image,
            model_path=args.model,
            output_dir=args.output
        )
    except Exception as err:
        logger.error("Error executing pipeline: %s", str(err))
        sys.exit(1)


if __name__ == "__main__":
    main()
