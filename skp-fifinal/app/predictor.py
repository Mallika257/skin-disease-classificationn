import os
import sys
from pathlib import Path
from typing import Dict, List, Any, Tuple
import numpy as np
import tensorflow as tf
import cv2
import streamlit as st
from tensorflow.keras.applications.efficientnet import preprocess_input

# Inject workspace directory into system path to allow clean imports if needed
workspace_dir = str(Path(__file__).resolve().parent.parent)
if workspace_dir not in sys.path:
    sys.path.insert(0, workspace_dir)

def load_class_names() -> List[str]:
    possible_paths = [
        Path("results/class_names.txt"),
        Path("../results/class_names.txt"),
        Path(workspace_dir) / "results" / "class_names.txt"
    ]
    for path in possible_paths:
        if path.is_file():
            try:
                with open(path, "r", encoding="utf-8") as f:
                    classes = [line.strip() for line in f if line.strip()]
                if len(classes) == 15:
                    return classes
            except Exception:
                pass
    # Fallback list of 15 classes matching results/class_names.txt
    return [
        "Acne",
        "Actinic Keratosis",
        "Basal Cell Carcinoma",
        "Chickenpox",
        "Dermato Fibroma",
        "Dyshidrotic Eczema",
        "Melanoma",
        "Nail Fungus",
        "Nevus",
        "Normal Skin",
        "Pigmented Benign Keratosis",
        "Ringworm",
        "Seborrheic Keratosis",
        "Squamous Cell Carcinoma",
        "Vascular Lesion"
    ]

CLASS_NAMES = load_class_names()

@st.cache_resource
def load_skin_model(model_path: str = "models/skin15_best.keras") -> tf.keras.Model:
    """Loads the pre-trained Keras model from the specified path.
    
    Uses st.cache_resource to load only once across user sessions.
    """
    path = Path(model_path)
    if not path.is_file():
        path = Path(workspace_dir) / model_path
    if not path.is_file():
        raise FileNotFoundError(
            f"Trained model file not found at: {path.resolve()}\n"
            "Please verify that the model is in the models/ directory."
        )
    try:
        model = tf.keras.models.load_model(str(path))
    except Exception as e:
        raise RuntimeError(f"Failed to load Keras model from {path}: {str(e)}")

    # Dynamic Class Count Safety Check (Step 5 & Phase 1)
    model_classes = model.output_shape[-1]
    num_labels = len(CLASS_NAMES)
    if num_labels != 15:
        raise ValueError(
            f"Startup Validation Error: class_names.txt must contain exactly 15 classes, but found {num_labels}."
        )
    if model_classes != 15:
        raise ValueError(
            f"Startup Validation Error: Model output class count ({model_classes}) must be 15."
        )
        
    # Phase 1: Startup Validation Print
    print("==================================================")
    print("      MODEL STARTUP VALIDATION CHECK       ")
    print("==================================================")
    print(f"TensorFlow Version:   {tf.__version__}")
    print(f"Model Input Shape:    {model.input_shape}")
    print(f"Model Output Shape:   {model.output_shape}")
    print(f"Number of Classes:    {num_labels}")
    print(f"Loaded Class Names:   {CLASS_NAMES}")
    print("==================================================")
        
    # Log input shape and dummy prediction (Step 1, Step 5, Phase 1)
    dummy_input = tf.zeros((1, 224, 224, 3))
    try:
        preds = model.predict(dummy_input, verbose=0)
        top_indices = np.argsort(preds[0])[::-1][:3]
        top_probs = [float(preds[0][i]) for i in top_indices]
        
        import logging
        logger = logging.getLogger("predictor")
        logger.info("Startup dummy inference validation passed.")
        logger.info("Prediction tensor shape: %s", preds.shape)
        logger.info("Top-3 prediction indices: %s", top_indices.tolist())
        logger.info("Top-3 probabilities: %s", top_probs)
    except Exception as e:
        raise RuntimeError(f"Dummy model prediction failed during startup validation: {str(e)}")
        
    return model

def preprocess_image(image_bytes: bytes) -> Tuple[np.ndarray, tf.Tensor]:
    """Preprocesses skin condition image bytes for EfficientNetB0.
    
    Validates shape, resizes to 224x224, converts to RGB if grayscale or RGBA, and applies preprocessing.
    """
    import logging
    logger = logging.getLogger("predictor")

    # Decode image bytes using OpenCV (Phase 2 & Phase 5)
    nparr = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError("Failed to decode image: cv2.imdecode returned None.")
        
    logger.info("preprocess_image: Raw decoded shape: %s, dimensions: %d", image.shape, image.ndim)
        
    # Convert grayscale or RGBA to RGB (Phase 5/2 requirements)
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        logger.info("Converted Grayscale image to RGB. Shape: %s", image.shape)
    elif image.ndim == 3:
        channels = image.shape[-1]
        if channels == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
            logger.info("Converted RGBA/BGRA image to RGB. Shape: %s", image.shape)
        elif channels == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            logger.info("Converted BGR image to RGB. Shape: %s", image.shape)
        else:
            raise ValueError(f"Unsupported number of image channels: {channels}")
    else:
        raise ValueError(f"Invalid image dimensions: {image.ndim}")
        
    original_image = image.copy()
    
    # Resize to 224x224 using bilinear interpolation matching training
    resized_image = cv2.resize(image, (224, 224), interpolation=cv2.INTER_LINEAR)
    
    # Validate final tensor shape (224, 224, 3) before batching (Phase 2 shape assertion)
    assert resized_image.shape == (224, 224, 3), f"Final tensor shape assertion failed: {resized_image.shape} != (224, 224, 3)"
    
    # Cast to float32 and add batch dimension
    img_float = resized_image.astype(np.float32)
    img_batched = np.expand_dims(img_float, axis=0)
    
    # Apply official EfficientNet preprocessing function
    preprocessed_img = preprocess_input(img_batched)
    
    # Convert to tf.Tensor for compatibility
    preprocessed_tensor = tf.convert_to_tensor(preprocessed_img, dtype=tf.float32)
    
    # Log original shape, resized shape, and preprocessed shape
    logger.info("preprocess_image: Original shape: %s, Resized shape: %s, Preprocessed shape: %s",
                original_image.shape, resized_image.shape, preprocessed_tensor.shape)
                
    return original_image, preprocessed_tensor

def predict(model: tf.keras.Model, preprocessed_img: tf.Tensor) -> Dict[str, Any]:
    """Runs inference on the preprocessed image tensor and extracts classification categories.
    
    Returns:
        dict: A dictionary containing:
            - "predicted_class": The full name of the predicted skin condition (str)
            - "confidence": The confidence score of the predicted class (float, range [0,1])
            - "confidence_status": Prediction confidence rating (e.g. LOW CONFIDENCE or NORMAL)
            - "top3": A list of dictionaries representing top-3 predictions (keys: class_name, probability)
    """
    import logging
    logger = logging.getLogger("predictor")

    try:
        preds = model.predict(preprocessed_img, verbose=0)[0]
    except Exception as e:
        raise RuntimeError(f"Prediction inference failed: {str(e)}")
    
    # Get top-3 class indices sorted in descending order of probability
    top_indices = np.argsort(preds)[::-1][:3]
    
    top3_list = []
    for idx in top_indices:
        prob = float(preds[idx])
        top3_list.append({
            "class_name": CLASS_NAMES[idx],
            "probability": prob
        })
        
    predicted_class_idx = int(top_indices[0])
    predicted_class_name = CLASS_NAMES[predicted_class_idx]
    confidence = float(preds[predicted_class_idx])
    
    confidence_status = "LOW CONFIDENCE" if confidence < 0.60 else "NORMAL"
    
    # Detailed logging before Grad-CAM (Phase 3 requirements)
    logger.info("predict: Predictions shape: %s", preds.shape)
    logger.info("predict: Predicted Class: %s", predicted_class_name)
    logger.info("predict: Confidence: %f (%s)", confidence, confidence_status)
    logger.info("predict: Top-3 Predictions: %s", top3_list)
    
    if confidence < 0.60:
        logger.warning("[LOW CONFIDENCE] Prediction confidence %f is below 60%% threshold.", confidence)
    else:
        logger.info("Prediction confidence %f is above threshold.", confidence)
    
    return {
        "predicted_class": predicted_class_name,
        "confidence": confidence,
        "confidence_status": confidence_status,
        "top3": top3_list
    }
