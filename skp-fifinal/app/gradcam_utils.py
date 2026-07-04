import logging
from typing import Tuple, Optional, Dict, Union, List, Any
from pathlib import Path
import cv2
import numpy as np
import tensorflow as tf
from predictor import CLASS_NAMES

# Configure logger
logger = logging.getLogger("GradCAMUtils")

def find_last_conv_layer(model: tf.keras.Model) -> Tuple[tf.keras.Model, tf.keras.layers.Layer]:
    """Dynamically discovers the final Conv2D layer in the model or backbone."""
    base_model = None
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model) or (hasattr(layer, "layers") and "efficientnet" in layer.name.lower()):
            base_model = layer
            break
            
    # Check if top_conv exists in the base_model or model
    if base_model is not None:
        try:
            conv_layer = base_model.get_layer("top_conv")
            return base_model, conv_layer
        except ValueError:
            pass
    else:
        try:
            conv_layer = model.get_layer("top_conv")
            return model, conv_layer
        except ValueError:
            pass
            
    # If top_conv is not found, dynamically find the final Conv2D layer (Phase 2 fallback)
    search_target = base_model if base_model is not None else model
    for layer in reversed(search_target.layers):
        if "conv2d" in layer.__class__.__name__.lower() or "conv" in layer.name.lower():
            return search_target, layer
            
    raise ValueError("Grad-CAM failed: No convolutional layer could be found in the model architecture.")

def generate_gradcam_heatmap(
    model: tf.keras.Model,
    preprocessed_img: tf.Tensor,
    predicted_class_idx: int
) -> np.ndarray:
    """Computes true Grad-CAM activation heatmap using tf.GradientTape for EfficientNetB0.
    
    Uses top_conv as the target convolution layer, backpropagating gradients from logits.
    """
    logger.info("generate_gradcam_heatmap: Preprocessed tensor shape: %s, class index: %d", 
                preprocessed_img.shape, predicted_class_idx)

    # 1. Discover the target layer and backbone dynamically (Phase 2)
    search_model, conv_layer = find_last_conv_layer(model)
    logger.info("Selected Grad-CAM layer: %s", conv_layer.name)
    logger.info("Layer type: %s", conv_layer.__class__.__name__)
    logger.info("Activation shape: %s", conv_layer.output.shape)

    # 2. Build helper models and obtain logits (Phase 3 logit calculation)
    base_model = None
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model) or (hasattr(layer, "layers") and "efficientnet" in layer.name.lower()):
            base_model = layer
            break
            
    if base_model is not None and conv_layer in base_model.layers:
        logger.info("Grad-CAM target layer: %s (in backbone submodel)", conv_layer.name)
        
        # backbone maps inputs -> conv output and base output
        backbone_grad_model = tf.keras.Model(
            inputs=base_model.inputs,
            outputs=[conv_layer.output, base_model.output]
        )
        
        # Rebuild the classification head to output raw LOGITS instead of softmax probabilities
        # This prevents vanishing gradients caused by high-confidence softmax outputs
        # Document implementation in comments: This is necessary as softmax saturation makes gradients vanish near 1.0.
        head_input = tf.keras.Input(shape=base_model.output_shape[1:])
        x = head_input
        
        base_idx = model.layers.index(base_model)
        for i in range(base_idx + 1, len(model.layers)):
            layer = model.layers[i]
            if i == len(model.layers) - 1:
                # Under Keras 3, instantiate Dense and use set_weights after calling on symbolic tensor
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
        
        # Route inputs through any preceding layers before the backbone
        inputs_to_backbone = preprocessed_img
        for i in range(base_idx):
            layer = model.layers[i]
            if not isinstance(layer, tf.keras.layers.InputLayer):
                inputs_to_backbone = layer(inputs_to_backbone)
                
        with tf.GradientTape() as tape:
            conv_outputs, base_outputs = backbone_grad_model(inputs_to_backbone, training=False)
            tape.watch(conv_outputs)
            predictions = head_model(base_outputs, training=False)
            class_channel = predictions[:, predicted_class_idx]
    else:
        logger.info("Grad-CAM target layer: %s (in main model)", conv_layer.name)
        # Fallback if backbone is flat: extract penultimate layer and manually compute logits
        penultimate_grad_model = tf.keras.Model(
            inputs=model.inputs,
            outputs=[conv_layer.output, model.layers[-2].output]
        )
        with tf.GradientTape() as tape:
            conv_outputs, penultimate_outputs = penultimate_grad_model(preprocessed_img, training=False)
            tape.watch(conv_outputs)
            
            # Retrieve weights of final Dense layer to compute linear activation (logits)
            last_layer = model.layers[-1]
            weights = last_layer.get_weights()
            kernel = weights[0]
            bias = weights[1] if len(weights) > 1 else 0.0
            
            logits = tf.matmul(penultimate_outputs, kernel) + bias
            class_channel = logits[:, predicted_class_idx]

    # 3. Compute gradients and apply Grad-CAM mathematics (Phase 3)
    grads = tape.gradient(class_channel, conv_outputs)
    if grads is None:
        raise ValueError(
            f"Grad-CAM error: Gradients for conv layer '{conv_layer.name}' are None. "
            "Verify that this layer is connected in the active graph."
        )

    # Average gradients spatially (pooled_grads)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    
    # Weighted sum of activation maps
    conv_outputs_0 = conv_outputs[0]
    heatmap = tf.reduce_sum(conv_outputs_0 * pooled_grads, axis=-1)
    
    # Apply ReLU (maximum with 0)
    heatmap = tf.maximum(heatmap, 0.0)
    
    # Normalize to [0, 1] range
    heatmap_np = heatmap.numpy()
    heatmap_max = np.max(heatmap_np)
    if heatmap_max > 0.0:
        heatmap_np = heatmap_np / heatmap_max
        
    logger.info("Generated heatmap successfully. Shape: %s, Min: %f, Max: %f", 
                heatmap_np.shape, np.min(heatmap_np), np.max(heatmap_np))
    return heatmap_np

def create_overlay(
    original_image: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.6,
    beta: float = 0.4
) -> Tuple[np.ndarray, np.ndarray]:
    """Generates the blended overlay using OpenCV COLORMAP_JET."""
    # OpenCV Resize Hardening validation checks (Requirement 5)
    if heatmap is None:
        raise ValueError("Heatmap validation failed: heatmap is None.")
    if not isinstance(heatmap, np.ndarray):
        raise TypeError(f"Heatmap validation failed: expected numpy array, got {type(heatmap)}")
    if heatmap.size == 0:
        raise ValueError("Heatmap validation failed: heatmap is empty (size 0).")
    if heatmap.ndim < 2:
        raise ValueError(f"Heatmap validation failed: expected at least 2 dimensions, got shape {heatmap.shape}")
        
    if original_image is None:
        raise ValueError("Image validation failed: original_image is None.")
    if not isinstance(original_image, np.ndarray):
        raise TypeError(f"Image validation failed: expected numpy array, got {type(original_image)}")
    if original_image.size == 0:
        raise ValueError("Image validation failed: original_image is empty (size 0).")
    if original_image.ndim < 2:
        raise ValueError(f"Image validation failed: expected at least 2 dimensions, got shape {original_image.shape}")

    height, width = original_image.shape[:2]
    if height <= 0 or width <= 0:
        raise ValueError(f"Invalid original image dimensions: height={height}, width={width}")

    # Ensure heatmap is float32 to prevent cv2.resize crashes under mixed precision
    heatmap_f32 = np.float32(heatmap)
    
    # Resize raw heatmap first using INTER_CUBIC interpolation (Requirement Step 2)
    try:
        heatmap_resized = cv2.resize(heatmap_f32, (width, height), interpolation=cv2.INTER_CUBIC)
    except Exception as e:
        raise RuntimeError(f"OpenCV resize operation failed: {str(e)}")
    
    # Apply post-upsampling smoothing with a very small (3,3) kernel (Requirement Step 3)
    heatmap_smoothed = cv2.GaussianBlur(heatmap_resized, (3, 3), 0)
    
    # Normalization (Requirement Step 4)
    heatmap_norm = heatmap_smoothed - np.min(heatmap_smoothed)
    heatmap_max = np.max(heatmap_norm)
    if heatmap_max > 0.0:
        heatmap_norm = heatmap_norm / heatmap_max
    
    # Scale to [0, 255] and convert to uint8
    heatmap_uint8 = np.uint8(255 * heatmap_norm)
    
    # Apply OpenCV colormap COLORMAP_JET (Requirement Step 5)
    heatmap_color_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    
    # Convert colormap from BGR to RGB
    heatmap_color_rgb = cv2.cvtColor(heatmap_color_bgr, cv2.COLOR_BGR2RGB)
    
    # Blend images: overlay = original * 0.6 + heatmap * 0.4 (Requirement Step 5)
    overlay = cv2.addWeighted(original_image, alpha, heatmap_color_rgb, beta, 0)
    
    return heatmap_color_rgb, overlay

def generate_gradcam_plus_plus_heatmap(
    model: tf.keras.Model,
    preprocessed_img: tf.Tensor,
    predicted_class_idx: int
) -> np.ndarray:
    """Computes true Grad-CAM++ activation heatmap using first, second, and third-order gradients."""
    search_model, conv_layer = find_last_conv_layer(model)
    
    base_model = None
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model) or (hasattr(layer, "layers") and "efficientnet" in layer.name.lower()):
            base_model = layer
            break
            
    if base_model is not None and conv_layer in base_model.layers:
        base_idx = model.layers.index(base_model)
        
        backbone_grad_model = tf.keras.Model(
            inputs=base_model.inputs,
            outputs=[conv_layer.output, base_model.output]
        )
        
        head_input = tf.keras.Input(shape=base_model.output_shape[1:])
        x = head_input
        for i in range(base_idx + 1, len(model.layers)):
            layer_obj = model.layers[i]
            if i == len(model.layers) - 1:
                dense_layer = tf.keras.layers.Dense(
                    units=layer_obj.units,
                    activation="linear",
                    dtype="float32",
                    name="head_predictions_logits"
                )
                x = dense_layer(x)
                dense_layer.set_weights(layer_obj.get_weights())
            else:
                if 'bn' in layer_obj.name.lower() or 'batch_normalization' in layer_obj.name.lower() or 'dropout' in layer_obj.name.lower():
                    x = layer_obj(x, training=False)
                else:
                    x = layer_obj(x)
        head_model = tf.keras.Model(inputs=head_input, outputs=x)
        
        inputs_to_backbone = preprocessed_img
        for i in range(base_idx):
            layer_obj = model.layers[i]
            if not isinstance(layer_obj, tf.keras.layers.InputLayer):
                inputs_to_backbone = layer_obj(inputs_to_backbone)
                
        with tf.GradientTape() as d3_tape:
            with tf.GradientTape() as d2_tape:
                with tf.GradientTape() as d1_tape:
                    conv_outputs, base_outputs = backbone_grad_model(inputs_to_backbone, training=False)
                    d1_tape.watch(conv_outputs)
                    predictions = head_model(base_outputs, training=False)
                    class_channel = predictions[:, predicted_class_idx]
                grads_1 = d1_tape.gradient(class_channel, conv_outputs)
                d2_tape.watch(grads_1)
            grads_2 = d2_tape.gradient(grads_1, conv_outputs)
            d3_tape.watch(grads_2)
        grads_3 = d3_tape.gradient(grads_2, conv_outputs)
    else:
        # Fallback if flat
        penultimate_grad_model = tf.keras.Model(
            inputs=model.inputs,
            outputs=[conv_layer.output, model.layers[-2].output]
        )
        with tf.GradientTape() as d3_tape:
            with tf.GradientTape() as d2_tape:
                with tf.GradientTape() as d1_tape:
                    conv_outputs, penultimate_outputs = penultimate_grad_model(preprocessed_img, training=False)
                    d1_tape.watch(conv_outputs)
                    
                    last_layer = model.layers[-1]
                    weights = last_layer.get_weights()
                    kernel = weights[0]
                    bias = weights[1] if len(weights) > 1 else 0.0
                    
                    logits = tf.matmul(penultimate_outputs, kernel) + bias
                    class_channel = logits[:, predicted_class_idx]
                grads_1 = d1_tape.gradient(class_channel, conv_outputs)
                d2_tape.watch(grads_1)
            grads_2 = d2_tape.gradient(grads_1, conv_outputs)
            d3_tape.watch(grads_2)
        grads_3 = d3_tape.gradient(grads_2, conv_outputs)

    # Compute Grad-CAM++ weights using stable float32 math to prevent float16 underflow NaNs
    if grads_1 is None:
        raise ValueError("Gradients are None.")
        
    g1 = tf.cast(grads_1[0], tf.float32)
    g2 = tf.cast(grads_2[0], tf.float32) if grads_2 is not None else tf.zeros_like(g1)
    g3 = tf.cast(grads_3[0], tf.float32) if grads_3 is not None else tf.zeros_like(g1)
    
    conv_outputs_0 = tf.cast(conv_outputs[0], tf.float32)
    
    # Check if higher-order gradients vanished (or contain NaN)
    g2_sum = tf.reduce_sum(tf.abs(g2))
    if tf.math.is_nan(g2_sum) or g2_sum < 1e-5:
        # Fallback if second-order gradients are zero/NaN (piecewise linear saturation or unsupported ops)
        pooled_grads = tf.reduce_mean(g1, axis=(0, 1))
        heatmap = tf.reduce_sum(conv_outputs_0 * pooled_grads, axis=-1)
    else:
        spatial_sum = tf.reduce_sum(conv_outputs_0, axis=(0, 1)) # shape (C,)
        spatial_sum_broadcast = tf.reshape(spatial_sum, (1, 1, -1))
        
        alpha_num = g2
        alpha_denom = 2.0 * g2 + spatial_sum_broadcast * g3
        
        # Sign-preserving epsilon to prevent division by zero or NaN under float32
        denom_sign = tf.where(tf.equal(alpha_denom, 0.0), 1.0, tf.sign(alpha_denom))
        alpha_denom_safe = tf.where(tf.abs(alpha_denom) < 1e-8, denom_sign * 1e-8, alpha_denom)
        alpha = alpha_num / alpha_denom_safe
        
        positive_grads = tf.maximum(g1, 0.0)
        weights = tf.reduce_sum(alpha * positive_grads, axis=(0, 1))
        
        heatmap = tf.reduce_sum(conv_outputs_0 * weights, axis=-1)
        
    heatmap = tf.maximum(heatmap, 0.0)
    heatmap_np = heatmap.numpy()
    heatmap_max = np.max(heatmap_np)
    if heatmap_max > 0.0:
        heatmap_np = heatmap_np / heatmap_max
    return heatmap_np

def generate_gradcam(
    model: tf.keras.Model,
    preprocessed_img: tf.Tensor,
    original_image: np.ndarray,
    predicted_class_name: str,
    method: str = "standard"
) -> Union[Tuple[np.ndarray, np.ndarray], Dict[str, Any]]:
    """Higher-level function called from Streamlit app."""
    try:
        logger.info("generate_gradcam: Original image shape: %s, Preprocessed tensor shape: %s, method: %s", 
                    original_image.shape, preprocessed_img.shape, method)
        
        try:
            predicted_class_idx = CLASS_NAMES.index(predicted_class_name)
        except ValueError:
            try:
                predicted_class_idx = int(predicted_class_name)
            except ValueError:
                predicted_class_idx = 0
                
        if method == "plus_plus":
            heatmap = generate_gradcam_plus_plus_heatmap(model, preprocessed_img, predicted_class_idx)
        else:
            heatmap = generate_gradcam_heatmap(model, preprocessed_img, predicted_class_idx)
        
        # Log runtime verification details (Phase 2)
        try:
            import datetime
            workspace_dir = Path(__file__).resolve().parent.parent
            model_path_str = "models/skin15_best.keras"
            input_shape_str = str(model.input_shape)
            output_shape_str = str(model.output_shape)
            _, target_layer = find_last_conv_layer(model)
            layer_name = target_layer.name
            
            # Get softmax probability
            softmax_preds = model(preprocessed_img, training=False)
            softmax_prob = float(softmax_preds[0, predicted_class_idx].numpy())
            
            # Extract logit
            base_model = None
            for layer_obj in model.layers:
                if isinstance(layer_obj, tf.keras.Model) or (hasattr(layer_obj, "layers") and "efficientnet" in layer_obj.name.lower()):
                    base_model = layer_obj
                    break
            if base_model is not None:
                base_idx = model.layers.index(base_model)
                backbone_grad_model = tf.keras.Model(
                    inputs=base_model.inputs,
                    outputs=[target_layer.output, base_model.output]
                )
                head_input = tf.keras.Input(shape=base_model.output_shape[1:])
                x_head = head_input
                for i in range(base_idx + 1, len(model.layers)):
                    layer_obj = model.layers[i]
                    if i == len(model.layers) - 1:
                        dense_layer = tf.keras.layers.Dense(
                            units=layer_obj.units,
                            activation="linear",
                            dtype="float32",
                            name="head_predictions_logits_logger"
                        )
                        x_head = dense_layer(x_head)
                        dense_layer.set_weights(layer_obj.get_weights())
                    else:
                        if 'bn' in layer_obj.name.lower() or 'batch_normalization' in layer_obj.name.lower() or 'dropout' in layer_obj.name.lower():
                            x_head = layer_obj(x_head, training=False)
                        else:
                            x_head = layer_obj(x_head)
                head_model = tf.keras.Model(inputs=head_input, outputs=x_head)
                
                inputs_to_backbone = preprocessed_img
                for i in range(base_idx):
                    layer_obj = model.layers[i]
                    if not isinstance(layer_obj, tf.keras.layers.InputLayer):
                        inputs_to_backbone = layer_obj(inputs_to_backbone)
                _, base_outputs = backbone_grad_model(inputs_to_backbone, training=False)
                logits_tensor = head_model(base_outputs, training=False)
                logit_val = float(logits_tensor[0, predicted_class_idx].numpy())
            else:
                logit_val = 0.0
                
            heatmap_min_val = float(np.min(heatmap)) if heatmap is not None else 0.0
            heatmap_max_val = float(np.max(heatmap)) if heatmap is not None else 0.0
            heatmap_shape_str = str(heatmap.shape) if heatmap is not None else "None"
            
            log_file_path = workspace_dir / "results" / "runtime_gradcam_validation.txt"
            log_content = (
                f"timestamp: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
                f"model path: {model_path_str}\n"
                f"model input shape: {input_shape_str}\n"
                f"model output shape: {output_shape_str}\n"
                f"selected Grad-CAM layer: {layer_name}\n"
                f"logits value: {logit_val:.6f}\n"
                f"softmax probability: {softmax_prob:.6f}\n"
                f"heatmap min: {heatmap_min_val:.6f}\n"
                f"heatmap max: {heatmap_max_val:.6f}\n"
                f"heatmap shape: {heatmap_shape_str}\n"
                "--------------------------------------------------\n"
            )
            with open(log_file_path, "a", encoding="utf-8") as lf:
                lf.write(log_content)
            logger.info("Saved runtime Grad-CAM verification log to: %s", log_file_path)
        except Exception as log_err:
            logger.error("Failed to write runtime verification logs: %s", str(log_err), exc_info=True)
        
        # Validation before overlay generation and resize (Phase 6)
        height, width = original_image.shape[:2]
        if heatmap is None or heatmap.size == 0 or heatmap.ndim < 2 or height <= 0 or width <= 0:
            logger.warning("Validation failed before cv2.resize: heatmap size=%s, target shape=(%d, %d)", 
                           0 if heatmap is None else heatmap.size, height, width)
            return {"gradcam_available": False, "error": "Grad-CAM heatmap validation failed"}
            
        heatmap_color_rgb, overlay = create_overlay(original_image, heatmap)
        return heatmap_color_rgb, overlay
        
    except Exception as e:
        logger.error("Error generating Grad-CAM: %s", str(e), exc_info=True)
        return {"gradcam_available": False, "error": f"Grad-CAM heatmap generation failed: {str(e)}"}
