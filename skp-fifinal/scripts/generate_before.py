import os
import sys
import csv
import json
from pathlib import Path
import cv2
import numpy as np
import tensorflow as tf

# Add paths
workspace_dir = Path(__file__).resolve().parent.parent
app_dir = workspace_dir / "app"
if str(workspace_dir) not in sys.path:
    sys.path.insert(0, str(workspace_dir))
if str(app_dir) not in sys.path:
    sys.path.insert(0, str(app_dir))

from predictor import load_skin_model, preprocess_image, predict
from gradcam_utils import find_last_conv_layer, create_overlay

def setup_before_gradcam_models(model, conv_layer):
    """Sets up helper models that compute Grad-CAM from softmax probabilities."""
    base_model = None
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model) or (hasattr(layer, "layers") and "efficientnet" in layer.name.lower()):
            base_model = layer
            break
            
    if base_model is not None and conv_layer in base_model.layers:
        base_idx = model.layers.index(base_model)
        
        # 1. Backbone grad model (base inputs -> conv output and base output)
        backbone_grad_model = tf.keras.Model(
            inputs=base_model.inputs,
            outputs=[conv_layer.output, base_model.output]
        )
        
        # 2. Rebuild the head model keeping original softmax activation
        head_input = tf.keras.Input(shape=base_model.output_shape[1:])
        x = head_input
        for i in range(base_idx + 1, len(model.layers)):
            x = model.layers[i](x)
        head_model = tf.keras.Model(inputs=head_input, outputs=x)
        
        # Pre-backbone layers routing function
        def get_backbone_inputs(preprocessed_img):
            inputs_to_backbone = preprocessed_img
            for i in range(base_idx):
                layer = model.layers[i]
                if not isinstance(layer, tf.keras.layers.InputLayer):
                    inputs_to_backbone = layer(inputs_to_backbone)
            return inputs_to_backbone
            
        return backbone_grad_model, head_model, get_backbone_inputs
    else:
        # Fallback if flat: use standard model directly (which has softmax)
        grad_model = tf.keras.Model(
            inputs=model.inputs,
            outputs=[conv_layer.output, model.output]
        )
        return grad_model, None, None

def generate_before_heatmap(model_components, preprocessed_img, predicted_class_idx):
    backbone_grad_model, head_model, get_backbone_inputs = model_components
    
    if head_model is not None:
        inputs_to_backbone = get_backbone_inputs(preprocessed_img)
        with tf.GradientTape() as tape:
            conv_outputs, base_outputs = backbone_grad_model(inputs_to_backbone, training=False)
            tape.watch(conv_outputs)
            predictions = head_model(base_outputs, training=False)
            class_channel = predictions[:, predicted_class_idx]
    else:
        # Flat model fallback (uses softmax)
        grad_model = backbone_grad_model
        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(preprocessed_img, training=False)
            tape.watch(conv_outputs)
            class_channel = predictions[:, predicted_class_idx]
            
    grads = tape.gradient(class_channel, conv_outputs)
    if grads is None:
        raise ValueError("Gradients are None.")
        
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs_0 = conv_outputs[0]
    heatmap = tf.reduce_sum(conv_outputs_0 * pooled_grads, axis=-1)
    heatmap = tf.maximum(heatmap, 0.0)
    
    heatmap_np = heatmap.numpy()
    heatmap_max = np.max(heatmap_np)
    if heatmap_max > 0.0:
        heatmap_np = heatmap_np / heatmap_max
    return heatmap_np

def main():
    print("=== Generating Baseline Grad-CAM (Before Fix - Softmax Gradients) ===")
    
    model_path = workspace_dir / "models" / "skin15_best.keras"
    csv_path = workspace_dir / "processed" / "validation.csv"
    output_dir = workspace_dir / "results" / "gradcam_before_fix"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load model
    model = load_skin_model(str(model_path))
    _, conv_layer = find_last_conv_layer(model)
    print(f"Target Layer: {conv_layer.name}")
    
    # Setup before models
    model_components = setup_before_gradcam_models(model, conv_layer)
    
    # Read validation records
    records = []
    with open(csv_path, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            records.append(row)
            
    print(f"Found {len(records)} validation records. Finding 20 valid images...")
    
    count = 0
    stats = []
    
    for row in records:
        if count >= 20:
            break
            
        wsl_path = row["image_path"]
        win_path = wsl_path.replace("/mnt/d/", "D:/")
        img_path = Path(win_path)
        
        if not img_path.is_file():
            continue
            
        count += 1
        sample_name = f"sample_{count:02d}"
        sample_dir = output_dir / sample_name
        sample_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"[{count}/20] Processing {img_path.name}...")
        
        with open(img_path, "rb") as img_f:
            img_bytes = img_f.read()
            
        orig_rgb, prep_tensor = preprocess_image(img_bytes)
        pred_res = predict(model, prep_tensor)
        
        from predictor import CLASS_NAMES
        pred_class = pred_res["predicted_class"]
        pred_idx = CLASS_NAMES.index(pred_class)
        confidence = pred_res["confidence"]
        
        heatmap = generate_before_heatmap(model_components, prep_tensor, pred_idx)
        heatmap_color_rgb, overlay_rgb = create_overlay(orig_rgb, heatmap)
        
        # Save assets
        cv2.imwrite(str(sample_dir / "original.jpg"), cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(sample_dir / "heatmap.png"), np.uint8(heatmap * 255))
        cv2.imwrite(str(sample_dir / "overlay.jpg"), cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR))
        
        # Save stats
        stats.append({
            "sample_name": sample_name,
            "img_name": img_path.name,
            "predicted_class": pred_class,
            "confidence": confidence,
            "heatmap_min": float(np.min(heatmap)),
            "heatmap_max": float(np.max(heatmap)),
            "heatmap_mean": float(np.mean(heatmap)),
            "heatmap_std": float(np.std(heatmap))
        })
        
    # Write stats JSON
    with open(output_dir / "before_stats.json", "w", encoding="utf-8") as sf:
        json.dump(stats, sf, indent=4)
        
    print(f"Baseline generation complete. Processed {count} images.")

if __name__ == "__main__":
    main()
