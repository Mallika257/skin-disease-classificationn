import os
import sys
import numpy as np
import tensorflow as tf
import cv2
from pathlib import Path

# Add paths
workspace_dir = Path(__file__).resolve().parent.parent
app_dir = workspace_dir / "app"
if str(workspace_dir) not in sys.path:
    sys.path.insert(0, str(workspace_dir))
if str(app_dir) not in sys.path:
    sys.path.insert(0, str(app_dir))

from predictor import load_skin_model, preprocess_image, predict
from gradcam_utils import generate_gradcam, find_last_conv_layer, generate_gradcam_heatmap

def main():
    print("=== Verification of Grad-CAM Visual Fix ===")
    
    # Paths
    model_path = workspace_dir / "models" / "skin15_best.keras"
    img_path = workspace_dir / "results" / "gradcam" / "original_image.png"
    out_dir = workspace_dir / "results" / "debug_after_fix"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Load model and image
    model = load_skin_model(str(model_path))
    _, conv_layer = find_last_conv_layer(model)
    
    with open(img_path, "rb") as f:
        img_bytes = f.read()
        
    original_image, preprocessed_img = preprocess_image(img_bytes)
    
    # 2. Run prediction
    pred_res = predict(model, preprocessed_img)
    pred_class = pred_res["predicted_class"]
    print(f"Predicted Class: {pred_class} with confidence {pred_res['confidence']:.2%}")
    
    from predictor import CLASS_NAMES
    pred_idx = CLASS_NAMES.index(pred_class)
    
    # 3. Generate raw 7x7 heatmap and save matrix
    raw_heatmap = generate_gradcam_heatmap(model, preprocessed_img, pred_idx)
    raw_npy_path = out_dir / "raw_heatmap.npy"
    np.save(raw_npy_path, raw_heatmap)
    print(f"Saved raw heatmap to: {raw_npy_path}")
    
    # 4. Save raw heatmap image (nearest-neighbor blocky 224x224 visualization)
    raw_uint8 = np.uint8(255 * raw_heatmap)
    raw_color = cv2.applyColorMap(raw_uint8, cv2.COLORMAP_JET)
    raw_color_rgb = cv2.cvtColor(raw_color, cv2.COLOR_BGR2RGB)
    raw_blocky = cv2.resize(raw_color_rgb, (224, 224), interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(str(out_dir / "raw_heatmap.png"), cv2.cvtColor(raw_blocky, cv2.COLOR_RGB2BGR))
    print("Saved raw_heatmap.png")
    
    # 5. Generate final output using the fixed create_overlay path
    gradcam_res = generate_gradcam(
        model=model,
        preprocessed_img=preprocessed_img,
        original_image=original_image,
        predicted_class_name=pred_class
    )
    
    if isinstance(gradcam_res, dict):
        print(f"[FAIL] generate_gradcam returned error: {gradcam_res}")
        sys.exit(1)
        
    heatmap_color_rgb, overlay = gradcam_res
    
    # Save resized heatmap image (from create_overlay)
    # We reconstruct the same step to save resized_heatmap.png
    height, width = original_image.shape[:2]
    heatmap_resized = cv2.resize(np.float32(raw_heatmap), (width, height), interpolation=cv2.INTER_CUBIC)
    heatmap_smoothed = cv2.GaussianBlur(heatmap_resized, (3, 3), 0)
    
    # Normalize
    heatmap_norm = heatmap_smoothed - np.min(heatmap_smoothed)
    heatmap_max = np.max(heatmap_norm)
    if heatmap_max > 0.0:
        heatmap_norm = heatmap_norm / heatmap_max
        
    resized_uint8 = np.uint8(255 * heatmap_norm)
    resized_color_bgr = cv2.applyColorMap(resized_uint8, cv2.COLORMAP_JET)
    
    cv2.imwrite(str(out_dir / "resized_heatmap.png"), resized_color_bgr)
    print("Saved resized_heatmap.png")
    
    # Save overlay image
    cv2.imwrite(str(out_dir / "overlay.png"), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    print("Saved overlay.png")
    
    print("\n--- Output Statistics (Fixed) ---")
    print(f"Raw Heatmap Min:   {np.min(raw_heatmap):.6f}")
    print(f"Raw Heatmap Max:   {np.max(raw_heatmap):.6f}")
    print(f"Resized Heatmap Min: {np.min(heatmap_norm):.6f}")
    print(f"Resized Heatmap Max: {np.max(heatmap_norm):.6f}")
    print("Verification execution successful.")

if __name__ == "__main__":
    main()
