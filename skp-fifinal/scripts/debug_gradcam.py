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
from gradcam_utils import generate_gradcam_heatmap, find_last_conv_layer, create_overlay

def main():
    print("=== Grad-CAM Debugging Script ===")
    
    # Paths
    model_path = workspace_dir / "models" / "skin15_best.keras"
    img_path = workspace_dir / "results" / "gradcam" / "original_image.png"
    debug_dir = workspace_dir / "results" / "debug"
    debug_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Load model and image
    model = load_skin_model(str(model_path))
    _, conv_layer = find_last_conv_layer(model)
    
    with open(img_path, "rb") as f:
        img_bytes = f.read()
        
    original_image, preprocessed_img = preprocess_image(img_bytes)
    
    # 2. Run prediction
    pred_res = predict(model, preprocessed_img)
    pred_class = pred_res["predicted_class"]
    from predictor import CLASS_NAMES
    pred_idx = CLASS_NAMES.index(pred_class)
    
    # 3. Generate raw heatmap (7x7)
    raw_heatmap = generate_gradcam_heatmap(model, preprocessed_img, pred_idx)
    
    # 4. Save raw matrix
    raw_npy_path = debug_dir / "raw_heatmap.npy"
    np.save(raw_npy_path, raw_heatmap)
    print(f"Saved raw heatmap matrix to: {raw_npy_path}")
    
    # 5. Export raw heatmap image (as color mapped 7x7)
    # We will also save a nearest-neighbor upscaled version for visualization so it is not 7x7 pixels in size on screen.
    raw_uint8 = np.uint8(255 * raw_heatmap)
    raw_color = cv2.applyColorMap(raw_uint8, cv2.COLORMAP_JET)
    raw_color_rgb = cv2.cvtColor(raw_color, cv2.COLOR_BGR2RGB)
    
    # We save both raw 7x7 and a 224x224 blocky version for debugging.
    cv2.imwrite(str(debug_dir / "raw_heatmap_7x7.png"), cv2.cvtColor(raw_color_rgb, cv2.COLOR_RGB2BGR))
    
    # Upscale 7x7 to 224x224 using NEAREST NEIGHBOR to preserve raw pixel values without blur
    raw_blocky = cv2.resize(raw_color_rgb, (224, 224), interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(str(debug_dir / "raw_heatmap.png"), cv2.cvtColor(raw_blocky, cv2.COLOR_RGB2BGR))
    print("Saved raw_heatmap.png (nearest-neighbor blocky 224x224 visualization)")
    
    # 6. Apply smoothing and resizing (mimicking create_overlay)
    heatmap_f32 = np.float32(raw_heatmap)
    heatmap_smoothed = cv2.GaussianBlur(heatmap_f32, (5, 5), 0)
    
    height, width = original_image.shape[:2]
    resized_heatmap = cv2.resize(heatmap_smoothed, (width, height), interpolation=cv2.INTER_LINEAR)
    resized_uint8 = np.uint8(255 * resized_heatmap)
    resized_color_bgr = cv2.applyColorMap(resized_uint8, cv2.COLORMAP_JET)
    resized_color_rgb = cv2.cvtColor(resized_color_bgr, cv2.COLOR_BGR2RGB)
    
    cv2.imwrite(str(debug_dir / "resized_heatmap.png"), resized_color_bgr)
    print("Saved resized_heatmap.png")
    
    # 7. Generate final overlay
    overlay = cv2.addWeighted(original_image, 0.6, resized_color_rgb, 0.4, 0)
    cv2.imwrite(str(debug_dir / "final_overlay.png"), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    print("Saved final_overlay.png")
    
    # 8. Print stats
    print("\n--- Statistics ---")
    print(f"Selected Layer:         {conv_layer.name}")
    print(f"Raw Heatmap Shape:      {raw_heatmap.shape}")
    print(f"Raw Heatmap Min:        {np.min(raw_heatmap):.6f}")
    print(f"Raw Heatmap Max:        {np.max(raw_heatmap):.6f}")
    print(f"Raw Heatmap Mean:       {np.mean(raw_heatmap):.6f}")
    
    # Inspect raw heatmap matrix values
    print("\nRaw Heatmap 7x7 Matrix Values:")
    for row in raw_heatmap:
        print(" ".join(f"{val:.3f}" for val in row))
        
    print("\nSmoothed Heatmap 7x7 Matrix Values (Before resizing):")
    for row in heatmap_smoothed:
        print(" ".join(f"{val:.3f}" for val in row))

if __name__ == "__main__":
    main()
