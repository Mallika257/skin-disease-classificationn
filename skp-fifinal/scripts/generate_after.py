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
from gradcam_utils import generate_gradcam, find_last_conv_layer

def main():
    print("=== Generating Fixed Grad-CAM (After Fix - Logits Gradients) ===")
    
    model_path = workspace_dir / "models" / "skin15_best.keras"
    csv_path = workspace_dir / "processed" / "validation.csv"
    output_dir = workspace_dir / "results" / "gradcam_after_fix"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load model
    model = load_skin_model(str(model_path))
    _, conv_layer = find_last_conv_layer(model)
    print(f"Target Layer: {conv_layer.name}")
    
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
        
        pred_class = pred_res["predicted_class"]
        confidence = pred_res["confidence"]
        
        # Run fixed Grad-CAM which uses logits
        gradcam_res = generate_gradcam(
            model=model,
            preprocessed_img=prep_tensor,
            original_image=orig_rgb,
            predicted_class_name=pred_class
        )
        
        if isinstance(gradcam_res, dict):
            print(f"[ERROR] Grad-CAM generation failed for {img_path.name}: {gradcam_res}")
            continue
            
        heatmap_color_rgb, overlay_rgb = gradcam_res
        
        # Re-extract heatmap from gradcam_res to compute stats (using the fixed path logic)
        from gradcam_utils import generate_gradcam_heatmap
        from predictor import CLASS_NAMES
        pred_idx = CLASS_NAMES.index(pred_class)
        heatmap = generate_gradcam_heatmap(model, prep_tensor, pred_idx)
        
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
    with open(output_dir / "after_stats.json", "w", encoding="utf-8") as sf:
        json.dump(stats, sf, indent=4)
        
    print(f"Fixed generation complete. Processed {count} images.")

if __name__ == "__main__":
    main()
