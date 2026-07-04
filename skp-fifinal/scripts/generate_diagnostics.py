import os
import sys
import csv
from pathlib import Path
import cv2
import numpy as np
import tensorflow as tf

def main():
    print("==================================================")
    print("      SKIN CONDITION CLASSIFICATION SYSTEM GRAD-CAM DIAGNOSTIC PIPELINE        ")
    print("==================================================")

    # 1. Setup paths
    workspace_dir = Path(__file__).resolve().parent.parent
    app_dir = workspace_dir / "app"
    
    # Inject paths into system path for clean imports
    if str(workspace_dir) not in sys.path:
        sys.path.insert(0, str(workspace_dir))
    if str(app_dir) not in sys.path:
        sys.path.insert(0, str(app_dir))

    from predictor import load_skin_model, preprocess_image, predict
    from gradcam_utils import find_last_conv_layer, generate_gradcam_heatmap, create_overlay

    model_path = workspace_dir / "models" / "skin15_best.keras"
    csv_path = workspace_dir / "processed" / "validation.csv"
    diagnostics_dir = workspace_dir / "results" / "gradcam_diagnostics"

    # Create diagnostic directory
    diagnostics_dir.mkdir(parents=True, exist_ok=True)

    # Load model
    print(f"Loading model from {model_path}...")
    model = load_skin_model(str(model_path))
    
    # Auto-discover target conv layer
    _, conv_layer = find_last_conv_layer(model)
    target_layer_name = conv_layer.name

    # Read validation CSV
    print(f"Reading validation CSV: {csv_path}...")
    if not csv_path.is_file():
        print(f"[ERROR] Validation CSV not found at: {csv_path}")
        sys.exit(1)

    records = []
    with open(csv_path, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            records.append(row)

    print(f"Found {len(records)} validation records. Processing first 20 valid images...")

    samples_processed = 0
    report_entries = []

    for idx, row in enumerate(records):
        if samples_processed >= 20:
            break

        # Map WSL path to Windows path
        wsl_path = row["image_path"]
        win_path = wsl_path.replace("/mnt/d/", "D:/")
        img_path = Path(win_path)

        if not img_path.is_file():
            print(f"[WARNING] Image file not found: {win_path}. Skipping...")
            continue

        samples_processed += 1
        sample_name = f"sample_{samples_processed:02d}"
        sample_dir = diagnostics_dir / sample_name
        sample_dir.mkdir(parents=True, exist_ok=True)

        print(f"[{samples_processed}/20] Processing {sample_name} ({img_path.name})...")

        try:
            # Read image bytes
            with open(img_path, "rb") as img_f:
                img_bytes = img_f.read()

            # Preprocess
            orig_rgb, prep_tensor = preprocess_image(img_bytes)

            # Predict
            pred_res = predict(model, prep_tensor)
            pred_class = pred_res["predicted_class"]
            confidence = pred_res["confidence"]
            confidence_status = pred_res["confidence_status"]
            top3 = pred_res["top3"]

            # Generate Heatmap (Phase 5 Math verification)
            try:
                from predictor import CLASS_NAMES
                pred_idx = CLASS_NAMES.index(pred_class)
            except ValueError:
                pred_idx = 0
            
            heatmap = generate_gradcam_heatmap(model, prep_tensor, pred_idx)
            
            # Generate Overlay (Phase 7 OpenCV Hardening / Phase 8 Visual checks)
            heatmap_color_rgb, overlay_rgb = create_overlay(orig_rgb, heatmap)

            # Save Images (converting RGB to BGR for cv2.imwrite)
            cv2.imwrite(str(sample_dir / "original.jpg"), cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(sample_dir / "raw_heatmap.png"), np.uint8(heatmap * 255))
            cv2.imwrite(str(sample_dir / "colored_heatmap.png"), cv2.cvtColor(heatmap_color_rgb, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(sample_dir / "overlay.jpg"), cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR))

            # Heatmap stats
            h_min, h_max = float(np.min(heatmap)), float(np.max(heatmap))
            h_shape = heatmap.shape

            report_entries.append({
                "sample_id": sample_name,
                "img_name": img_path.name,
                "pred_class": pred_class,
                "confidence": confidence,
                "confidence_status": confidence_status,
                "top3": top3,
                "target_layer": target_layer_name,
                "heatmap_min": h_min,
                "heatmap_max": h_max,
                "heatmap_shape": h_shape
            })

        except Exception as e:
            print(f"[ERROR] Failed to process sample {sample_name}: {str(e)}")
            samples_processed -= 1  # retry / find next valid image

    # 2. Write report.md
    report_path = diagnostics_dir / "report.md"
    print(f"Generating diagnostic report at {report_path}...")
    
    with open(report_path, "w", encoding="utf-8") as rf:
        rf.write("# Skin Condition Classification System Grad-CAM Diagnostic Report\n\n")
        rf.write(f"Generated on: {np.datetime64('now')}\n")
        rf.write(f"Model used: `models/skin15_best.keras` (15 classes)\n")
        rf.write(f"Target Grad-CAM Convolution Layer: `{target_layer_name}`\n\n")
        
        rf.write("## Diagnostic Samples Summary\n\n")
        rf.write("| Sample ID | Image Name | Predicted Class | Confidence | Status | Heatmap Shape | Min / Max |\n")
        rf.write("| --- | --- | --- | --- | --- | --- | --- |\n")
        
        for entry in report_entries:
            conf_pct = f"{entry['confidence']:.2%}"
            status_str = f"**{entry['confidence_status']}**" if entry['confidence_status'] == "LOW CONFIDENCE" else "NORMAL"
            rf.write(f"| {entry['sample_id']} | {entry['img_name']} | {entry['pred_class']} | {conf_pct} | {status_str} | {entry['heatmap_shape']} | {entry['heatmap_min']:.4f} / {entry['heatmap_max']:.4f} |\n")
            
        rf.write("\n\n## Detailed Sample Differential Analysis\n\n")
        for entry in report_entries:
            rf.write(f"### {entry['sample_id']}: {entry['img_name']}\n\n")
            status_badge = "⚠️ **[LOW CONFIDENCE]**" if entry['confidence_status'] == "LOW CONFIDENCE" else "🟢 NORMAL"
            rf.write(f"- **Confidence Rating:** {status_badge} ({entry['confidence']:.2%})\n")
            rf.write(f"- **Predicted Class:** `{entry['pred_class']}`\n")
            rf.write(f"- **Top-3 Differential Predictions:**\n")
            for rank, item in enumerate(entry['top3'], 1):
                rf.write(f"  {rank}. {item['class_name']} ({item['probability']:.2%})\n")
            rf.write(f"- **Heatmap Shape:** {entry['heatmap_shape']}\n")
            rf.write(f"- **Heatmap Range:** [{entry['heatmap_min']:.4f}, {entry['heatmap_max']:.4f}]\n\n")
            rf.write(f"**Visual Assets:**\n")
            rf.write(f"- [Original Image](file:///{sample_dir.parent / entry['sample_id']} /original.jpg)\n")
            rf.write(f"- [Raw Heatmap](file:///{sample_dir.parent / entry['sample_id']} /raw_heatmap.png)\n")
            rf.write(f"- [Colored Heatmap](file:///{sample_dir.parent / entry['sample_id']} /colored_heatmap.png)\n")
            rf.write(f"- [Overlay Image](file:///{sample_dir.parent / entry['sample_id']} /overlay.jpg)\n\n")
            rf.write("---\n\n")

    print(f"[PASS] Diagnostic pipeline execution successful. Processed {samples_processed} images.")

if __name__ == "__main__":
    main()
