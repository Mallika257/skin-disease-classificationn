import os
import sys
import datetime
from pathlib import Path
import numpy as np
import tensorflow as tf

def main():
    print("==================================================")
    print("      SKIN CONDITION CLASSIFICATION SYSTEM DEPLOYMENT VALIDATION SCRIPT         ")
    print("==================================================")

    # 1. Setup paths
    workspace_dir = Path(__file__).resolve().parent.parent
    app_dir = workspace_dir / "app"
    
    # Inject paths into system path for clean imports
    if str(workspace_dir) not in sys.path:
        sys.path.insert(0, str(workspace_dir))
    if str(app_dir) not in sys.path:
        sys.path.insert(0, str(app_dir))

    model_path = workspace_dir / "models" / "skin15_best.keras"
    classes_path = workspace_dir / "results" / "class_names.txt"

    # 2. Check model file exists
    print(f"Checking model file: {model_path}...")
    if not model_path.is_file():
        print(f"[FAIL] Model file not found at: {model_path}")
        sys.exit(1)
    print("[OK] Model file found.")

    # 3. Check class_names.txt exists
    print(f"Checking class names file: {classes_path}...")
    if not classes_path.is_file():
        print(f"[FAIL] Class names file not found at: {classes_path}")
        sys.exit(1)
    print("[OK] Class names file found.")

    # 4. Load class names
    with open(classes_path, "r", encoding="utf-8") as f:
        class_names = [line.strip() for line in f if line.strip()]
    num_classes = len(class_names)
    print(f"Detected {num_classes} classes.")
    if num_classes != 15:
        print(f"[FAIL] Number of classes ({num_classes}) is not 15.")
        sys.exit(1)

    # 5. Load model and verify output dimensions
    print("Loading model for verification...")
    try:
        from predictor import load_skin_model
        model = load_skin_model(str(model_path))
    except Exception as e:
        print(f"[FAIL] Failed to load Keras model: {str(e)}")
        sys.exit(1)
    print("[OK] Model loaded successfully.")

    model_classes = model.output_shape[-1]
    print(f"Model output shape: {model.output_shape} (Classes count: {model_classes})")
    if model_classes != 15:
        print(f"[FAIL] Model output classes count ({model_classes}) is not 15.")
        sys.exit(1)
    if model_classes != num_classes:
        print(f"[FAIL] Model output shape classes count ({model_classes}) does not match results/class_names.txt count ({num_classes})")
        sys.exit(1)
    print("[OK] Model output size matches class list length and is exactly 15.")

    # 6. Execute one dummy prediction
    print("Executing one dummy prediction...")
    dummy_input = tf.zeros((1, 224, 224, 3))
    try:
        from predictor import predict
        dummy_pred_res = predict(model, dummy_input)
    except Exception as e:
        print(f"[FAIL] Dummy prediction failed: {str(e)}")
        sys.exit(1)
    print(f"[OK] Dummy prediction executed. Output results: {dummy_pred_res}")

    # 7. Check Grad-CAM layer 'top_conv' exists
    print("Locating Grad-CAM target layer 'top_conv'...")
    base_model = None
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model) or (hasattr(layer, "layers") and "efficientnet" in layer.name.lower()):
            base_model = layer
            break

    conv_layer = None
    if base_model is None:
        try:
            conv_layer = model.get_layer("top_conv")
            print(f"[OK] Target Grad-CAM layer 'top_conv' found directly in main model.")
        except ValueError:
            pass
    else:
        try:
            conv_layer = base_model.get_layer("top_conv")
            print(f"[OK] Target Grad-CAM layer 'top_conv' found in backbone submodel.")
        except ValueError:
            pass

    if conv_layer is None:
        print("[FAIL] Could not locate 'top_conv' layer or any fallback convolutional layer.")
        sys.exit(1)

    # 8. Check Grad-CAM generation succeeds
    print("Testing Grad-CAM generation on dummy input...")
    try:
        from gradcam_utils import generate_gradcam
        dummy_original = np.zeros((224, 224, 3), dtype=np.uint8)
        gradcam_res = generate_gradcam(
            model=model,
            preprocessed_img=dummy_input,
            original_image=dummy_original,
            predicted_class_name=dummy_pred_res["predicted_class"]
        )
        if isinstance(gradcam_res, dict):
            print(f"[FAIL] Grad-CAM generation returned error status: {gradcam_res}")
            sys.exit(1)
        heatmap, overlay = gradcam_res
        print(f"[OK] Grad-CAM generated. Heatmap shape: {heatmap.shape}, Overlay shape: {overlay.shape}")
    except Exception as e:
        print(f"[FAIL] Grad-CAM generation failed: {str(e)}")
        sys.exit(1)

    # 9. Check PDF report generation succeeds
    print("Testing PDF report generation...")
    try:
        from report_generator import generate_pdf_report
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        pdf_bytes = generate_pdf_report(
            prediction_result=dummy_pred_res,
            original_image_np=dummy_original,
            overlay_image_np=overlay,
            timestamp=timestamp,
            image_name="dummy_test.png"
        )
        if not pdf_bytes or len(pdf_bytes) == 0:
            print("[FAIL] Generated PDF is empty.")
            sys.exit(1)
        print(f"[OK] PDF generated successfully. Size: {len(pdf_bytes)} bytes.")
    except Exception as e:
        print(f"[FAIL] PDF report generation failed: {str(e)}")
        sys.exit(1)

    print("\n[PASS] Deployment validation successful\n")
    sys.exit(0)

if __name__ == "__main__":
    main()
