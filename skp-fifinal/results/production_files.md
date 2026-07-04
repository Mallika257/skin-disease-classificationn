# The System Production Files Catalog

This document classifies all files within the The System workspace to establish clear boundaries for the production deployment.

## 1. Production Files
These files form the runtime core of the Streamlit application, model inference engine, explainability pipeline, and deployment validation scripts.

| File | Purpose |
| :--- | :--- |
| [`app/app.py`](file:///c:/Users/ASUS/Desktop/SkinPrj/app/app.py) | Main entrypoint for the Streamlit medical SaaS web application interface. |
| [`app/predictor.py`](file:///c:/Users/ASUS/Desktop/SkinPrj/app/predictor.py) | Handles image decoding, RGB conversion, resizing, and batch prediction. |
| [`app/gradcam_utils.py`](file:///c:/Users/ASUS/Desktop/SkinPrj/app/gradcam_utils.py) | Implements true Grad-CAM and Grad-CAM++ algorithms using linear logit backpropagation. |
| [`app/report_generator.py`](file:///c:/Users/ASUS/Desktop/SkinPrj/app/report_generator.py) | Formulates professional, multi-page patient-facing PDF reports with ReportLab. |
| [`src/train_skin15.py`](file:///c:/Users/ASUS/Desktop/SkinPrj/src/train_skin15.py) | The official production model training script using two-stage transfer learning. |
| [`scripts/validate_deployment.py`](file:///c:/Users/ASUS/Desktop/SkinPrj/scripts/validate_deployment.py) | Validates that all production pieces (model loading, inference, Grad-CAM, and PDF) run. |

## 2. Supporting Files
These files provide metadata, assets, libraries, and trained parameters required by the active application.

| File | Purpose |
| :--- | :--- |
| [`requirements.txt`](file:///c:/Users/ASUS/Desktop/SkinPrj/requirements.txt) | Lists dependencies required to run training and streamlit application. |
| [`README.md`](file:///c:/Users/ASUS/Desktop/SkinPrj/README.md) | Initial setup instruction manual. |
| [`results/class_names.txt`](file:///c:/Users/ASUS/Desktop/SkinPrj/results/class_names.txt) | List of 15 diagnostic condition names loaded dynamically at runtime. |
| [`models/skin15_best.keras`](file:///c:/Users/ASUS/Desktop/SkinPrj/models/skin15_best.keras) | Best validation checkpoint model weights loaded by predictor.py. |
| [`models/skin15_final.keras`](file:///c:/Users/ASUS/Desktop/SkinPrj/models/skin15_final.keras) | Final epoch model weights saved during training. |
| [`results/model_metadata.json`](file:///c:/Users/ASUS/Desktop/SkinPrj/results/model_metadata.json) | Metadata containing training parameters, accuracy baselines, and class details. |
| [`results/class_weights.json`](file:///c:/Users/ASUS/Desktop/SkinPrj/results/class_weights.json) | Extracted training distribution class weight dictionary. |

## 3. Experimental & Diagnostic Files
These files were utilized during research, dataset exploration, or visual comparison runs, but are not imported or executed by the active application.

| File | Purpose |
| :--- | :--- |
| `src/dataset_analysis.py` | Exploratory data analysis scripts. |
| `src/dataset_loader.py` | Initial dataset loaders replaced by `train_skin15.py`'s tf.data pipeline. |
| `src/data_pipeline.py` | Old data pipelines. |
| `src/preprocessing.py` | Initial preprocessing prototyping scripts. |
| `src/gradcam.py` | Old Grad-CAM prototyping scripts (replaced by `app/gradcam_utils.py`). |
| `src/train_efficientnet.py` | Early EfficientNet model testing training scripts. |
| `src/train_mobilenet.py` | Mobilenet training scripts from the HAM10000 model era. |
| `scripts/debug_gradcam.py` | Single-image standalone Grad-CAM debugger. |
| `scripts/generate_before.py` | Grad-CAM heatmap comparison generator (before fix baseline). |
| `scripts/generate_after.py` | Grad-CAM heatmap comparison generator (after fix baseline). |
| `scripts/generate_comparison.py` | Combines before and after visual heatmaps for contrast reporting. |
| `scripts/generate_diagnostics.py` | Runs Grad-CAM diagnostic validations. |
| `scripts/run_attention_audit.py` | Audit utility for visual activation regions. |
| `scripts/run_gradcampp_comparison.py`| Heatmap comparison between Grad-CAM and Grad-CAM++. |
| `scripts/run_heatmap_benchmark.py` | Performance benchmarking for heatmap latency. |
| `scripts/run_layer_comparison.py` | Grad-CAM extraction from different EfficientNet conv layers. |
| `scripts/run_model_audit.py` | Audits layer architectures and weights. |
| `scripts/test_derivatives.py` | Tests backpropagated derivatives stability. |
| `scripts/verify_gradcam_fix.py` | Verification for mathematical bounds after Grad-CAM fix. |
| `scripts/verify_logits.py` | Verification of raw logit extraction. |
| `scripts/visual_comparison.py` | Visual grid comparison plotting tools. |

## 4. Dead / Obsolete Files
These files are either redundant duplicates, obsolete backups, or weights from older models that are no longer supported.

| File | Purpose |
| :--- | :--- |
| `src/data_pipeline.py.backup` | Backup copy of old data pipeline code. |
| `models/efficientnet_best.keras` | Old EfficientNet weights (superseded by skin15_best). |
| `models/efficientnet_final.keras` | Old EfficientNet weights (superseded by skin15_final). |
| `models/mobilenetv3_best.keras` | HAM10000 baseline model weights. |
| `models/mobilenetv3_final.keras` | HAM10000 baseline model weights. |
