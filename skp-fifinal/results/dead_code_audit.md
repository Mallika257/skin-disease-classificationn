# The System Dead Code Audit

This audit evaluates all files in the `scripts/` directory to determine their active status, historical reference value, or obsolescence.

## 1. Scripts Directory Audit Summary

| File | Status | Description | Recommendation |
| :--- | :--- | :--- | :--- |
| [`validate_deployment.py`](file:///c:/Users/ASUS/Desktop/SkinPrj/scripts/validate_deployment.py) | **Active / Production** | Validates end-to-end model inference, Grad-CAM generation, and PDF reports. Runs on CI/CD or local checks. | **Must Keep** |
| [`debug_gradcam.py`](file:///c:/Users/ASUS/Desktop/SkinPrj/scripts/debug_gradcam.py) | **Reference Only** | Standalone debugger to dump raw activation matrices (7x7) and blurred maps. | Archive to research folder. |
| [`generate_before.py`](file:///c:/Users/ASUS/Desktop/SkinPrj/scripts/generate_before.py) | **Obsolete** | Visual comparison generator utilizing the outdated Grad-CAM setup. | Archive or delete. |
| [`generate_after.py`](file:///c:/Users/ASUS/Desktop/SkinPrj/scripts/generate_after.py) | **Reference Only** | Visual comparison generator utilizing the corrected Grad-CAM setup. | Archive to research folder. |
| [`generate_comparison.py`](file:///c:/Users/ASUS/Desktop/SkinPrj/scripts/generate_comparison.py) | **Reference Only** | Combines side-by-side grids of heatmaps before and after fix. | Archive. |
| [`generate_diagnostics.py`](file:///c:/Users/ASUS/Desktop/SkinPrj/scripts/generate_diagnostics.py) | **Reference Only** | Runs internal activation diagnostic checks. | Archive. |
| [`run_attention_audit.py`](file:///c:/Users/ASUS/Desktop/SkinPrj/scripts/run_attention_audit.py) | **Reference Only** | Audits spatial focus region quality across validations. | Archive. |
| [`run_gradcampp_comparison.py`](file:///c:/Users/ASUS/Desktop/SkinPrj/scripts/run_gradcampp_comparison.py) | **Reference Only** | Prototyped standard Grad-CAM vs Grad-CAM++ algorithms. | Archive. |
| [`run_heatmap_benchmark.py`](file:///c:/Users/ASUS/Desktop/SkinPrj/scripts/run_heatmap_benchmark.py) | **Reference Only** | Measures execution latency for heatmap calculation. | Archive. |
| [`run_layer_comparison.py`](file:///c:/Users/ASUS/Desktop/SkinPrj/scripts/run_layer_comparison.py) | **Reference Only** | Visualizes gradients across different backbone blocks. | Archive. |
| [`run_model_audit.py`](file:///c:/Users/ASUS/Desktop/SkinPrj/scripts/run_model_audit.py) | **Reference Only** | Formulates architectural mapping tables. | Archive. |
| [`test_derivatives.py`](file:///c:/Users/ASUS/Desktop/SkinPrj/scripts/test_derivatives.py) | **Reference Only** | Evaluates mathematical gradients stability. | Archive. |
| [`verify_gradcam_fix.py`](file:///c:/Users/ASUS/Desktop/SkinPrj/scripts/verify_gradcam_fix.py) | **Reference Only** | Verifies heatmap normalization bounds (0 to 1). | Archive. |
| [`verify_logits.py`](file:///c:/Users/ASUS/Desktop/SkinPrj/scripts/verify_logits.py) | **Reference Only** | Inspects gradient vanishing in raw dense layers. | Archive. |
| [`visual_comparison.py`](file:///c:/Users/ASUS/Desktop/SkinPrj/scripts/visual_comparison.py) | **Reference Only** | Grid rendering utility functions for Matplotlib. | Archive. |

## 2. General Workspace Cleanliness Findings

- No dead/obsolete files are imported by the Streamlit application (`app/app.py`).
- Stale `__pycache__` directories exist in `scripts/` and `src/` directories.
- Old training weights (`models/efficientnet_*`, `models/mobilenetv3_*`) are obsolete and occupy significant disk space (total ~126MB). They are safe to archive or delete since the current production checkpoint is `models/skin15_best.keras`.
- `src/data_pipeline.py.backup` is an obsolete backup file that should be removed to maintain repository hygiene.
