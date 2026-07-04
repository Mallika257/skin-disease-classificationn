# The System Deployment Validation Report

This document confirms the validation of local inference and web application components. All components have passed testing successfully.

## 1. Validation Run Summary

* **Execution Status:** **`[PASS]`**
* **Verification Timestamp:** 2026-06-17
* **TensorFlow Version:** 2.21.0
* **Platform:** Native Windows
* **Validation Command:** `python scripts/validate_deployment.py`

## 2. Test Execution Details

The following checklist details the verification steps executed and confirmed by the validation suite:

| Checkpoint | Status | Findings |
| :--- | :---: | :--- |
| **Model File Verification** | **`[OK]`** | Model weights `models/skin15_best.keras` found. |
| **Class Label Configuration** | **`[OK]`** | Class file `results/class_names.txt` exists and contains 15 entries. |
| **Model Output Dimensions** | **`[OK]`** | Model output matches class mapping length (exactly 15 classes). |
| **Dummy Prediction Inference** | **`[OK]`** | Correctly resolved classification outcome on empty input: predicted `Squamous Cell Carcinoma` (confidence `47.11%`, badge: `LOW CONFIDENCE`). |
| **Target Layer Discovery** | **`[OK]`** | Target Grad-CAM convolutional layer `top_conv` correctly resolved inside the model's backbone. |
| **Grad-CAM Generation** | **`[OK]`** | Heatmap and overlay tensors of shape `(224, 224, 3)` created successfully. |
| **Clinical PDF Compilation** | **`[OK]`** | PDF compiled successfully. Output report size: 24,203 bytes. |

## 3. Actual Command Output
```text
==================================================
      THE SYSTEM DEPLOYMENT VALIDATION SCRIPT         
==================================================
Checking model file: C:\Users\ASUS\Desktop\SkinPrj\models\skin15_best.keras...
[OK] Model file found.
Checking class names file: C:\Users\ASUS\Desktop\SkinPrj\results\class_names.txt...
[OK] Class names file found.
Detected 15 classes.
Loading model for verification...
==================================================
      THE SYSTEM STARTUP MODEL VALIDATION CHECK       
==================================================
TensorFlow Version:   2.21.0
Model Input Shape:    (None, 224, 224, 3)
Model Output Shape:   (None, 15)
Number of Classes:    15
Loaded Class Names:   ['Acne', 'Actinic Keratosis', 'Basal Cell Carcinoma', 'Chickenpox', 'Dermato Fibroma', 'Dyshidrotic Eczema', 'Melanoma', 'Nail Fungus', 'Nevus', 'Normal Skin', 'Pigmented Benign Keratosis', 'Ringworm', 'Seborrheic Keratosis', 'Squamous Cell Carcinoma', 'Vascular Lesion']
==================================================
[OK] Model loaded successfully.
Model output shape: (None, 15) (Classes count: 15)
[OK] Model output size matches class list length and is exactly 15.
Executing one dummy prediction...
[OK] Dummy prediction executed. Output results: {'predicted_class': 'Squamous Cell Carcinoma', 'confidence': 0.47110575437545776, 'confidence_status': 'LOW CONFIDENCE', 'top3': [{'class_name': 'Squamous Cell Carcinoma', 'probability': 0.47110575437545776}, {'class_name': 'Acne', 'probability': 0.2878079414367676}, {'class_name': 'Dyshidrotic Eczema', 'probability': 0.15980875492095947}]}
Locating Grad-CAM target layer 'top_conv'...
[OK] Target Grad-CAM layer 'top_conv' found in backbone submodel.
Testing Grad-CAM generation on dummy input...
[OK] Grad-CAM generated. Heatmap shape: (224, 224, 3), Overlay shape: (224, 224, 3)
Testing PDF report generation...
[OK] PDF generated successfully. Size: 24203 bytes.

[PASS] Deployment validation successful
```

## 4. Warnings and Non-Critical Exceptions

During validation, the following user warnings were logged by Keras:
```text
C:\Users\ASUS\AppData\Local\Programs\Python\Python311\Lib\site-packages\keras\src\saving\saving_lib.py:798: UserWarning: Skipping variable loading for optimizer 'adam', because it has 248 variables whereas the saved optimizer has 252 variables. 
  saveable.load_own_variables(weights_store.get(inner_path))
```
- **Explanation:** This warning indicates that Keras is skipping loading optimizer variables since the application is running in inference mode. This is harmless because optimizer state is only required for continuing model training, not for forward prediction.
```text
WARNING streamlit.runtime.scriptrunner_utils.script_run_context: Thread 'MainThread': missing ScriptRunContext! This warning can be ignored when running in bare mode.
```
- **Explanation:** This warning occurs because the deployment script imports `predictor.py` which contains Streamlit cache decorators (`@st.cache_resource`) and Streamlit is checking for context. This is expected and completely harmless outside of a `streamlit run` context.
