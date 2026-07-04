# The System Streamlit Application Audit Report

This report documents the website completion audit performed on the The System Streamlit application (`app/app.py`, `app/predictor.py`, `app/gradcam_utils.py`, and `app/report_generator.py`).

## 1. Audit Summary Checklist

| Verification Item | Status | Verified Component / Value | Reference Location |
| --- | --- | --- | --- |
| Model Reference | Verified | `skin15_best.keras` | [app.py](file:///c:/Users/ASUS/Desktop/SkinPrj/app/app.py#L88), [predictor.py](file:///c:/Users/ASUS/Desktop/SkinPrj/app/predictor.py#L53) |
| Class Count | Verified | 15 Classes | [predictor.py](file:///c:/Users/ASUS/Desktop/SkinPrj/app/predictor.py#L72-L81) |
| Preprocessing Pipeline | Verified | `tensorflow.keras.applications.efficientnet.preprocess_input` | [predictor.py](file:///c:/Users/ASUS/Desktop/SkinPrj/app/predictor.py#L157-L158) |
| Differential Diagnosis Table | Verified | Top-3 predictions in Rank/Class/Probability format | [app.py](file:///c:/Users/ASUS/Desktop/SkinPrj/app/app.py#L432-L459) |
| Technical Metadata Panel | Verified | Top-1 Accuracy: 90.94%, Top-3 Accuracy: 97.26% | [app.py](file:///c:/Users/ASUS/Desktop/SkinPrj/app/app.py#L594-L627) |
| Medical Disclaimer | Verified | Multi-layered user disclaimers on every page | [app.py](file:///c:/Users/ASUS/Desktop/SkinPrj/app/app.py#L160-L172) |
| Scope Limitations | Verified | Strict boundaries and threshold warnings | [app.py](file:///c:/Users/ASUS/Desktop/SkinPrj/app/app.py#L174-L184) |
| Clinical PDF Generation | Verified | `generate_pdf_report` with Grad-CAM visualization | [app.py](file:///c:/Users/ASUS/Desktop/SkinPrj/app/app.py#L537-L572) |
| AI Attention Visualization | Verified | Interactive Grad-CAM heatmap and overlay layouts | [app.py](file:///c:/Users/ASUS/Desktop/SkinPrj/app/app.py#L480-L532) |

---

## 2. Search and Cleanup of Legacy References

A comprehensive regex and substring audit was conducted across the `app` directory to scan for legacy keywords.

### A) HAM10000 Dataset References
* **Query:** `HAM10000`
* **Result:** **0 Matches.** All references to the legacy 7-class HAM10000 dataset have been fully removed. The application correctly labels the source as the 15-class **The System database**.

### B) MobileNet Backbone References
* **Query:** `MobileNet` / `mobilenet`
* **Result:** **0 Matches.** All references to MobileNet backbone and legacy model scripts have been successfully removed. The system is configured exclusively for the **EfficientNetB0** backbone.

### C) Legacy Model Files
* **Query:** `mobilenetv3_best.keras`
* **Result:** **0 Matches.** The app relies solely on `skin15_best.keras`.

### D) Old Label Mappings
* **Query:** `CLASS_NAMES` length / custom arrays
* **Result:** Verified that the labels load dynamically from `results/class_names.txt` with a local fallback containing the correct 15 classes:
  1. Acne
  2. Actinic Keratosis
  3. Basal Cell Carcinoma
  4. Chickenpox
  5. Dermato Fibroma
  6. Dyshidrotic Eczema
  7. Melanoma
  8. Nail Fungus
  9. Nevus
  10. Normal Skin
  11. Pigmented Benign Keratosis
  12. Ringworm
  13. Seborrheic Keratosis
  14. Squamous Cell Carcinoma
  15. Vascular Lesion

---

## 3. Conclusion

The The System Streamlit application has been audited and contains **no remaining legacy code or reference to older models/datasets**. The system architecture matches the final production build parameters exactly.
