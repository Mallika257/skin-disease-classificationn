# HAM10000 Dataset — Research Notes for IEEE Paper

> Auto-generated on 2026-06-12 12:11:56
> These notes are intended to assist in writing the IEEE EMBS paper.

## 1. Dataset Size
- Total dermatoscopic images: **10,015**
- Unique skin lesions: **7,470**
- Average images per lesion: **1.34**
- Some lesions have multiple images (different angles/timepoints)
- Image format: JPEG, original resolution ~600×450 px
- Resized to 224×224 for model input

## 2. Number of Classes
- **7 diagnostic categories:**
  - `akiec` — Actinic Keratoses: 327 images (3.3%)
  - `bcc` — Basal Cell Carcinoma: 514 images (5.1%)
  - `bkl` — Benign Keratosis: 1,099 images (11.0%)
  - `df` — Dermatofibroma: 115 images (1.1%)
  - `mel` — Melanoma: 1,113 images (11.1%)
  - `nv` — Melanocytic Nevi: 6,705 images (66.9%)
  - `vasc` — Vascular Lesions: 142 images (1.4%)

## 3. Class Distribution Observations
- The dataset exhibits **significant class imbalance**
- `nv` (Melanocytic Nevi) dominates with 6,705 images (66.9%)
- `df` (Dermatofibroma) is the rarest with only 115 images (1.1%)
- **3 classes** have <5% representation:
  - `akiec` (Actinic Keratoses): 327 (3.3%)
  - `vasc` (Vascular Lesions): 142 (1.4%)
  - `df` (Dermatofibroma): 115 (1.1%)

## 4. Class Imbalance Observations
- Imbalance ratio: **58.3:1** (majority/minority)
- Imbalance severity: **severe**
- **Impact on training**: Without mitigation, models will be biased toward `nv`
- **Mitigation strategies applied**:
  1. Class-weighted loss function (weights inversely proportional to class frequency)
  2. Stratified data splitting to maintain class proportions
  3. Data augmentation targeting minority classes
  4. Per-class evaluation metrics (not just overall accuracy)
- Class weights saved to `results/class_weights.json`

## 5. Age Distribution Observations
- Mean age: **51.9 ± 17.0 years**
- Median age: **50.0 years**
- Range: **0.0 — 85.0 years**
- Missing age values: **57** (0.57%)
- The dataset skews toward **middle-aged and older patients**
- This reflects the clinical reality that skin lesions are more common in older adults
- **Paper note**: Report that age was not used as a model feature to avoid demographic bias

## 6. Gender Distribution Observations
- Male: **5,406** (54.0%)
- Female: **4,552** (45.5%)
- Unknown: **57** (0.6%)
- Gender distribution is **relatively balanced**

## 7. Localization Observations
- **Top 3 body sites:**
  - back: 2,192 (21.9%)
  - lower extremity: 2,077 (20.7%)
  - trunk: 1,404 (14.0%)
- Total unique localizations: **15**
- Concentration on certain body sites may introduce localization bias
- **Paper note**: Models should learn lesion morphology, not background skin patterns

## 8. Potential Dataset Limitations
1. **Class imbalance**: Severe underrepresentation of rare diagnoses may limit model sensitivity for these classes
2. **Duplicate lesions**: Some lesions have multiple images, potentially inflating training set if not handled during splitting
3. **Missing values**: 57 missing age entries may affect demographic-aware analyses
4. **Single institution**: HAM10000 originates primarily from the Medical University of Vienna and a practice in Queensland, limiting geographic diversity
5. **Image quality variation**: Dermatoscopic images vary in lighting, magnification, and presence of artifacts (hair, rulers, ink marks)
6. **Label reliability**: Not all diagnoses are histopathologically confirmed — some use consensus or follow-up diagnosis

## 9. Potential Threats to Validity
### Internal Validity
- Data leakage risk: Multiple images per lesion must be kept in the same split (train/val/test)
- Class imbalance may cause the model to optimize for majority class at the expense of clinically important minority classes

### External Validity
- Limited to dermatoscopic images — may not generalize to clinical (smartphone) photos
- Patient demographics skew toward European/Australian populations
- Skin phototype distribution may not represent global populations

### Construct Validity
- Accuracy alone is insufficient; must report sensitivity, specificity, and per-class F1
- Model confidence calibration should be evaluated alongside prediction accuracy

## 10. Notes Useful for IEEE Paper Writing
### For Abstract
- "We evaluated our approach on the HAM10000 benchmark dataset comprising 10,015 dermatoscopic images across 7 diagnostic categories."

### For Methodology
- Describe class-weighted cross-entropy loss with weights from `class_weights.json`
- Mention stratified splitting by `lesion_id` to prevent data leakage
- Specify 224×224 input resolution with ImageNet normalization

### For Results
- Report confusion matrix highlighting per-class performance
- Compare model performance on majority vs minority classes
- Use Grad-CAM to show model attention on clinically relevant regions

### For Discussion
- Address how class imbalance affected per-class metrics
- Discuss model interpretability via Grad-CAM visualization
- Compare lightweight model efficiency vs larger models
- Acknowledge demographic and geographic limitations