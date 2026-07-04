# HAM10000 Research Validation and Leakage Analysis

## 1. Objective and Clinical Rationale
In clinical computer vision pipelines, models must generalize to patients, anatomies, and lesions they have never seen before. Evaluating classifiers on splits generated at the image level introduces structural validation errors. The objective of this document is to establish and validate the data partitioning protocol implemented in `preprocessing.py` for the explainable skin lesion classification model.

## 2. Theoretical Background: Image vs. Lesion-Level Splits

### Why Image-Level Splitting is Scientifically Incorrect
If a single physical lesion is photographed multiple times (e.g., different angles, lighting, zoom ratios), these images represent highly correlated, non-independent samples.
If the split occurs at the image level:
- Images of the *same lesion* end up in both the training set and the validation/test sets.
- The evaluation metrics no longer reflect diagnostic capability on unseen lesions.
- Instead, the model is tested on its ability to recognize patient-specific background features, light artifacts, or local skin texture, resulting in inflated accuracy metrics (data leakage).

### Why Lesion-Level Splitting is Required
To guarantee clinical validity, the partitioning unit must be the patient or the physical lesion (`lesion_id`). This ensures that:
- Every image associated with a specific `lesion_id` is assigned exclusively to one partition.
- The test partition comprises entirely unseen lesions, mimicking true clinical deployment.

## 3. Empirical Evidence: HAM10000 Analysis
The lesion structure analysis of the raw HAM10000 dataset yields the following metrics:
- **Total Images**: 10,015
- **Unique Lesions**: 7,470
- **Multi-image Lesions**: 1,956 (26.18% of all lesions)
- **Dataset Duplication**: 25.41% of all images represent duplicate views of existing lesions.

Because more than a quarter of all physical lesions are captured in multiple photographs, a random image-level split is guaranteed to cause severe data leakage, rendering experimental validation invalid.

## 4. Leakage-Free Imputation Protocol
Data leakage also occurs during data cleaning. If parameters (like the median value for age imputation) are calculated using the entire dataset, validation/test metrics leak back into the training weights.
To prevent this:
1. Split partitioning is performed first.
2. The median age is computed **exclusively on the training partition**.
3. This single training median value is applied to fill NaN records in all three partitions (`Train`, `Validation`, and `Test`).

## 5. Overlap Validation Proof
Our preprocessor validates the partitions programmatically before exporting. Let $T$, $V$, and $S$ represent the sets of lesion and image IDs for Train, Validation, and Test splits. We assert:
- $T \cap V = \emptyset$
- $T \cap S = \emptyset$
- $V \cap S = \emptyset$

These assertions have been validated successfully, confirming zero leakage.

## 6. Reproducibility Notes
To ensure reproducibility:
- Random Seed: `42`
- Split Ratios: Train=70%, Val=15%, Test=15%
- Target Mapping: `akiec`=0, `bcc`=1, `bkl`=2, `df`=3, `mel`=4, `nv`=5, `vasc`=6.
