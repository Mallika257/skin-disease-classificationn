"""
HAM10000 Dataset Loader and Integrity Verifier
===============================================
Phase 2, Pipeline Initialization

Project: Explainable and Confidence-Aware Skin Lesion
         Classification Using Lightweight Deep Learning
         Models on the HAM10000 Dataset

Purpose:
    Provides a unified, robust, and clean source of truth for loading,
    validating, and analyzing the HAM10000 dataset. Ensures that data splits
    and downstream processes are free from data leakage by validating lesion
    consistency and documenting the many-to-one image-to-lesion mapping.

Author: SkinPrj Team
Date: June 2026
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Module Constants
# ---------------------------------------------------------------------------

DATASET_DIR: str = r"D:\SkinDS\SkinDataSet"

EXPECTED_COLUMNS: Set[str] = {
    "lesion_id",
    "image_id",
    "dx",
    "dx_type",
    "age",
    "sex",
    "localization",
}

VALID_CLASSES: Set[str] = {"akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"}

CLASS_NAMES: Dict[str, str] = {
    "akiec": "Actinic Keratoses",
    "bcc": "Basal Cell Carcinoma",
    "bkl": "Benign Keratosis",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic Nevi",
    "vasc": "Vascular Lesions",
}

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
RESULTS_DIR: Path = PROJECT_ROOT / "results"

logger = logging.getLogger(__name__)


class HAM10000Loader:
    """Loads, validates, and analyzes the HAM10000 skin lesion dataset.

    This loader acts as the single source of truth for reading image file paths
    and metadata, checking for integrity anomalies, verifying lesion consistency
    to prevent data leakage, and exporting structured metrics for publication.
    """

    def __init__(
        self,
        dataset_dir: str = DATASET_DIR,
        metadata_file: Optional[str] = None,
        image_dirs: Optional[List[str]] = None,
    ) -> None:
        """Initializes the loader with dataset directories and files.

        Args:
            dataset_dir: Root path to the HAM10000 dataset.
            metadata_file: Path to the metadata CSV file.
            image_dirs: List of paths to the image folders.
        """
        self.dataset_dir = Path(dataset_dir)
        self.metadata_file = (
            Path(metadata_file)
            if metadata_file
            else self.dataset_dir / "HAM10000_metadata.csv"
        )
        self.image_dirs = (
            [Path(d) for d in image_dirs]
            if image_dirs
            else [
                self.dataset_dir / "HAM10000_images_part_1",
                self.dataset_dir / "HAM10000_images_part_2",
            ]
        )

    def load(self) -> pd.DataFrame:
        """Runs the validation and path resolution pipeline.

        Returns:
            A clean, verified pd.DataFrame containing resolved image paths.

        Raises:
            FileNotFoundError: If any of the expected directories or files are missing.
            ValueError: If metadata validation or lesion consistency checks fail.
        """
        logger.info("Initializing HAM10000 dataset loading pipeline...")

        # 1. Validate physical filesystem
        self._validate_filesystem()

        # 2. Load metadata CSV
        df = self._load_metadata()

        # 3. Validate columns and class structures
        self._validate_columns(df)
        self._validate_classes(df)

        # 4. Resolve image paths on disk
        image_lookup = self._build_image_lookup()
        df = self._resolve_image_paths(df, image_lookup)

        # 5. Verify image completeness and consistency
        self._verify_completeness(df)
        self._validate_lesion_consistency(df)

        logger.info(
            "Successfully loaded and validated HAM10000 dataset. "
            "Total images: %d, Unique lesions: %d.",
            len(df),
            df["lesion_id"].nunique(),
        )
        return df

    def get_class_names(self) -> Dict[str, str]:
        """Provides the mapping of diagnostic codes to clinical names."""
        return dict(CLASS_NAMES)

    def get_dataset_dir(self) -> str:
        """Returns the dataset root directory path."""
        return str(self.dataset_dir)

    def analyze_lesion_structure(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Computes structural metrics on the image-to-lesion relations.

        Args:
            df: Validated HAM10000 DataFrame.

        Returns:
            A dictionary containing structural metrics for the dataset.
        """
        logger.info("Performing lesion structure analysis...")
        images_per_lesion = df.groupby("lesion_id").size()

        total_images = len(df)
        total_lesions = len(images_per_lesion)
        single_image_lesions = int((images_per_lesion == 1).sum())
        multi_image_lesions = int((images_per_lesion > 1).sum())

        # Distribution of images per lesion
        distribution = {
            int(k): int(v)
            for k, v in images_per_lesion.value_counts().sort_index().items()
        }

        # Per-class metrics
        lesion_dx = df.groupby("lesion_id")["dx"].first()
        class_lesion_counts = (
            lesion_dx.value_counts().reindex(sorted(VALID_CLASSES), fill_value=0)
        )
        class_image_counts = (
            df["dx"].value_counts().reindex(sorted(VALID_CLASSES), fill_value=0)
        )

        class_duplication_rates = {}
        for cls in sorted(VALID_CLASSES):
            imgs = int(class_image_counts[cls])
            lesions = int(class_lesion_counts[cls])
            rate = round(imgs / lesions, 4) if lesions > 0 else 0.0
            class_duplication_rates[cls] = rate

        duplication_percentage = round(
            ((total_images - total_lesions) / total_images) * 100, 4
        )

        return {
            "total_images": total_images,
            "total_lesions": total_lesions,
            "average_images_per_lesion": round(float(images_per_lesion.mean()), 4),
            "median_images_per_lesion": float(images_per_lesion.median()),
            "maximum_images_per_lesion": int(images_per_lesion.max()),
            "single_image_lesions": single_image_lesions,
            "multi_image_lesions": multi_image_lesions,
            "duplication_percentage": duplication_percentage,
            "image_per_lesion_distribution": distribution,
            "class_image_counts": class_image_counts.to_dict(),
            "class_lesion_counts": class_lesion_counts.to_dict(),
            "class_duplication_rates": class_duplication_rates,
        }

    def export_lesion_report(
        self, df: pd.DataFrame, output_path: Optional[str] = None
    ) -> str:
        """Exports a detailed lesion analysis report for the IEEE paper.

        Args:
            df: Validated HAM10000 DataFrame.
            output_path: Path to write the text report.

        Returns:
            The path where the report was saved.
        """
        if output_path is None:
            RESULTS_DIR.mkdir(parents=True, exist_ok=True)
            output_path = str(RESULTS_DIR / "lesion_analysis.txt")

        metrics = self.analyze_lesion_structure(df)
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        border = "=" * 80
        divider = "-" * 80

        report_lines = [
            border,
            "             HAM10000 DATASET LESION STRUCTURE ANALYSIS REPORT",
            f"             Generated: {timestamp}",
            border,
            "",
            "SECTION 1: CORE METRICS",
            divider,
            f"  Total Images:                       {metrics['total_images']:,}",
            f"  Total Unique Lesions:               {metrics['total_lesions']:,}",
            f"  Average Images per Lesion:          {metrics['average_images_per_lesion']:.4f}",
            f"  Median Images per Lesion:           {metrics['median_images_per_lesion']:.1f}",
            f"  Maximum Images per Lesion:          {metrics['maximum_images_per_lesion']}",
            f"  Single-image Lesions:               {metrics['single_image_lesions']:,}",
            f"  Multi-image Lesions:                {metrics['multi_image_lesions']:,}",
            f"  Dataset Duplication Percentage:     {metrics['duplication_percentage']:.2f}%",
            "",
            "SECTION 2: IMAGE-PER-LESION DISTRIBUTION",
            divider,
            f"  {'Images/Lesion':<15} {'Lesion Count':<15} {'Percentage':<15}",
            f"  {'-'*13:<15} {'-'*12:<15} {'-'*10:<15}",
        ]

        for num_imgs, count in sorted(metrics["image_per_lesion_distribution"].items()):
            pct = (count / metrics["total_lesions"]) * 100
            report_lines.append(f"  {num_imgs:<15d} {count:<15,} {pct:<14.2f}%")

        report_lines.extend(
            [
                "",
                "SECTION 3: PER-CLASS LESION ANALYSIS",
                divider,
                f"  {'Class':<8} {'Clinical Name':<25} {'Images':<12} {'Lesions':<12} {'Dup Rate':<10}",
                f"  {'-'*5:<8} {'-'*13:<25} {'-'*6:<12} {'-'*7:<12} {'-'*8:<10}",
            ]
        )

        for cls in sorted(VALID_CLASSES):
            name = CLASS_NAMES[cls]
            imgs = metrics["class_image_counts"].get(cls, 0)
            lesions = metrics["class_lesion_counts"].get(cls, 0)
            rate = metrics["class_duplication_rates"].get(cls, 0.0)
            report_lines.append(
                f"  {cls:<8} {name:<25} {imgs:<12,} {lesions:<12,} {rate:<10.2f}"
            )

        report_lines.extend(
            [
                "",
                "SECTION 4: RESEARCH JUSTIFICATION FOR LESION-LEVEL SPLITTING",
                divider,
                "  In medical imaging classification, data splits must occur at the patient",
                "  or lesion level rather than the individual image level. The HAM10000",
                f"  dataset exhibits a significant many-to-one mapping, where {metrics['multi_image_lesions']:,}",
                f"  lesions ({metrics['multi_image_lesions'] / metrics['total_lesions'] * 100:.2f}%) are represented by more than one image.",
                "  Splitting images randomly into train, validation, and test sets without",
                "  respect to the lesion identity results in the presence of highly similar",
                "  or near-identical images of the same physical lesion across the splits.",
                "  This violates key statistical validation assumptions and invalidates model",
                "  generalizability metrics.",
                "",
                "SECTION 5: DATA LEAKAGE DISCUSSION",
                divider,
                "  Image-level splitting causes severe data leakage. If a lesion has",
                "  multiple views, and one view is assigned to the training partition while",
                "  another view is placed in the test partition, the model is evaluated on",
                "  unseen images of already seen instances. Consequently, the model may",
                "  memorize lesion-specific characteristics (e.g., patient-specific skin",
                "  texture, lighting, background artifacts) instead of learning generalized",
                "  clinical features. This leads to artificially inflated test performance",
                "  and subsequent failure when deployed in clinical environments.",
                "",
                "SECTION 6: METHODOLOGY IMPLICATIONS",
                divider,
                "  1. The dataset splitting strategy must partition on unique 'lesion_id'",
                "     to ensure no lesion spans across training, validation, or test sets.",
                "  2. Stratification should be performed at the lesion level to maintain",
                "     representative class distributions across splits.",
                f"  3. The true independent sample size for statistical analysis is {metrics['total_lesions']:,}",
                f"     (unique lesions) rather than the total image count of {metrics['total_images']:,}.",
                "",
                border,
                f"             End of Report. Saved to: {output_path}",
                border,
            ]
        )

        report_content = "\n".join(report_lines)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(report_content)

        logger.info("Exported lesion report to: %s", output_path)
        return output_path

    def save_dataset_metadata(
        self, df: pd.DataFrame, output_path: Optional[str] = None
    ) -> str:
        """Exports dataset metadata structure as JSON to support reproducibility.

        Args:
            df: Validated HAM10000 DataFrame.
            output_path: Path to write the JSON metadata.

        Returns:
            The path where the JSON file was saved.
        """
        if output_path is None:
            RESULTS_DIR.mkdir(parents=True, exist_ok=True)
            output_path = str(RESULTS_DIR / "dataset_metadata.json")

        metrics = self.analyze_lesion_structure(df)
        total_images = metrics["total_images"]

        class_distribution_percent = {}
        for cls, count in metrics["class_image_counts"].items():
            pct = round((count / total_images) * 100, 4) if total_images > 0 else 0.0
            class_distribution_percent[cls] = pct

        metadata_dict = {
            "dataset_name": "HAM10000",
            "total_images": total_images,
            "total_lesions": metrics["total_lesions"],
            "classes": sorted(list(VALID_CLASSES)),
            "class_counts": metrics["class_image_counts"],
            "class_distribution_percent": class_distribution_percent,
            "multi_image_lesions": metrics["multi_image_lesions"],
            "multi_image_percentage": round(
                (metrics["multi_image_lesions"] / metrics["total_lesions"]) * 100,
                4,
            ),
            "dataset_path": str(self.dataset_dir.resolve()),
            "generation_timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(metadata_dict, f, indent=4)

        logger.info("Saved dataset metadata JSON to: %s", output_path)
        return output_path

    # -----------------------------------------------------------------------
    # Private Helper Pipeline Methods
    # -----------------------------------------------------------------------

    def _validate_filesystem(self) -> None:
        """Verifies that essential filesystem resources are reachable."""
        if not self.dataset_dir.is_dir():
            raise FileNotFoundError(
                f"Dataset directory not found: {self.dataset_dir}"
            )

        if not self.metadata_file.is_file():
            raise FileNotFoundError(
                f"Metadata CSV file not found: {self.metadata_file}"
            )

        for img_dir in self.image_dirs:
            if not img_dir.is_dir():
                raise FileNotFoundError(
                    f"Expected image directory not found: {img_dir}"
                )

        logger.debug("Filesystem directories and files verified successfully.")

    def _load_metadata(self) -> pd.DataFrame:
        """Loads the metadata CSV file.

        Returns:
            Raw pandas DataFrame loaded from CSV.
        """
        logger.info("Reading metadata from: %s", self.metadata_file)
        try:
            df = pd.read_csv(self.metadata_file)
        except Exception as e:
            raise ValueError(f"Failed to parse metadata CSV: {e}") from e

        if df.empty:
            raise ValueError(
                f"Metadata file is empty: {self.metadata_file}"
            )
        return df

    def _validate_columns(self, df: pd.DataFrame) -> None:
        """Verifies metadata contains all required columns and is not empty."""
        missing = EXPECTED_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(
                f"Metadata contains missing columns. Missing: {missing}. "
                f"Found columns: {list(df.columns)}"
            )

        # Confirm critical columns do not contain NaN values
        critical_cols = ["lesion_id", "image_id", "dx"]
        for col in critical_cols:
            if df[col].isna().any():
                null_indices = df[df[col].isna()].index.tolist()
                raise ValueError(
                    f"Critical column '{col}' contains NaN values at indices: {null_indices[:10]}"
                )

        logger.debug("Metadata column checks passed.")

    def _validate_classes(self, df: pd.DataFrame) -> None:
        """Asserts all class labels exist within the approved set."""
        unique_classes = set(df["dx"].unique())
        invalid_classes = unique_classes - VALID_CLASSES
        if invalid_classes:
            raise ValueError(
                f"Metadata contains unexpected diagnosis label(s): {invalid_classes}. "
                f"Valid labels are: {VALID_CLASSES}"
            )

        missing_classes = VALID_CLASSES - unique_classes
        if missing_classes:
            logger.warning(
                "Expected diagnoses missing in current metadata slice: %s",
                missing_classes,
            )

        logger.debug("Metadata diagnosis label validation passed.")

    def _build_image_lookup(self) -> Dict[str, str]:
        """Builds a map from image stems to absolute paths.

        Returns:
            A dictionary mapping image_id to its absolute file path string.
        """
        image_lookup: Dict[str, str] = {}
        duplicates: List[Path] = []

        for img_dir in self.image_dirs:
            count = 0
            for file_path in img_dir.glob("*.jpg"):
                image_id = file_path.stem
                if image_id in image_lookup:
                    duplicates.append(file_path)
                image_lookup[image_id] = str(file_path.resolve())
                count += 1
            logger.info(
                "Indexed %d image files in directory: %s", count, img_dir.name
            )

        if duplicates:
            logger.warning(
                "Detected %d duplicate image_id stems on disk. "
                "First 5 duplicate paths: %s",
                len(duplicates),
                [str(p) for p in duplicates[:5]],
            )

        return image_lookup

    def _resolve_image_paths(
        self, df: pd.DataFrame, lookup: Dict[str, str]
    ) -> pd.DataFrame:
        """Appends the resolved image path column to the metadata DataFrame."""
        df = df.copy()
        df["image_path"] = df["image_id"].map(lookup)
        resolved_count = df["image_path"].notna().sum()
        logger.info(
            "Resolved image paths: %d / %d", resolved_count, len(df)
        )
        return df

    def _verify_completeness(self, df: pd.DataFrame) -> None:
        """Ensures every metadata record maps to a valid image file path."""
        missing_mask = df["image_path"].isna()
        missing_count = missing_mask.sum()
        if missing_count > 0:
            sample_ids = df.loc[missing_mask, "image_id"].head(5).tolist()
            raise ValueError(
                f"Images declared in metadata do not exist on disk. "
                f"Total missing: {missing_count}. Sample image_ids: {sample_ids}"
            )
        logger.debug("Dataset image completeness verification passed.")

    def _validate_lesion_consistency(self, df: pd.DataFrame) -> None:
        """Ensures each lesion has a single unique diagnosis.

        Raises:
            ValueError: If any lesion_id is associated with multiple labels.
        """
        lesion_dx_groups = df.groupby("lesion_id")["dx"].nunique()
        inconsistent_lesions = lesion_dx_groups[lesion_dx_groups > 1]

        if not inconsistent_lesions.empty:
            diagnostics = []
            for lesion_id in inconsistent_lesions.index[:5]:
                conflicting_classes = df.loc[
                    df["lesion_id"] == lesion_id, "dx"
                ].unique()
                diagnostics.append(
                    f"  Lesion ID '{lesion_id}' is mapped to conflicting diagnoses: {list(conflicting_classes)}"
                )

            raise ValueError(
                f"Data inconsistency: {len(inconsistent_lesions)} lesion(s) mapped to multiple classes. "
                f"First 5 conflicting cases:\n" + "\n".join(diagnostics)
            )

        logger.debug("Lesion consistency checks completed successfully.")


# ---------------------------------------------------------------------------
# Module Helper Functions
# ---------------------------------------------------------------------------


def load_ham10000(dataset_dir: str = DATASET_DIR) -> pd.DataFrame:
    """Convenience wrapper for loading the validated HAM10000 DataFrame."""
    loader = HAM10000Loader(dataset_dir=dataset_dir)
    return loader.load()


# ---------------------------------------------------------------------------
# Standalone Execution Mode
# ---------------------------------------------------------------------------


def main() -> None:
    """Standalone entry point for verifying the dataset loader."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    border = "=" * 80
    print(border)
    print("                 HAM10000 DATASET LOADER VERIFICATION MODE")
    print(border)

    try:
        loader = HAM10000Loader()
        df = loader.load()

        print("\n--- DATASET INTEGRITY SUMMARY ---")
        print(f"  Total Images Loaded:         {len(df):,}")
        print(f"  Unique Lesion IDs:           {df['lesion_id'].nunique():,}")
        print(f"  Expected Columns Present:    Yes")
        print(f"  Image Path Resolution:       Completeness Verified")

        print("\n--- CLINICAL CLASS DISTRIBUTION ---")
        class_names = loader.get_class_names()
        for label, count in df["dx"].value_counts().sort_index().items():
            percentage = (count / len(df)) * 100
            print(
                f"  {label:<6} ({class_names[label]:<25}): {count:>5,} ({percentage:>5.2f}%)"
            )

        # Run analysis & save reports
        print("\n--- EXPORTING ANALYSES AND METADATA ---")
        report_path = loader.export_lesion_report(df)
        print(f"  [OK] Saved lesion report to: {report_path}")

        metadata_path = loader.save_dataset_metadata(df)
        print(f"  [OK] Saved metadata JSON to: {metadata_path}")

        print("\n" + border)
        print("  [SUCCESS] All data loader integrity verifications passed.")
        print(border)

    except Exception as err:
        logger.exception("Verification failed with error: %s", err)
        print("\n" + border)
        print(f"  [FAILURE] Verification failed: {err}")
        print(border)


if __name__ == "__main__":
    main()
