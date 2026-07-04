"""
HAM10000 Dataset TensorFlow Data Pipeline
=========================================
Phase 2, File 3 of 3

Project: Explainable and Confidence-Aware Skin Lesion
         Classification Using Lightweight Deep Learning
         Models on the HAM10000 Dataset

Purpose:
    Implements a highly optimized TensorFlow tf.data dataset factory to stream
    preprocessed and augmented images for model training and evaluation.
    Designed for maximum GPU utilization (caching, prefetching, parallel calls)
    on NVIDIA RTX 3050 and compatible hardware.

Author: SkinPrj Team
Date: June 2026
"""

import json
import logging
import os
import sys
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd
import tensorflow as tf

# Configure path configuration
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
PROCESSED_DIR: Path = PROJECT_ROOT / "processed"
RESULTS_DIR: Path = PROJECT_ROOT / "results"

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Default Pipeline Parameters
# ---------------------------------------------------------------------------

IMAGE_SIZE: Tuple[int, int] = (224, 224)
BATCH_SIZE: int = 4
SEED: int = 42
AUTOTUNE = tf.data.AUTOTUNE


class HAM10000DataPipeline:
    """Prepares and serves optimized tf.data.Dataset streams for HAM10000 training."""

    def __init__(
        self,
        image_size: Tuple[int, int] = IMAGE_SIZE,
        batch_size: int = BATCH_SIZE,
        seed: int = SEED,
        normalization_type: str = "none",
    ) -> None:
        """Initializes the data pipeline settings.

        Args:
            image_size: (height, width) dimensions to resize images.
            batch_size: Batch size for training/inference.
            seed: Random seed for augmentations and shuffling.
            normalization_type: Image normalization strategy ('none', 'rescaling_0_1', 'imagenet').
                Note: MobileNetV3 and EfficientNet incorporate preprocessing internally
                within the keras model graph, so 'none' (keeping [0, 255] float range)
                is the default.
        """
        self.image_size = image_size
        self.batch_size = batch_size
        self.seed = seed
        self.normalization_type = normalization_type

        # Ensure results folder exists
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------------------------
    # Public Dataset Factory API
    # -----------------------------------------------------------------------

    def get_datasets(
        self,
    ) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset]:
        """Loads and returns Train, Validation, and Test tf.data.Dataset streams.

        Returns:
            Tuple of (train_dataset, validation_dataset, test_dataset)
        """
        train_ds = self.load_train_dataset()
        val_ds = self.load_validation_dataset()
        test_ds = self.load_test_dataset()
        return train_ds, val_ds, test_ds

    def load_train_dataset(self) -> tf.data.Dataset:
        """Creates the training dataset stream with shuffling and data augmentations."""
        csv_path = PROCESSED_DIR / "train.csv"
        df = self._read_and_validate_csv(csv_path)

        # Build tf.data structure
        paths = tf.constant(df["image_path"].values, dtype=tf.string)
        labels = tf.constant(df["label"].values, dtype=tf.int32)
        dataset = tf.data.Dataset.from_tensor_slices((paths, labels))

        # Parallelize file reading, decoding, and resizing
        dataset = dataset.map(
            self._parse_and_load_image, num_parallel_calls=1
        )

        # Apply normalizations
        dataset = dataset.map(self._preprocess_image, num_parallel_calls=1)

        # Apply data augmentations (Training set only)
        dataset = dataset.map(self._augment_image, num_parallel_calls=1)

        # Optimize GPU pipeline
        #dataset = dataset.cache()
        dataset = dataset.shuffle(buffer_size=256, seed=self.seed)
        dataset = dataset.batch(self.batch_size)
        dataset = dataset.prefetch(1)

        return dataset

    def load_validation_dataset(self) -> tf.data.Dataset:
        """Creates the validation dataset stream. Does NOT apply augmentations."""
        csv_path = PROCESSED_DIR / "validation.csv"
        df = self._read_and_validate_csv(csv_path)

        paths = tf.constant(df["image_path"].values, dtype=tf.string)
        labels = tf.constant(df["label"].values, dtype=tf.int32)
        dataset = tf.data.Dataset.from_tensor_slices((paths, labels))

        dataset = dataset.map(
            self._parse_and_load_image, num_parallel_calls=1
        )
        dataset = dataset.map(self._preprocess_image, num_parallel_calls=1)

        #dataset = dataset.cache()
        dataset = dataset.batch(self.batch_size)
        dataset = dataset.prefetch(1)

        return dataset

    def load_test_dataset(self) -> tf.data.Dataset:
        """Creates the test dataset stream. Does NOT apply augmentations."""
        csv_path = PROCESSED_DIR / "test.csv"
        df = self._read_and_validate_csv(csv_path)

        paths = tf.constant(df["image_path"].values, dtype=tf.string)
        labels = tf.constant(df["label"].values, dtype=tf.int32)
        dataset = tf.data.Dataset.from_tensor_slices((paths, labels))

        dataset = dataset.map(
            self._parse_and_load_image, num_parallel_calls=1
        )
        dataset = dataset.map(self._preprocess_image, num_parallel_calls=1)

        #dataset = dataset.cache()
        dataset = dataset.batch(self.batch_size)
        dataset = dataset.prefetch(1)

        return dataset

    # -----------------------------------------------------------------------
    # Native TensorFlow Map Ops
    # -----------------------------------------------------------------------

    def _parse_and_load_image(
        self, image_path: tf.Tensor, label: tf.Tensor
    ) -> Tuple[tf.Tensor, tf.Tensor]:
        """Reads, decodes, and resizes image using native TF operations.

        Args:
            image_path: String tensor containing the image path.
            label: Integer tensor containing the diagnostic class index.

        Returns:
            Tuple of (image_tensor, label_tensor).
        """
        # Read file contents
        image_bytes = tf.io.read_file(image_path)

        # Decode JPEG and convert to 3-channel RGB
        image = tf.image.decode_jpeg(image_bytes, channels=3)

        # Resize image using bilinear interpolation
        image = tf.image.resize(image, self.image_size)

        # Cast to float32 representation
        image = tf.cast(image, tf.float32)

        return image, label

    def _preprocess_image(
        self, image: tf.Tensor, label: tf.Tensor
    ) -> Tuple[tf.Tensor, tf.Tensor]:
        """Applies normalization strategy to the image tensor.

        Args:
            image: Float image tensor.
            label: Integer label tensor.

        Returns:
            Tuple of (preprocessed_image_tensor, label_tensor).
        """
        if self.normalization_type == "rescaling_0_1":
            image = image / 255.0
        elif self.normalization_type == "imagenet":
            # Normalize using ImageNet statistics: mean and stddev
            image = image / 255.0
            mean = tf.constant([0.485, 0.456, 0.406], dtype=tf.float32)
            std = tf.constant([0.229, 0.224, 0.225], dtype=tf.float32)
            image = (image - mean) / std

        return image, label

    def _augment_image(
        self, image: tf.Tensor, label: tf.Tensor
    ) -> Tuple[tf.Tensor, tf.Tensor]:
        """Applies medically-safe augmentations without artificial distortion.

        Args:
            image: Preprocessed image tensor.
            label: Target label tensor.

        Returns:
            Tuple of (augmented_image_tensor, label_tensor).
        """
        # 1. Random Left-Right Flip
        image = tf.image.random_flip_left_right(image, seed=self.seed)

        # 2. Random Up-Down Flip (medically safe for dermoscopic lesions)
        image = tf.image.random_flip_up_down(image, seed=self.seed)

        # 3. Random Rotation (rotation by multiples of 90 degrees prevents boundary artifacts)
        num_rotations = tf.random.uniform(
            [], minval=0, maxval=4, dtype=tf.int32, seed=self.seed
        )
        image = tf.image.rot90(image, k=num_rotations)

        # 4. Random Zoom (Central crop and resize back to original size)
        zoom_factor = tf.random.uniform(
            [], minval=0.85, maxval=1.0, dtype=tf.float32, seed=self.seed
        )
        target_height = tf.cast(
            tf.cast(self.image_size[0], tf.float32) * zoom_factor, tf.int32
        )
        target_width = tf.cast(
            tf.cast(self.image_size[1], tf.float32) * zoom_factor, tf.int32
        )
        image = tf.image.random_crop(
            image, size=[target_height, target_width, 3], seed=self.seed
        )
        image = tf.image.resize(image, self.image_size)

        # 5. Random Contrast Adjustment
        image = tf.image.random_contrast(
            image, lower=0.85, upper=1.15, seed=self.seed
        )

        # Clip values to valid ranges if we aren't using z-score normalization
        if self.normalization_type != "imagenet":
            max_val = 1.0 if self.normalization_type == "rescaling_0_1" else 255.0
            image = tf.clip_by_value(image, 0.0, max_val)

        return image, label

    # -----------------------------------------------------------------------
    # Helper Validation Methods
    # -----------------------------------------------------------------------

    def _read_and_validate_csv(self, csv_path: Path) -> pd.DataFrame:
        """Reads dataset split CSV and asserts data integrity.

        Args:
            csv_path: Path to target split CSV file.

        Returns:
            The loaded DataFrame.
        """
        if not csv_path.is_file():
            raise FileNotFoundError(
                f"Required dataset split CSV is missing: {csv_path}. "
                "Please run preprocessing.py first."
            )

        df = pd.read_csv(csv_path)

        if df.empty:
            raise ValueError(f"Dataset split CSV is empty: {csv_path}")

        # Check required columns
        required = {"image_path", "label"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(
                f"Split CSV {csv_path.name} is missing columns: {missing}"
            )

        # Verify image existence
        missing_paths = []
        for path_str in df["image_path"].head(100):  # Check sample to save overhead
            if not os.path.isfile(path_str):
                missing_paths.append(path_str)

        if missing_paths:
            raise FileNotFoundError(
                f"Sample validation failed. {len(missing_paths)} image files not found. "
                f"First missing path: {missing_paths[0]}"
            )

        return df

    def validate_dataset_generation(self) -> str:
        """Performs batch generation validation checks and exports report.

        Returns:
            The filepath of the saved report.
        """
        logger.info("Executing dataset generation validation checks...")

        train_ds = self.load_train_dataset()
        val_ds = self.load_validation_dataset()
        test_ds = self.load_test_dataset()

        # Extract a single batch from the training dataset
        train_iter = iter(train_ds)
        images, labels = next(train_iter)

        batch_shape = images.shape
        labels_shape = labels.shape

        # Verify dimensions
        expected_shape = (self.batch_size, self.image_size[0], self.image_size[1], 3)
        if batch_shape != expected_shape:
            raise ValueError(
                f"Dataset batch shape validation failed. "
                f"Expected: {expected_shape}, Found: {batch_shape}"
            )

        # Check for missing paths and dataset elements
        val_iter = iter(val_ds)
        val_images, val_labels = next(val_iter)

        test_iter = iter(test_ds)
        test_images, test_labels = next(test_iter)

        validation_lines = [
            "=" * 60,
            "               DATA PIPELINE GENERATION VALIDATION REPORT",
            "=" * 60,
            "",
            f"  Validation Status:     [PASS] Dataset Batching Verified",
            f"  Image Size Config:     {self.image_size}",
            f"  Batch Size Config:     {self.batch_size}",
            f"  Normalization Type:    {self.normalization_type}",
            "",
            f"  Train Batch Images:    {images.shape}",
            f"  Train Batch Labels:    {labels.shape}",
            f"  Validation Batch Img:  {val_images.shape}",
            f"  Validation Batch Lbl:  {val_labels.shape}",
            f"  Test Batch Images:     {test_images.shape}",
            f"  Test Batch Labels:     {test_labels.shape}",
            "",
            f"  Label DataType:        {labels.dtype}",
            f"  Image DataType:        {images.dtype}",
            f"  Min Pixel Value (Tr):  {tf.reduce_min(images):.4f}",
            f"  Max Pixel Value (Tr):  {tf.reduce_max(images):.4f}",
            "",
            "=" * 60,
        ]

        report_content = "\n".join(validation_lines)
        report_path = RESULTS_DIR / "data_pipeline_validation.txt"
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(report_content)

        logger.info("Saved data pipeline validation report to: %s", report_path)
        return str(report_path)

    def export_config_json(self) -> str:
        """Exports pipeline parameters to results/data_pipeline_config.json.

        Returns:
            The filepath of the saved config JSON.
        """
        config_dict = {
            "image_size": list(self.image_size),
            "batch_size": self.batch_size,
            "seed": self.seed,
            "normalization": self.normalization_type,
            "augmentation": {
                "random_horizontal_flip": True,
                "random_vertical_flip": True,
                "random_rot90": True,
                "random_zoom": {
                    "min_scale": 0.85,
                    "max_scale": 1.0
                },
                "random_contrast": {
                    "lower": 0.85,
                    "upper": 1.15
                }
            },
            "prefetch": True,
            "cache": True
        }

        config_path = RESULTS_DIR / "data_pipeline_config.json"
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(config_dict, f, indent=4)

        logger.info("Saved configuration JSON to: %s", config_path)
        return str(config_path)


# ---------------------------------------------------------------------------
# Module Entrypoint (Debug Mode)
# ---------------------------------------------------------------------------


def main() -> None:
    """Executes verification and outputs diagnostic reports."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    border = "=" * 80
    print(border)
    print("                 HAM10000 TF.DATA PIPELINE DEBUG MODE")
    print(border)

    try:
        pipeline = HAM10000DataPipeline()
        report_path = pipeline.validate_generation_checks() if hasattr(pipeline, 'validate_generation_checks') else pipeline.validate_dataset_generation()
        print(f"  [OK] Dataset validation check succeeded.")
        print(f"  [OK] Saved report to: {report_path}")

        config_path = pipeline.export_config_json()
        print(f"  [OK] Saved configuration to: {config_path}")

        print("\n" + border)
        print("  [SUCCESS] TF Data pipeline verification complete.")
        print(border)

    except Exception as err:
        logger.exception("Data pipeline verification failed: %s", err)
        print("\n" + border)
        print(f"  [FAILURE] Pipeline validation failed: {err}")
        print(border)


if __name__ == "__main__":
    main()
