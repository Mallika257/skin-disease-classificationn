"""
============================================================
HAM10000 Dataset Analysis Script
============================================================
Phase 1: Comprehensive Dataset Analysis & Research Preparation

Project: Explainable Lightweight Deep Learning Framework
         for Skin Lesion Classification using HAM10000 Dataset

Purpose:
    - Load and validate HAM10000 metadata
    - Analyze class distribution and demographic features
    - Compute class imbalance metrics and training weights
    - Verify image availability across both image folders
    - Generate publication-ready figures (300 DPI, IEEE format)
    - Export research notes for IEEE paper writing

Dataset Location: D:\\SkinDS\\SkinDataSet
Output Folders:   figures/, results/

Usage:
    python src/dataset_analysis.py

Author: SkinPrj Team
Date: June 2026
============================================================
"""

import os
import sys
import json
import glob
import warnings
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for file-only output
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
from PIL import Image

warnings.filterwarnings('ignore')

# ============================================================
# CONFIGURATION
# ============================================================

# Dataset paths
DATASET_DIR = r"D:\SkinDS\SkinDataSet"
METADATA_FILE = os.path.join(DATASET_DIR, "HAM10000_metadata.csv")
IMAGE_DIRS = [
    os.path.join(DATASET_DIR, "HAM10000_images_part_1"),
    os.path.join(DATASET_DIR, "HAM10000_images_part_2"),
]

# Project output paths (relative to project root)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGURES_DIR = os.path.join(PROJECT_ROOT, "figures")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

# HAM10000 class name mapping (abbreviation -> full clinical name)
CLASS_NAMES = {
    'akiec': 'Actinic Keratoses',
    'bcc':   'Basal Cell Carcinoma',
    'bkl':   'Benign Keratosis',
    'df':    'Dermatofibroma',
    'mel':   'Melanoma',
    'nv':    'Melanocytic Nevi',
    'vasc':  'Vascular Lesions',
}

# Publication-quality figure settings
FIGURE_DPI = 300
FONT_FAMILY = 'serif'
TITLE_SIZE = 14
LABEL_SIZE = 12
TICK_SIZE = 10
LEGEND_SIZE = 10

# Medical-themed color palette (consistent across all figures)
# Order matches sorted class keys: akiec, bcc, bkl, df, mel, nv, vasc
CLASS_COLORS = {
    'akiec': '#E74C3C',  # Red — precancerous
    'bcc':   '#E67E22',  # Orange — carcinoma
    'bkl':   '#3498DB',  # Blue — benign
    'df':    '#2ECC71',  # Green — benign
    'mel':   '#9B59B6',  # Purple — melanoma (dangerous)
    'nv':    '#1ABC9C',  # Teal — nevi (most common)
    'vasc':  '#F39C12',  # Amber — vascular
}


# ============================================================
# MATPLOTLIB GLOBAL STYLE CONFIGURATION
# ============================================================

def configure_matplotlib():
    """
    Configure matplotlib for IEEE publication-quality figures.
    
    Uses serif fonts, consistent sizing, and clean styling
    appropriate for academic paper inclusion.
    """
    plt.rcParams.update({
        'font.family': FONT_FAMILY,
        'font.size': TICK_SIZE,
        'axes.titlesize': TITLE_SIZE,
        'axes.labelsize': LABEL_SIZE,
        'xtick.labelsize': TICK_SIZE,
        'ytick.labelsize': TICK_SIZE,
        'legend.fontsize': LEGEND_SIZE,
        'figure.dpi': FIGURE_DPI,
        'savefig.dpi': FIGURE_DPI,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.15,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.grid': False,
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
        'savefig.facecolor': 'white',
    })


# ============================================================
# UTILITY FUNCTIONS
# ============================================================

def ensure_directories():
    """Create output directories if they don't exist."""
    os.makedirs(FIGURES_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    print(f"[OK] Output directories verified:")
    print(f"     Figures: {FIGURES_DIR}")
    print(f"     Results: {RESULTS_DIR}")


def print_section_header(title):
    """Print a formatted section header for console output."""
    width = 60
    print(f"\n{'='*width}")
    print(f"  {title}")
    print(f"{'='*width}")


def save_figure(fig, filename):
    """
    Save a matplotlib figure to the figures directory.
    
    Args:
        fig: matplotlib Figure object
        filename: Output filename (e.g., 'class_distribution_bar.png')
    """
    filepath = os.path.join(FIGURES_DIR, filename)
    fig.savefig(filepath, dpi=FIGURE_DPI, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close(fig)
    print(f"[SAVED] {filepath}")


# ============================================================
# STEP 1: LOAD AND INSPECT METADATA
# ============================================================

def load_metadata():
    """
    Load the HAM10000 metadata CSV file and perform initial inspection.
    
    Returns:
        pd.DataFrame: The loaded metadata DataFrame.
    
    Raises:
        FileNotFoundError: If the metadata CSV does not exist.
        ValueError: If the CSV is empty or has unexpected columns.
    """
    print_section_header("STEP 1: LOADING METADATA")
    
    # --- Validate file exists ---
    if not os.path.exists(METADATA_FILE):
        raise FileNotFoundError(
            f"Metadata file not found at: {METADATA_FILE}\n"
            f"Please ensure the HAM10000 dataset is at: {DATASET_DIR}"
        )
    
    # --- Load CSV ---
    df = pd.read_csv(METADATA_FILE)
    
    # --- Validate not empty ---
    if df.empty:
        raise ValueError("Metadata CSV is empty!")
    
    # --- Validate expected columns ---
    expected_cols = {'lesion_id', 'image_id', 'dx', 'dx_type', 'age', 'sex', 'localization'}
    actual_cols = set(df.columns)
    missing_cols = expected_cols - actual_cols
    if missing_cols:
        raise ValueError(
            f"Missing expected columns: {missing_cols}\n"
            f"Found columns: {list(df.columns)}"
        )
    
    # --- Print inspection results ---
    print(f"\n[OK] Metadata loaded successfully")
    print(f"\n--- Dataset Shape ---")
    print(f"  Rows:    {df.shape[0]:,}")
    print(f"  Columns: {df.shape[1]}")
    
    print(f"\n--- Column Names & Data Types ---")
    for col in df.columns:
        dtype = df[col].dtype
        non_null = df[col].notna().sum()
        print(f"  {col:20s}  dtype={str(dtype):10s}  non-null={non_null:,}")
    
    print(f"\n--- First 5 Rows ---")
    print(df.head().to_string(index=False))
    
    print(f"\n--- Last 5 Rows ---")
    print(df.tail().to_string(index=False))
    
    return df


# ============================================================
# STEP 2: VALIDATE DATASET INTEGRITY (MISSING VALUES)
# ============================================================

def analyze_missing_values(df):
    """
    Detect and report missing/null values across all columns.
    
    This is critical for research reproducibility — readers need to know
    how missing data was handled.
    
    Args:
        df: HAM10000 metadata DataFrame
    
    Returns:
        pd.DataFrame: Missing value summary table.
    """
    print_section_header("STEP 2: MISSING VALUE ANALYSIS")
    
    total_rows = len(df)
    missing_data = []
    
    for col in df.columns:
        n_missing = df[col].isna().sum()
        pct_missing = (n_missing / total_rows) * 100
        n_unique = df[col].nunique()
        missing_data.append({
            'Column': col,
            'Missing': n_missing,
            'Missing (%)': round(pct_missing, 2),
            'Non-Null': total_rows - n_missing,
            'Unique Values': n_unique,
            'Data Type': str(df[col].dtype),
        })
    
    missing_df = pd.DataFrame(missing_data)
    
    print(f"\n--- Missing Value Report ---")
    print(missing_df.to_string(index=False))
    
    # --- Highlight columns with missing values ---
    cols_with_missing = missing_df[missing_df['Missing'] > 0]
    if len(cols_with_missing) > 0:
        print(f"\n[WARNING] {len(cols_with_missing)} column(s) have missing values:")
        for _, row in cols_with_missing.iterrows():
            print(f"  - {row['Column']}: {row['Missing']:,} missing ({row['Missing (%)']:.2f}%)")
    else:
        print(f"\n[OK] No missing values detected in any column.")
    
    return missing_df


# ============================================================
# STEP 3: CLASS DISTRIBUTION ANALYSIS
# ============================================================

def analyze_class_distribution(df):
    """
    Analyze the distribution of diagnostic classes in the dataset.
    
    This analysis is essential for:
    - IEEE Paper Section 4 (Experimental Setup): justifying augmentation strategy
    - IEEE Paper Section 5 (Results): explaining per-class performance variations
    
    Args:
        df: HAM10000 metadata DataFrame
    
    Returns:
        pd.DataFrame: Class distribution table with counts and percentages.
    """
    print_section_header("STEP 3: CLASS DISTRIBUTION ANALYSIS")
    
    # --- Compute counts ---
    class_counts = df['dx'].value_counts().sort_index()
    total = class_counts.sum()
    
    # --- Build distribution table ---
    dist_data = []
    for cls_abbrev in sorted(CLASS_NAMES.keys()):
        count = class_counts.get(cls_abbrev, 0)
        pct = (count / total) * 100
        dist_data.append({
            'Abbreviation': cls_abbrev,
            'Full Name': CLASS_NAMES[cls_abbrev],
            'Count': count,
            'Percentage (%)': round(pct, 2),
        })
    
    dist_df = pd.DataFrame(dist_data)
    
    print(f"\n--- Class Distribution ---")
    print(dist_df.to_string(index=False))
    print(f"\n  Total samples: {total:,}")
    
    return dist_df


# ============================================================
# STEP 4: CLASS IMBALANCE ANALYSIS
# ============================================================

def analyze_class_imbalance(df):
    """
    Compute class imbalance metrics and training weights.
    
    This is a key research contribution: demonstrating awareness of class
    imbalance and providing a principled solution (class weights) that
    improves model fairness across rare diagnoses.
    
    Metrics computed:
    - Majority/minority class identification
    - Imbalance ratio (majority count / minority count)
    - Imbalance factor (1 - 1/imbalance_ratio)
    - Sklearn-style balanced class weights
    
    Args:
        df: HAM10000 metadata DataFrame
    
    Returns:
        dict: Class weights dictionary {class_name: weight}
    """
    print_section_header("STEP 4: CLASS IMBALANCE ANALYSIS")
    
    class_counts = df['dx'].value_counts()
    total = class_counts.sum()
    n_classes = len(class_counts)
    
    # --- Identify majority and minority classes ---
    majority_class = class_counts.idxmax()
    minority_class = class_counts.idxmin()
    majority_count = class_counts.max()
    minority_count = class_counts.min()
    
    # --- Compute imbalance metrics ---
    imbalance_ratio = majority_count / minority_count
    imbalance_factor = 1 - (1 / imbalance_ratio)
    
    print(f"\n--- Imbalance Metrics ---")
    print(f"  Majority class:     {majority_class} ({CLASS_NAMES[majority_class]}) — {majority_count:,} samples")
    print(f"  Minority class:     {minority_class} ({CLASS_NAMES[minority_class]}) — {minority_count:,} samples")
    print(f"  Imbalance ratio:    {imbalance_ratio:.2f}:1")
    print(f"  Imbalance factor:   {imbalance_factor:.4f}")
    
    # --- Compute balanced class weights ---
    # Formula: weight_i = total / (n_classes * count_i)
    # This is the same formula used by sklearn.utils.class_weight.compute_class_weight
    class_weights = {}
    print(f"\n--- Class Weights (for model training) ---")
    for cls_name in sorted(CLASS_NAMES.keys()):
        count = class_counts.get(cls_name, 1)
        weight = total / (n_classes * count)
        class_weights[cls_name] = round(weight, 4)
        print(f"  {cls_name:8s} ({CLASS_NAMES[cls_name]:25s}): weight = {weight:.4f}  (n={count:,})")
    
    # --- Save class weights as JSON ---
    weights_path = os.path.join(RESULTS_DIR, "class_weights.json")
    weights_output = {
        'class_weights': class_weights,
        'metadata': {
            'formula': 'total_samples / (n_classes * class_count)',
            'total_samples': int(total),
            'n_classes': n_classes,
            'majority_class': majority_class,
            'minority_class': minority_class,
            'imbalance_ratio': round(imbalance_ratio, 4),
            'imbalance_factor': round(imbalance_factor, 4),
            'generated_at': datetime.now().isoformat(),
        }
    }
    with open(weights_path, 'w') as f:
        json.dump(weights_output, f, indent=2)
    print(f"\n[SAVED] {weights_path}")
    
    # --- Recommendations ---
    print(f"\n--- Recommendations for Handling Imbalance ---")
    if imbalance_ratio > 10:
        severity = "SEVERE"
    elif imbalance_ratio > 5:
        severity = "MODERATE"
    else:
        severity = "MILD"
    
    print(f"  Severity: {severity} (ratio = {imbalance_ratio:.1f}:1)")
    print(f"  1. Use class weights during training (provided in class_weights.json)")
    print(f"  2. Apply data augmentation primarily to minority classes")
    print(f"  3. Use stratified train/val/test splits to preserve class proportions")
    print(f"  4. Report per-class metrics (precision, recall, F1) not just accuracy")
    print(f"  5. Consider oversampling minority classes during data loading")
    
    return class_weights


# ============================================================
# STEP 5: DEMOGRAPHIC ANALYSIS
# ============================================================

def analyze_demographics(df):
    """
    Analyze age, sex, and localization distributions.
    
    Demographic analysis is important for:
    - Identifying potential dataset biases (e.g., age/sex skew)
    - Understanding clinical context for the IEEE paper discussion section
    - Identifying threats to external validity
    
    Args:
        df: HAM10000 metadata DataFrame
    
    Returns:
        dict: Summary statistics for demographics
    """
    print_section_header("STEP 5: DEMOGRAPHIC ANALYSIS")
    
    demographics = {}
    
    # --- Age Analysis ---
    print(f"\n--- Age Distribution ---")
    age_data = df['age'].dropna()
    demographics['age'] = {
        'mean': round(age_data.mean(), 1),
        'median': round(age_data.median(), 1),
        'std': round(age_data.std(), 1),
        'min': round(age_data.min(), 1),
        'max': round(age_data.max(), 1),
        'missing': int(df['age'].isna().sum()),
    }
    print(f"  Mean:    {demographics['age']['mean']} years")
    print(f"  Median:  {demographics['age']['median']} years")
    print(f"  Std Dev: {demographics['age']['std']} years")
    print(f"  Range:   {demographics['age']['min']} — {demographics['age']['max']} years")
    print(f"  Missing: {demographics['age']['missing']} entries")
    
    # --- Sex Analysis ---
    print(f"\n--- Sex Distribution ---")
    sex_counts = df['sex'].value_counts(dropna=False)
    demographics['sex'] = {}
    for sex_val, count in sex_counts.items():
        label = str(sex_val) if pd.notna(sex_val) else 'unknown'
        pct = (count / len(df)) * 100
        demographics['sex'][label] = {'count': int(count), 'percentage': round(pct, 2)}
        print(f"  {label:10s}: {count:,} ({pct:.1f}%)")
    
    # --- Localization Analysis ---
    print(f"\n--- Localization Distribution ---")
    loc_counts = df['localization'].value_counts()
    demographics['localization'] = {}
    for loc, count in loc_counts.items():
        pct = (count / len(df)) * 100
        demographics['localization'][loc] = {'count': int(count), 'percentage': round(pct, 2)}
        print(f"  {loc:25s}: {count:,} ({pct:.1f}%)")
    
    # --- Diagnosis Type Analysis ---
    print(f"\n--- Diagnosis Method (dx_type) Distribution ---")
    dx_type_counts = df['dx_type'].value_counts()
    demographics['dx_type'] = {}
    for dx_type, count in dx_type_counts.items():
        pct = (count / len(df)) * 100
        demographics['dx_type'][dx_type] = {'count': int(count), 'percentage': round(pct, 2)}
        print(f"  {dx_type:15s}: {count:,} ({pct:.1f}%)")
    
    # --- Unique Lesions vs Images ---
    n_unique_lesions = df['lesion_id'].nunique()
    n_images = len(df)
    avg_images_per_lesion = n_images / n_unique_lesions
    demographics['unique_lesions'] = n_unique_lesions
    demographics['avg_images_per_lesion'] = round(avg_images_per_lesion, 2)
    
    print(f"\n--- Lesion vs Image Count ---")
    print(f"  Unique lesions:        {n_unique_lesions:,}")
    print(f"  Total images:          {n_images:,}")
    print(f"  Avg images per lesion: {avg_images_per_lesion:.2f}")
    
    return demographics


# ============================================================
# STEP 6: IMAGE AVAILABILITY VERIFICATION
# ============================================================

def verify_images(df):
    """
    Verify that every image_id in the metadata has a corresponding .jpg file,
    and check for orphaned images not referenced in metadata.
    
    This is critical for data integrity — training on corrupted or missing
    images will produce unreliable results.
    
    Args:
        df: HAM10000 metadata DataFrame
    
    Returns:
        dict: Verification report with matched, missing, and orphaned counts.
    """
    print_section_header("STEP 6: IMAGE AVAILABILITY VERIFICATION")
    
    # --- Collect all available image files from both folders ---
    available_images = {}
    for img_dir in IMAGE_DIRS:
        if not os.path.exists(img_dir):
            print(f"[WARNING] Image directory not found: {img_dir}")
            continue
        
        for img_file in os.listdir(img_dir):
            if img_file.lower().endswith('.jpg'):
                image_id = os.path.splitext(img_file)[0]
                available_images[image_id] = os.path.join(img_dir, img_file)
    
    print(f"\n  Total image files found: {len(available_images):,}")
    
    # --- Check metadata image_ids against available files ---
    metadata_ids = set(df['image_id'].values)
    available_ids = set(available_images.keys())
    
    matched = metadata_ids & available_ids
    missing_from_disk = metadata_ids - available_ids
    orphaned_on_disk = available_ids - metadata_ids
    
    report = {
        'total_metadata_ids': len(metadata_ids),
        'total_image_files': len(available_ids),
        'matched': len(matched),
        'missing_from_disk': len(missing_from_disk),
        'orphaned_on_disk': len(orphaned_on_disk),
        'missing_ids': sorted(list(missing_from_disk))[:20],  # First 20 for report
        'orphaned_ids': sorted(list(orphaned_on_disk))[:20],
        'image_paths': available_images,
    }
    
    print(f"\n--- Verification Report ---")
    print(f"  Metadata image IDs:  {report['total_metadata_ids']:,}")
    print(f"  Image files on disk: {report['total_image_files']:,}")
    print(f"  Matched:             {report['matched']:,}")
    print(f"  Missing from disk:   {report['missing_from_disk']:,}")
    print(f"  Orphaned on disk:    {report['orphaned_on_disk']:,}")
    
    if report['missing_from_disk'] > 0:
        print(f"\n[WARNING] Missing images (first 20):")
        for img_id in report['missing_ids']:
            print(f"    - {img_id}")
    
    if report['orphaned_on_disk'] > 0:
        print(f"\n[INFO] Orphaned images not in metadata (first 20):")
        for img_id in report['orphaned_ids']:
            print(f"    - {img_id}")
    
    if report['missing_from_disk'] == 0 and report['orphaned_on_disk'] == 0:
        print(f"\n[OK] Perfect match — all metadata images found, no orphans.")
    elif report['missing_from_disk'] == 0:
        print(f"\n[OK] All metadata images are available on disk.")
    
    return report


# ============================================================
# FIGURE GENERATION FUNCTIONS
# ============================================================

def generate_bar_chart(df):
    """
    Generate a bar chart of class distribution with count and percentage labels.
    
    Output: figures/class_distribution_bar.png
    """
    print_section_header("FIGURE: Class Distribution Bar Chart")
    
    class_counts = df['dx'].value_counts().sort_index()
    total = class_counts.sum()
    
    classes = list(class_counts.index)
    counts = list(class_counts.values)
    colors = [CLASS_COLORS[c] for c in classes]
    full_names = [CLASS_NAMES[c] for c in classes]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    bars = ax.bar(range(len(classes)), counts, color=colors, edgecolor='white',
                  linewidth=0.8, width=0.7, zorder=3)
    
    # Add count and percentage labels on bars
    for i, (bar, count) in enumerate(zip(bars, counts)):
        pct = (count / total) * 100
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + total * 0.008,
                f'{count:,}\n({pct:.1f}%)', ha='center', va='bottom',
                fontsize=9, fontweight='bold')
    
    ax.set_xticks(range(len(classes)))
    ax.set_xticklabels([f'{fn}\n({c})' for c, fn in zip(classes, full_names)],
                       rotation=25, ha='right', fontsize=9)
    ax.set_ylabel('Number of Images', fontsize=LABEL_SIZE)
    ax.set_title('HAM10000 Class Distribution', fontsize=TITLE_SIZE, fontweight='bold', pad=15)
    
    # Add subtle horizontal grid
    ax.yaxis.grid(True, alpha=0.3, linestyle='--', zorder=0)
    ax.set_axisbelow(True)
    
    # Add total annotation
    ax.text(0.98, 0.95, f'Total: {total:,} images',
            transform=ax.transAxes, ha='right', va='top',
            fontsize=10, style='italic',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='lightgray', alpha=0.5))
    
    fig.tight_layout()
    save_figure(fig, 'class_distribution_bar.png')


def generate_pie_chart(df):
    """
    Generate a pie chart of class proportions.
    
    Output: figures/class_distribution_pie.png
    """
    print_section_header("FIGURE: Class Distribution Pie Chart")
    
    class_counts = df['dx'].value_counts().sort_index()
    
    classes = list(class_counts.index)
    counts = list(class_counts.values)
    colors = [CLASS_COLORS[c] for c in classes]
    labels = [f'{CLASS_NAMES[c]}\n({c})' for c in classes]
    
    fig, ax = plt.subplots(figsize=(9, 7))
    
    # Explode the smallest classes slightly for visibility
    total = sum(counts)
    explode = [0.05 if (c / total) < 0.05 else 0.02 for c in counts]
    
    wedges, texts, autotexts = ax.pie(
        counts, labels=labels, colors=colors, explode=explode,
        autopct='%1.1f%%', startangle=140, pctdistance=0.8,
        wedgeprops=dict(edgecolor='white', linewidth=1.5),
        textprops=dict(fontsize=9)
    )
    
    # Style percentage text
    for autotext in autotexts:
        autotext.set_fontsize(8)
        autotext.set_fontweight('bold')
    
    ax.set_title('HAM10000 Class Proportions', fontsize=TITLE_SIZE,
                 fontweight='bold', pad=20)
    
    fig.tight_layout()
    save_figure(fig, 'class_distribution_pie.png')


def generate_age_histogram(df):
    """
    Generate an age distribution histogram with per-class breakdown.
    
    Output: figures/age_distribution.png
    """
    print_section_header("FIGURE: Age Distribution")
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # --- Left: Overall age histogram ---
    ax1 = axes[0]
    age_data = df['age'].dropna()
    
    ax1.hist(age_data, bins=30, color='#3498DB', edgecolor='white',
             linewidth=0.8, alpha=0.85, zorder=3)
    ax1.axvline(age_data.mean(), color='#E74C3C', linestyle='--', linewidth=1.5,
                label=f'Mean = {age_data.mean():.1f} yrs')
    ax1.axvline(age_data.median(), color='#2ECC71', linestyle='--', linewidth=1.5,
                label=f'Median = {age_data.median():.1f} yrs')
    
    ax1.set_xlabel('Age (years)', fontsize=LABEL_SIZE)
    ax1.set_ylabel('Frequency', fontsize=LABEL_SIZE)
    ax1.set_title('Overall Age Distribution', fontsize=TITLE_SIZE, fontweight='bold')
    ax1.legend(fontsize=LEGEND_SIZE, loc='upper left')
    ax1.yaxis.grid(True, alpha=0.3, linestyle='--', zorder=0)
    ax1.set_axisbelow(True)
    
    # --- Right: Age distribution per class (box plot style using hist) ---
    ax2 = axes[1]
    sorted_classes = sorted(CLASS_NAMES.keys())
    age_per_class = [df[df['dx'] == c]['age'].dropna().values for c in sorted_classes]
    
    bp = ax2.boxplot(age_per_class, patch_artist=True, notch=False,
                     widths=0.6, showfliers=True,
                     flierprops=dict(marker='o', markersize=3, alpha=0.4))
    
    for patch, cls in zip(bp['boxes'], sorted_classes):
        patch.set_facecolor(CLASS_COLORS[cls])
        patch.set_alpha(0.7)
        patch.set_edgecolor('gray')
    for median in bp['medians']:
        median.set_color('black')
        median.set_linewidth(1.5)
    
    ax2.set_xticklabels(sorted_classes, fontsize=TICK_SIZE)
    ax2.set_xlabel('Diagnosis Class', fontsize=LABEL_SIZE)
    ax2.set_ylabel('Age (years)', fontsize=LABEL_SIZE)
    ax2.set_title('Age Distribution by Class', fontsize=TITLE_SIZE, fontweight='bold')
    ax2.yaxis.grid(True, alpha=0.3, linestyle='--', zorder=0)
    ax2.set_axisbelow(True)
    
    fig.tight_layout(w_pad=3)
    save_figure(fig, 'age_distribution.png')


def generate_sex_chart(df):
    """
    Generate a sex distribution bar chart.
    
    Output: figures/sex_distribution.png
    """
    print_section_header("FIGURE: Sex Distribution")
    
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    
    # --- Left: Overall sex distribution ---
    ax1 = axes[0]
    sex_counts = df['sex'].value_counts(dropna=False)
    
    # Clean up NaN labels
    labels = []
    values = []
    for label, count in sex_counts.items():
        labels.append(str(label) if pd.notna(label) else 'Unknown')
        values.append(count)
    
    sex_colors = ['#3498DB', '#E74C3C', '#95A5A6'][:len(labels)]
    bars = ax1.bar(labels, values, color=sex_colors, edgecolor='white',
                   linewidth=0.8, width=0.5, zorder=3)
    
    for bar, val in zip(bars, values):
        pct = (val / len(df)) * 100
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + len(df) * 0.005,
                 f'{val:,}\n({pct:.1f}%)', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    ax1.set_ylabel('Number of Images', fontsize=LABEL_SIZE)
    ax1.set_title('Overall Sex Distribution', fontsize=TITLE_SIZE, fontweight='bold')
    ax1.yaxis.grid(True, alpha=0.3, linestyle='--', zorder=0)
    ax1.set_axisbelow(True)
    
    # --- Right: Sex distribution per class (stacked) ---
    ax2 = axes[1]
    sorted_classes = sorted(CLASS_NAMES.keys())
    sex_values = df['sex'].dropna().unique()
    
    x = np.arange(len(sorted_classes))
    width = 0.35
    
    for i, sex_val in enumerate(sorted(sex_values)):
        counts_per_class = [len(df[(df['dx'] == c) & (df['sex'] == sex_val)]) for c in sorted_classes]
        offset = (i - 0.5) * width
        bars = ax2.bar(x + offset, counts_per_class, width,
                       label=sex_val.capitalize(), color=sex_colors[i],
                       edgecolor='white', linewidth=0.8, zorder=3)
    
    ax2.set_xticks(x)
    ax2.set_xticklabels(sorted_classes, fontsize=TICK_SIZE)
    ax2.set_xlabel('Diagnosis Class', fontsize=LABEL_SIZE)
    ax2.set_ylabel('Number of Images', fontsize=LABEL_SIZE)
    ax2.set_title('Sex Distribution by Class', fontsize=TITLE_SIZE, fontweight='bold')
    ax2.legend(fontsize=LEGEND_SIZE)
    ax2.yaxis.grid(True, alpha=0.3, linestyle='--', zorder=0)
    ax2.set_axisbelow(True)
    
    fig.tight_layout(w_pad=3)
    save_figure(fig, 'sex_distribution.png')


def generate_localization_chart(df):
    """
    Generate a horizontal bar chart of body localization distribution.
    
    Output: figures/localization_distribution.png
    """
    print_section_header("FIGURE: Localization Distribution")
    
    loc_counts = df['localization'].value_counts().sort_values(ascending=True)
    total = len(df)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Use a gradient from light to dark teal
    n = len(loc_counts)
    cmap = plt.cm.viridis
    colors = [cmap(0.3 + 0.6 * i / n) for i in range(n)]
    
    bars = ax.barh(range(n), loc_counts.values, color=colors,
                   edgecolor='white', linewidth=0.8, height=0.7, zorder=3)
    
    ax.set_yticks(range(n))
    ax.set_yticklabels(loc_counts.index, fontsize=TICK_SIZE)
    ax.set_xlabel('Number of Images', fontsize=LABEL_SIZE)
    ax.set_title('Lesion Localization Distribution', fontsize=TITLE_SIZE,
                 fontweight='bold', pad=15)
    
    # Add count labels
    for i, (bar, count) in enumerate(zip(bars, loc_counts.values)):
        pct = (count / total) * 100
        ax.text(bar.get_width() + total * 0.005, bar.get_y() + bar.get_height() / 2,
                f'{count:,} ({pct:.1f}%)', ha='left', va='center', fontsize=9)
    
    ax.xaxis.grid(True, alpha=0.3, linestyle='--', zorder=0)
    ax.set_axisbelow(True)
    
    fig.tight_layout()
    save_figure(fig, 'localization_distribution.png')


def generate_summary_table(df, missing_df, class_dist_df, demographics, verification):
    """
    Generate a rendered table image summarizing the entire dataset.
    
    Output: figures/dataset_summary_table.png
    """
    print_section_header("FIGURE: Dataset Summary Table")
    
    # --- Prepare summary data ---
    rows = [
        ['Total Images', f"{len(df):,}"],
        ['Unique Lesions', f"{df['lesion_id'].nunique():,}"],
        ['Number of Classes', f"{df['dx'].nunique()}"],
        ['Image Dimensions', '600 × 450 px (original)'],
        ['Image Format', 'JPEG (.jpg)'],
        ['Majority Class', f"{CLASS_NAMES.get(df['dx'].value_counts().idxmax(), 'N/A')} ({df['dx'].value_counts().max():,})"],
        ['Minority Class', f"{CLASS_NAMES.get(df['dx'].value_counts().idxmin(), 'N/A')} ({df['dx'].value_counts().min():,})"],
        ['Mean Age', f"{demographics['age']['mean']} ± {demographics['age']['std']} years"],
        ['Age Range', f"{demographics['age']['min']} — {demographics['age']['max']} years"],
        ['Missing Age Values', f"{demographics['age']['missing']:,}"],
        ['Images Verified', f"{verification['matched']:,} / {verification['total_metadata_ids']:,}"],
    ]
    
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.axis('off')
    
    table = ax.table(
        cellText=rows,
        colLabels=['Property', 'Value'],
        cellLoc='left',
        loc='center',
        colWidths=[0.45, 0.55],
    )
    
    # Style the table
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.6)
    
    # Header styling
    for j in range(2):
        cell = table[0, j]
        cell.set_facecolor('#2C3E50')
        cell.set_text_props(color='white', fontweight='bold', fontsize=11)
        cell.set_edgecolor('white')
    
    # Row styling (alternating)
    for i in range(1, len(rows) + 1):
        for j in range(2):
            cell = table[i, j]
            if i % 2 == 0:
                cell.set_facecolor('#ECF0F1')
            else:
                cell.set_facecolor('#FFFFFF')
            cell.set_edgecolor('#BDC3C7')
    
    ax.set_title('HAM10000 Dataset Summary', fontsize=TITLE_SIZE,
                 fontweight='bold', pad=20)
    
    fig.tight_layout()
    save_figure(fig, 'dataset_summary_table.png')


def generate_sample_images(df, verification):
    """
    Generate a grid of representative sample images from each class.
    
    Displays 5 sample images per class (7 classes = 35 images total).
    
    Output: figures/sample_images_per_class.png
    
    Args:
        df: HAM10000 metadata DataFrame
        verification: Image verification report dict containing image paths
    """
    print_section_header("FIGURE: Sample Images Per Class")
    
    image_paths = verification.get('image_paths', {})
    if not image_paths:
        print("[WARNING] No image paths available. Skipping sample image generation.")
        return
    
    sorted_classes = sorted(CLASS_NAMES.keys())
    n_samples = 5
    n_classes = len(sorted_classes)
    
    fig, axes = plt.subplots(n_classes, n_samples, figsize=(15, 21))
    
    for row, cls in enumerate(sorted_classes):
        # Get image IDs for this class
        class_image_ids = df[df['dx'] == cls]['image_id'].values
        
        # Filter to only those that exist on disk
        valid_ids = [img_id for img_id in class_image_ids if img_id in image_paths]
        
        if len(valid_ids) == 0:
            print(f"  [WARNING] No valid images found for class: {cls}")
            continue
        
        # Select samples (deterministic: first n for reproducibility)
        np.random.seed(42)
        selected = np.random.choice(valid_ids, size=min(n_samples, len(valid_ids)), replace=False)
        
        for col in range(n_samples):
            ax = axes[row, col]
            
            if col < len(selected):
                img_id = selected[col]
                img_path = image_paths[img_id]
                
                try:
                    img = Image.open(img_path)
                    ax.imshow(img)
                except Exception as e:
                    ax.text(0.5, 0.5, 'Error', ha='center', va='center',
                            transform=ax.transAxes, fontsize=9)
                    print(f"  [ERROR] Could not load {img_path}: {e}")
            
            ax.axis('off')
            
            # Add class label on the leftmost column
            if col == 0:
                ax.set_ylabel(f'{CLASS_NAMES[cls]}\n({cls})',
                             fontsize=10, fontweight='bold', rotation=0,
                             labelpad=100, ha='right', va='center')
    
    fig.suptitle('Representative Sample Images per Class',
                 fontsize=TITLE_SIZE + 2, fontweight='bold', y=1.01)
    fig.tight_layout()
    save_figure(fig, 'sample_images_per_class.png')


# ============================================================
# STEP 7: TEXT REPORTS
# ============================================================

def generate_dataset_summary(df, missing_df, class_dist_df, demographics, verification, class_weights):
    """
    Generate a comprehensive text summary of all analysis results.
    
    Output: results/dataset_summary.txt
    """
    print_section_header("GENERATING DATASET SUMMARY REPORT")
    
    summary_path = os.path.join(RESULTS_DIR, "dataset_summary.txt")
    
    class_counts = df['dx'].value_counts().sort_index()
    total = len(df)
    
    lines = []
    lines.append("=" * 70)
    lines.append("  HAM10000 DATASET ANALYSIS SUMMARY")
    lines.append(f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("=" * 70)
    
    lines.append("\n1. DATASET OVERVIEW")
    lines.append("-" * 40)
    lines.append(f"  Total samples:    {total:,}")
    lines.append(f"  Unique lesions:   {df['lesion_id'].nunique():,}")
    lines.append(f"  Number of classes: {df['dx'].nunique()}")
    lines.append(f"  Columns:          {', '.join(df.columns)}")
    
    lines.append("\n2. CLASS DISTRIBUTION")
    lines.append("-" * 40)
    for _, row in class_dist_df.iterrows():
        lines.append(f"  {row['Abbreviation']:8s} {row['Full Name']:30s} {row['Count']:>6,}  ({row['Percentage (%)']:>5.1f}%)")
    
    lines.append("\n3. CLASS IMBALANCE")
    lines.append("-" * 40)
    majority = class_counts.idxmax()
    minority = class_counts.idxmin()
    ratio = class_counts.max() / class_counts.min()
    lines.append(f"  Majority class: {majority} ({CLASS_NAMES[majority]}) — {class_counts.max():,}")
    lines.append(f"  Minority class: {minority} ({CLASS_NAMES[minority]}) — {class_counts.min():,}")
    lines.append(f"  Imbalance ratio: {ratio:.2f}:1")
    lines.append(f"  Class weights saved to: results/class_weights.json")
    
    lines.append("\n4. DEMOGRAPHICS")
    lines.append("-" * 40)
    lines.append(f"  Age: {demographics['age']['mean']} ± {demographics['age']['std']} years (range: {demographics['age']['min']}–{demographics['age']['max']})")
    lines.append(f"  Missing age values: {demographics['age']['missing']}")
    for sex, info in demographics['sex'].items():
        lines.append(f"  Sex — {sex}: {info['count']:,} ({info['percentage']:.1f}%)")
    
    lines.append("\n5. IMAGE VERIFICATION")
    lines.append("-" * 40)
    lines.append(f"  Metadata IDs:      {verification['total_metadata_ids']:,}")
    lines.append(f"  Files on disk:     {verification['total_image_files']:,}")
    lines.append(f"  Matched:           {verification['matched']:,}")
    lines.append(f"  Missing from disk: {verification['missing_from_disk']:,}")
    lines.append(f"  Orphaned on disk:  {verification['orphaned_on_disk']:,}")
    
    lines.append("\n6. MISSING VALUES")
    lines.append("-" * 40)
    for _, row in missing_df.iterrows():
        status = "✓" if row['Missing'] == 0 else "✗"
        lines.append(f"  [{status}] {row['Column']:20s}: {row['Missing']:,} missing ({row['Missing (%)']:.2f}%)")
    
    lines.append("\n" + "=" * 70)
    lines.append("  END OF REPORT")
    lines.append("=" * 70)
    
    report_text = "\n".join(lines)
    
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write(report_text)
    
    print(f"[SAVED] {summary_path}")
    return report_text


def generate_research_notes(df, demographics, verification, class_weights):
    """
    Generate automatically-written research notes for IEEE paper writing.
    
    These notes are designed to be directly useful for Section 4 (Experimental Setup),
    Section 5 (Results), and Section 6 (Discussion) of the IEEE paper.
    
    Output: results/research_notes.md
    """
    print_section_header("GENERATING RESEARCH NOTES")
    
    notes_path = os.path.join(RESULTS_DIR, "research_notes.md")
    
    class_counts = df['dx'].value_counts()
    total = len(df)
    majority_cls = class_counts.idxmax()
    minority_cls = class_counts.idxmin()
    imbalance_ratio = class_counts.max() / class_counts.min()
    
    notes = []
    notes.append("# HAM10000 Dataset — Research Notes for IEEE Paper")
    notes.append(f"\n> Auto-generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    notes.append("> These notes are intended to assist in writing the IEEE EMBS paper.\n")
    
    # --- Dataset Size ---
    notes.append("## 1. Dataset Size")
    notes.append(f"- Total dermatoscopic images: **{total:,}**")
    notes.append(f"- Unique skin lesions: **{df['lesion_id'].nunique():,}**")
    notes.append(f"- Average images per lesion: **{demographics['avg_images_per_lesion']:.2f}**")
    notes.append(f"- Some lesions have multiple images (different angles/timepoints)")
    notes.append(f"- Image format: JPEG, original resolution ~600×450 px")
    notes.append(f"- Resized to 224×224 for model input\n")
    
    # --- Number of Classes ---
    notes.append("## 2. Number of Classes")
    notes.append(f"- **{df['dx'].nunique()} diagnostic categories:**")
    for cls in sorted(CLASS_NAMES.keys()):
        count = class_counts.get(cls, 0)
        pct = (count / total) * 100
        notes.append(f"  - `{cls}` — {CLASS_NAMES[cls]}: {count:,} images ({pct:.1f}%)")
    notes.append("")
    
    # --- Class Distribution Observations ---
    notes.append("## 3. Class Distribution Observations")
    notes.append(f"- The dataset exhibits **significant class imbalance**")
    notes.append(f"- `{majority_cls}` ({CLASS_NAMES[majority_cls]}) dominates with {class_counts.max():,} images ({(class_counts.max()/total)*100:.1f}%)")
    notes.append(f"- `{minority_cls}` ({CLASS_NAMES[minority_cls]}) is the rarest with only {class_counts.min():,} images ({(class_counts.min()/total)*100:.1f}%)")
    
    # Count classes below 5% representation
    underrepresented = [(c, cnt) for c, cnt in class_counts.items() if (cnt/total)*100 < 5]
    if underrepresented:
        notes.append(f"- **{len(underrepresented)} classes** have <5% representation:")
        for cls, cnt in underrepresented:
            notes.append(f"  - `{cls}` ({CLASS_NAMES[cls]}): {cnt:,} ({(cnt/total)*100:.1f}%)")
    notes.append("")
    
    # --- Class Imbalance Observations ---
    notes.append("## 4. Class Imbalance Observations")
    notes.append(f"- Imbalance ratio: **{imbalance_ratio:.1f}:1** (majority/minority)")
    severity = "severe" if imbalance_ratio > 10 else "moderate" if imbalance_ratio > 5 else "mild"
    notes.append(f"- Imbalance severity: **{severity}**")
    notes.append(f"- **Impact on training**: Without mitigation, models will be biased toward `{majority_cls}`")
    notes.append("- **Mitigation strategies applied**:")
    notes.append("  1. Class-weighted loss function (weights inversely proportional to class frequency)")
    notes.append("  2. Stratified data splitting to maintain class proportions")
    notes.append("  3. Data augmentation targeting minority classes")
    notes.append("  4. Per-class evaluation metrics (not just overall accuracy)")
    notes.append(f"- Class weights saved to `results/class_weights.json`\n")
    
    # --- Age Distribution ---
    notes.append("## 5. Age Distribution Observations")
    notes.append(f"- Mean age: **{demographics['age']['mean']} ± {demographics['age']['std']} years**")
    notes.append(f"- Median age: **{demographics['age']['median']} years**")
    notes.append(f"- Range: **{demographics['age']['min']} — {demographics['age']['max']} years**")
    notes.append(f"- Missing age values: **{demographics['age']['missing']}** ({(demographics['age']['missing']/total)*100:.2f}%)")
    notes.append("- The dataset skews toward **middle-aged and older patients**")
    notes.append("- This reflects the clinical reality that skin lesions are more common in older adults")
    notes.append("- **Paper note**: Report that age was not used as a model feature to avoid demographic bias\n")
    
    # --- Gender Distribution ---
    notes.append("## 6. Gender Distribution Observations")
    for sex, info in demographics['sex'].items():
        notes.append(f"- {sex.capitalize()}: **{info['count']:,}** ({info['percentage']:.1f}%)")
    
    male_info = demographics['sex'].get('male', {})
    female_info = demographics['sex'].get('female', {})
    if male_info and female_info:
        ratio = male_info['count'] / max(female_info['count'], 1)
        if ratio > 1.2:
            notes.append(f"- **Mild male overrepresentation** (ratio {ratio:.2f}:1)")
        elif ratio < 0.8:
            notes.append(f"- **Mild female overrepresentation** (ratio {1/ratio:.2f}:1)")
        else:
            notes.append("- Gender distribution is **relatively balanced**")
    notes.append("")
    
    # --- Localization ---
    notes.append("## 7. Localization Observations")
    loc_counts = df['localization'].value_counts()
    top_3 = loc_counts.head(3)
    notes.append("- **Top 3 body sites:**")
    for loc, cnt in top_3.items():
        notes.append(f"  - {loc}: {cnt:,} ({(cnt/total)*100:.1f}%)")
    notes.append(f"- Total unique localizations: **{loc_counts.nunique()}**")
    notes.append("- Concentration on certain body sites may introduce localization bias")
    notes.append("- **Paper note**: Models should learn lesion morphology, not background skin patterns\n")
    
    # --- Potential Limitations ---
    notes.append("## 8. Potential Dataset Limitations")
    notes.append("1. **Class imbalance**: Severe underrepresentation of rare diagnoses may limit model sensitivity for these classes")
    notes.append("2. **Duplicate lesions**: Some lesions have multiple images, potentially inflating training set if not handled during splitting")
    notes.append(f"3. **Missing values**: {demographics['age']['missing']} missing age entries may affect demographic-aware analyses")
    notes.append("4. **Single institution**: HAM10000 originates primarily from the Medical University of Vienna and a practice in Queensland, limiting geographic diversity")
    notes.append("5. **Image quality variation**: Dermatoscopic images vary in lighting, magnification, and presence of artifacts (hair, rulers, ink marks)")
    notes.append("6. **Label reliability**: Not all diagnoses are histopathologically confirmed — some use consensus or follow-up diagnosis\n")
    
    # --- Threats to Validity ---
    notes.append("## 9. Potential Threats to Validity")
    notes.append("### Internal Validity")
    notes.append("- Data leakage risk: Multiple images per lesion must be kept in the same split (train/val/test)")
    notes.append("- Class imbalance may cause the model to optimize for majority class at the expense of clinically important minority classes")
    notes.append("")
    notes.append("### External Validity")
    notes.append("- Limited to dermatoscopic images — may not generalize to clinical (smartphone) photos")
    notes.append("- Patient demographics skew toward European/Australian populations")
    notes.append("- Skin phototype distribution may not represent global populations")
    notes.append("")
    notes.append("### Construct Validity")
    notes.append("- Accuracy alone is insufficient; must report sensitivity, specificity, and per-class F1")
    notes.append("- Model confidence calibration should be evaluated alongside prediction accuracy\n")
    
    # --- Notes for Paper Writing ---
    notes.append("## 10. Notes Useful for IEEE Paper Writing")
    notes.append("### For Abstract")
    notes.append(f"- \"We evaluated our approach on the HAM10000 benchmark dataset comprising {total:,} dermatoscopic images across {df['dx'].nunique()} diagnostic categories.\"")
    notes.append("")
    notes.append("### For Methodology")
    notes.append("- Describe class-weighted cross-entropy loss with weights from `class_weights.json`")
    notes.append("- Mention stratified splitting by `lesion_id` to prevent data leakage")
    notes.append("- Specify 224×224 input resolution with ImageNet normalization")
    notes.append("")
    notes.append("### For Results")
    notes.append("- Report confusion matrix highlighting per-class performance")
    notes.append("- Compare model performance on majority vs minority classes")
    notes.append("- Use Grad-CAM to show model attention on clinically relevant regions")
    notes.append("")
    notes.append("### For Discussion")
    notes.append("- Address how class imbalance affected per-class metrics")
    notes.append("- Discuss model interpretability via Grad-CAM visualization")
    notes.append("- Compare lightweight model efficiency vs larger models")
    notes.append("- Acknowledge demographic and geographic limitations")
    
    notes_text = "\n".join(notes)
    
    with open(notes_path, 'w', encoding='utf-8') as f:
        f.write(notes_text)
    
    print(f"[SAVED] {notes_path}")
    return notes_text


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():
    """
    Execute the complete HAM10000 dataset analysis pipeline.
    
    Steps:
        1. Load metadata
        2. Validate dataset integrity (missing values)
        3. Analyze class distribution
        4. Analyze class imbalance
        5. Analyze demographics
        6. Verify image availability
        7. Generate all publication-ready figures
        8. Generate text reports and research notes
    """
    print("\n" + "=" * 70)
    print("  HAM10000 DATASET ANALYSIS PIPELINE")
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)
    
    # --- Setup ---
    configure_matplotlib()
    ensure_directories()
    
    # ==========================================
    # ANALYSIS PHASE
    # ==========================================
    
    # Step 1: Load metadata
    df = load_metadata()
    
    # Step 2: Missing value analysis
    missing_df = analyze_missing_values(df)
    
    # Step 3: Class distribution
    class_dist_df = analyze_class_distribution(df)
    
    # Step 4: Class imbalance analysis
    class_weights = analyze_class_imbalance(df)
    
    # Step 5: Demographics
    demographics = analyze_demographics(df)
    
    # Step 6: Image verification
    verification = verify_images(df)
    
    # ==========================================
    # FIGURE GENERATION PHASE
    # ==========================================
    
    print_section_header("GENERATING PUBLICATION-READY FIGURES")
    
    # Figure 1: Class distribution bar chart
    generate_bar_chart(df)
    
    # Figure 2: Class distribution pie chart
    generate_pie_chart(df)
    
    # Figure 3: Age distribution
    generate_age_histogram(df)
    
    # Figure 4: Sex distribution
    generate_sex_chart(df)
    
    # Figure 5: Localization distribution
    generate_localization_chart(df)
    
    # Figure 6: Dataset summary table
    generate_summary_table(df, missing_df, class_dist_df, demographics, verification)
    
    # Figure 7: Sample images per class
    generate_sample_images(df, verification)
    
    # ==========================================
    # REPORT GENERATION PHASE
    # ==========================================
    
    # Report 1: Dataset summary text
    generate_dataset_summary(df, missing_df, class_dist_df, demographics, verification, class_weights)
    
    # Report 2: Research notes markdown
    generate_research_notes(df, demographics, verification, class_weights)
    
    # ==========================================
    # FINAL SUMMARY
    # ==========================================
    
    print_section_header("PIPELINE COMPLETE")
    print(f"\n  Analysis completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"\n  Generated Figures ({FIGURES_DIR}/):")
    for f_name in sorted(os.listdir(FIGURES_DIR)):
        f_path = os.path.join(FIGURES_DIR, f_name)
        size_kb = os.path.getsize(f_path) / 1024
        print(f"    |-- {f_name} ({size_kb:.1f} KB)")
    
    print(f"\n  Generated Reports ({RESULTS_DIR}/):")
    for f_name in sorted(os.listdir(RESULTS_DIR)):
        f_path = os.path.join(RESULTS_DIR, f_name)
        size_kb = os.path.getsize(f_path) / 1024
        print(f"    |-- {f_name} ({size_kb:.1f} KB)")
    
    print(f"\n  Phase 1 Dataset Analysis: COMPLETE [OK]")
    print("=" * 70)


if __name__ == '__main__':
    main()
