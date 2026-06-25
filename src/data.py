"""
data.py - Cancer Detection Data Pipeline
==========================================
Medical images load karna, preprocess karna,
aur augmentation apply karna training ke liye.

Dataset Structure Expected:
    data/
    ├── train/
    │   ├── skin_melanoma/       ← Folder name = class name
    │   ├── skin_basal_cell/
    │   ├── brain_glioma/
    │   └── ... (baaki classes)
    ├── val/
    │   └── ... (same structure)
    └── test/
        └── ... (same structure)
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.utils import to_categorical

# Image size — 224x224 standard medical imaging ke liye
IMG_SIZE   = (224, 224)
IMG_SHAPE  = (224, 224, 3)  # Height x Width x RGB channels

# Training configuration
BATCH_SIZE = 32   # Ek baar mein kitni images process karni hain
SEED       = 42   # Reproducibility ke liye fixed seed

# All cancer class names (folder names se match karna chahiye)
CANCER_CLASSES = [
    "skin_melanoma", "skin_basal_cell", "skin_benign",
    "brain_glioma", "brain_meningioma", "brain_no_tumor",
    "breast_malignant", "breast_benign",
    "lung_adenocarcinoma", "lung_squamous_cell", "lung_normal",
]
NUM_CLASSES = len(CANCER_CLASSES)


def get_augmentation_layer():
    """
    Training augmentation pipeline banata hai.

    Medical images ke liye specific augmentations:
    - Horizontal flip: Cancer left-right symmetric hoti hai
    - Rotation: MRI/CT scans alag angles pe hoti hain
    - Zoom: Different sizes ki tumors
    - Brightness/Contrast: Different scanner settings

    Returns:
        Keras Sequential augmentation model
    """
    return tf.keras.Sequential([
        # Left-right flip — medical images symmetric hoti hain
        tf.keras.layers.RandomFlip("horizontal_and_vertical"),

        # Thoda rotate karo — scanner orientation vary hoti hai
        tf.keras.layers.RandomRotation(0.15),

        # Zoom in/out — tumor size vary hoti hai
        tf.keras.layers.RandomZoom(0.15),

        # Brightness adjust — different scanner intensity
        tf.keras.layers.RandomBrightness(0.1),

        # Contrast adjust — tissue visibility
        tf.keras.layers.RandomContrast(0.15),

    ], name="medical_augmentation")


def load_from_directory(data_dir: str, subset: str = "training"):
    """
    Folder structure se images load karta hai.

    Args:
        data_dir: Data folder ka path (train/val/test)
        subset:   "training" ya "validation"

    Returns:
        tf.data.Dataset
    """
    if not os.path.exists(data_dir):
        raise FileNotFoundError(
            f"Data folder nahi mila: {data_dir}\n"
            f"Kaggle se dataset download karo — README dekho!"
        )

    dataset = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        labels="inferred",           # Folder names se labels lega automatically
        label_mode="categorical",    # One-hot encoding
        image_size=IMG_SIZE,         # Resize to 224x224
        batch_size=BATCH_SIZE,
        shuffle=(subset == "training"),  # Sirf training mein shuffle karo
        seed=SEED,
        color_mode="rgb",            # 3 channels (RGB)
    )

    return dataset


def build_pipeline(dataset, augment: bool = False):
    """
    tf.data pipeline optimize karta hai performance ke liye.

    Args:
        dataset: Raw tf.data.Dataset
        augment: Training augmentation apply karna hai?

    Returns:
        Optimized tf.data.Dataset
    """
    # Augmentation sirf training ke liye
    if augment:
        aug = get_augmentation_layer()
        dataset = dataset.map(
            lambda img, lbl: (aug(img, training=True), lbl),
            num_parallel_calls=tf.data.AUTOTUNE  # CPU cores parallel use karega
        )

    # Cache + Prefetch — GPU ko wait nahi karna padega data ke liye
    dataset = dataset.cache()
    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset


def get_class_weights(data_dir: str) -> dict:
    """
    Class imbalance handle karne ke liye weights calculate karta hai.

    Medical datasets mein normal cases zyada hoti hain cancerous se.
    Class weights se model balanced seekhta hai.

    Args:
        data_dir: Training data folder

    Returns:
        Dict of {class_index: weight}
    """
    class_counts = {}
    total = 0

    for i, class_name in enumerate(CANCER_CLASSES):
        class_path = os.path.join(data_dir, class_name)
        if os.path.exists(class_path):
            count = len(os.listdir(class_path))
            class_counts[i] = count
            total += count
        else:
            class_counts[i] = 1  # Default agar folder nahi mila

    # Minority classes ko zyada weight milta hai
    weights = {
        i: total / (NUM_CLASSES * count)
        for i, count in class_counts.items()
    }

    print("[data] Class weights calculated:")
    for i, w in weights.items():
        print(f"  {CANCER_CLASSES[i]:<25} weight: {w:.3f}")

    return weights


def get_datasets(base_dir: str = "data"):
    """
    Train, validation aur test datasets ek saath load karta hai.

    Args:
        base_dir: Base data directory

    Returns:
        (train_ds, val_ds, test_ds) — ready for model.fit()
    """
    train_dir = os.path.join(base_dir, "train")
    val_dir   = os.path.join(base_dir, "val")
    test_dir  = os.path.join(base_dir, "test")

    print("[data] Loading training data...")
    train_ds = load_from_directory(train_dir, subset="training")
    train_ds = build_pipeline(train_ds, augment=True)  # Augmentation ON

    print("[data] Loading validation data...")
    val_ds = load_from_directory(val_dir, subset="validation")
    val_ds = build_pipeline(val_ds, augment=False)  # No augmentation

    print("[data] Loading test data...")
    test_ds = load_from_directory(test_dir, subset="validation")
    test_ds = build_pipeline(test_ds, augment=False)  # No augmentation

    return train_ds, val_ds, test_ds
