"""
model.py - Multi-Cancer Detection CNN Architecture
=====================================================
Ye file CNN model define karti hai jo multiple types
of cancers detect kar sakta hai medical images se.

Supported Cancer Types:
  - Skin Cancer      (dermoscopy images)
  - Brain Tumor      (MRI scans)
  - Breast Cancer    (histology images)
  - Lung Cancer      (CT scan images)
"""

import tensorflow as tf
from tensorflow.keras import layers, models, regularizers


# -------------------------------------------------
# Sabhi cancer classes ka list (labels)
# -------------------------------------------------
CANCER_CLASSES = [
    # Skin Cancer Types
    "skin_melanoma",          # Skin ka sabse dangerous cancer
    "skin_basal_cell",        # Common skin cancer
    "skin_benign",            # Non-cancerous skin lesion

    # Brain Tumor Types
    "brain_glioma",           # Brain ka aggressive tumor
    "brain_meningioma",       # Brain ki outer layer ka tumor
    "brain_no_tumor",         # Normal brain MRI

    # Breast Cancer Types
    "breast_malignant",       # Cancerous breast tissue
    "breast_benign",          # Non-cancerous breast tissue

    # Lung Cancer Types
    "lung_adenocarcinoma",    # Lung cancer type 1
    "lung_squamous_cell",     # Lung cancer type 2
    "lung_normal",            # Normal lung CT
]

NUM_CLASSES = len(CANCER_CLASSES)  # Total = 11 classes


def conv_block(filters, kernel_size=3, dropout_rate=0.25):
    """
    Ek reusable Conv Block banata hai:
    Conv2D → BatchNorm → Conv2D → BatchNorm → MaxPool → Dropout

    Args:
        filters:      Kitne filters use karne hain (32, 64, 128...)
        kernel_size:  Filter ka size (default 3x3)
        dropout_rate: Dropout probability (overfitting rokne ke liye)

    Returns:
        List of Keras layers
    """
    return [
        # Pehla convolution — features extract karta hai
        layers.Conv2D(
            filters, (kernel_size, kernel_size),
            padding="same",
            activation="relu",
            kernel_regularizer=regularizers.l2(1e-4)  # L2 weight decay
        ),
        layers.BatchNormalization(),  # Training stable rakhta hai

        # Doosra convolution — aur deep features
        layers.Conv2D(
            filters, (kernel_size, kernel_size),
            padding="same",
            activation="relu",
            kernel_regularizer=regularizers.l2(1e-4)
        ),
        layers.BatchNormalization(),

        # Spatial dimensions half karta hai (2x2 window)
        layers.MaxPooling2D((2, 2)),

        # Random neurons band karta hai — overfitting prevent karta hai
        layers.Dropout(dropout_rate),
    ]


def build_cancer_cnn(
    input_shape=(224, 224, 3),
    num_classes=NUM_CLASSES
) -> tf.keras.Model:
    """
    Multi-Cancer Detection CNN build karta hai.

    Architecture:
        Input (224x224x3)
          ↓
        Block 1: Conv(32)  → BN → Conv(32)  → BN → MaxPool → Dropout(0.25)
          ↓
        Block 2: Conv(64)  → BN → Conv(64)  → BN → MaxPool → Dropout(0.25)
          ↓
        Block 3: Conv(128) → BN → Conv(128) → BN → MaxPool → Dropout(0.30)
          ↓
        Block 4: Conv(256) → BN → Conv(256) → BN → MaxPool → Dropout(0.40)
          ↓
        GlobalAveragePooling
          ↓
        Dense(512) → BN → Dropout(0.50)
          ↓
        Dense(256) → BN → Dropout(0.30)
          ↓
        Dense(11, softmax) ← Final cancer class prediction

    Args:
        input_shape: Image ka size (Height, Width, Channels)
        num_classes: Kitne cancer types detect karne hain

    Returns:
        Compiled Keras model ready for training
    """

    # ---------------------------------------------------
    # Model layers define karo
    # ---------------------------------------------------
    all_layers = [
        layers.Input(shape=input_shape),

        # Image normalization — pixel values 0-255 ko 0-1 mein laata hai
        layers.Rescaling(1.0 / 255),

        # === BLOCK 1: Basic edges aur textures detect karta hai ===
        *conv_block(32, dropout_rate=0.25),

        # === BLOCK 2: Shapes aur patterns detect karta hai ===
        *conv_block(64, dropout_rate=0.25),

        # === BLOCK 3: Complex medical patterns detect karta hai ===
        *conv_block(128, dropout_rate=0.30),

        # === BLOCK 4: High-level cancer features detect karta hai ===
        *conv_block(256, dropout_rate=0.40),

        # Flatten ki jagah GlobalAveragePooling — better generalization
        layers.GlobalAveragePooling2D(),

        # === CLASSIFICATION HEAD ===
        # Pehla dense layer — feature combination
        layers.Dense(
            512, activation="relu",
            kernel_regularizer=regularizers.l2(1e-4)
        ),
        layers.BatchNormalization(),
        layers.Dropout(0.50),  # Strong dropout — overfitting bahut zyada hota hai medical data mein

        # Doosra dense layer — final decision
        layers.Dense(
            256, activation="relu",
            kernel_regularizer=regularizers.l2(1e-4)
        ),
        layers.BatchNormalization(),
        layers.Dropout(0.30),

        # Output layer — har class ki probability
        # Softmax: sabhi probabilities ka sum = 1.0
        layers.Dense(num_classes, activation="softmax"),
    ]

    model = models.Sequential(all_layers, name="MultiCancer_CNN")

    # ---------------------------------------------------
    # Model compile karo
    # ---------------------------------------------------
    model.compile(
        # Adam optimizer — automatic learning rate adjustment
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),

        # Categorical crossentropy — multi-class classification ke liye
        loss="categorical_crossentropy",

        # Accuracy track karo training mein
        metrics=[
            "accuracy",
            tf.keras.metrics.AUC(name="auc"),          # Area Under Curve
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )

    return model


if __name__ == "__main__":
    # Model summary print karo
    model = build_cancer_cnn()
    model.summary()
    print(f"\nTotal cancer classes: {NUM_CLASSES}")
    print(f"Classes: {CANCER_CLASSES}")
