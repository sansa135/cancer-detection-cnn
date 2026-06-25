"""
train.py - Cancer Detection CNN Training Script
=================================================
Model ko train karne ka main script.
Callbacks: Checkpoint, EarlyStopping, LR Scheduler, TensorBoard
"""

import os
import argparse
import tensorflow as tf
from data import get_datasets, get_class_weights, NUM_CLASSES
from model import build_cancer_cnn, CANCER_CLASSES


def get_callbacks(model_dir: str = "models") -> list:
    """
    Training callbacks set up karta hai.

    Callbacks kya karte hain:
    1. ModelCheckpoint → Sabse best model save karta hai automatically
    2. EarlyStopping   → Agar improvement nahi ho toh training rok deta hai
    3. ReduceLROnPlateau → Learning rate automatically kam karta hai
    4. TensorBoard     → Training graphs visualize karne ke liye

    Args:
        model_dir: Jahan model save hoga

    Returns:
        List of Keras callbacks
    """
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs("results/logs", exist_ok=True)

    # -----------------------------------------
    # CALLBACK 1: Best model save karo
    # -----------------------------------------
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        filepath=os.path.join(model_dir, "best_cancer_model.keras"),
        monitor="val_accuracy",   # Validation accuracy track karo
        save_best_only=True,      # Sirf improve hone pe save karo
        verbose=1,
    )

    # -----------------------------------------
    # CALLBACK 2: Jab improvement ruk jaye
    # -----------------------------------------
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        patience=12,              # 12 epochs tak wait karo improvement ke liye
        restore_best_weights=True,  # Best weights wapas laao
        verbose=1,
    )

    # -----------------------------------------
    # CALLBACK 3: Learning rate scheduler
    # Jab loss plateau kare toh LR half kar do
    # -----------------------------------------
    lr_scheduler = tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,       # LR ko half karo
        patience=6,       # 6 epochs baad reduce karo
        min_lr=1e-7,      # Minimum LR limit
        verbose=1,
    )

    # -----------------------------------------
    # CALLBACK 4: TensorBoard visualization
    # Run: tensorboard --logdir results/logs
    # -----------------------------------------
    tensorboard = tf.keras.callbacks.TensorBoard(
        log_dir="results/logs",
        histogram_freq=1,    # Weights histogram har epoch ke baad
    )

    return [checkpoint, early_stop, lr_scheduler, tensorboard]


def train(
    data_dir:   str = "data",
    model_dir:  str = "models",
    epochs:     int = 60,
    batch_size: int = 32,
):
    """
    Main training function.

    Steps:
    1. Data load karo (train/val/test)
    2. CNN model build karo
    3. Class weights calculate karo (imbalance handle karne ke liye)
    4. Model train karo
    5. Final evaluation karo

    Args:
        data_dir:   Data folder ka path
        model_dir:  Model save karne ka path
        epochs:     Maximum training epochs
        batch_size: Ek iteration mein kitni images
    """

    print("\n" + "="*55)
    print("   🏥 CANCER DETECTION CNN — TRAINING START")
    print("="*55)

    # -----------------------------------------
    # STEP 1: Data Load karo
    # -----------------------------------------
    print("\n📂 Step 1: Dataset load ho raha hai...")
    train_ds, val_ds, test_ds = get_datasets(data_dir)

    # -----------------------------------------
    # STEP 2: Model Build karo
    # -----------------------------------------
    print("\n🧠 Step 2: CNN model build ho raha hai...")
    model = build_cancer_cnn(num_classes=NUM_CLASSES)
    model.summary()

    # -----------------------------------------
    # STEP 3: Class Weights
    # Medical data imbalanced hota hai — normal cases zyada hote hain
    # -----------------------------------------
    print("\n⚖️  Step 3: Class weights calculate ho rahe hain...")
    train_dir = os.path.join(data_dir, "train")
    class_weights = get_class_weights(train_dir)

    # -----------------------------------------
    # STEP 4: Training
    # -----------------------------------------
    print(f"\n🏋️  Step 4: Training shuru — {epochs} epochs max...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=get_callbacks(model_dir),
        class_weight=class_weights,  # Imbalance handle
        verbose=1,
    )

    # -----------------------------------------
    # STEP 5: Final Test Evaluation
    # -----------------------------------------
    print("\n📊 Step 5: Test set pe evaluation...")
    results = model.evaluate(test_ds, verbose=0)
    print(f"\n{'='*45}")
    print(f"  ✅ Test Accuracy  : {results[1]*100:.2f}%")
    print(f"  📉 Test Loss      : {results[0]:.4f}")
    print(f"  📈 Test AUC       : {results[2]:.4f}")
    print(f"  🎯 Precision      : {results[3]:.4f}")
    print(f"  🔍 Recall         : {results[4]:.4f}")
    print(f"{'='*45}\n")

    return history, model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cancer Detection CNN Training")
    parser.add_argument("--data_dir",  type=str, default="data",   help="Data folder path")
    parser.add_argument("--model_dir", type=str, default="models", help="Model save path")
    parser.add_argument("--epochs",    type=int, default=60,       help="Max training epochs")
    parser.add_argument("--batch",     type=int, default=32,       help="Batch size")
    args = parser.parse_args()

    train(args.data_dir, args.model_dir, args.epochs, args.batch)
