"""
evaluate.py - Cancer Detection Model Evaluation
=================================================
Trained model ko test set pe evaluate karta hai.
Outputs: Accuracy, AUC, Confusion Matrix, Classification Report
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from data import get_datasets, CANCER_CLASSES, NUM_CLASSES

# Short display names for plots
SHORT_NAMES = [
    "Skin Mel.", "Skin BCC", "Skin Ben.",
    "Brain Gli.", "Brain Men.", "Brain Norm.",
    "Breast Mal.", "Breast Ben.",
    "Lung Adeno.", "Lung SCC", "Lung Norm.",
]


def plot_confusion_matrix(y_true, y_pred, save_dir="results"):
    """
    Confusion matrix plot karta hai — kaunsi class galat predict ho rahi hai.

    Diagonal pe sahi predictions hoti hain (green)
    Off-diagonal pe galat predictions hoti hain (light)
    """
    os.makedirs(save_dir, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(14, 12))
    sns.heatmap(
        cm, annot=True, fmt="d",
        cmap="Blues",
        xticklabels=SHORT_NAMES,
        yticklabels=SHORT_NAMES,
        linewidths=0.5,
    )
    plt.title("Cancer Detection — Confusion Matrix", fontsize=14, fontweight="bold", pad=15)
    plt.ylabel("True Label (Actual)", fontsize=12)
    plt.xlabel("Predicted Label", fontsize=12)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()

    path = os.path.join(save_dir, "confusion_matrix.png")
    plt.savefig(path, dpi=150)
    print(f"[evaluate] Confusion matrix saved → {path}")
    plt.show()


def plot_per_class_accuracy(y_true, y_pred, save_dir="results"):
    """
    Har cancer type ki alag accuracy dikhata hai.
    Kaunsa cancer best detect ho raha hai aur kaunsa weak hai.
    """
    os.makedirs(save_dir, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred)

    # Har class ki accuracy = diagonal / total of that row
    per_class_acc = cm.diagonal() / cm.sum(axis=1)

    colors = [
        "#e74c3c" if acc < 0.70 else   # Red: 70% se kam — problem!
        "#f39c12" if acc < 0.85 else   # Orange: 70-85% — average
        "#2ecc71"                        # Green: 85%+ — good
        for acc in per_class_acc
    ]

    plt.figure(figsize=(14, 6))
    bars = plt.bar(SHORT_NAMES, per_class_acc * 100, color=colors, edgecolor="white", linewidth=0.5)

    # Percentage labels bars ke upar
    for bar, acc in zip(bars, per_class_acc):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.5,
            f"{acc*100:.1f}%",
            ha="center", va="bottom", fontsize=9, fontweight="bold"
        )

    plt.title("Per-Class Detection Accuracy", fontsize=14, fontweight="bold")
    plt.ylabel("Accuracy (%)")
    plt.xticks(rotation=45, ha="right")
    plt.ylim(0, 110)
    plt.axhline(y=85, color="gray", linestyle="--", alpha=0.5, label="85% target")
    plt.legend()
    plt.tight_layout()

    path = os.path.join(save_dir, "per_class_accuracy.png")
    plt.savefig(path, dpi=150)
    print(f"[evaluate] Per-class accuracy saved → {path}")
    plt.show()


def evaluate(model_path: str = "models/best_cancer_model.keras", data_dir: str = "data"):
    """
    Complete evaluation pipeline chalata hai.

    Steps:
    1. Model load karo
    2. Test data load karo
    3. Predictions lo
    4. Metrics calculate karo
    5. Plots banao
    """

    print("\n" + "="*50)
    print("   📊 CANCER DETECTION — EVALUATION")
    print("="*50)

    # -----------------------------------------
    # Model load karo
    # -----------------------------------------
    print(f"\n🧠 Model load ho raha hai: {model_path}")
    model = tf.keras.models.load_model(model_path)

    # -----------------------------------------
    # Test data load karo
    # -----------------------------------------
    print("📂 Test data load ho rahi hai...")
    _, _, test_ds = get_datasets(data_dir)

    # -----------------------------------------
    # Overall metrics
    # -----------------------------------------
    print("🔍 Evaluation chal rahi hai...")
    results = model.evaluate(test_ds, verbose=1)
    print(f"\n{'='*45}")
    print(f"  ✅ Test Accuracy  : {results[1]*100:.2f}%")
    print(f"  📉 Test Loss      : {results[0]:.4f}")
    print(f"  📈 AUC Score      : {results[2]:.4f}")
    print(f"  🎯 Precision      : {results[3]:.4f}")
    print(f"  🔍 Recall         : {results[4]:.4f}")
    print(f"{'='*45}")

    # -----------------------------------------
    # Per-class predictions
    # -----------------------------------------
    print("\n📋 Detailed classification report bana raha hai...")
    y_true, y_pred = [], []

    for images, labels in test_ds:
        preds = model.predict(images, verbose=0)
        y_true.extend(np.argmax(labels.numpy(), axis=1))
        y_pred.extend(np.argmax(preds, axis=1))

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    print("\n📄 Classification Report:")
    print(classification_report(y_true, y_pred, target_names=SHORT_NAMES))

    # -----------------------------------------
    # Plots banao
    # -----------------------------------------
    plot_confusion_matrix(y_true, y_pred)
    plot_per_class_accuracy(y_true, y_pred)

    print("\n✅ Evaluation complete! Results 'results/' folder mein save hain.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",    default="models/best_cancer_model.keras")
    parser.add_argument("--data_dir", default="data")
    args = parser.parse_args()
    evaluate(args.model, args.data_dir)
