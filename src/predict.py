"""
predict.py - Cancer Detection — Single Image Prediction
=========================================================
Ek image dene pe model bata dega:
- Kaunsa cancer type hai
- Kitni probability hai
- Top 5 possibilities
"""

import argparse
import numpy as np
import tensorflow as tf
import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os

# Cancer classes aur unke colors visualization ke liye
CANCER_CLASSES = [
    "skin_melanoma", "skin_basal_cell", "skin_benign",
    "brain_glioma", "brain_meningioma", "brain_no_tumor",
    "breast_malignant", "breast_benign",
    "lung_adenocarcinoma", "lung_squamous_cell", "lung_normal",
]

# Dangerous classes red mein, normal green mein dikhao
DANGER_LEVEL = {
    "skin_melanoma":       "🔴 HIGH RISK",
    "skin_basal_cell":     "🟡 MODERATE",
    "skin_benign":         "🟢 NORMAL",
    "brain_glioma":        "🔴 HIGH RISK",
    "brain_meningioma":    "🟡 MODERATE",
    "brain_no_tumor":      "🟢 NORMAL",
    "breast_malignant":    "🔴 HIGH RISK",
    "breast_benign":       "🟢 NORMAL",
    "lung_adenocarcinoma": "🔴 HIGH RISK",
    "lung_squamous_cell":  "🔴 HIGH RISK",
    "lung_normal":         "🟢 NORMAL",
}

IMG_SIZE = (224, 224)


def preprocess_image(image_path: str) -> np.ndarray:
    """
    Image ko model ke liye ready karta hai.

    Steps:
    1. Image load karo
    2. RGB mein convert karo (OpenCV BGR use karta hai)
    3. 224x224 mein resize karo
    4. Batch dimension add karo (model expects 4D input)

    Args:
        image_path: Image file ka path

    Returns:
        Preprocessed image array (1, 224, 224, 3)
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image nahi mili: {image_path}")

    # Image load karo
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Image read nahi ho sakti: {image_path}")

    # BGR → RGB convert karo
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Resize to 224x224
    img = cv2.resize(img, IMG_SIZE)

    # float32 mein convert karo
    img = img.astype("float32")

    # Batch dimension add karo: (224,224,3) → (1,224,224,3)
    return np.expand_dims(img, axis=0)


def predict_cancer(image_path: str, model_path: str = "models/best_cancer_model.keras"):
    """
    Image mein cancer detect karta hai aur results display karta hai.

    Args:
        image_path: Medical image ka path
        model_path: Trained model ka path
    """

    # -----------------------------------------
    # Model load karo
    # -----------------------------------------
    print(f"\n🧠 Model load ho raha hai: {model_path}")
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model nahi mila: {model_path}\n"
            "Pehle train karo: python train.py"
        )
    model = tf.keras.models.load_model(model_path)

    # -----------------------------------------
    # Image preprocess karo
    # -----------------------------------------
    print(f"📸 Image process ho rahi hai: {image_path}")
    img = preprocess_image(image_path)

    # -----------------------------------------
    # Prediction karo
    # -----------------------------------------
    print("🔍 Cancer detection chal rahi hai...")
    probs = model.predict(img, verbose=0)[0]  # Shape: (11,)

    # Top 5 predictions sort karo (highest probability pehle)
    top5_idx = np.argsort(probs)[::-1][:5]

    # -----------------------------------------
    # Results print karo
    # -----------------------------------------
    top_class = CANCER_CLASSES[top5_idx[0]]
    top_prob  = probs[top5_idx[0]] * 100
    danger    = DANGER_LEVEL[top_class]

    print(f"\n{'='*50}")
    print(f"  🏥 CANCER DETECTION RESULT")
    print(f"{'='*50}")
    print(f"  Detected : {top_class.replace('_', ' ').upper()}")
    print(f"  Confidence: {top_prob:.1f}%")
    print(f"  Risk Level: {danger}")
    print(f"{'='*50}")
    print(f"\n📊 Top 5 Predictions:")

    for i, idx in enumerate(top5_idx):
        bar   = "█" * int(probs[idx] * 40)
        space = " " * (40 - len(bar))
        print(f"  {i+1}. {CANCER_CLASSES[idx]:<25} |{bar}{space}| {probs[idx]*100:.1f}%")

    # -----------------------------------------
    # Visualization — image + bar chart
    # -----------------------------------------
    os.makedirs("results", exist_ok=True)
    original = cv2.cvtColor(cv2.imread(image_path), cv2.COLOR_BGR2RGB)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("🏥 Cancer Detection Result", fontsize=14, fontweight="bold")

    # Left: Original image with prediction label
    axes[0].imshow(original)
    color = "red" if "HIGH RISK" in danger else ("orange" if "MODERATE" in danger else "green")
    axes[0].set_title(
        f"{top_class.replace('_', ' ').title()}\n{top_prob:.1f}% confidence",
        fontsize=12, fontweight="bold", color=color
    )
    axes[0].axis("off")

    # Right: Probability bar chart
    class_names = [CANCER_CLASSES[i].replace("_", " ") for i in top5_idx]
    confidences = [probs[i] * 100 for i in top5_idx]
    bar_colors  = []
    for idx in top5_idx:
        d = DANGER_LEVEL[CANCER_CLASSES[idx]]
        bar_colors.append(
            "#e74c3c" if "HIGH RISK" in d else
            "#f39c12" if "MODERATE" in d else
            "#2ecc71"
        )

    bars = axes[1].barh(class_names[::-1], confidences[::-1], color=bar_colors[::-1])
    axes[1].set_xlabel("Confidence (%)")
    axes[1].set_title("Top 5 Predictions", fontweight="bold")
    axes[1].set_xlim(0, 105)

    # Percentage labels bars ke andar
    for bar, conf in zip(bars, confidences[::-1]):
        axes[1].text(
            bar.get_width() + 1, bar.get_y() + bar.get_height() / 2,
            f"{conf:.1f}%", va="center", fontsize=10
        )

    # Legend
    legend = [
        mpatches.Patch(color="#e74c3c", label="High Risk"),
        mpatches.Patch(color="#f39c12", label="Moderate"),
        mpatches.Patch(color="#2ecc71", label="Normal"),
    ]
    axes[1].legend(handles=legend, loc="lower right")

    plt.tight_layout()
    out_path = "results/cancer_prediction.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\n💾 Result saved: {out_path}")
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cancer Detection Prediction")
    parser.add_argument("--image", required=True, help="Medical image ka path")
    parser.add_argument("--model", default="models/best_cancer_model.keras", help="Model path")
    args = parser.parse_args()

    predict_cancer(args.image, args.model)
