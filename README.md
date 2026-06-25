<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0d1117,50:1a0a0a,100:2d0a0a&height=200&section=header&text=Cancer%20Detection%20CNN&fontSize=40&fontColor=ff6b6b&fontAlignY=38&desc=Multi-Cancer%20Detection%20%7C%20TensorFlow%20%7C%20Python&descAlignY=58&descColor=8b949e" width="100%"/>

<p>
  <img src="https://img.shields.io/badge/Python-3.8%2B-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/TensorFlow-2.13%2B-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white"/>
  <img src="https://img.shields.io/badge/Cancer_Types-4-red?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/Classes-11-blueviolet?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge"/>
</p>

<p>
  <img src="https://img.shields.io/github/stars/sansa135/cancer-detection-cnn?style=social"/>
  &nbsp;
  <img src="https://img.shields.io/github/forks/sansa135/cancer-detection-cnn?style=social"/>
</p>

> ⚠️ **Disclaimer:** Ye project research aur educational purposes ke liye hai. Medical diagnosis ke liye certified doctors se consult karein.

</div>

---

## 🏥 Overview

A deep learning system built with **CNN from scratch** using TensorFlow/Keras to detect **4 types of cancer** across **11 classes** from medical images.

---

## 🔬 Supported Cancer Types

| Cancer Type | Classes | Image Type | Risk |
|-------------|---------|------------|------|
| 🧴 **Skin Cancer** | Melanoma, Basal Cell, Benign | Dermoscopy | 🔴 High / 🟢 Normal |
| 🧠 **Brain Tumor** | Glioma, Meningioma, No Tumor | MRI Scan | 🔴 High / 🟢 Normal |
| 🩺 **Breast Cancer** | Malignant, Benign | Histology | 🔴 High / 🟢 Normal |
| 🫁 **Lung Cancer** | Adenocarcinoma, Squamous Cell, Normal | CT Scan | 🔴 High / 🟢 Normal |

---

## 🏗️ CNN Architecture

```
Input (224 × 224 × 3)
         │
         ▼
┌─────────────────────────────────────────┐
│  Block 1 │ Conv(32) → BN → Conv(32)     │
│          │ → BN → MaxPool → Dropout(25%)│  ← Edges & textures
└─────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────┐
│  Block 2 │ Conv(64) → BN → Conv(64)     │
│          │ → BN → MaxPool → Dropout(25%)│  ← Shapes & patterns
└─────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────┐
│  Block 3 │ Conv(128) → BN → Conv(128)   │
│          │ → BN → MaxPool → Dropout(30%)│  ← Medical features
└─────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────┐
│  Block 4 │ Conv(256) → BN → Conv(256)   │
│          │ → BN → MaxPool → Dropout(40%)│  ← High-level patterns
└─────────────────────────────────────────┘
         │
         ▼
  GlobalAveragePooling2D
         │
         ▼
  Dense(512) → BN → Dropout(50%)
         │
         ▼
  Dense(256) → BN → Dropout(30%)
         │
         ▼
  Dense(11, Softmax) → Cancer Class
```

---

## 📁 Project Structure

```
cancer-detection-cnn/
│
├── 📂 src/
│   ├── model.py          # 🧠 CNN architecture (4 blocks)
│   ├── data.py           # 📦 Data loading & medical augmentation
│   ├── train.py          # 🏋️  Training with callbacks
│   ├── evaluate.py       # 📊 Confusion matrix & per-class accuracy
│   ├── predict.py        # 🔍 Single image cancer detection
│   └── download_data.py  # 📥 Kaggle dataset downloader
│
├── 📂 data/
│   ├── train/            # Training images (organized by class)
│   ├── val/              # Validation images
│   └── test/             # Test images
│
├── 📂 models/            # Saved .keras model
├── 📂 results/           # Plots, confusion matrix, logs
├── 📂 tests/             # Unit tests
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## ⚡ Quick Start

### 1️⃣ Clone & Install

```bash
git clone https://github.com/sansa135/cancer-detection-cnn.git
cd cancer-detection-cnn

python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

### 2️⃣ Dataset Download (Kaggle)

```bash
# Kaggle API key setup karo pehle (~/.kaggle/kaggle.json)
python src/download_data.py
```

**Manual option:** Ye datasets Kaggle se download karo aur `data/train/`, `data/val/`, `data/test/` mein organize karo:
- [Skin Cancer HAM10000](https://www.kaggle.com/kmader/skin-cancer-mnist-ham10000)
- [Brain Tumor MRI](https://www.kaggle.com/sartajbhuvaji/brain-tumor-classification-mri)
- [Breast Histopathology](https://www.kaggle.com/paultimothymooney/breast-histopathology-images)
- [Lung Cancer Images](https://www.kaggle.com/andrewmvd/lung-and-colon-cancer-histopathological-images)

### 3️⃣ Train

```bash
python src/train.py --epochs 60 --batch 32
```

### 4️⃣ Evaluate

```bash
python src/evaluate.py --model models/best_cancer_model.keras
```

### 5️⃣ Predict Single Image

```bash
python src/predict.py --image path/to/medical_image.jpg
```

---

## 🔧 Key Features

| Feature | Details |
|---------|---------|
| 🔄 Data Augmentation | Flip, Rotate, Zoom, Brightness, Contrast |
| ⚖️ Class Weighting | Imbalanced medical data handle karta hai |
| 🧮 Batch Normalization | Har Conv layer ke baad |
| 🛑 Progressive Dropout | 25% → 30% → 40% → 50% |
| 📉 LR Scheduling | ReduceLROnPlateau (factor=0.5, patience=6) |
| 🏆 Early Stopping | patience=12, best weights restore |
| 📊 Rich Evaluation | AUC, Precision, Recall, Confusion Matrix |
| 🎨 Visualization | Per-class accuracy, risk level color coding |

---

## 📊 Expected Performance

| Cancer Type | Expected Accuracy |
|-------------|------------------|
| Skin Cancer | ~85–90% |
| Brain Tumor | ~90–95% |
| Breast Cancer | ~85–88% |
| Lung Cancer | ~88–92% |
| **Overall** | **~88–92%** |

---

## 🧪 Run Tests

```bash
pytest tests/ -v
```

---

## 🤝 Contributing

1. Fork the project
2. Create branch (`git checkout -b feature/new-cancer-type`)
3. Commit (`git commit -m 'Add new cancer detection'`)
4. Push (`git push origin feature/new-cancer-type`)
5. Open Pull Request

---

## 📄 License

MIT © [sansa135](https://github.com/sansa135)

---

<div align="center">

Built with ❤️ for medical AI research by [sansa135](https://github.com/sansa135)

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:2d0a0a,50:1a0a0a,100:0d1117&height=100&section=footer" width="100%"/>

</div>
