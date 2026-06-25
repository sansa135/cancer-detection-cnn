"""
download_data.py - Kaggle se Cancer Datasets Download karo
============================================================
Ye script automatically Kaggle se datasets download karke
sahi folder structure mein organize karti hai.

Prerequisites:
    pip install kaggle
    Kaggle API key setup karo (README dekho)
"""

import os
import shutil
import subprocess
import sys


# Kaggle dataset IDs for each cancer type
DATASETS = {
    "skin":   "kmader/skin-cancer-mnist-ham10000",
    "brain":  "sartajbhuvaji/brain-tumor-classification-mri",
    "breast": "paultimothymooney/breast-histopathology-images",
    "lung":   "andrewmvd/lung-and-colon-cancer-histopathological-images",
}

# Target folder structure
DATA_DIR = "data"


def check_kaggle_setup():
    """
    Kaggle API setup check karta hai.
    kaggle.json file honi chahiye ~/.kaggle/ mein.
    """
    kaggle_json = os.path.expanduser("~/.kaggle/kaggle.json")
    if not os.path.exists(kaggle_json):
        print("❌ Kaggle API key nahi mili!")
        print("\nSetup steps:")
        print("  1. https://www.kaggle.com/account pe jao")
        print("  2. 'Create New API Token' click karo")
        print("  3. kaggle.json download hogi")
        print("  4. Use karo: C:\\Users\\YourName\\.kaggle\\kaggle.json (Windows)")
        print("  5. Ya: ~/.kaggle/kaggle.json (Linux/Mac)")
        sys.exit(1)
    print("✅ Kaggle API key mili!")


def download_dataset(name: str, dataset_id: str, download_dir: str = "downloads"):
    """
    Ek dataset Kaggle se download karta hai.

    Args:
        name:         Dataset ka naam (skin, brain, etc.)
        dataset_id:   Kaggle dataset identifier
        download_dir: Temporary download folder
    """
    print(f"\n📥 Downloading {name} cancer dataset...")
    os.makedirs(download_dir, exist_ok=True)

    cmd = [
        "kaggle", "datasets", "download",
        "-d", dataset_id,
        "-p", download_dir,
        "--unzip"
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        print(f"⚠️  {name} download failed: {result.stderr}")
        return False

    print(f"✅ {name} dataset downloaded!")
    return True


def setup_folder_structure():
    """
    Required folder structure banata hai.

    data/
    ├── train/
    │   ├── skin_melanoma/
    │   ├── brain_glioma/
    │   └── ... (sabhi classes)
    ├── val/
    └── test/
    """
    from model import CANCER_CLASSES

    for split in ["train", "val", "test"]:
        for class_name in CANCER_CLASSES:
            folder = os.path.join(DATA_DIR, split, class_name)
            os.makedirs(folder, exist_ok=True)

    print("✅ Folder structure ready!")
    print(f"\nAb apni images yahan organize karo:")
    print(f"  data/train/skin_melanoma/   ← Skin melanoma training images")
    print(f"  data/train/brain_glioma/    ← Brain glioma training images")
    print(f"  ... aur baaki classes bhi")


if __name__ == "__main__":
    print("🏥 Cancer Detection Dataset Setup")
    print("="*40)

    check_kaggle_setup()
    setup_folder_structure()

    print("\n📦 Datasets download ho rahe hain...")
    for name, dataset_id in DATASETS.items():
        download_dataset(name, dataset_id)

    print("\n✅ Setup complete! Ab train karo:")
    print("   python train.py")
