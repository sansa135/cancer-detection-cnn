"""
test_model.py - Cancer Detection CNN Unit Tests
"""

import sys
import os
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../src"))


def test_model_output_shape():
    """Model ka output shape sahi hona chahiye (batch, 11 classes)"""
    from model import build_cancer_cnn, NUM_CLASSES
    model = build_cancer_cnn(input_shape=(224, 224, 3), num_classes=NUM_CLASSES)
    dummy = np.random.randint(0, 255, (2, 224, 224, 3)).astype("float32")
    output = model.predict(dummy, verbose=0)
    assert output.shape == (2, NUM_CLASSES), f"Expected (2, {NUM_CLASSES}), got {output.shape}"


def test_model_softmax_sum():
    """Softmax output ka sum 1.0 hona chahiye"""
    from model import build_cancer_cnn
    model = build_cancer_cnn()
    dummy = np.random.randint(0, 255, (3, 224, 224, 3)).astype("float32")
    output = model.predict(dummy, verbose=0)
    assert np.allclose(output.sum(axis=1), 1.0, atol=1e-5)


def test_num_classes():
    """11 cancer classes honi chahiye"""
    from model import NUM_CLASSES, CANCER_CLASSES
    assert NUM_CLASSES == 11
    assert len(CANCER_CLASSES) == 11


def test_cancer_classes_names():
    """Sabhi expected cancer classes present honi chahiye"""
    from model import CANCER_CLASSES
    assert "skin_melanoma" in CANCER_CLASSES
    assert "brain_glioma" in CANCER_CLASSES
    assert "breast_malignant" in CANCER_CLASSES
    assert "lung_adenocarcinoma" in CANCER_CLASSES
