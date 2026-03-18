# fMRI Brain Scan Analysis — Kaggle API AI Pipeline

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?logo=tensorflow)](https://tensorflow.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![GitHub Stars](https://img.shields.io/github/stars/YOUR_USERNAME/fmri-brain-scan-analysis?style=social)](https://github.com/YOUR_USERNAME/fmri-brain-scan-analysis)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_USERNAME/fmri-brain-scan-analysis/blob/main/notebooks/full_pipeline.ipynb)

> An end-to-end AI pipeline for brain MRI/fMRI analysis using the Kaggle API,
> deep learning (CNN, ResNet50, VGG16), and explainable AI (Grad-CAM) to detect
> neurological disorders such as brain tumors.

---

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Results](#results)
- [Pipeline Workflow](#pipeline-workflow)

---

## Overview

This project develops a **Kaggle API-based AI pipeline** to:

-  Access and download fMRI/MRI brain scan datasets via Kaggle API
-  Preprocess neuroimaging data (normalization, denoising, segmentation)
-  Perform Exploratory Data Analysis (EDA) with heatmaps and visualizations
-  Train CNN models from scratch and via transfer learning (ResNet50, VGG16)
-  Evaluate models using Accuracy, AUC-ROC, Precision, Recall, F1-Score
-  Interpret model decisions using **Grad-CAM** explainability


---

##  Dataset

This project uses the **Brain MRI Images for Brain Tumor Detection** dataset from Kaggle.

| Property       | Details                                      |
|----------------|----------------------------------------------|
| **Source**     | Kaggle — `navoneel/brain-mri-images-for-brain-tumor-detection` |
| **Size**       | 253 brain MRI images                         |
| **Classes**    | Tumor (Yes) / No Tumor (No)                  |
| **Format**     | JPEG images                                  |
| **License**    | Public / Open Access                         |

>  The dataset is **not included** in this repository.

---

##  Results
<img width="1789" height="709" alt="image" src="https://github.com/user-attachments/assets/a28278e6-0267-44d6-b925-7f402b195c70" />
<img width="1280" height="512" alt="image" src="https://github.com/user-attachments/assets/e8f1d146-8372-407d-9fb1-62744a982f1c" />
TensorFlow version: 2.19.0
GPU available: True
Model: "sequential"
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┓
┃ Layer (type)                    ┃ Output Shape           ┃       Param # ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━┩
│ conv2d (Conv2D)                 │ (None, 128, 128, 32)   │           896 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ batch_normalization             │ (None, 128, 128, 32)   │           128 │
│ (BatchNormalization)            │                        │               │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ conv2d_1 (Conv2D)               │ (None, 128, 128, 32)   │         9,248 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ max_pooling2d (MaxPooling2D)    │ (None, 64, 64, 32)     │             0 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dropout (Dropout)               │ (None, 64, 64, 32)     │             0 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ conv2d_2 (Conv2D)               │ (None, 64, 64, 64)     │        18,496 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ batch_normalization_1           │ (None, 64, 64, 64)     │           256 │
│ (BatchNormalization)            │                        │               │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ conv2d_3 (Conv2D)               │ (None, 64, 64, 64)     │        36,928 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ max_pooling2d_1 (MaxPooling2D)  │ (None, 32, 32, 64)     │             0 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dropout_1 (Dropout)             │ (None, 32, 32, 64)     │             0 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ conv2d_4 (Conv2D)               │ (None, 32, 32, 128)    │        73,856 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ batch_normalization_2           │ (None, 32, 32, 128)    │           512 │
│ (BatchNormalization)            │                        │               │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ conv2d_5 (Conv2D)               │ (None, 32, 32, 128)    │       147,584 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ max_pooling2d_2 (MaxPooling2D)  │ (None, 16, 16, 128)    │             0 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dropout_2 (Dropout)             │ (None, 16, 16, 128)    │             0 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ global_average_pooling2d        │ (None, 128)            │             0 │
│ (GlobalAveragePooling2D)        │                        │               │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dense (Dense)                   │ (None, 256)            │        33,024 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ batch_normalization_3           │ (None, 256)            │         1,024 │
│ (BatchNormalization)            │                        │               │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dropout_3 (Dropout)             │ (None, 256)            │             0 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dense_1 (Dense)                 │ (None, 1)              │           257 │
└─────────────────────────────────┴────────────────────────┴───────────────┘
 Total params: 322,209 (1.23 MB)
 Trainable params: 321,249 (1.23 MB)
 Non-trainable params: 960 (3.75 KB)

from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

X_train_flat = X_train.reshape(X_train.shape[0], -1)
X_test_flat  = X_test.reshape(X_test.shape[0],  -1)

from sklearn.decomposition import PCA
pca_ml = PCA(n_components=100, random_state=RANDOM_SEED)
X_train_pca = pca_ml.fit_transform(X_train_flat)
X_test_pca  = pca_ml.transform(X_test_flat)

print(" Training SVM...")
svm_model = SVC(kernel='rbf', C=10, gamma='scale',
                probability=True, random_state=RANDOM_SEED)
svm_model.fit(X_train_pca, y_train)
svm_pred = svm_model.predict(X_test_pca)
svm_acc  = accuracy_score(y_test, svm_pred)
print(f"   SVM Test Accuracy: {svm_acc:.4f}")

print("\n Training Random Forest...")
rf_model = RandomForestClassifier(n_estimators=200, max_depth=15,
                                   random_state=RANDOM_SEED, n_jobs=-1)
rf_model.fit(X_train_pca, y_train)
rf_pred = rf_model.predict(X_test_pca)
rf_acc  = accuracy_score(y_test, rf_pred)
print(f"   Random Forest Test Accuracy: {rf_acc:.4f}")

print("\n=== SVM Classification Report ===")
print(classification_report(y_test, svm_pred,
      target_names=['No Tumor', 'Tumor']))

print("\n=== Random Forest Classification Report ===")
print(classification_report(y_test, rf_pred,
      target_names=['No Tumor', 'Tumor']))

<img width="1783" height="492" alt="image" src="https://github.com/user-attachments/assets/ecf4c6c7-45a8-4b75-bf48-353bbbcbf06e" />
<img width="2484" height="528" alt="image" src="https://github.com/user-attachments/assets/43bdb7fb-4b07-4c51-bfbe-9618eb120d5e" />
<img width="1584" height="684" alt="image" src="https://github.com/user-attachments/assets/7738b788-5052-4484-a833-c8c2f14bc419" />
<img width="1979" height="1022" alt="image" src="https://github.com/user-attachments/assets/eaee6275-cfef-4594-9580-2c3dab120dcd" />
<img width="1384" height="584" alt="image" src="https://github.com/user-attachments/assets/e3fb39fb-a857-4504-9d1e-7b38ff484d0b" />

### Prerequisites

- Python 3.8 or higher
- Kaggle account with API key ([Get it here](https://www.kaggle.com/settings))
- GPU recommended (Google Colab works perfectly)

### 1. Clone the Repository

```bash
git clone https://github.com/astro-keerthana/fmri-brain-scan-analysis.git
cd fmri-brain-scan-analysis

[Kaggle API] ──► [Download Dataset] ──► [DICOM/NIfTI/JPEG Loading]
                                                    │
                                                    ▼
                              [Preprocessing: Resize → Denoise → Normalize]
                                                    │
                                                    ▼
                              [EDA: Heatmaps, Distributions, Statistics]
                                                    │
                                                    ▼
                    ┌───────────────────────────────┼───────────────────────┐
                    ▼                               ▼                       ▼
             [Custom CNN]                    [ResNet50]                  [VGG16]
                    │                               │                       │
                    └───────────────────────────────┼───────────────────────┘
                                                    │
                                                    ▼
                              [Evaluation: Accuracy, AUC, F1, Confusion Matrix]
                                                    │
                                                    ▼
                                    [Grad-CAM Explainability]
                                                    │
                                                    ▼
                                        [Final Report & Outputs]



