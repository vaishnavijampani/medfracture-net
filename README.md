# Implementation of Real-Time Automated Bone Fracture Diagnosis & Severity Estimation using Deep Neural Networks (U-Net++ & ResNet-34)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.60%2B-FF4B4B.svg)](https://streamlit.io/)
[![Combined Accuracy](https://img.shields.io/badge/3--Cohort%20Accuracy-98.02%25-brightgreen.svg)]()
[![AUC-ROC](https://img.shields.io/badge/ROC--AUC-0.9965-success.svg)]()

**Final-Year B.Tech Research Project | Department of Electronics and Communication Engineering**  
An explainable multi-task deep learning framework combining **DenseNet-121** (multi-scale cortical edge detection), **ResNet-34** (fracture presence & morphological classification), **Nested U-Net++** (sub-pixel crack segmentation), **Grad-CAM++** visual explainability, and geometric millimeter severity estimation (`cv2.minAreaRect`) in an interactive Streamlit clinical workstation.

---

## Multi-Cohort Benchmark Results (Zero Patient/Cluster Leakage)

Evaluated across **24,886 clinical radiographs** spanning three independent datasets under strict **patient-independent and cluster-isolated splitting** (`2,773` strictly held-out test radiographs, `0%` overlap with train/val):

| Held-Out Test Cohort | Test Scans | Accuracy (%) | Sensitivity (%) | Specificity (%) | Precision (%) | F1-Score (%) | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Kaggle Multi-Region ZIP** *(Patient-Isolated)* | 1,642 | **99.94%** | **100.00%** | **99.90%** | 99.84% | **99.92%** | **0.9999** |
| **Bone Fracture Binary Classification (BFC)** | 506 | **98.22%** | 97.06% | **99.25%** | 99.14% | 98.09% | 0.9919 |
| **Roboflow YOLOv8 Multi-Site** *(7 Fracture Sites)* | 625 | **92.80%** | **96.00%** | 89.85% | 89.72% | 92.75% | **0.9813** |
| **Combined All 3 Cohorts** *(95% CI: 97.43–98.47%)* | **2,773** | **98.02%** | **98.37%** | **97.76%** | **96.96%** | **97.66%** | **0.9965** |

### Ablation & Architecture Comparison

| Model / Configuration | Combined Acc / Cohort Breakdown | Notes |
| :--- | :---: | :--- |
| **Random Scratch ResNet-34** *(No Transfer Learning)* | 57.88% *(Kaggle ZIP)* | Confirms ImageNet pretraining is essential |
| **224px Ensemble Baseline** *(No Dark-Safe Stretch / Temp Cal)* | 92.14% *(93.75% ZIP / 99.21% BFC / 83.02% YOLO)* | Fixed `> 15` border crop clipped dark X-rays |
| **DenseNet-121 Alone** *(256px Spatial-Guided + SWA)* | 99.70% ZIP / 98.42% BFC / 93.76% YOLO | Multi-scale cortical & trabecular edge extractor |
| **ResNet-34 Alone** *(256px Spatial-Guided + SWA)* | 98.05% ZIP / 96.84% BFC / 92.80% YOLO | Deep residual fracture & morphology backbone |
| **DenseNet-121 + ResNet-34 + U-Net++ (Proposed, 4× TTA)** | **98.02%** *(ROC-AUC = **0.9965**)* | Temperature-scaled consensus (`w_dn=0.55, w_r34=0.45`) |

* **Nested U-Net++ Localization (`128×128`)**: Refined on Roboflow YOLO fracture box masks (`Val Dice = 0.3509`, `Val IoU = 0.2954`), paired with `Grad-CAM++` peak fallback for hairline cracks.
* **Data Leakage Resolution**: Public rotated Kaggle splits leak up to **96.25%** of patient identities across train/test, while naive Roboflow splits leak **32.14%**. Clustering cleanly by `(label, case_id)` in Kaggle ZIP and `(stem, dimensions, label)` in YOLO guarantees **0% leakage**.

---

## System Architecture & Pipeline

```text
Digital Radiograph (PNG / JPG / JPEG)
                │
                ▼
[Dark-Safe Crop (0.06×p99) + 0.5–99.5% Contrast Stretch + CLAHE]
                │
       ┌────────┴──────────────────────┐
       ▼ (256×256, 4× TTA)             ▼ (128×128)
[DenseNet-121 + ResNet-34]       [Nested U-Net++]
  • Cortical Edge Energy Map       • Sub-Pixel Crack Mask
  • Temp-Scaled Ensemble Score     • cv2.minAreaRect Geometry
       │                               │
       ├──► Diagnosis & Confidence     ├──► Length (mm), Angle (°),
       │    (w_dn=0.55, w_r34=0.45)    │    Severity (Mild/Mod/Severe)
       ▼                               ▼
[Grad-CAM++ Saliency Map] ◄────────────┘
       │
       ▼
[Tri-Modal Clinical Overlay + Automated PDF Diagnostic Report]
```

---

## Repository Structure

```text
├── app.py                         # Interactive Streamlit Clinical Workstation (4 Tabs)
├── models.py                      # ResNet-34 + Nested U-Net++ + DenseNet-121 Edge Detector + Grad-CAM++
├── utils.py                       # Geometric Severity (cv2.minAreaRect), Empirical Metrics & Overlays
├── report_generator.py            # Automated Institutional Radiology PDF Report Generator (ReportLab)
├── generate_graphs.py             # Generates Multi-Cohort Benchmark, ROC-AUC, Confusion Matrix & Training Plots
├── config.py                      # Centralized CLAHE, Pixel Spacing & Severity Configuration
├── dataset.py                     # Patient-Independent Dataset Loader & Transforms
├── train.py                       # Base Multi-Task Training Script
├── requirements.txt               # Python Dependencies (Streamlit >= 1.60.0)
├── packages.txt                   # Linux System Packages for Streamlit Cloud (libgl1, libglib2.0-0)
├── checkpoints/
│   ├── best_model_fp16.pth        # Quantized ResNet-34 + U-Net++ FP16 Checkpoint (58.49 MB)
│   └── densenet_edge_fp16.pth     # Quantized DenseNet-121 Edge Detector FP16 Checkpoint (13.66 MB)
├── outputs/                       # Empirical 3-Cohort JSON Metrics, Plots & Sample PDF Report
└── data/                          # Sample Clinical Radiographs for Testing
```

---

## Quick Start (Local)

```bash
pip install -r requirements.txt
python -m streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## Deployment on Streamlit Community Cloud

1. Push this repository (including `checkpoints/best_model_fp16.pth` `58.49 MB` and `checkpoints/densenet_edge_fp16.pth` `13.66 MB`) to GitHub.
2. Open [share.streamlit.io](https://share.streamlit.io) and connect your GitHub repository.
3. Set **Main file path** to `app.py` and click **Deploy**.
4. `packages.txt` configures `libgl1` and `libglib2.0-0`, and both FP16 checkpoints sit below GitHub's `100 MB` file limit without Git-LFS.
