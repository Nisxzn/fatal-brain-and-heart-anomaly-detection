# 🔬 FATEL RISK V2: AI-Assisted Fetal Anomaly Screening

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.142+-009688.svg)](https://fastapi.tiangolo.com)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x%20CPU%2FCUDA-EE4C2C.svg)](https://pytorch.org/)
[![React 19](https://img.shields.io/badge/React-19.2+-61DAFB.svg)](https://react.dev/)
[![TypeScript](https://img.shields.io/badge/TypeScript-6.0+-3178C6.svg)](https://www.typescriptlang.org/)
[![Vite](https://img.shields.io/badge/Vite-8.x-646CFF.svg)](https://vitejs.dev/)
[![License](https://img.shields.io/badge/license-Research%20Prototype-yellow.svg)](#disclaimer)

> **⚠️ RESEARCH PROTOTYPE DISCLAIMER**:  
> **FATEL RISK V2 is an investigational research framework** designed for technical evaluation, machine learning benchmarking, and computer vision research in prenatal sonography.  
> **Its outputs are NOT certified medical diagnoses or clinical risk assessments.** This system must not be used as a standalone diagnostic tool or for clinical patient management without oversight from certified medical specialists.

---

## 📖 Table of Contents

1. [Project Overview](#-project-overview)
2. [Key Capabilities & Features](#-key-capabilities--features)
3. [System Architecture](#-system-architecture)
4. [Repository Directory Structure](#-repository-directory-structure)
5. [Model Zoo & Benchmarks](#-model-zoo--benchmarks)
6. [Datasets & Manifests](#-datasets--manifests)
7. [Getting Started (Quickstart)](#-getting-started-quickstart)
   - [Prerequisites](#prerequisites)
   - [1. Backend Setup & API Server](#1-backend-setup--api-server)
   - [2. Frontend Setup (React + Vite)](#2-frontend-setup-react--vite)
   - [3. Alternative Lightweight UI (Streamlit)](#3-alternative-lightweight-ui-streamlit)
8. [API Reference & Schema](#-api-reference--schema)
9. [Experimental Phases & Script Index](#-experimental-phases--script-index)
10. [Hardware Footprint & Performance](#-hardware-footprint--performance)
11. [Teammate Development Guide](#-teammate-development-guide)
12. [Troubleshooting & FAQs](#-troubleshooting--faqs)

---

## 🌟 Project Overview

Prenatal ultrasound examination is the primary screening modality for detecting fetal structural anomalies. However, standard screening requires substantial clinical expertise, faces high inter-observer variability, and is challenged by acoustic artifacts, fetal motion, and variations across ultrasound machine manufacturers.

**FATEL RISK V2** is a unified, multi-center AI research system engineered for end-to-end automated screening and explainability of:
1. **Fetal Congenital Heart Defects (CHD)** from 2D ultrasound frames and video sweeps.
2. **Left Ventricle (LV) and Myocardium (MYO)** chamber segmentation with automated geometry validation.
3. **Fetal Brain Plane Identification & Intracranial Abnormalities** across 16 pathological subtypes.
4. **Transparent Explainability** using Grad-CAM attention heatmaps and perturbation tests to ensure models focus on physiological anatomy rather than scanner watermarks or border artifacts.

---

## 🚀 Key Capabilities & Features

- **Automated Anatomical Modality Routing**: Automatically detects standard anatomical planes (Brain, Thorax/Heart, Abdomen, Femur, Cervix) to dispatch scans to specialized pipelines without manual tagging.
- **Bi-Ventricular Cardiac Segmentation**: U-Net architecture producing multi-class pixel masks for Left Ventricle and Myocardium with an automated geometry safety validator.
- **Multi-Center Robust Heart Classifier**: Phase 10-A Unweighted EfficientNet-B0 achieving **96.9% ROC-AUC**, validated across diverse clinical datasets (FeEcho4D, CARDIUM, and external FOCUS).
- **Temporal Video Inference**: Extracts ordered ultrasound video cine-loops, processes temporal representations, and yields dynamic frame-by-frame diagnostic activations.
- **Comprehensive Neurosonographic Screening**: 99.2% accuracy in binary brain abnormality screening, with multi-head classification across 16 neurodevelopmental conditions.
- **Dual UI Choices**:
  - **Full Web Application**: Modern React 19 + TypeScript dashboard with interactive segmentation masks, Grad-CAM overlays, and PDF clinical research report exports.
  - **Data Science Streamlit UI**: Rapid local inspection interface for quick model evaluation and diagnostic testing.
- **Pure CPU Optimized**: Fully operational on standard hospital workstations (~0.06s end-to-end latency per scan, < 550 MB RAM footprint).

---

## 📐 System Architecture

The following diagram illustrates the complete data flow from image/video ingest to explainability and report generation:

```
                  ┌─────────────────────────────────────────┐
                  │    Input Ultrasound Image or Video      │
                  └────────────────────┬────────────────────┘
                                       │
                                       ▼
                  ┌─────────────────────────────────────────┐
                  │    Image / Video Preprocessing Module   │
                  │ (Letterboxing, Resize 224x224, Norm)    │
                  └────────────────────┬────────────────────┘
                                       │
                                       ▼
                  ┌─────────────────────────────────────────┐
                  │ Phase 15.1 Anatomical Modality Router   │
                  │   (MobileNetV3 Plane Head: 94.2% Acc)   │
                  └────────────┬───────────────┬────────────┘
                               │               │
            [Plane: Brain]     │               │    [Plane: Thorax / Other]
                               ▼               ▼
         ┌──────────────────────────┐     ┌────────────────────────────────┐
         │  Fetal Brain Pipeline    │     │   Fetal Cardiac Pipeline       │
         ├──────────────────────────┤     ├────────────────────────────────┤
         │ • 6-Plane Classifier     │     │ • Phase 6-7 Cardiac U-Net      │
         │ • 4-Subplane Head        │     │   - Left Ventricle (Dice 89%)  │
         │ • Binary Abnormality     │     │   - Myocardium (Dice 66.2%)    │
         │   (Normal vs Abnormal)   │     │ • Geometry Safety Validator    │
         │ • 16-Class Pathology     │     │ • Phase 10-A Heart Classifier  │
         │ • Dual-Head Grad-CAM     │     │   (AUC 96.9%, Threshold 0.50)  │
         └─────────────┬────────────┘     │ • Video Temporal Classifier    │
                       │                  │ • Heart Grad-CAM Attention     │
                       │                  └───────────────┬────────────────┘
                       │                                  │
                       └─────────────────┬────────────────┘
                                         ▼
                  ┌─────────────────────────────────────────┐
                  │    Structured Results & Serialization   │
                  │ (Base64 Overlays, JSON Metrics, Logs)   │
                  └──────────────────────┬──────────────────┘
                                         │
                         ┌───────────────┴───────────────┐
                         ▼                               ▼
            ┌─────────────────────────┐     ┌─────────────────────────┐
            │   FastAPI Web Service   │     │  Interactive Frontends  │
            │   Port 8000 (/api)      │     │  • React 19 UI (:5173)  │
            │   In-memory Analysis DB │     │  • Streamlit (:8501)    │
            └─────────────────────────┘     └─────────────────────────┘
```

---

## 📂 Repository Directory Structure

```text
fetal/
├── app/                                 # Backend application source code
│   ├── api.py                           # FastAPI application endpoints & routing
│   ├── main.py                          # Streamlit interactive UI application
│   └── inference/                       # Core inference pipelines & ML logic
│       ├── __init__.py                  # Inference package init
│       ├── brain_pipeline.py            # Phase 9/10 Brain planes & abnormality pipeline
│       ├── explainability.py            # Grad-CAM heatmap extraction & overlay utilities
│       ├── heart_pipeline.py            # U-Net segmentation, geometry checks & heart classification
│       ├── image_pipeline.py            # Top-level image entrypoint & modality router dispatch
│       ├── model_loader.py              # PyTorch model definitions & singleton ModelManager
│       ├── preprocessing.py             # Letterboxing, normalization, video frame extraction
│       └── video_pipeline.py            # Multi-frame temporal video cine-loop analysis
├── configs/
│   └── paths.yaml                       # Centralized dataset, output, and checkpoint paths
├── datasets/                            # Dataset root (Raw and Processed)
│   ├── Processed/
│   │   ├── final_manifests/             # Standardized CSV manifests for train/val/test splits
│   │   └── preprocessed/                # Standardized preprocessed image directories
│   └── Raw/                             # Source zips and archives (FeEcho4D, Fetal Planes, etc.)
├── outputs/                             # Model checkpoints, evaluation reports, and figures
│   ├── FINAL_SYSTEM_EVALUATION_REPORT.md# Master empirical system evaluation & benchmarks
│   ├── brain_plane_classification/      # Phase 9 router & brain subplane checkpoints
│   ├── heart_classification_expanded/   # Phase 10-A production heart classifier weights
│   ├── phase10_brain_abnormality/       # Phase 10 dual-head brain model weights
│   ├── segmentation/                    # Phase 6 U-Net cardiac segmentation checkpoints
│   └── video_analysis/                  # Phase 8 temporal video model checkpoints
├── scripts/                             # Experimental research, training & validation scripts (Phases 0-19)
│   ├── check_integrity.py               # Complete dataset and manifest integrity verification
│   ├── phase0_audit.py                  # Dataset baseline verification
│   ├── phase10_brain_abnormality_classification.py
│   ├── phase15_3_train_modality_v2.py
│   ├── phase17_external_testing.py      # External FOCUS multi-center validation
│   └── validate_phase15_integration.py  # End-to-end multi-task regression validation
├── tests/
│   └── sample_data/                     # Sample ultrasound images for quick local testing
├── web/                                 # Production React + TypeScript web frontend
│   ├── index.html
│   ├── package.json
│   ├── vite.config.ts
│   └── src/
│       ├── pages/                       # Dashboard, Analysis, Results, Report, Research
│       ├── components/                  # UI cards, masks, Grad-CAM viewers, report generator
│       └── api/                         # Backend client and mock fallback adapter
├── extract_fecho4d.py                   # Script to extract and prepare FeEcho4D dataset
├── run_api.py                           # Convenient runner script for FastAPI backend
├── requirements.txt                     # Pinned Python dependencies for reproducibility
└── README.md                            # Project documentation (this file)
```

---

## 🏆 Model Zoo & Benchmarks

The complete production system consists of 6 specialized models cached in memory by [`ModelManager`](file:///w:/~Works/Cookies/fetal/app/inference/model_loader.py):

| Pipeline Stage | Model Architecture | Weights Path | Primary Metrics |
| :--- | :--- | :--- | :--- |
| **Anatomical Router** | MobileNetV3-Small | `outputs/brain_plane_classification/checkpoints/best_model.pth` | **94.2% Plane Accuracy**<br>• 99.3% Brain F1<br>• 94.7% Thorax F1 |
| **Cardiac Segmentation** | U-Net (ResNet34) | `outputs/segmentation/checkpoints/best_unet_model.pth` | **LV Dice: 88.99% (IoU: 80.2%)**<br>MYO Dice: 66.24% |
| **Production Heart Classifier** | EfficientNet-B0 (Unweighted) | `outputs/heart_classification_expanded/final/heart_image_classifier_final.pth` | **Validation ROC-AUC: 96.90%**<br>• Sensitivity: 85.10%<br>• Specificity: 94.11%<br>• CARDIUM Cross-Center: 84.7% AUC |
| **Heart Video Temporal** | EfficientNet-B0 + Temporal Pool | `outputs/video_analysis/checkpoints/best_video_model.pth` | Preserves temporal order<br>Dynamic frame Grad-CAM |
| **Brain Plane & Subplane** | Dual-Head EfficientNet-B0 | `outputs/brain_plane_classification/checkpoints/best_model.pth` | **Plane: 94.2% Acc**<br>Subplane: 73.6% Acc |
| **Brain Abnormality** | Dual-Head EfficientNet-B0 | `outputs/phase10_brain_abnormality/checkpoints/best_model.pth` | **Binary Acc: 99.24%** (Recall: 99.15%)<br>16-Class Pathology Acc: 87.79% |

### Key Experimental Discoveries (from Phase 10 to Phase 17)
- **Phase 10-A vs Phase 14.5 (ROI-Guided) vs Phase 16 (Dual-Branch)**: While dual-branch architectures showed strong localization, the global **Phase 10-A Unweighted EfficientNet-B0** achieved superior cross-center generalizability (84.7% CARDIUM AUC) without suffering from cascading errors if a segmentation boundary is sub-optimal.
- **External FOCUS Dataset Robustness**: Tested against 300 unseen external scans with **zero data leakage** against 47,841 internal frames; 100% router stability and zero pipeline crashes.
- **Shortcut Verification**: Validated via perimeter and background occlusion tests; confirms model attention concentrates on ventricular parenchymal structures rather than border artifacts.

---

## 📊 Datasets & Manifests

All data splits are cataloged with strict sample counts in `datasets/Processed/final_manifests/`:

| Dataset Manifest | Split | Count | Task & Details |
| :--- | :---: | :---: | :--- |
| `fecho4d_train.csv` | Train | 2,664 | 4-Chamber Fetal Echocardiography (Images + LV/MYO Masks) |
| `fecho4d_val.csv` | Val | 592 | Validation partition with balanced CHD distribution |
| `fecho4d_test.csv` | Test | 592 | Unseen patient test partition |
| `brain_abnormalities_train.csv` | Train | 609 | Neurosonographic images across normal and 16 abnormalities |
| `brain_abnormalities_val.csv` | Val | 130 | Binary and multi-class brain validation set |
| `brain_abnormalities_test.csv` | Test | 131 | Independent brain pathology test benchmark |
| `fetal_planes_train.csv` | Train | 9,029 | Fetal anatomical planes (Brain, Thorax, Abdomen, Femur, etc.) |
| `fetal_planes_val.csv` | Val | 1,661 | Validation split for anatomical router |
| `fetal_planes_test.csv` | Test | 1,710 | Independent multi-center evaluation split |

To confirm that all files and manifests are present on your machine, run:
```bash
python scripts/check_integrity.py
```

---

## ⚡ Getting Started (Quickstart)

### Prerequisites

- **Python**: Version 3.9, 3.10, or 3.11 (3.12+ also compatible)
- **Node.js**: Version 18+ and `npm` 9+
- **Package Manager**: [`uv`](https://github.com/astral-sh/uv) (recommended for high-speed setup) or standard `pip`

---

### 1. Backend Setup & API Server

Clone or navigate to the repository directory:

```bash
cd "w:\~Works\Cookies\fetal"
```

#### Option A: Using `uv` (Recommended — 10x faster)
```bash
# Create virtual environment
uv venv

# Activate virtual environment
# On Windows PowerShell:
.venv\Scripts\Activate.ps1
# On Linux/macOS:
source .venv/bin/activate

# Install dependencies from pinned requirements
uv pip install -r requirements.txt
```

#### Option B: Using standard Python `pip`
```bash
python -m venv .venv
# Activate:
.venv\Scripts\activate      # Windows
source .venv/bin/activate   # Linux/macOS

pip install -r requirements.txt
```

#### Start the FastAPI Server
```bash
python run_api.py
```
> The API will be live at: **`http://localhost:8000`**  
> Interactive Swagger Documentation: **`http://localhost:8000/docs`**

Verify the backend health check in another terminal or browser:
```bash
curl http://localhost:8000/api/health
# Response: {"status": "ok", "models_loaded": 6}
```

---

### 2. Frontend Setup (React + Vite)

The frontend is a modern web application built with React 19, TypeScript, and Tailwind CSS.

```bash
# Open a new terminal and navigate to the web directory
cd web

# Install frontend dependencies
npm install

# Configure environment variables (defaults to localhost:8000)
# Windows:
copy .env.example .env
# Linux/macOS:
cp .env.example .env

# Launch Vite development server
npm run dev
```

> Open your browser at: **`http://localhost:5173`**

#### Frontend Environment Variables (`web/.env`)
- `VITE_API_BASE_URL`: Base API address (`http://localhost:8000/api` by default).
- `VITE_USE_MOCK_API`: Set to `false` for live inference with local models, or `true` for frontend UI prototyping without backend weights loaded.

---

### 3. Alternative Lightweight UI (Streamlit)

For quick debugging, live data inspection, or rapid evaluation without starting the React frontend:

```bash
# Ensure your virtual environment is active
streamlit run app/main.py
```
> Streamlit will launch locally at **`http://localhost:8501`**.

---

## 📡 API Reference & Schema

### `GET /api/health`
Checks whether all 6 models are loaded into memory and ready for inference.
```json
{
  "status": "ok",
  "models_loaded": 6
}
```

### `POST /api/analyze`
Uploads an ultrasound image (`.png`, `.jpg`, `.jpeg`, `.bmp`) or video cine-loop (`.mp4`, `.avi`, `.mov`).

- **Parameters (`multipart/form-data`)**:
  - `file`: The ultrasound image or video file (required).
  - `force_anatomy`: Optional string override (`"heart"`, `"brain"`, `"both"`, or `null` for automated routing).

- **Sample Request (cURL)**:
```bash
curl -X POST "http://localhost:8000/api/analyze" \
  -F "file=@tests/sample_data/sample_heart_chd.png" \
  -F "force_anatomy="
```

- **Response Structure (High Level)**:
```json
{
  "analysisId": "8fbf4f23-3b1a-4d76-9c71-0ce0f62bbf61",
  "createdAt": "2026-10-04T13:00:00Z",
  "inputType": "image",
  "pathway": "heart",
  "status": "completed",
  "processingTimeSec": 0.058,
  "filename": "sample_heart_chd.png",
  "raw_backend_result": {
    "routing": {
      "detected_plane": "Fetal thorax",
      "routing_decision": "Heart analysis",
      "plane_confidence": 0.965
    },
    "heart": {
      "segmentation": {
        "validation": { "status": "VALID", "lv_area_ratio": 0.052 },
        "overlay": "data:image/jpeg;base64,...",
        "lv_mask": "data:image/jpeg;base64,...",
        "myo_mask": "data:image/jpeg;base64,..."
      },
      "image_only_classifier": {
        "predicted_class": "CHD",
        "chd_probability": 0.884,
        "confidence_percentage": 88.4,
        "threshold": 0.50,
        "explainability": {
          "cam_overlay": "data:image/jpeg;base64,..."
        }
      }
    }
  }
}
```

### `GET /api/analysis/{analysis_id}`
Retrieves previous analysis by UUID from the in-memory cache.

### `GET /api/analyses`
Returns summary metadata list of all analyzed scans sorted by most recent.

---

## 🔬 Experimental Phases & Script Index

The `scripts/` directory tracks the full empirical research lifecycle from Phase 0 to Phase 19:

- **Phase 0–4: Data Ingestion & Sanitization**
  - [`scripts/phase0_audit.py`](file:///w:/~Works/Cookies/fetal/scripts/phase0_audit.py): Audits dataset distributions, missing images, and metadata integrity.
  - [`scripts/phase4_data_cleaning.py`](file:///w:/~Works/Cookies/fetal/scripts/phase4_data_cleaning.py): Cleans ultrasound cones and validates ground truth masks.
- **Phase 5–7: Segmentation & Cardiac Baselines**
  - [`scripts/phase6_fecho4d_segmentation.py`](file:///w:/~Works/Cookies/fetal/scripts/phase6_fecho4d_segmentation.py): Trains U-Net on LV and Myocardium masks.
  - [`scripts/phase7_fecho4d_classification.py`](file:///w:/~Works/Cookies/fetal/scripts/phase7_fecho4d_classification.py): Compares Image-Only vs ROI-Guided classifiers.
- **Phase 8: Multi-Center Expansion & Video Modeling**
  - [`scripts/phase8_train_expanded_heart.py`](file:///w:/~Works/Cookies/fetal/scripts/phase8_train_expanded_heart.py): Trains on FeEcho4D + CARDIUM multi-center images.
  - [`scripts/phase8_video_analysis.py`](file:///w:/~Works/Cookies/fetal/scripts/phase8_video_analysis.py): Trains temporal pooling video classifiers.
- **Phase 9–10: Brain Anatomy & Intracranial Anomalies**
  - [`scripts/phase9_brain_plane_classification.py`](file:///w:/~Works/Cookies/fetal/scripts/phase9_brain_plane_classification.py): Trains 6-plane and 4-subplane models.
  - [`scripts/phase10_brain_abnormality_classification.py`](file:///w:/~Works/Cookies/fetal/scripts/phase10_brain_abnormality_classification.py): Dual-head 2-class / 16-class brain model.
- **Phase 12–15: Integration, Robustness & Modality Router**
  - [`scripts/run_phase12_comprehensive_validation.py`](file:///w:/~Works/Cookies/fetal/scripts/run_phase12_comprehensive_validation.py): 23-step end-to-end integration test suite.
  - [`scripts/validate_phase15_integration.py`](file:///w:/~Works/Cookies/fetal/scripts/validate_phase15_integration.py): Full pipeline routing and regression verification.
  - [`scripts/phase15_3_train_modality_v2.py`](file:///w:/~Works/Cookies/fetal/scripts/phase15_3_train_modality_v2.py): Trains the final Phase 15.1 modality router.
- **Phase 16–17: Reproducibility & External Testing**
  - [`scripts/phase16_reproducibility.py`](file:///w:/~Works/Cookies/fetal/scripts/phase16_reproducibility.py): Freezes random seeds and evaluates deterministic output consistency.
  - [`scripts/phase17_external_testing.py`](file:///w:/~Works/Cookies/fetal/scripts/phase17_external_testing.py): Evaluates external multi-center FOCUS dataset with SHA-256 data leakage checks.

---

## 💻 Hardware Footprint & Performance

FATEL RISK is optimized for clinical deployment without requiring specialized GPU hardware:

- **Compute Requirement**: 100% CPU compatible (`x86_64` or `ARM64`).
- **Inference Latency**:
  - Preprocessing: **~0.008s**
  - Modality Router (MobileNetV3): **~0.012s**
  - U-Net Segmentation: **~0.024s**
  - Heart / Brain EfficientNet-B0 Classifier: **~0.015s**
  - Grad-CAM Heatmap Generation: **~0.009s**
  - **End-to-End Single Scan Latency: ~0.06 seconds**
- **Throughput**: ~3.1 images/second on standard 8-core CPU.
- **Memory Consumption**: Stable at **~530 MB RAM** with zero memory leaks across sustained inference.
- **Model Checkpoints**: Total weight footprint across all models is **< 140 MB**.

---

## 👥 Teammate Development Guide

### 1. Working on ML Models & Inference
- Model definitions and checkpoint paths are centralized in [`app/inference/model_loader.py`](file:///w:/~Works/Cookies/fetal/app/inference/model_loader.py).
- When training a new model version, add or update the path in `ModelManager.checkpoint_paths`.
- Ensure any new model implements `.eval()` and runs safely within `torch.no_grad()` during inference.
- Test your changes using sample images:
  ```bash
  python -c "from app.inference.image_pipeline import analyze_ultrasound_image; import cv2; res = analyze_ultrasound_image('tests/sample_data/sample_heart_chd.png'); print('Status:', res['status'])"
  ```

### 2. Working on Backend APIs
- Main routes are declared in [`app/api.py`](file:///w:/~Works/Cookies/fetal/app/api.py).
- Images returned to the frontend must be converted to base64 via `numpy_to_base64()`.
- Run backend tests or integrity checks before submitting code:
  ```bash
  python scripts/check_integrity.py
  ```

### 3. Working on Frontend UI
- Frontend uses **React 19 + TypeScript + Vite + Tailwind CSS**.
- Reusable UI primitives reside in `web/src/components/ui/`.
- To test the UI without needing model weights or PyTorch, set `VITE_USE_MOCK_API=true` in `web/.env`.
- To verify TypeScript and bundling before committing:
  ```bash
  cd web
  npm run build
  ```

### 4. Git & Contribution Hygiene
- Keep `.pth` files and raw video binaries out of Git commits (these belong in `outputs/` or cloud storage).
- Do not commit environment files (`web/.env` or `.venv/`).
- Use informative commit messages referencing the component (e.g. `feat(heart_pipeline): add confidence threshold alert`, `fix(web): handle empty segmentation mask display`).

---

## ❓ Troubleshooting & FAQs

### Q1: `FileNotFoundError: Checkpoint file not found: outputs/...`
**Solution**: Ensure you are running commands from the project root (`w:/~Works/Cookies/fetal/`). The `ModelManager` searches relative to project root or the path defined in `configs/paths.yaml`.

### Q2: Frontend displays "API Connection Error" or fails to load analyses
**Solution**:
1. Check that the backend server is running: `python run_api.py`.
2. Check `http://localhost:8000/api/health` in your browser.
3. Verify that `web/.env` contains `VITE_API_BASE_URL=http://localhost:8000/api`.

### Q3: My GPU isn't being used by PyTorch
**Solution**: The models are lightweight (5.3M parameters) and specifically optimized for instant CPU execution. If you have an NVIDIA GPU and want CUDA acceleration, install the CUDA-enabled PyTorch build (`pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121`). The code automatically detects and routes to `cuda` if available.

### Q4: "Segmentation is unusually small" warning on my test image
**Solution**: This is an intentional feature! The `validate_heart_segmentation()` module detects if an input scan does not present a clear four-chamber orientation or is obscured by acoustic shadows. It marks the ROI as `UNCERTAIN` and safely falls back to global Image-Only classification to prevent false localization.

---

## 📜 Disclaimer & Citation

This framework is developed for academic research purposes. If you use this codebase or benchmark methodology in your research, please cite the project repository:

```bibtex
@misc{fatelrisk2026,
  author = {FATEL RISK Research Team},
  title = {FATEL RISK V2: Unified Multi-Center Fetal Heart and Brain Anomaly Screening Framework},
  year = {2026},
  publisher = {GitHub}
}
```
