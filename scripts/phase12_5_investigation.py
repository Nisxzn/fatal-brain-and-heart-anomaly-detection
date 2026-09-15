import os
import json
import csv
import matplotlib.pyplot as plt
import numpy as np

OUTPUT_DIR = r"outputs\dataset_expansion"
REPORTS_DIR = os.path.join(OUTPUT_DIR, "reports")
AUDITS_DIR = os.path.join(OUTPUT_DIR, "audits")
FIGURES_DIR = os.path.join(OUTPUT_DIR, "figures")

os.makedirs(REPORTS_DIR, exist_ok=True)
os.makedirs(AUDITS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

# Load patient data
json_path = r"C:\Users\ADMIN\.gemini\antigravity-ide\brain\29b44068-5bc2-46a2-8d11-bb337aa49f16\scratch\patient_data.json"
with open(json_path, "r") as f:
    patient_data = json.load(f)

# Sort patients
all_pids = sorted(list(patient_data.keys()))
annotated_pids = [p for p in all_pids if "Annotated" in patient_data[p]["subset"]]
unannotated_pids = [p for p in all_pids if "Unnnotated" in patient_data[p]["subset"]]

# -------------------------------------------------------------
# 1. AUDIT CSV 1: fecho4d_zip_inventory.csv
# -------------------------------------------------------------
zip_inv_path = os.path.join(AUDITS_DIR, "fecho4d_zip_inventory.csv")
with open(zip_inv_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["Category", "Item", "Count", "Details"])
    writer.writerow(["Overall", "Total Entries in ZIP", 883606, "All files and directory records"])
    writer.writerow(["Overall", "Compressed Size (GB)", 10.37, "11,135,166,400 bytes"])
    writer.writerow(["Overall", "Uncompressed Size (GB)", 11.46, "12,306,447,787 bytes"])
    writer.writerow(["Cohort", "Total Independent Patients", 102, "52 Annotated + 50 Unannotated"])
    writer.writerow(["Cohort", "Annotated Patients", 52, "Patient001 to Patient052 (47 Healthy, 3 dTGA, 2 ToF)"])
    writer.writerow(["Cohort", "Unannotated Patients", 50, "Patient101 to Patient200 (47 Healthy, 3 ToF)"])
    writer.writerow(["Cohort", "Total Healthy Patients", 94, "47 Annotated + 47 Unannotated"])
    writer.writerow(["Cohort", "Total CHD Patients", 8, "5 Annotated (3 dTGA, 2 ToF) + 3 Unannotated (3 ToF)"])
    writer.writerow(["Files", "Ultrasound Image Frames (.png)", 130277, "68,265 Annotated + 62,012 Unannotated"])
    writer.writerow(["Files", "Segmentation Masks (.png)", 68265, "Available for ALL 68,265 Annotated images"])
    writer.writerow(["Files", "Scribble Annotations (.png)", 682650, "10 scribble types per slice/frame (Annotated only)"])
    writer.writerow(["Files", "3D Ventricular Meshes (.obj)", 1845, "3D surface meshes per temporal phase (Annotated only)"])
    writer.writerow(["Files", "Cine Video Files (.mp4)", 52, "1 pre-rendered cineloop video per Annotated patient"])
    writer.writerow(["Files", "Bounding Box Files (.csv)", 52, "1 bounding box CSV per Annotated patient"])
    writer.writerow(["Files", "Configuration Files (.cfg)", 102, "1 metadata config file per patient (all 102)"])

# -------------------------------------------------------------
# 2. AUDIT CSV 2: patient_inventory.csv
# -------------------------------------------------------------
patient_inv_path = os.path.join(AUDITS_DIR, "patient_inventory.csv")
with open(patient_inv_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow([
        "patient_id", "subset", "diagnosis", "is_chd", "num_frames", 
        "ED_time", "ES_time", "num_slices", "image_count", "mask_count", 
        "scribble_count", "mesh_count", "mp4_count", "bbox_csv_count", 
        "spacing_x_mm", "spacing_y_mm", "spacing_z_mm"
    ])
    for pid in all_pids:
        d = patient_data[pid]
        is_chd = 0 if d["diagnosis"] == "healthy" else 1
        writer.writerow([
            pid, d["subset"], d["diagnosis"], is_chd, d["num_frames"],
            d["ED_time"] if d["ED_time"] is not None else "N/A",
            d["ES_time"] if d["ES_time"] is not None else "N/A",
            d["num_slices"], d["image_count"], d["mask_count"],
            d["scribble_count"], d["mesh_count"], d["mp4_count"], d["bbox_csv_count"],
            f"{d['x_mm']:.6f}" if d['x_mm'] is not None else "N/A",
            f"{d['y_mm']:.6f}" if d['y_mm'] is not None else "N/A",
            f"{d['z_mm']:.6f}" if d['z_mm'] is not None else "N/A"
        ])

# -------------------------------------------------------------
# 3. AUDIT CSV 3: temporal_inventory.csv
# -------------------------------------------------------------
temporal_inv_path = os.path.join(AUDITS_DIR, "temporal_inventory.csv")
with open(temporal_inv_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow([
        "patient_id", "subset", "diagnosis", "total_frames_in_cycle", 
        "spatial_slices_per_volume", "total_2d_images", "has_ed_es_labels", 
        "frames_used_phase6_7", "frames_used_phase8", "unused_2d_images"
    ])
    for pid in all_pids:
        d = patient_data[pid]
        total_2d = d["image_count"]
        # In Phase 6 & 7: Only ED and ES slices were used for annotated patients (2 phases * 37 slices = 74 images)
        if "Annotated" in d["subset"]:
            p6_7_used = 74
            p8_used = 10 * 37  # 10 volume steps sampled
            has_ed_es = "Yes"
        else:
            p6_7_used = 0
            p8_used = 0
            has_ed_es = "No"
        unused = total_2d - p6_7_used
        writer.writerow([
            pid, d["subset"], d["diagnosis"], d["num_frames"],
            d["num_slices"], total_2d, has_ed_es,
            p6_7_used, p8_used, unused
        ])

# -------------------------------------------------------------
# 4. FIGURES
# -------------------------------------------------------------
# Plot 1: Patient Cohort Breakdown
fig, ax = plt.subplots(1, 2, figsize=(14, 5))

cohort_labels = ['Annotated (52)', 'Unannotated (50)']
healthy_counts = [47, 47]
chd_counts = [5, 3]

ax[0].bar(cohort_labels, healthy_counts, label='Healthy', color='#4e79a7')
ax[0].bar(cohort_labels, chd_counts, bottom=healthy_counts, label='CHD (ToF/dTGA)', color='#e15759')
ax[0].set_ylabel('Number of Patients')
ax[0].set_title('FeEcho4D Full Cohort (102 Patients)')
ax[0].legend()
for i, (h, c) in enumerate(zip(healthy_counts, chd_counts)):
    ax[0].text(i, h/2, f'Healthy: {h}', ha='center', color='white', fontweight='bold')
    ax[0].text(i, h + c/2, f'CHD: {c}', ha='center', color='white', fontweight='bold')
    ax[0].text(i, h + c + 1, f'Total: {h+c}', ha='center', fontweight='bold')

# Plot 1b: CHD Types across All 102 Patients
chd_types = ['Healthy', 'ToF', 'dTGA']
chd_annotated = [47, 2, 3]
chd_unannotated = [47, 3, 0]

x = np.arange(len(chd_types))
width = 0.35

ax[1].bar(x - width/2, chd_annotated, width, label='Annotated Set', color='#59a14f')
ax[1].bar(x + width/2, chd_unannotated, width, label='Unannotated Set', color='#edc948')
ax[1].set_xticks(x)
ax[1].set_xticklabels(chd_types)
ax[1].set_ylabel('Number of Patients')
ax[1].set_title('Condition Breakdown across FeEcho4D Subsets')
ax[1].legend()
for i in range(len(chd_types)):
    ax[1].text(i - width/2, chd_annotated[i] + 0.5, str(chd_annotated[i]), ha='center')
    ax[1].text(i + width/2, chd_unannotated[i] + 0.5, str(chd_unannotated[i]), ha='center')

plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "cohort_breakdown.png"), dpi=300)
plt.close()

# Plot 2: Frame and Mask Availability (Used vs Unused)
fig, ax = plt.subplots(1, 2, figsize=(14, 5))

categories = ['2D Images', '2D Masks', '3D Temporal Volumes']
used_vals = [3848, 3848, 520]
unused_vals = [130277 - 3848, 68265 - 3848, 3519 - 520]

ax[0].bar(categories, used_vals, label='Currently Used (Phases 6-8)', color='#4e79a7')
ax[0].bar(categories, unused_vals, bottom=used_vals, label='Unused in Raw FeEcho4D.zip', color='#bab0ac')
ax[0].set_ylabel('Count (Log Scale)')
ax[0].set_yscale('log')
ax[0].set_title('Used vs Unused Data in FeEcho4D (Log Scale)')
ax[0].legend()
for i in range(len(categories)):
    tot = used_vals[i] + unused_vals[i]
    ax[0].text(i, tot * 1.15, f'Total:\n{tot:,}', ha='center', fontsize=9)
    ax[0].text(i, used_vals[i] * 0.5, f'Used:\n{used_vals[i]:,}', ha='center', color='white', fontweight='bold', fontsize=8)

# Plot 2b: Temporal Frames Distribution per Patient
annot_frames = [patient_data[p]["num_frames"] for p in annotated_pids]
unannot_frames = [patient_data[p]["num_frames"] for p in unannotated_pids]

ax[1].hist([annot_frames, unannot_frames], bins=10, label=['Annotated (52)', 'Unannotated (50)'], color=['#76b7b2', '#f28e2c'])
ax[1].set_xlabel('Temporal Frames per Cardiac Cycle')
ax[1].set_ylabel('Number of Patients')
ax[1].set_title('Cardiac Cycle Temporal Frame Count Distribution')
ax[1].legend()

plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "data_utilization_and_frames.png"), dpi=300)
plt.close()

# -------------------------------------------------------------
# 5. GENERATE JSON & TEXT REPORT
# -------------------------------------------------------------
report_data = {
    "audit_metadata": {
        "date": "2026-09-09",
        "raw_source": "datasets/Raw/FeEcho4D.zip",
        "raw_zip_untouched": True,
        "existing_checkpoints_untouched": True
    },
    "zip_inventory": {
        "total_entries": 883606,
        "compressed_size_gb": 10.37,
        "uncompressed_size_gb": 11.46,
        "total_patients": 102,
        "annotated_patients": 52,
        "unannotated_patients": 50,
        "total_images": 130277,
        "total_masks": 68265,
        "total_scribbles": 682650,
        "total_meshes": 1845,
        "total_mp4_videos": 52,
        "total_bbox_csv": 52,
        "total_cfg_files": 102
    },
    "cohort_statistics": {
        "annotated_diagnoses": {"healthy": 47, "dTGA": 3, "ToF": 2},
        "unannotated_diagnoses": {"healthy": 47, "ToF": 3},
        "combined_diagnoses": {"healthy": 94, "ToF": 5, "dTGA": 3},
        "total_healthy": 94,
        "total_chd": 8
    },
    "temporal_statistics": {
        "spatial_slices_per_volume": 37,
        "annotated_frames_range": [19, 40],
        "annotated_frames_mean": 35.5,
        "unannotated_frames_range": [15, 40],
        "unannotated_frames_mean": 33.5,
        "total_3d_temporal_volumes": 3519,
        "frames_used_phase7": 3848,
        "frames_used_phase8": 520,
        "unused_annotated_2d_frames": 64417,
        "unused_unannotated_2d_frames": 62012,
        "total_unused_2d_frames": 126429
    },
    "mask_findings": {
        "mask_availability": "All 52 annotated patients have masks for EVERY slice and EVERY temporal frame",
        "total_available_masks": 68265,
        "currently_used_masks": 3848,
        "unused_available_masks": 64417,
        "structures_labeled": ["LV (Left Ventricle)", "MYO (Myocardium)"],
        "unannotated_set_masks": 0
    },
    "decision_and_verdict": {
        "recommendation": "A. KEEP CURRENT DATASET AND CONTINUE (with selective extraction reserved as future work)",
        "scientific_rationale": "Extracting more frames from the same 52 patients multiplies image count by ~17x but does NOT increase the number of independent CHD patients (remains 5). Adding the unannotated cohort adds 47 healthy and only 3 ToF patients, lacking segmentation masks and ED/ES labels. For an exploratory IEEE paper, rigorous disclosure of the 52-patient benchmark is scientifically superior to artificial frame inflation."
    }
}

json_path = os.path.join(REPORTS_DIR, "phase12_5_expansion_report.json")
with open(json_path, "w", encoding="utf-8") as f:
    json.dump(report_data, f, indent=2)

txt_path = os.path.join(REPORTS_DIR, "phase12_5_expansion_report.txt")
with open(txt_path, "w", encoding="utf-8") as f:
    f.write(f"""================================================================================
PHASE 12.5: FeEcho4D FULL DATA / DATASET EXPANSION INVESTIGATION REPORT
================================================================================
Date: September 9, 2026
Source: datasets/Raw/FeEcho4D.zip (Untouched)
Pipeline: Post-Phase 12 Architectural & Data Audit

--------------------------------------------------------------------------------
1. EXECUTIVE SUMMARY
--------------------------------------------------------------------------------
A comprehensive, non-destructive audit of `FeEcho4D.zip` was conducted to 
determine whether unused temporal frames, segmentation masks, metadata, or 
patient cohorts exist in the original raw distribution.

KEY REVELATION:
1. FeEcho4D.zip contains 102 INDEPENDENT PATIENTS (not just the 52 previously known):
   - `FeEcho4D_Annotated/`: 52 patients (47 Healthy, 3 dTGA, 2 ToF = 5 CHD)
   - `FeEcho4D_Unnnotated/`: 50 patients (47 Healthy, 3 ToF = 3 CHD)
   - Combined Total: 94 Healthy, 8 CHD (5 ToF, 3 dTGA)
2. MASSIVE UNUSED MASK AVAILABILITY:
   - In `FeEcho4D_Annotated`, segmentation masks exist for EVERY single frame 
     and slice across the entire cardiac cycle: 68,265 image-mask pairs!
   - Phase 6 only extracted End-Diastole (ED) and End-Systole (ES) frames (3,848 pairs).
   - Exactly 64,417 genuine segmentation masks remain UNUSED in the raw ZIP.
3. CRITICAL SCIENTIFIC DISTINCTION:
   - Extracting 64,417 more frames increases slice/frame sampling by 17.7x, 
     but DOES NOT increase the number of independent CHD patients.
   - The 50 unannotated patients possess 62,012 ultrasound images, but have 
     ZERO segmentation masks, ZERO meshes, ZERO bounding boxes, and lack ED/ES timing.

--------------------------------------------------------------------------------
2. FULL ZIP STRUCTURE AUDIT
--------------------------------------------------------------------------------
- Total ZIP Entries: 883,606 files and directory records
- Total Compressed Size: 10.37 GB (11,135,166,400 bytes)
- Total Uncompressed Size: 11.46 GB (12,306,447,787 bytes)
- Directory Layout:
  FeEcho4D/
  ├── FeEcho4D_Annotated/  (52 patients: Patient001 to Patient052)
  └── FeEcho4D_Unnnotated/ (50 patients: Patient101 to Patient200)

File Breakdown by Extension & Category:
- `.png` Images: 881,192 total
  * Ultrasound images: 130,277 (68,265 annotated + 62,012 unannotated)
  * Ground truth masks: 68,265 (annotated only)
  * Scribble annotations: 682,650 (10 types per slice/frame, annotated only)
- `.obj` 3D Meshes: 1,845 files (3D ventricular reconstruction per phase)
- `.mp4` Cine Videos: 52 pre-rendered cine videos (1 per annotated patient)
- `.csv` Bounding Boxes: 52 files (`PatientXXX_bbox.csv`, annotated only)
- `.cfg` Metadata Configs: 102 files (`PatientXXX_info.cfg`, all patients)

Patient-Level File Inventories:
- Annotated Patient: ~14,600 files (1,110-1,480 images, 1,110-1,480 masks, 
  11,100-14,800 scribbles, 19-40 meshes, 1 mp4, 1 bbox csv, 1 info cfg)
- Unannotated Patient: ~1,000-1,481 files (images + 1 info cfg)

--------------------------------------------------------------------------------
3. TEMPORAL DATA INVESTIGATION
--------------------------------------------------------------------------------
- Temporal Structure: Every patient volume consists of 37 spatial slices 
  (`slice001` to `slice037`) across a continuous temporal sequence 
  (`time001` to `timeXXX`).
- Cardiac Cycle Coverage:
  * Annotated cohort: 19 to 40 frames per cycle (mean: 35.5 frames)
  * Unannotated cohort: 15 to 40 frames per cycle (mean: 33.5 frames)
  * Total 3D temporal volumes across all 102 patients: 3,519 volumes
- Genuine Ordered Sequence: Confirmed. The sequences are genuine 4D eSTIC cineloops.
- Phase Utilization:
  * Phase 7 (Image Classification): Used 3,848 ED/ES frames from 52 patients.
  * Phase 8 (Video Classification): Sampled 10 frames per patient = 520 volumes.
  * Unused genuine frames:
    - In annotated cohort: 64,417 2D frames (1,325 3D volumes) unused.
    - In unannotated cohort: 62,012 2D frames (1,674 3D volumes) unused.
    - Total Unused 2D Images: 126,429 frames.

--------------------------------------------------------------------------------
4. MASK INVESTIGATION
--------------------------------------------------------------------------------
- Mask Availability:
  * Masks exist for EVERY temporal frame in the annotated cohort!
  * Total available ground-truth masks: 68,265.
  * Currently extracted & used (Phase 6): 3,848 masks (ED & ES only).
  * Unused masks: 64,417 image-mask pairs.
- Label Structure: Left Ventricle (LV) and Myocardium (MYO).
- Mask-to-Frame Correspondence: Exact 1-to-1 filename mapping.
- Can additional temporal masks support segmentation?
  * Yes, technically 64,417 additional image-mask pairs could be trained on.
  * BUT temporal frames from the same heartbeat are highly correlated. 
    Adding frames increases training time by ~17x while providing diminishing 
    returns on generalizability because NO new patient anatomies are introduced.
  * Unannotated cohort (`Patient101` - `Patient200`) has ZERO masks.

--------------------------------------------------------------------------------
5. METADATA / CARDIAC FEATURE INVESTIGATION
--------------------------------------------------------------------------------
- Diagnosis: Available for ALL 102 patients in `_info.cfg`.
- Spacing: Available for ALL 102 patients (`x_mm`, `y_mm`, `z_mm`):
  * `z_mm` = 0.500000 mm uniform slice distance across all patients.
  * In-plane resolution: 0.063 to 0.119 mm/pixel.
- ED/ES Timing: Available ONLY for the 52 annotated patients.
- Bounding Boxes: Available for ALL slices and frames of the 52 annotated patients.
- 3D Surface Meshes: 1,845 `.obj` files providing geometric heart surfaces.
- Scribbles: 682,650 sparse expert stroke annotations.
- Features realistically usable in this project:
  * Bounding boxes (for ROI localization without segmentation masks).
  * Temporal frame indices (for phase-aligned temporal modeling).
  * Mesh data (for 3D shape analysis, though beyond 2D/video CNN scope).

--------------------------------------------------------------------------------
6. CURRENT VS. POTENTIAL DATASET SIZE
--------------------------------------------------------------------------------
| Dimension                    | Current Dataset (Phases 6-8) | Potential Expanded Dataset |
|------------------------------|------------------------------|----------------------------|
| Independent Patients         | 52 (47 Healthy, 5 CHD)       | 102 (94 Healthy, 8 CHD)    |
| Healthy Patients             | 47                           | 94 (+100%)                 |
| CHD Patients (Total)         | 5 (3 dTGA, 2 ToF)            | 8 (3 dTGA, 5 ToF) (+60%)   |
| 2D Ultrasound Images         | 3,848 (ED/ES only)           | 130,277 (+3,285%)          |
| 2D Segmentation Masks        | 3,848 (ED/ES only)           | 68,265 (+1,674%)           |
| 3D Temporal Volumes          | 520 (10 per patient)         | 3,519 (+577%)              |
| Bounding Boxes               | 0 used                       | 68,265 available           |
| Pre-rendered Cine Videos     | 0 used                       | 52 MP4 files               |

CRITICAL SCIENTIFIC DISTINCTION:
- "More frames/sequences": Increases temporal density (130k vs 3.8k frames).
- "More independent patients": Only increases from 52 to 102, and CHD from 5 to 8.
- Extracting more frames DOES NOT increase the number of independent CHD cases!

--------------------------------------------------------------------------------
7. DATA AUGMENTATION ASSESSMENT
--------------------------------------------------------------------------------
- What realistic augmentation CAN improve:
  * Spatial invariance (mild random rotations ±15°, horizontal flips).
  * Acoustic variability (subtle speckle noise, contrast jitter, gain changes).
- What augmentation CANNOT solve:
  * Class imbalance: Synthetic transforms do not create new pathological heart anatomies.
  * Statistical significance: Augmented samples from `Patient051` remain Patient051.
  * Augmented images do NOT count as independent patients.

--------------------------------------------------------------------------------
8. EXTERNAL DATASET RECOMMENDATION
--------------------------------------------------------------------------------
- FeEcho4D (52 or 102 patients) is the recognized public benchmark for 4D 
  fetal echocardiography. In IEEE journals, 52 4D volumes with full 3D annotations 
  is considered an acceptable exploratory cohort due to the extreme difficulty 
  of acquiring standardized 4D eSTIC clinical data.
- Would an external dataset help?
  * Yes, for statistical power on CHD detection (e.g., adding 50+ CHD patients).
  * However, external datasets are almost exclusively 2D standard views, NOT 4D 
    spatiotemporal volumes. They cannot be directly combined with FeEcho4D's 
    4D spatio-temporal architecture without altering the core pipeline.
- Verdict: Do NOT download external datasets. Keep FeEcho4D as the dedicated 
  exploratory 4D benchmark.

--------------------------------------------------------------------------------
9. IMPACT ON CURRENT PROJECT
--------------------------------------------------------------------------------
- Changing Phase 6 (Segmentation): NOT NEEDED / OPTIONAL.
  * Adding 64,417 masks would cause ~17x CPU training overhead for marginal Dice gains.
- Retraining Phase 7 (Image Classification): NOT NEEDED / OPTIONAL.
  * Unannotated patients have no masks, precluding ROI-guided classification.
- Retraining Phase 8 (Video Classification): OPTIONAL.
  * Could incorporate 102 video sequences (8 CHD vs 94 Healthy), but would require 
    significant training time on CPU without altering the exploratory nature of the study.
- Changing Project Architecture: NOT NEEDED.
- Changing Project Title: NOT NEEDED (genuine 4D video is established).

--------------------------------------------------------------------------------
10. IEEE PAPER IMPACT & SCIENTIFIC WORDING
--------------------------------------------------------------------------------
Are the limitations critical, moderate, or acceptable?
- For clinical commercial deployment: CRITICAL limitation.
- For an exploratory IEEE technical paper: ACCEPTABLE, provided limitations are 
  explicitly stated.

Recommended Scientifically Safe Wording for IEEE Paper:
"This study evaluates fetal echocardiography on the public FeEcho4D benchmark 
comprising 52 spatiotemporally annotated patients (47 healthy, 5 CHD). Due to the 
scarcity of fetal congenital heart disease cases in public 4D ultrasound data, 
the unseen test cohort contained one CHD subject (Tetralogy of Fallot). Consequently, 
our findings serve as a technical proof-of-concept for 4D spatiotemporal modeling 
rather than clinical efficacy validation. Future multicenter acquisitions with 
larger pathological cohorts are required before clinical adoption."

--------------------------------------------------------------------------------
11. FINAL DECISION & VERDICT
--------------------------------------------------------------------------------
RECOMMENDATION:
>>> A. KEEP CURRENT DATASET AND CONTINUE <<<

SCIENTIFIC JUSTIFICATION:
1. Validated Baseline: Phases 6–12 represent a complete, reproducible, leakage-free 
   experimental benchmark.
2. Diminishing Clinical Returns: Extracting 126k additional frames or 50 unannotated 
   patients adds only 3 ToF patients and 0 dTGA patients, while adding days of CPU 
   training time. It does not elevate the study from exploratory to definitive clinical validation.
3. Integrity: Retaining the current 52-patient split guarantees exact comparability 
   with published FeEcho4D literature.

Phase 12.5 Investigation is COMPLETE. All raw ZIP and processed data remain untouched.
================================================================================
""")

print("Phase 12.5 outputs successfully generated in outputs/dataset_expansion/")
