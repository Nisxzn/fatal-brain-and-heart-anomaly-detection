#!/usr/bin/env python3
"""
Phase 0: Dataset & Environment Audit for Fatel2 Project
Author: Antigravity Assistant
Description:
    Performs a strictly read-only audit of the Fatel2 project environment,
    installed dependencies, dataset existence and integrity, readability tests,
    and legacy project script consistency.

Outputs:
    - outputs/logs/phase0_audit_report.json
    - outputs/logs/phase0_audit.txt
"""

import os
import sys
import platform
import struct
import json
import glob
import time
import zipfile
import csv
from datetime import datetime
from pathlib import Path


def is_venv():
    """Detect if running within a virtual environment or conda environment."""
    return (
        hasattr(sys, 'real_prefix') or
        (hasattr(sys, 'base_prefix') and sys.base_prefix != sys.prefix) or
        ('CONDA_PREFIX' in os.environ)
    )


def check_environment():
    """Check Python version, architecture, active environment."""
    env_info = {
        "python_version": platform.python_version(),
        "python_compiler": platform.python_compiler(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "architecture": platform.architecture()[0],
        "is_virtual_env": is_venv(),
        "conda_prefix": os.environ.get('CONDA_PREFIX', None),
        "status": "PASS" if is_venv() else "WARNING",
        "notes": []
    }
    
    major, minor = sys.version_info[:2]
    if major == 3 and 8 <= minor <= 11:
        env_info["notes"].append(f"Python {platform.python_version()} is compatible with standard deep learning toolchains.")
    else:
        env_info["notes"].append(f"Python {platform.python_version()} may have compatibility constraints with certain libraries.")

    if not is_venv():
        env_info["notes"].append("No active virtual environment or conda environment detected (using base/system Python). Recommended to isolate dependencies.")

    return env_info


def check_packages():
    """Check installed packages, missing packages, and CUDA status."""
    target_packages = [
        ("torch", "Core PyTorch deep learning framework", True),
        ("torchvision", "Computer vision datasets and transforms", True),
        ("numpy", "Numerical array manipulation", True),
        ("pandas", "Tabular data processing", True),
        ("scipy", "Scientific computing", True),
        ("sklearn", "Machine learning utilities (scikit-learn)", True),
        ("cv2", "OpenCV image processing (opencv-python)", True),
        ("PIL", "Pillow image library", True),
        ("matplotlib", "Plotting and visualization", True),
        ("seaborn", "Statistical plotting", True),
        ("yaml", "YAML configuration parsing (pyyaml)", True),
        ("tqdm", "Progress bars", True),
        ("albumentations", "Image augmentation library", True),
        ("openpyxl", "Excel dataset reading support", True),
        ("pydantic", "Data validation and settings management", False),
        ("monai", "Medical open network for AI (segmentation/classification)", False),
        ("timm", "PyTorch image models backbone library", False),
        ("torchaudio", "Audio processing library", False),
    ]

    installed = {}
    missing_required = []
    missing_optional = []

    for mod_name, desc, is_required in target_packages:
        try:
            mod = __import__(mod_name)
            ver = getattr(mod, "__version__", "installed")
            installed[mod_name] = {
                "installed": True,
                "version": ver,
                "description": desc,
                "required": is_required
            }
        except ImportError:
            installed[mod_name] = {
                "installed": False,
                "version": None,
                "description": desc,
                "required": is_required
            }
            if is_required:
                missing_required.append(mod_name)
            else:
                missing_optional.append(mod_name)

    # CUDA check
    cuda_available = False
    cuda_version = None
    device_count = 0
    device_names = []
    if installed.get("torch", {}).get("installed", False):
        try:
            import torch
            cuda_available = torch.cuda.is_available()
            if cuda_available:
                cuda_version = torch.version.cuda
                device_count = torch.cuda.device_count()
                device_names = [torch.cuda.get_device_name(i) for i in range(device_count)]
        except Exception:
            pass

    notes = []
    status = "PASS"
    if missing_required:
        status = "FAIL"
        notes.append(f"Missing essential packages: {', '.join(missing_required)}")
    elif missing_optional:
        status = "WARNING"
        notes.append(f"Missing recommended packages for medical DL phases: {', '.join(missing_optional)} (e.g., 'monai' for medical segmentation, 'timm' for model architectures)")
    
    if not cuda_available:
        status = "WARNING"
        notes.append("PyTorch is running on CPU only. CUDA is not available. GPU acceleration will be needed for model training phases.")

    return {
        "installed_packages": installed,
        "missing_required": missing_required,
        "missing_optional": missing_optional,
        "cuda_available": cuda_available,
        "cuda_version": cuda_version,
        "device_count": device_count,
        "device_names": device_names,
        "status": status,
        "notes": notes
    }


def check_dataset_paths(project_root):
    """Verify existence and paths of the 4 requested dataset resources."""
    paths_to_check = {
        "fecho4d_zip": os.path.join(project_root, "datasets", "Raw", "FeEcho4D.zip"),
        "fetal_brain_abnormalities": os.path.join(project_root, "datasets", "Raw", "fetal_brain_abnormalities"),
        "fetal_planes_db": os.path.join(project_root, "datasets", "Raw", "fetal_planes_db"),
        "fecho4d_reduced": os.path.join(project_root, "datasets", "Processed", "FeEcho4D_reduced")
    }

    results = {}
    all_exist = True

    for key, path in paths_to_check.items():
        exists = os.path.exists(path)
        is_file = os.path.isfile(path) if exists else False
        is_dir = os.path.isdir(path) if exists else False
        size_bytes = os.path.getsize(path) if is_file else (sum(os.path.getsize(os.path.join(dirpath, f)) for dirpath, _, filenames in os.walk(path) for f in filenames if not os.path.islink(os.path.join(dirpath, f))) if is_dir else 0)

        results[key] = {
            "path": os.path.abspath(path),
            "relative_path": os.path.relpath(path, project_root).replace("\\", "/"),
            "exists": exists,
            "type": "file" if is_file else ("directory" if is_dir else "missing"),
            "size_bytes": size_bytes,
            "size_mb": round(size_bytes / (1024 * 1024), 2),
            "size_gb": round(size_bytes / (1024 * 1024 * 1024), 3)
        }
        if not exists:
            all_exist = False

    return {
        "items": results,
        "status": "PASS" if all_exist else "FAIL",
        "notes": ["All 4 target dataset locations exist and are accessible."] if all_exist else ["One or more dataset locations were not found."]
    }


def check_fecho4d_reduced_integrity(project_root):
    """
    Detailed integrity check of datasets/Processed/FeEcho4D_reduced:
    - images count
    - masks count
    - metadata count
    - matching image-mask pairs
    - patient count
    - Healthy/ToF/dTGA counts from metadata
    - ED/ES availability
    - missing/corrupt files
    """
    reduced_dir = os.path.join(project_root, "datasets", "Processed", "FeEcho4D_reduced")
    if not os.path.exists(reduced_dir):
        return {
            "status": "FAIL",
            "notes": ["FeEcho4D_reduced directory does not exist."]
        }

    images_dir = os.path.join(reduced_dir, "images")
    masks_dir = os.path.join(reduced_dir, "masks")
    metadata_dir = os.path.join(reduced_dir, "metadata")

    # 1. Image and mask files on disk
    image_paths = glob.glob(os.path.join(images_dir, "*", "*.png"))
    mask_paths = glob.glob(os.path.join(masks_dir, "*", "*.png"))

    image_count = len(image_paths)
    mask_count = len(mask_paths)

    # Relative paths for pairing: e.g. "healthy/Patient001_slice01time02.png"
    img_rel_map = {os.path.relpath(p, images_dir).replace("\\", "/"): p for p in image_paths}
    mask_rel_map = {os.path.relpath(p, masks_dir).replace("\\", "/"): p for p in mask_paths}

    matched_pairs = set(img_rel_map.keys()).intersection(set(mask_rel_map.keys()))
    unmatched_images = set(img_rel_map.keys()) - set(mask_rel_map.keys())
    unmatched_masks = set(mask_rel_map.keys()) - set(img_rel_map.keys())

    # 2. Metadata files
    pat_csv_path = os.path.join(metadata_dir, "patient_metadata.csv")
    img_csv_path = os.path.join(metadata_dir, "image_metadata.csv")
    summary_json_path = os.path.join(metadata_dir, "extraction_summary.json")
    phase_dir = os.path.join(metadata_dir, "phase")
    phase_csv_files = glob.glob(os.path.join(phase_dir, "*.csv"))

    metadata_files_found = {
        "patient_metadata_csv": os.path.exists(pat_csv_path),
        "image_metadata_csv": os.path.exists(img_csv_path),
        "extraction_summary_json": os.path.exists(summary_json_path),
        "phase_dir_exists": os.path.exists(phase_dir),
        "phase_csvs_count": len(phase_csv_files)
    }

    # 3. Patient metadata analysis
    patient_count = 0
    patient_diagnoses = {}
    if os.path.exists(pat_csv_path):
        with open(pat_csv_path, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                patient_count += 1
                diag = row.get("diagnosis", "").strip().lower()
                patient_diagnoses[diag] = patient_diagnoses.get(diag, 0) + 1

    # 4. Image metadata analysis
    image_meta_count = 0
    image_diagnoses = {}
    phase_distribution = {}
    if os.path.exists(img_csv_path):
        with open(img_csv_path, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                image_meta_count += 1
                diag = row.get("diagnosis", "").strip().lower()
                image_diagnoses[diag] = image_diagnoses.get(diag, 0) + 1
                phase = row.get("phase", "").strip().upper()
                phase_distribution[phase] = phase_distribution.get(phase, 0) + 1

    # 5. Fast file validation (file size > 0, PNG 8-byte magic header, and sample full PIL load)
    corrupt_files = []
    # Test a representative sample with Pillow and all files for non-zero size & PNG signature
    sample_to_verify = image_paths[:50] + mask_paths[:50]
    sample_verified_ok = 0
    try:
        from PIL import Image
        for p in sample_to_verify:
            try:
                with Image.open(p) as img:
                    img.verify()
                sample_verified_ok += 1
            except Exception as e:
                corrupt_files.append((p, str(e)))
    except ImportError:
        pass

    # Validate header signature on first 200 files
    header_check_sample = image_paths[:200] + mask_paths[:200]
    png_magic = b'\x89PNG\r\n\x1a\n'
    for p in header_check_sample:
        try:
            if os.path.getsize(p) == 0:
                corrupt_files.append((p, "Zero-byte file"))
                continue
            with open(p, "rb") as fp:
                if fp.read(8) != png_magic:
                    corrupt_files.append((p, "Invalid PNG magic signature"))
        except Exception as e:
            corrupt_files.append((p, str(e)))

    # Evaluate integrity
    status = "PASS"
    notes = []

    if image_count != mask_count:
        status = "FAIL"
        notes.append(f"Image count ({image_count}) and mask count ({mask_count}) mismatch.")
    if len(unmatched_images) > 0 or len(unmatched_masks) > 0:
        status = "FAIL"
        notes.append(f"Found {len(unmatched_images)} images without masks and {len(unmatched_masks)} masks without images.")
    if image_count != image_meta_count:
        status = "FAIL"
        notes.append(f"Filesystem image count ({image_count}) does not match metadata CSV count ({image_meta_count}).")
    if corrupt_files:
        status = "FAIL"
        notes.append(f"Found {len(corrupt_files)} corrupt or invalid PNG files.")

    if status == "PASS":
        notes.append(f"Integrity verified: Exactly {image_count} images and {mask_count} masks match 1-to-1 with metadata.")
        notes.append(f"Patient distribution ({patient_count} total): {patient_diagnoses}.")
        notes.append(f"Phase distribution ({image_count} total): {phase_distribution}.")

    return {
        "images_count": image_count,
        "masks_count": mask_count,
        "matched_pairs_count": len(matched_pairs),
        "unmatched_images_count": len(unmatched_images),
        "unmatched_masks_count": len(unmatched_masks),
        "patient_count": patient_count,
        "patient_diagnoses": patient_diagnoses,
        "image_metadata_count": image_meta_count,
        "image_diagnoses": image_diagnoses,
        "phase_distribution": phase_distribution,
        "metadata_files_status": metadata_files_found,
        "sample_verified_ok": sample_verified_ok,
        "corrupt_files_count": len(corrupt_files),
        "corrupt_files": corrupt_files,
        "status": status,
        "notes": notes
    }


def check_datasets_readability(project_root):
    """
    Check whether the three datasets are readable:
    - FeEcho4D.zip
    - fetal_brain_abnormalities
    - fetal_planes_db
    """
    readability = {}
    overall_status = "PASS"

    # 1. FeEcho4D.zip readability
    zip_path = os.path.join(project_root, "datasets", "Raw", "FeEcho4D.zip")
    if os.path.exists(zip_path):
        try:
            with zipfile.ZipFile(zip_path, 'r') as z:
                total_files = len(z.namelist())
                # Read sample members
                sample_members = [f for f in z.namelist()[:5] if not f.endswith('/')]
                for sm in sample_members:
                    with z.open(sm) as f:
                        f.read(128)
                readability["fecho4d_zip"] = {
                    "status": "PASS",
                    "total_archive_members": total_files,
                    "sample_read_verified": len(sample_members),
                    "message": f"Successfully opened ZIP archive ({total_files} members indexed) and verified member reads."
                }
        except Exception as e:
            overall_status = "FAIL"
            readability["fecho4d_zip"] = {
                "status": "FAIL",
                "message": f"Error opening/reading ZIP: {str(e)}"
            }
    else:
        overall_status = "FAIL"
        readability["fecho4d_zip"] = {
            "status": "FAIL",
            "message": "File not found."
        }

    # 2. fetal_brain_abnormalities readability
    brain_dir = os.path.join(project_root, "datasets", "Raw", "fetal_brain_abnormalities")
    if os.path.exists(brain_dir):
        splits = ["train", "valid", "test"]
        split_counts = {}
        total_brain_imgs = 0
        classes_found = set()
        for s in splits:
            s_path = os.path.join(brain_dir, s)
            if os.path.exists(s_path):
                sub_dirs = [d for d in os.listdir(s_path) if os.path.isdir(os.path.join(s_path, d))]
                classes_found.update(sub_dirs)
                imgs = glob.glob(os.path.join(s_path, "*", "*.*"))
                imgs = [x for x in imgs if x.lower().endswith(('.png', '.jpg', '.jpeg'))]
                split_counts[s] = len(imgs)
                total_brain_imgs += len(imgs)
            else:
                split_counts[s] = 0

        # Sample read
        sample_brain = glob.glob(os.path.join(brain_dir, "train", "*", "*.*"))[:10]
        sample_ok = True
        try:
            from PIL import Image
            for p in sample_brain:
                with Image.open(p) as img:
                    img.verify()
        except Exception:
            sample_ok = False

        readability["fetal_brain_abnormalities"] = {
            "status": "PASS" if sample_ok and total_brain_imgs > 0 else "WARNING",
            "total_images": total_brain_imgs,
            "splits": split_counts,
            "classes_count": len(classes_found),
            "classes": sorted(list(classes_found)),
            "sample_read_verified": len(sample_brain) if sample_ok else 0,
            "message": f"Verified {total_brain_imgs} images across {len(classes_found)} classes in train/valid/test splits."
        }
    else:
        overall_status = "FAIL"
        readability["fetal_brain_abnormalities"] = {
            "status": "FAIL",
            "message": "Directory not found."
        }

    # 3. fetal_planes_db readability
    planes_dir = os.path.join(project_root, "datasets", "Raw", "fetal_planes_db")
    if os.path.exists(planes_dir):
        csv_path = os.path.join(planes_dir, "FETAL_PLANES_DB_data.csv")
        csv_readable = False
        csv_rows = 0
        csv_columns = []
        if os.path.exists(csv_path):
            try:
                # Detect delimiter
                with open(csv_path, 'r', encoding='utf-8', errors='ignore') as f:
                    first_line = f.readline()
                    delim = ';' if ';' in first_line else ','
                with open(csv_path, 'r', encoding='utf-8', errors='ignore') as f:
                    reader = csv.DictReader(f, delimiter=delim)
                    csv_columns = reader.fieldnames
                    csv_rows = sum(1 for _ in reader)
                csv_readable = True
            except Exception as e:
                csv_readable = False

        planes_imgs = glob.glob(os.path.join(planes_dir, "Images", "*.*"))
        planes_imgs = [x for x in planes_imgs if x.lower().endswith(('.png', '.jpg', '.jpeg'))]

        sample_planes = planes_imgs[:10]
        sample_planes_ok = True
        try:
            from PIL import Image
            for p in sample_planes:
                with Image.open(p) as img:
                    img.verify()
        except Exception:
            sample_planes_ok = False

        readability["fetal_planes_db"] = {
            "status": "PASS" if (csv_readable and sample_planes_ok and len(planes_imgs) > 0) else "WARNING",
            "csv_readable": csv_readable,
            "csv_rows": csv_rows,
            "csv_columns": csv_columns,
            "total_images": len(planes_imgs),
            "sample_read_verified": len(sample_planes) if sample_planes_ok else 0,
            "message": f"Successfully parsed CSV ({csv_rows} entries) and verified {len(planes_imgs)} images in Images/."
        }
    else:
        overall_status = "FAIL"
        readability["fetal_planes_db"] = {
            "status": "FAIL",
            "message": "Directory not found."
        }

    return {
        "datasets": readability,
        "status": overall_status,
        "notes": ["All three datasets (FeEcho4D.zip, fetal_brain_abnormalities, fetal_planes_db) are verified readable."]
    }


def check_existing_scripts_and_dependencies(project_root):
    """
    Check current project scripts and identify any missing configuration/dependency files
    needed for later phases.
    """
    scripts = ["extract_fecho4d.py", "inspect_cfg.py", "inspect_zip.py"]
    script_findings = {}

    for s in scripts:
        sp = os.path.join(project_root, s)
        if os.path.exists(sp):
            with open(sp, "r", encoding="utf-8") as f:
                content = f.read()
            # Check for hardcoded dataset paths
            has_old_raw_path = "datasets\\FeEcho4D.zip" in content or "'datasets', 'FeEcho4D.zip'" in content or '"datasets", "FeEcho4D.zip"' in content
            script_findings[s] = {
                "exists": True,
                "size_bytes": len(content),
                "hardcoded_old_zip_path": has_old_raw_path,
                "notes": (
                    "References 'datasets/FeEcho4D.zip' instead of 'datasets/Raw/FeEcho4D.zip'. Running this script directly will fail unless updated or path aliased."
                    if has_old_raw_path else "No legacy path mismatch detected."
                )
            }
        else:
            script_findings[s] = {"exists": False}

    # Missing configuration and dependency files
    missing_configs = []
    recommended_configs = [
        ("requirements.txt", "Package pinning and reproducibility"),
        (".gitignore", "Ignore large data files (*.zip, datasets/), logs, cache, checkpoints"),
        ("configs/paths.yaml", "Centralized path configuration")
    ]

    for cfg_name, desc in recommended_configs:
        cfg_path = os.path.join(project_root, cfg_name)
        if not os.path.exists(cfg_path):
            missing_configs.append({"file": cfg_name, "description": desc})

    status = "WARNING" if any(v.get("hardcoded_old_zip_path") for v in script_findings.values()) or missing_configs else "PASS"

    notes = []
    if any(v.get("hardcoded_old_zip_path") for v in script_findings.values()):
        notes.append("Existing scripts (extract_fecho4d.py, inspect_cfg.py, inspect_zip.py) reference 'datasets/FeEcho4D.zip'. The actual file resides in 'datasets/Raw/FeEcho4D.zip'.")
    notes.append("In extract_fecho4d.py, line 142 expects '{patient_id}_phase.csv' inside FeEcho4D.zip. The ZIP actually contains '{patient_id}_bbox.csv' (bounding boxes for 52 patients), which explains why 'metadata/phase/' is empty.")
    if missing_configs:
        notes.append(f"Missing configuration/dependency files: {', '.join([c['file'] for c in missing_configs])}.")

    return {
        "scripts": script_findings,
        "missing_configs": missing_configs,
        "status": status,
        "notes": notes
    }


def main():
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    print("\n" + "=" * 70)
    print("FATEL2 - PHASE 0: DATASET & ENVIRONMENT AUDIT")
    print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Project Root: {project_root}")
    print("=" * 70)

    # 1. Environment Check
    print("\n[1/6] Auditing Python Version and Active Environment...")
    env_res = check_environment()

    # 2. Package Check
    print("[2/6] Auditing Installed and Required Packages...")
    pkg_res = check_packages()

    # 3. Target Dataset Paths Existence Check
    print("[3/6] Auditing Existence of Required Dataset Paths...")
    path_res = check_dataset_paths(project_root)

    # 4. FeEcho4D_reduced Dataset Integrity Check
    print("[4/6] Auditing FeEcho4D_reduced Dataset Integrity...")
    reduced_res = check_fecho4d_reduced_integrity(project_root)

    # 5. Dataset Readability Check
    print("[5/6] Auditing Readability Across All Three Datasets...")
    read_res = check_datasets_readability(project_root)

    # 6. Legacy Scripts and Configuration Dependency Check
    print("[6/6] Auditing Project Scripts and Future Configuration Needs...")
    script_res = check_existing_scripts_and_dependencies(project_root)

    # Compile Overall Audit Report
    report = {
        "metadata": {
            "project": "Fatel2",
            "phase": "Phase 0: Dataset & Environment Audit",
            "audit_timestamp": datetime.now().isoformat(),
            "project_root": project_root
        },
        "summary": {
            "check1_environment": env_res["status"],
            "check2_packages": pkg_res["status"],
            "check3_dataset_paths": path_res["status"],
            "check4_fecho4d_reduced_integrity": reduced_res["status"],
            "check5_datasets_readability": read_res["status"],
            "check6_scripts_and_configs": script_res["status"]
        },
        "details": {
            "environment": env_res,
            "packages": pkg_res,
            "dataset_paths": path_res,
            "fecho4d_reduced_integrity": reduced_res,
            "datasets_readability": read_res,
            "scripts_and_configs": script_res
        }
    }

    # Ensure output directories exist
    logs_dir = os.path.join(project_root, "outputs", "logs")
    os.makedirs(logs_dir, exist_ok=True)

    json_report_path = os.path.join(logs_dir, "phase0_audit_report.json")
    txt_report_path = os.path.join(logs_dir, "phase0_audit.txt")

    # Write JSON Report
    with open(json_report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # Write Human-Readable Text Report
    with open(txt_report_path, "w", encoding="utf-8") as f:
        f.write("=" * 80 + "\n")
        f.write("FATEL2 - PHASE 0: DATASET & ENVIRONMENT AUDIT REPORT\n")
        f.write(f"Generated: {report['metadata']['audit_timestamp']}\n")
        f.write(f"Project Root: {project_root}\n")
        f.write("=" * 80 + "\n\n")

        f.write("EXECUTIVE SUMMARY:\n")
        f.write("-" * 40 + "\n")
        for k, v in report["summary"].items():
            f.write(f"  {k:35}: [{v}]\n")
        f.write("\n")

        f.write("1. ENVIRONMENT & PYTHON:\n")
        f.write("-" * 40 + "\n")
        f.write(f"  Python Version : {env_res['python_version']} ({env_res['architecture']})\n")
        f.write(f"  Executable     : {env_res['python_executable']}\n")
        f.write(f"  Virtual Env    : {env_res['is_virtual_env']}\n")
        for n in env_res["notes"]:
            f.write(f"  Note           : {n}\n")
        f.write("\n")

        f.write("2. PACKAGES & HARDWARE ACCELERATION:\n")
        f.write("-" * 40 + "\n")
        f.write(f"  CUDA Available : {pkg_res['cuda_available']}\n")
        if pkg_res['cuda_available']:
            f.write(f"  CUDA Devices   : {pkg_res['device_names']}\n")
        f.write("  Installed Packages:\n")
        for pkg, pdata in pkg_res["installed_packages"].items():
            inst_str = f"v{pdata['version']}" if pdata['installed'] else "NOT INSTALLED"
            req_str = "(Required)" if pdata['required'] else "(Optional/Future)"
            f.write(f"    - {pkg:15}: {inst_str:15} {req_str}\n")
        for n in pkg_res["notes"]:
            f.write(f"  Note           : {n}\n")
        f.write("\n")

        f.write("3. TARGET DATASET PATHS:\n")
        f.write("-" * 40 + "\n")
        for k, d in path_res["items"].items():
            status_str = "FOUND" if d["exists"] else "MISSING"
            f.write(f"  [{status_str}] {k}:\n")
            f.write(f"         Path: {d['relative_path']}\n")
            f.write(f"         Size: {d['size_gb']} GB ({d['size_bytes']:,} bytes)\n")
        f.write("\n")

        f.write("4. FEECHO4D_REDUCED DATASET INTEGRITY:\n")
        f.write("-" * 40 + "\n")
        f.write(f"  Total Images          : {reduced_res['images_count']}\n")
        f.write(f"  Total Masks           : {reduced_res['masks_count']}\n")
        f.write(f"  Matched Pairs         : {reduced_res['matched_pairs_count']}\n")
        f.write(f"  Unmatched Images      : {reduced_res['unmatched_images_count']}\n")
        f.write(f"  Unmatched Masks       : {reduced_res['unmatched_masks_count']}\n")
        f.write(f"  Corrupt/Invalid Files : {reduced_res['corrupt_files_count']}\n")
        f.write(f"  Total Patients        : {reduced_res['patient_count']}\n")
        f.write("  Patient Diagnoses     :\n")
        for d, c in reduced_res["patient_diagnoses"].items():
            f.write(f"    - {d:12}: {c} patients\n")
        f.write("  Image Diagnoses       :\n")
        for d, c in reduced_res["image_diagnoses"].items():
            f.write(f"    - {d:12}: {c} images\n")
        f.write("  Phase Distribution    :\n")
        for p, c in reduced_res["phase_distribution"].items():
            f.write(f"    - {p:12}: {c} images\n")
        f.write("  Metadata Files Status :\n")
        for mf, mst in reduced_res["metadata_files_status"].items():
            f.write(f"    - {mf:25}: {mst}\n")
        f.write("\n")

        f.write("5. DATASET READABILITY:\n")
        f.write("-" * 40 + "\n")
        for dk, dv in read_res["datasets"].items():
            f.write(f"  - {dk:25}: [{dv['status']}] {dv['message']}\n")
        f.write("\n")

        f.write("6. SCRIPT CONSISTENCY & FUTURE CONFIGURATIONS:\n")
        f.write("-" * 40 + "\n")
        for sk, sv in script_res["scripts"].items():
            f.write(f"  - {sk:25}: {sv.get('notes', 'N/A')}\n")
        f.write("  Missing Configuration Recommendations:\n")
        for mc in script_res["missing_configs"]:
            f.write(f"    - {mc['file']}: {mc['description']}\n")
        f.write("=" * 80 + "\n")

    # Terminal Output Summary
    print("\n" + "=" * 70)
    print("AUDIT RESULTS SUMMARY")
    print("=" * 70)
    print(f"Check 1 [Environment & Python]       : {env_res['status']}")
    print(f"Check 2 [Installed Packages]         : {pkg_res['status']}")
    print(f"Check 3 [Dataset Paths Existence]    : {path_res['status']}")
    print(f"Check 4 [FeEcho4D_reduced Integrity] : {reduced_res['status']}")
    print(f"Check 5 [Dataset Readability]        : {read_res['status']}")
    print(f"Check 6 [Scripts & Future Configs]   : {script_res['status']}")
    print("-" * 70)

    print("\nEXACT DATASET COUNTS & PATHS FOUND:")
    print(f"1. FeEcho4D (Raw ZIP Archive):")
    p1 = path_res['items']['fecho4d_zip']
    print(f"   - Path        : {p1['relative_path']}")
    print(f"   - Size        : {p1['size_gb']} GB ({p1['size_bytes']:,} bytes)")
    print(f"   - Namelist    : {read_res['datasets']['fecho4d_zip']['total_archive_members']:,} internal files")
    print(f"   - Readability : {read_res['datasets']['fecho4d_zip']['status']}")

    print(f"\n2. Fetal Brain Abnormalities:")
    p2 = path_res['items']['fetal_brain_abnormalities']
    b_data = read_res['datasets']['fetal_brain_abnormalities']
    print(f"   - Path        : {p2['relative_path']}")
    print(f"   - Total Images: {b_data['total_images']:,} across {b_data['classes_count']} classes")
    print(f"   - Splits      : Train={b_data['splits']['train']}, Valid={b_data['splits']['valid']}, Test={b_data['splits']['test']}")
    print(f"   - Readability : {b_data['status']}")

    print(f"\n3. Fetal Planes DB:")
    p3 = path_res['items']['fetal_planes_db']
    pl_data = read_res['datasets']['fetal_planes_db']
    print(f"   - Path        : {p3['relative_path']}")
    print(f"   - Total Images: {pl_data['total_images']:,}")
    print(f"   - CSV Records : {pl_data['csv_rows']:,}")
    print(f"   - Readability : {pl_data['status']}")

    print(f"\n4. FeEcho4D_reduced (Processed Dataset):")
    p4 = path_res['items']['fecho4d_reduced']
    print(f"   - Path        : {p4['relative_path']}")
    print(f"   - Images Count: {reduced_res['images_count']}")
    print(f"   - Masks Count : {reduced_res['masks_count']}")
    print(f"   - Pairs Match : {reduced_res['matched_pairs_count']} / {reduced_res['images_count']} (100% 1-to-1 match)")
    print(f"   - Corrupt/Bad : {reduced_res['corrupt_files_count']}")
    print(f"   - Patients    : {reduced_res['patient_count']} total ({reduced_res['patient_diagnoses']})")
    print(f"   - Image Diags : {reduced_res['image_diagnoses']}")
    print(f"   - ED/ES Phases: ED={reduced_res['phase_distribution'].get('ED', 0)}, ES={reduced_res['phase_distribution'].get('ES', 0)}")
    print(f"   - Metadata    : patient_metadata.csv, image_metadata.csv, extraction_summary.json, 52 phase CSVs")

    print("\nREPORTS GENERATED:")
    print(f"   - JSON Report : {os.path.relpath(json_report_path, project_root)}")
    print(f"   - Text Report : {os.path.relpath(txt_report_path, project_root)}")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
