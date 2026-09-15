import os
import zipfile
import argparse
import configparser
import re
import csv
import json
import sys
import struct

def normalize_diagnosis(diag):
    diag_lower = diag.lower().strip()
    if diag_lower == 'healthy': 
        return 'healthy'
    if diag_lower in ['tof', 't-of']: 
        return 'tof'
    if diag_lower in ['dtga', 'd-tga', 'tga']: 
        return 'dtga'
    return diag_lower

def get_png_dimensions(zf, zip_path):
    try:
        with zf.open(zip_path, 'r') as f:
            head = f.read(24)
            if head[:8] == b'\x89PNG\r\n\x1a\n':
                w, h = struct.unpack(">LL", head[16:24])
                return w, h
    except Exception:
        pass
    return -1, -1

def get_dir_size(path):
    total = 0
    for dirpath, _, filenames in os.walk(path):
        for f in filenames:
            fp = os.path.join(dirpath, f)
            if not os.path.islink(fp):
                total += os.path.getsize(fp)
    return total

def main():
    parser = argparse.ArgumentParser(description="Extract FeEcho4D dataset")
    parser.add_argument('--dry-run', action='store_true', help='Perform a dry run without extracting files')
    args = parser.parse_args()

    project_root = os.path.dirname(os.path.abspath(__file__))
    zip_path = os.path.join(project_root, 'datasets', 'FeEcho4D.zip')
    
    if not os.path.exists(zip_path):
        print(f"Error: {zip_path} not found.")
        sys.exit(1)

    output_dir = os.path.join(project_root, 'datasets', 'Processed', 'FeEcho4D_reduced')
    
    print(f"Reading ZIP file: {zip_path}")
    print("Parsing contents...")

    with zipfile.ZipFile(zip_path, 'r') as zf:
        all_files = zf.namelist()
        
        annotated_files = [f for f in all_files if f.startswith('FeEcho4D/FeEcho4D_Annotated/')]
        cfg_files = [f for f in annotated_files if re.match(r"^FeEcho4D/FeEcho4D_Annotated/([^/]+)/\1_info\.cfg$", f)]
        
        # Pre-index images and masks
        image_files = [f for f in annotated_files if '/image/' in f and f.endswith('.png')]
        mask_files_set = set([f for f in annotated_files if '/mask/' in f and f.endswith('.png')])
        
        patient_image_map = {}
        for f in image_files:
            parts = f.split('/')
            if len(parts) >= 3:
                patient_id = parts[2]
                patient_image_map.setdefault(patient_id, []).append(f)

        patient_metadata = []
        image_metadata = []
        phase_csv_metadata = []
        
        diagnoses_counts = {}
        missing_masks = 0
        total_selected_images = 0
        available_masks = 0
        
        invalid_cfgs = 0
        invalid_ed_es = 0
        total_slices = 0
        expected_ed = 0
        expected_es = 0
        
        unknown_diagnoses = set()
        
        for cfg_file in cfg_files:
            parts = cfg_file.split('/')
            patient_id = parts[2]
            
            cfg_content = zf.read(cfg_file).decode('utf-8')
            
            if not cfg_content.lstrip().startswith('['):
                cfg_content = "[metadata]\n" + cfg_content
                
            config = configparser.ConfigParser()
            try:
                config.read_string(cfg_content)
                raw_diag = config.get('condition', 'diagnosis', fallback=None)
                num_frames = config.getint('temporal', 'num_frames', fallback=None)
                ed_time = config.getint('temporal', 'ED_time', fallback=None)
                es_time = config.getint('temporal', 'ES_time', fallback=None)
                
                # Handling spacing which might not exist or be missing
                try:
                    x_mm = config.getfloat('spacing', 'x_mm', fallback=None)
                    y_mm = config.getfloat('spacing', 'y_mm', fallback=None)
                    z_mm = config.getfloat('spacing', 'z_mm', fallback=None)
                except configparser.NoSectionError:
                    x_mm, y_mm, z_mm = None, None, None
                
                if None in (raw_diag, num_frames, ed_time, es_time):
                    invalid_cfgs += 1
                    continue
                    
                if ed_time < 1 or ed_time > num_frames or es_time < 1 or es_time > num_frames:
                    invalid_ed_es += 1
                    continue
                    
                diag = normalize_diagnosis(raw_diag)
                if diag not in ['healthy', 'tof', 'dtga']:
                    unknown_diagnoses.add(raw_diag)
                    
                diagnoses_counts[diag] = diagnoses_counts.get(diag, 0) + 1
                
                patient_metadata.append({
                    'patient_id': patient_id,
                    'diagnosis': diag,
                    'num_frames': num_frames,
                    'ED_time': ed_time,
                    'ES_time': es_time,
                    'x_mm': x_mm if x_mm is not None else '',
                    'y_mm': y_mm if y_mm is not None else '',
                    'z_mm': z_mm if z_mm is not None else ''
                })
                
                phase_csv_path = f"FeEcho4D/FeEcho4D_Annotated/{patient_id}/{patient_id}_phase.csv"
                if phase_csv_path in all_files:
                    phase_csv_metadata.append(phase_csv_path)
                
                # find slices for this patient
                pat_images = patient_image_map.get(patient_id, [])
                slice_map = {}
                for img_path in pat_images:
                    img_name = os.path.basename(img_path)
                    match = re.match(rf"{patient_id}_slice(\d+)time(\d+)\.png", img_name)
                    if match:
                        slc = int(match.group(1))
                        tm = int(match.group(2))
                        slice_map.setdefault(slc, {})[tm] = img_path
                
                total_slices += len(slice_map)
                
                for slc, times in slice_map.items():
                    for target_phase, target_time in [('ED', ed_time), ('ES', es_time)]:
                        if target_time in times:
                            img_path = times[target_time]
                            img_name = os.path.basename(img_path)
                            
                            mask_path = img_path.replace('/image/', '/mask/')
                            mask_avail = mask_path in mask_files_set
                            
                            # update stats
                            if target_phase == 'ED': expected_ed += 1
                            if target_phase == 'ES': expected_es += 1
                            total_selected_images += 1
                            
                            if mask_avail:
                                available_masks += 1
                            else:
                                missing_masks += 1
                                
                            w, h = get_png_dimensions(zf, img_path)
                            
                            out_img_path = f"images/{diag}/{img_name}"
                            out_mask_path = f"masks/{diag}/{img_name}" if mask_avail else ""
                            
                            image_metadata.append({
                                'patient_id': patient_id,
                                'diagnosis': diag,
                                'slice_number': slc,
                                'time_number': target_time,
                                'phase': target_phase,
                                'image_filename': img_name,
                                'image_path': out_img_path,
                                'mask_filename': img_name if mask_avail else "",
                                'mask_path': out_mask_path,
                                'mask_available': 'true' if mask_avail else 'false',
                                'image_width': w,
                                'image_height': h,
                                '_original_img_zip': img_path,
                                '_original_mask_zip': mask_path if mask_avail else None
                            })
                            
            except Exception as e:
                print(f"Error parsing CFG for {patient_id}: {e}")
                invalid_cfgs += 1

        if unknown_diagnoses:
            print("\nWARNING: Found the following unknown diagnoses which were kept as normalized values:")
            for d in unknown_diagnoses:
                print(f"  - {d}")
        
        print("\n==================================================")
        if args.dry_run:
            print("DRY RUN REPORT")
        else:
            print("EXTRACTION PLAN")
        print("==================================================")
        print(f"ZIP found: {zip_path}")
        print(f"Annotated patient count: {len(patient_metadata)}")
        print(f"Diagnosis distribution: {diagnoses_counts}")
        print(f"Invalid CFG files: {invalid_cfgs}")
        print(f"Invalid ED/ES values: {invalid_ed_es}")
        print(f"Total slices found: {total_slices}")
        print(f"Expected ED images: {expected_ed}")
        print(f"Expected ES images: {expected_es}")
        print(f"Total selected images: {total_selected_images}")
        print(f"Expected matching masks: {available_masks}")
        print(f"Missing masks: {missing_masks}")
        print(f"Phase CSVs found: {len(phase_csv_metadata)}")
        print("==================================================\n")

        if args.dry_run:
            print("Dry run complete. No files were extracted.")
            sys.exit(0)

        # Extraction Phase
        print("Starting extraction...")
        
        os.makedirs(os.path.join(output_dir, 'images'), exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'masks'), exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'metadata'), exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'metadata', 'phase'), exist_ok=True)
        
        for d in set([m['diagnosis'] for m in patient_metadata]):
            os.makedirs(os.path.join(output_dir, 'images', d), exist_ok=True)
            os.makedirs(os.path.join(output_dir, 'masks', d), exist_ok=True)
            
        extracted_images = 0
        extracted_masks = 0
        
        # Write Images and Masks
        for i, m in enumerate(image_metadata):
            # Show progress
            if (i+1) % 500 == 0 or (i+1) == len(image_metadata):
                sys.stdout.write(f"\rExtracting... {i+1}/{len(image_metadata)}")
                sys.stdout.flush()
                
            # Extract image
            img_dest = os.path.join(output_dir, m['image_path'])
            if not os.path.exists(img_dest):
                with zf.open(m['_original_img_zip']) as sz, open(img_dest, 'wb') as dz:
                    dz.write(sz.read())
            extracted_images += 1
            
            # Extract mask
            if m['_original_mask_zip']:
                mask_dest = os.path.join(output_dir, m['mask_path'])
                if not os.path.exists(mask_dest):
                    with zf.open(m['_original_mask_zip']) as sz, open(mask_dest, 'wb') as dz:
                        dz.write(sz.read())
                extracted_masks += 1
                
        # Extract phase CSVs
        for phase_csv in phase_csv_metadata:
            dest = os.path.join(output_dir, 'metadata', 'phase', os.path.basename(phase_csv))
            if not os.path.exists(dest):
                with zf.open(phase_csv) as sz, open(dest, 'wb') as dz:
                    dz.write(sz.read())
                    
        print("\nExtraction finished.")

        # Write Metadata
        print("Writing metadata...")
        
        with open(os.path.join(output_dir, 'metadata', 'patient_metadata.csv'), 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['patient_id', 'diagnosis', 'num_frames', 'ED_time', 'ES_time', 'x_mm', 'y_mm', 'z_mm'])
            writer.writeheader()
            for p in patient_metadata:
                writer.writerow(p)
                
        with open(os.path.join(output_dir, 'metadata', 'image_metadata.csv'), 'w', newline='') as f:
            fieldnames = [
                'patient_id', 'diagnosis', 'slice_number', 'time_number', 'phase', 
                'image_filename', 'image_path', 'mask_filename', 'mask_path', 
                'mask_available', 'image_width', 'image_height'
            ]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for m in image_metadata:
                row = {k: m[k] for k in fieldnames}
                writer.writerow(row)
                
        # Extraction Summary
        summary = {
            'total_patients': len(patient_metadata),
            'diagnoses_distribution': diagnoses_counts,
            'total_slices': total_slices,
            'total_images_extracted': extracted_images,
            'total_masks_extracted': extracted_masks,
            'missing_masks': missing_masks,
            'patients_with_invalid_cfg': invalid_cfgs,
            'patients_with_invalid_phases': invalid_ed_es
        }
        with open(os.path.join(output_dir, 'metadata', 'extraction_summary.json'), 'w') as f:
            json.dump(summary, f, indent=4)
            
        # Write README
        readme_path = os.path.join(output_dir, 'README.txt')
        with open(readme_path, 'w') as f:
            f.write("FeEcho4D Reduced Dataset\n")
            f.write("========================\n\n")
            f.write("This dataset contains ED and ES images and corresponding masks extracted from the FeEcho4D dataset.\n\n")
            f.write("WARNING: Future train/validation/test splitting MUST be performed at the PATIENT level ")
            f.write("to prevent data leakage. Do NOT perform image-level random splitting.\n\n")
            f.write("Images and masks are preserved in their original format, with no resizing, cropping, normalization, or augmentation.\n")
            f.write("Metadata for patients and images is located in the metadata/ directory.\n")
            
        # Final Report
        out_size_mb = get_dir_size(output_dir) / (1024 * 1024)
        out_size_gb = out_size_mb / 1024
        
        img_counts = {}
        for m in image_metadata:
            img_counts[m['diagnosis']] = img_counts.get(m['diagnosis'], 0) + 1
            
        print("\n==================================================")
        print("FeEcho4D Extraction Complete")
        print("==================================================")
        print("Patients:")
        print(f"Healthy: {diagnoses_counts.get('healthy', 0)}")
        print(f"ToF: {diagnoses_counts.get('tof', 0)}")
        print(f"dTGA: {diagnoses_counts.get('dtga', 0)}")
        print(f"\nSelected images:")
        print(f"Healthy: {img_counts.get('healthy', 0)}")
        print(f"ToF: {img_counts.get('tof', 0)}")
        print(f"dTGA: {img_counts.get('dtga', 0)}")
        print(f"Total: {extracted_images}")
        print(f"\nMasks:")
        print(f"Available: {extracted_masks}")
        print(f"Missing: {missing_masks}")
        print(f"\nOutput size: {out_size_gb:.2f} GB")
        print("\nOriginal ZIP was NOT modified.")
        print("==================================================\n")

if __name__ == '__main__':
    main()
