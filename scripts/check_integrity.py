import os
import sys
import pandas as pd

def check_integrity():
    print("=== RUNNING FULL DATASET INTEGRITY CHECK ===")
    
    # 1. Structure check
    expected_dirs = [
        "datasets/Raw",
        "datasets/Raw/fetal_brain_abnormalities",
        "datasets/Raw/fetal_planes_db",
        "datasets/Processed/final_manifests",
        "datasets/Processed/preprocessed",
        "datasets/Processed/preprocessed/brain_abnormalities",
        "datasets/Processed/preprocessed/brain_abnormalities/images",
        "datasets/Processed/preprocessed/fecho4d",
        "datasets/Processed/preprocessed/fecho4d/images",
        "datasets/Processed/preprocessed/fecho4d/masks",
        "datasets/Processed/preprocessed/fecho4d/metadata",
        "datasets/Processed/preprocessed/fetal_planes",
        "datasets/Processed/preprocessed/fetal_planes/images"
    ]
    
    expected_files = [
        "datasets/Raw/FeEcho4D.zip",
        "datasets/Processed/preprocessed/fecho4d/README.txt",
        "datasets/Processed/preprocessed/fecho4d/metadata/extraction_summary.json",
        "datasets/Processed/preprocessed/fecho4d/metadata/image_metadata.csv",
        "datasets/Processed/preprocessed/fecho4d/metadata/patient_metadata.csv",
    ]
    
    for d in expected_dirs:
        assert os.path.isdir(d), f"Missing directory: {d}"
        print(f"[OK] Directory exists: {d}")
        
    for f in expected_files:
        assert os.path.isfile(f), f"Missing file: {f}"
        print(f"[OK] File exists: {f}")
        
    # Check no unexpected directories in datasets/Processed
    proc_children = set(os.listdir("datasets/Processed"))
    expected_proc = {"preprocessed", "final_manifests"}
    assert proc_children == expected_proc, f"Unexpected items in datasets/Processed: {proc_children - expected_proc}"
    print(f"[OK] datasets/Processed contains strictly: {proc_children}")

    # Check no unexpected directories in datasets/Processed/preprocessed
    prep_children = set(os.listdir("datasets/Processed/preprocessed"))
    expected_prep = {"brain_abnormalities", "fecho4d", "fetal_planes"}
    assert prep_children == expected_prep, f"Unexpected items in datasets/Processed/preprocessed: {prep_children - expected_prep}"
    print(f"[OK] datasets/Processed/preprocessed contains strictly: {prep_children}")
    
    # 2. Manifest integrity and image accessibility check
    manifest_dir = "datasets/Processed/final_manifests"
    manifests = [
        ("fecho4d_train.csv", 2664, True),
        ("fecho4d_val.csv", 592, True),
        ("fecho4d_test.csv", 592, True),
        ("brain_abnormalities_train.csv", 609, False),
        ("brain_abnormalities_val.csv", 130, False),
        ("brain_abnormalities_test.csv", 131, False),
        ("fetal_planes_train.csv", 9029, False),
        ("fetal_planes_val.csv", 1661, False),
        ("fetal_planes_test.csv", 1710, False)
    ]
    
    total_imgs = 0
    total_masks = 0
    for m, expected_count, has_mask in manifests:
        path = os.path.join(manifest_dir, m)
        assert os.path.exists(path), f"Manifest missing: {path}"
        df = pd.read_csv(path)
        assert len(df) == expected_count, f"{m} count mismatch: {len(df)} vs {expected_count}"
        
        # Verify all image files exist
        for img_p in df['image_path']:
            assert os.path.exists(img_p), f"Image missing: {img_p} from {m}"
            total_imgs += 1
            
        if has_mask:
            for mask_p in df['mask_path']:
                assert os.path.exists(mask_p), f"Mask missing: {mask_p} from {m}"
                total_masks += 1
                
        print(f"[OK] Manifest {m}: {len(df)} rows verified (all images{' and masks' if has_mask else ''} accessible)")
        
    print(f"\nTotal image file references verified: {total_imgs}")
    print(f"Total mask file references verified: {total_masks}")
    
    # Check preprocessed internal manifests
    for ds in ["brain_abnormalities", "fecho4d", "fetal_planes"]:
        for s in ["train", "val", "test"]:
            p = f"datasets/Processed/preprocessed/{ds}/{s}_manifest.csv"
            assert os.path.exists(p), f"Internal manifest missing: {p}"
            df = pd.read_csv(p)
            for img_p in df['image_path']:
                full_p = os.path.join("datasets/Processed/preprocessed", img_p)
                assert os.path.exists(full_p), f"Missing preprocessed image: {full_p}"
            if 'mask_path' in df.columns:
                for mask_p in df['mask_path'].dropna():
                    full_p = os.path.join("datasets/Processed/preprocessed", mask_p)
                    assert os.path.exists(full_p), f"Missing preprocessed mask: {full_p}"
            print(f"[OK] Preprocessed manifest {ds}/{s}_manifest.csv: {len(df)} rows verified")
            
    print("\nALL INTEGRITY CHECKS PASSED PERFECTLY!")

if __name__ == "__main__":
    check_integrity()
