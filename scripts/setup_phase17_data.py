import os
import csv
import shutil

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
EXTERNAL_TEST_DIR = os.path.join(PROJECT_ROOT, 'datasets', 'External_Test')

HEART_DIAGNOSES = [
    'normal',
    'VSD',
    'ToF',
    'dTGA',
    'Ebstein',
    'AVSD',
    'other_CHD',
    'unknown'
]

BRAIN_DIAGNOSES = [
    'normal',
    'abnormal',
    'unknown'
]

def setup_directory_structure():
    print(f"Setting up External Test Directory at: {EXTERNAL_TEST_DIR}")
    
    for diag in HEART_DIAGNOSES:
        path = os.path.join(EXTERNAL_TEST_DIR, 'heart', diag)
        os.makedirs(path, exist_ok=True)
        print(f"Created: {path}")
        
    for diag in BRAIN_DIAGNOSES:
        path = os.path.join(EXTERNAL_TEST_DIR, 'brain', diag)
        os.makedirs(path, exist_ok=True)
        print(f"Created: {path}")

def setup_csv_manifest():
    csv_path = os.path.join(EXTERNAL_TEST_DIR, 'external_cases.csv')
    
    headers = [
        'case_id',
        'image_path',
        'modality',
        'diagnosis',
        'view',
        'source',
        'source_case_id',
        'notes'
    ]
    
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(headers)
    print(f"Initialized manifest at: {csv_path}")
    return csv_path

def inject_dummy_data(csv_path):
    print("Injecting dummy test data...")
    dummy_heart_img = os.path.join(PROJECT_ROOT, 'tests', 'sample_data', 'sample_heart_image.png')
    
    if not os.path.exists(dummy_heart_img):
        print(f"Warning: Dummy image not found at {dummy_heart_img}")
        return
        
    # Copy to external test dir
    case_dir = os.path.join(EXTERNAL_TEST_DIR, 'heart', 'normal', 'case_dummy_001')
    os.makedirs(case_dir, exist_ok=True)
    
    dest_path = os.path.join(case_dir, 'image_01.png')
    shutil.copy2(dummy_heart_img, dest_path)
    
    # Add to CSV
    with open(csv_path, 'a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow([
            'case_dummy_001',
            dest_path,
            'ultrasound',
            'Healthy',
            '4CH',
            'dummy_source',
            'src_001',
            'Dummy data for testing pipeline script'
        ])
    print("Dummy data injected successfully.")

if __name__ == '__main__':
    setup_directory_structure()
    manifest_path = setup_csv_manifest()
    inject_dummy_data(manifest_path)
    print("\nPhase 17 Setup Complete.")
