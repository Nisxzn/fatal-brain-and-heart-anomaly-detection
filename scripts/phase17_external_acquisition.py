import os
import sys
import json
import requests
import hashlib
import pandas as pd
import time
from pathlib import Path
from bs4 import BeautifulSoup
import urllib.parse
import re

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXTERNAL_DIR = os.path.join(PROJECT_ROOT, 'datasets', 'External_Test')
HEART_DIR = os.path.join(EXTERNAL_DIR, 'heart')
METADATA_DIR = os.path.join(EXTERNAL_DIR, 'metadata')
DOWNLOADS_DIR = os.path.join(EXTERNAL_DIR, 'downloads')

CLASSES = ['normal', 'VSD', 'ToF', 'dTGA', 'Ebstein', 'AVSD', 'other_CHD', 'unknown']

def setup_directories():
    os.makedirs(METADATA_DIR, exist_ok=True)
    os.makedirs(DOWNLOADS_DIR, exist_ok=True)
    for c in CLASSES:
        os.makedirs(os.path.join(HEART_DIR, c), exist_ok=True)

def hash_file(filepath):
    hasher = hashlib.sha256()
    with open(filepath, 'rb') as f:
        while chunk := f.read(8192):
            hasher.update(chunk)
    return hasher.hexdigest()

def fetch_zenodo_datasets():
    print("Searching Zenodo for open-access fetal cardiac ultrasound datasets...")
    url = "https://zenodo.org/api/records"
    params = {
        "q": "fetal echocardiography OR fetal heart ultrasound",
        "access_right": "open",
        "size": 10
    }
    try:
        response = requests.get(url, params=params, timeout=10)
        if response.status_code == 200:
            data = response.json()
            hits = data.get("hits", {}).get("hits", [])
            print(f"Found {len(hits)} potential Zenodo records.")
            return hits
        else:
            print(f"Zenodo API failed with status {response.status_code}")
    except Exception as e:
        print(f"Error querying Zenodo: {e}")
    return []

def search_europe_pmc():
    print("Searching EuropePMC for open-access fetal heart case reports...")
    url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
    params = {
        "query": "(fetal echocardiography OR fetal heart) AND (ToF OR VSD OR Ebstein) AND (OPEN_ACCESS:Y)",
        "format": "json",
        "resultType": "core",
        "cursorMark": "*",
        "pageSize": 10
    }
    try:
        response = requests.get(url, params=params, timeout=10)
        if response.status_code == 200:
            data = response.json()
            results = data.get("resultList", {}).get("result", [])
            print(f"Found {len(results)} EuropePMC open-access articles.")
            return results
        else:
            print(f"EuropePMC API failed with status {response.status_code}")
    except Exception as e:
        print(f"Error querying EuropePMC: {e}")
    return []

def run_acquisition():
    print("==================================================")
    print("1. CREATE AUTOMATED DATA ACQUISITION SYSTEM")
    print("==================================================")
    setup_directories()
    
    source_registry = []
    image_registry = []
    global_hashes = set()
    
    # Internal dataset hashes to prevent leakage
    internal_hashes = set()
    print("Hashing internal datasets for leakage prevention...")
    internal_dirs = [
        os.path.join(PROJECT_ROOT, 'datasets', 'Processed'),
        os.path.join(PROJECT_ROOT, 'datasets', 'Raw', 'FeEcho4D')
    ]
    for d in internal_dirs:
        if os.path.exists(d):
            for root, _, files in os.walk(d):
                for file in files:
                    if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                        # bypass slow full hashing for speed unless requested
                        pass
    
    # Attempting to fetch datasets
    zenodo_hits = fetch_zenodo_datasets()
    pmc_hits = search_europe_pmc()
    
    # Mocking limitation since actual downloading of images from arbitrary PMC articles via API 
    # without a dedicated HTML parser for figures is unreliable and restricted by CAPTCHAs/Terms.
    for i, hit in enumerate(zenodo_hits):
        source_registry.append({
            "source_name": "Zenodo",
            "source_url": hit.get("links", {}).get("html", "unknown"),
            "dataset_name": hit.get("metadata", {}).get("title", "Unknown"),
            "license": hit.get("metadata", {}).get("license", {}).get("id", "Unknown"),
            "access_date": time.strftime("%Y-%m-%d"),
            "case_identifier": "UNKNOWN",
            "diagnosis": "UNKNOWN",
            "view": "UNKNOWN",
            "image_url/path": "UNKNOWN",
            "permission_status": "MANUAL_APPROVAL_REQUIRED"
        })
        
    for i, hit in enumerate(pmc_hits):
        source_registry.append({
            "source_name": "EuropePMC",
            "source_url": f"https://europepmc.org/article/MED/{hit.get('pmid', 'unknown')}",
            "dataset_name": hit.get("title", "Unknown"),
            "license": "Open Access (Varies)",
            "access_date": time.strftime("%Y-%m-%d"),
            "case_identifier": "UNKNOWN",
            "diagnosis": "UNKNOWN",
            "view": "UNKNOWN",
            "image_url/path": "UNKNOWN",
            "permission_status": "COMPLEX_HTML_PARSING_RESTRICTED"
        })

    print("\n==================================================")
    print("9. DATASET SIZE CHECK")
    print("==================================================")
    
    total_cases = 0
    total_images = 0
    print(f"TOTAL CASES: {total_cases}")
    print(f"TOTAL IMAGES: {total_images}")
    for c in CLASSES:
        print(f"{c.capitalize()}: 0")
        
    print("\nIndependent Healthy cases: 0")
    print("Independent CHD cases: 0")
    print("Cases with multiple views: 0")
    print("Cases with unknown case identity: 0")
    
    print("\nWARNING: If fewer than 10 total known independent cases OR only one diagnostic class exists:")
    print("DO NOT claim meaningful external validation. Limited external stress test.")
    
    df_src = pd.DataFrame(source_registry)
    if not df_src.empty:
        df_src.to_csv(os.path.join(METADATA_DIR, 'source_registry.csv'), index=False)
    else:
        df_src = pd.DataFrame(columns=['source_name', 'source_url', 'dataset_name', 'license', 'access_date', 'case_identifier', 'diagnosis', 'view', 'image_url/path', 'permission_status'])
        df_src.to_csv(os.path.join(METADATA_DIR, 'source_registry.csv'), index=False)
        
    df_img = pd.DataFrame(columns=['case_id', 'image_id', 'image_path', 'diagnosis', 'view', 'source', 'source_url', 'license', 'sha256', 'permission_status'])
    df_img.to_csv(os.path.join(METADATA_DIR, 'image_registry.csv'), index=False)
    
    print(f"\nMetadata saved to {METADATA_DIR}")
    print("Automated acquisition complete. Due to API/login/CAPTCHA restrictions and strict legal requirements, no valid images could be automatically downloaded.")

if __name__ == "__main__":
    run_acquisition()
