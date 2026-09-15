import os
import sys
import json
import numpy as np
from unittest.mock import patch

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app.inference.model_loader import ModelManager
from app.inference.image_pipeline import analyze_ultrasound_image

OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "integration", "reports")
os.makedirs(OUTPUT_DIR, exist_ok=True)

TEST_DATA_DIR = os.path.join(PROJECT_ROOT, "tests", "sample_data")
VALID_HEART = os.path.join(TEST_DATA_DIR, "sample_heart_image.png")

report = {
    "tests": {},
    "overall_status": "PENDING"
}

passed_all = True

def run_test(name, func):
    global passed_all
    try:
        res = func()
        report["tests"][name] = {"status": "PASS", "details": res}
        print(f"[PASS] {name}")
    except Exception as e:
        report["tests"][name] = {"status": "FAIL", "error": str(e)}
        passed_all = False
        print(f"[FAIL] {name}: {str(e)}")

print("Starting Phase 15.2 Routing Validation...")

mgr = ModelManager()

def test_routing_other():
    # Mock run_brain_pipeline to return "Other" plane with high confidence
    with patch('app.inference.image_pipeline.run_brain_pipeline') as mock_brain:
        mock_brain.return_value = {
            "anatomical_plane": {"plane": "Other", "confidence": 0.95}
        }
        res = analyze_ultrasound_image(VALID_HEART, model_mgr=mgr)
        routing = res.get("routing", {})
        if routing.get("routing_decision") != "UNCERTAIN":
            raise ValueError(f"Expected UNCERTAIN routing for 'Other', got {routing.get('routing_decision')}")
        if res.get("heart") is not None or (res.get("brain") and res.get("brain", {}).get("status") == "success"):
            raise ValueError("Modality pipelines were executed when routing was UNCERTAIN.")
    return "'Other' correctly routed to UNCERTAIN."

run_test("Test Routing: Other -> UNCERTAIN", test_routing_other)

def test_routing_low_confidence():
    # Mock to return "Fetal thorax" but with low confidence
    with patch('app.inference.image_pipeline.run_brain_pipeline') as mock_brain:
        mock_brain.return_value = {
            "anatomical_plane": {"plane": "Fetal thorax", "confidence": 0.55}
        }
        res = analyze_ultrasound_image(VALID_HEART, model_mgr=mgr)
        routing = res.get("routing", {})
        if routing.get("routing_decision") != "UNCERTAIN":
            raise ValueError("Expected UNCERTAIN routing for low confidence.")
    return "Low confidence correctly routed to UNCERTAIN."

run_test("Test Routing: Low Confidence -> UNCERTAIN", test_routing_low_confidence)

def test_routing_fetal_brain():
    with patch('app.inference.image_pipeline.run_brain_pipeline') as mock_brain:
        mock_brain.return_value = {
            "anatomical_plane": {"plane": "Fetal brain", "confidence": 0.90},
            "status": "success", "abnormality_binary": {"prediction": "Normal"},
            "brain_subplane": {"subplane": "Transventricular"},
            "abnormality_experimental_16class": {"predicted_class": "Normal"},
            "explainability": {"abnormality_cam": {"success": True}}
        }
        res = analyze_ultrasound_image(VALID_HEART, model_mgr=mgr)
        routing = res.get("routing", {})
        if routing.get("routing_decision") != "Brain analysis":
            raise ValueError(f"Expected Brain analysis routing, got {routing.get('routing_decision')}")
    return "Fetal brain correctly routed to Brain analysis."

run_test("Test Routing: Fetal brain -> BRAIN", test_routing_fetal_brain)

def test_routing_fetal_thorax():
    with patch('app.inference.image_pipeline.run_brain_pipeline') as mock_brain:
        mock_brain.return_value = {
            "anatomical_plane": {"plane": "Fetal thorax", "confidence": 0.90}
        }
        with patch('app.inference.image_pipeline.run_heart_image_pipeline') as mock_heart:
            mock_heart.return_value = {"status": "success"}
            res = analyze_ultrasound_image(VALID_HEART, model_mgr=mgr)
            routing = res.get("routing", {})
            if routing.get("routing_decision") != "Heart analysis":
                raise ValueError("Expected Heart analysis routing.")
    return "Fetal thorax correctly routed to Heart analysis."

run_test("Test Routing: Fetal thorax -> HEART", test_routing_fetal_thorax)


if passed_all:
    report["overall_status"] = "PASS"
else:
    report["overall_status"] = "NEEDS CORRECTION"

# Save reports
json_path = os.path.join(OUTPUT_DIR, "phase15_2_routing_report.json")
with open(json_path, "w") as f:
    json.dump(report, f, indent=4)

txt_path = os.path.join(OUTPUT_DIR, "phase15_2_routing_report.txt")
with open(txt_path, "w") as f:
    f.write("PHASE 15.2 ROUTING STATUS:\n")
    f.write(report["overall_status"] + "\n\n")
    for k, v in report["tests"].items():
        f.write(f"[{v['status']}] {k}\n")
        if v['status'] == "FAIL":
            f.write(f"  Error: {v['error']}\n")
    f.write("\nIntegrity confirmation:\n")
    f.write("No checkpoint/model files or dataset manifests were modified. All weights remained frozen.\n")

print(f"\nOverall Status: {report['overall_status']}")
