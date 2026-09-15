import os
import sys
import json
import time
import cv2
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app.inference.model_loader import ModelManager
from app.inference.image_pipeline import analyze_ultrasound_image

REPORTS_DIR = os.path.join(PROJECT_ROOT, "outputs", "integration", "reports")
os.makedirs(REPORTS_DIR, exist_ok=True)

SAMPLE_HEART = os.path.join(PROJECT_ROOT, "tests", "sample_data", "sample_heart_image.png")
SAMPLE_HEART_CHD = os.path.join(PROJECT_ROOT, "tests", "sample_data", "sample_heart_chd.png")
SAMPLE_BRAIN = os.path.join(PROJECT_ROOT, "tests", "sample_data", "sample_brain_image.png")
SAMPLE_ABDOMEN = os.path.join(PROJECT_ROOT, "datasets", "Processed", "preprocessed", "fetal_planes", "images", "test", "Patient00644_Plane2_1_of_2.png")
SAMPLE_EXTERNAL = os.path.join(PROJECT_ROOT, "tests", "sample_data", "problematic_external.png")
SAMPLE_INVALID = os.path.join(PROJECT_ROOT, "tests", "sample_data", "invalid_image.png")


def run_regression_suite():
    print("=" * 70)
    print("PHASE 15.3 DEDICATED MODALITY ROUTER REGRESSION TEST SUITE")
    print("=" * 70)

    mgr = ModelManager(base_dir=PROJECT_ROOT)
    results = {}
    passed_all = True

    # -------------------------------------------------------------
    # REGRESSION TEST 1: Normal Fetal Heart
    # -------------------------------------------------------------
    print("\n--- Regression Test 1: Normal Fetal Heart Routing ---")
    try:
        res1 = analyze_ultrasound_image(SAMPLE_HEART, model_mgr=mgr)
        r_info = res1.get("routing", {})
        print(f"  Predicted Modality: {r_info.get('predicted_modality')}")

        assert res1.get("heart") is not None, "Heart pipeline result missing"
        assert res1["heart"].get("validity") == "VALID", f"Expected Heart VALID, got {res1['heart'].get('validity')}"
        assert res1.get("brain") is not None, "Brain pipeline result missing"

        results["TEST_1_normal_heart"] = {
            "status": "PASS",
            "predicted_modality": r_info.get("predicted_modality"),
            "heart_validity": res1["heart"].get("validity"),
            "brain_validity": res1["brain"].get("validity")
        }
        print("  [PASS] Normal fetal heart correctly identified as VALID heart.")
    except Exception as e:
        passed_all = False
        results["TEST_1_normal_heart"] = {"status": "FAIL", "error": str(e)}
        print(f"  [FAIL] Test 1 failed: {str(e)}")

    # -------------------------------------------------------------
    # REGRESSION TEST 2: Abnormal Fetal Heart (CHD)
    # -------------------------------------------------------------
    print("\n--- Regression Test 2: Abnormal Fetal Heart (CHD) Routing ---")
    try:
        res2 = analyze_ultrasound_image(SAMPLE_HEART_CHD, model_mgr=mgr)
        r_info = res2.get("routing", {})
        print(f"  Predicted Modality: {r_info.get('predicted_modality')}")

        assert res2.get("heart") is not None, "Heart pipeline result missing"
        assert res2["heart"].get("validity") == "VALID", f"Expected Heart VALID, got {res2['heart'].get('validity')}"
        assert res2.get("brain") is not None, "Brain pipeline result missing"

        results["TEST_2_abnormal_heart_chd"] = {
            "status": "PASS",
            "predicted_modality": r_info.get("predicted_modality"),
            "heart_validity": res2["heart"].get("validity"),
            "brain_validity": res2["brain"].get("validity")
        }
        print("  [PASS] Abnormal fetal heart (CHD) correctly identified as VALID heart.")
    except Exception as e:
        passed_all = False
        results["TEST_2_abnormal_heart_chd"] = {"status": "FAIL", "error": str(e)}
        print(f"  [FAIL] Test 2 failed: {str(e)}")

    # -------------------------------------------------------------
    # REGRESSION TEST 3: Normal Fetal Brain
    # -------------------------------------------------------------
    print("\n--- Regression Test 3: Normal Fetal Brain Routing ---")
    try:
        res3 = analyze_ultrasound_image(SAMPLE_BRAIN, model_mgr=mgr)
        r_info = res3.get("routing", {})
        print(f"  Predicted Modality: {r_info.get('predicted_modality')}")

        assert res3.get("heart") is not None, "Heart pipeline result missing"
        assert res3["heart"].get("validity") == "INVALID", f"Expected Heart INVALID, got {res3['heart'].get('validity')}"
        assert res3.get("brain") is not None, "Brain pipeline result missing"
        assert res3["brain"].get("validity") == "VALID", f"Expected Brain VALID, got {res3['brain'].get('validity')}"

        results["TEST_3_normal_brain"] = {
            "status": "PASS",
            "predicted_modality": r_info.get("predicted_modality"),
            "heart_validity": res3["heart"].get("validity"),
            "brain_validity": res3["brain"].get("validity")
        }
        print("  [PASS] Normal fetal brain correctly identified as VALID brain and INVALID heart.")
    except Exception as e:
        passed_all = False
        results["TEST_3_normal_brain"] = {"status": "FAIL", "error": str(e)}
        print(f"  [FAIL] Test 3 failed: {str(e)}")

    # -------------------------------------------------------------
    # REGRESSION TEST 4: Non-Target / Unsupported Anatomy
    # -------------------------------------------------------------
    print("\n--- Regression Test 4: Unsupported / Non-Target Anatomy Routing ---")
    try:
        # Check abdomen sample from test set
        res4_abd = analyze_ultrasound_image(SAMPLE_ABDOMEN, model_mgr=mgr)
        r_abd = res4_abd.get("routing", {})
        print(f"  [Abdomen] Predicted: {r_abd.get('predicted_modality')}")
        assert res4_abd["heart"].get("validity") == "INVALID"
        assert res4_abd["brain"].get("validity") == "INVALID"

        # Check external ambiguous sample
        res4_ext = analyze_ultrasound_image(SAMPLE_EXTERNAL, model_mgr=mgr)
        r_ext = res4_ext.get("routing", {})
        print(f"  [External Ambiguous] Predicted: {r_ext.get('predicted_modality')}")
        assert res4_ext["heart"].get("validity") == "INVALID"
        assert res4_ext["brain"].get("validity") == "INVALID"

        results["TEST_4_unsupported_anatomy"] = {
            "status": "PASS",
            "abdomen_modality": r_abd.get("predicted_modality"),
            "external_modality": r_ext.get("predicted_modality")
        }
        print("  [PASS] Unsupported anatomical images correctly marked INVALID for both pipelines.")
    except Exception as e:
        passed_all = False
        results["TEST_4_unsupported_anatomy"] = {"status": "FAIL", "error": str(e)}
        print(f"  [FAIL] Test 4 failed: {str(e)}")

    # -------------------------------------------------------------
    # REGRESSION TEST 5: Invalid / Corrupt Image Handling
    # -------------------------------------------------------------
    print("\n--- Regression Test 5: Invalid / Corrupt Image Handling ---")
    try:
        res5 = analyze_ultrasound_image(SAMPLE_INVALID, model_mgr=mgr)
        assert res5.get("status") == "error", "Expected graceful error status on invalid image"
        results["TEST_5_invalid_input"] = {
            "status": "PASS",
            "handled_gracefully": True,
            "error_type": res5.get("error_type")
        }
        print("  [PASS] Corrupt/invalid image handled gracefully with structured error.")
    except Exception as e:
        passed_all = False
        results["TEST_5_invalid_input"] = {"status": "FAIL", "error": str(e)}
        print(f"  [FAIL] Test 5 failed: {str(e)}")

    # Summary
    overall_status = "PASS" if passed_all else "NEEDS CORRECTION"
    print("\n" + "=" * 70)
    print(f"OVERALL REGRESSION STATUS: {overall_status}")
    print("=" * 70)

    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "overall_status": overall_status,
        "regression_results": results
    }

    json_path = os.path.join(REPORTS_DIR, "phase15_3_regression_report.json")
    with open(json_path, "w") as f:
        json.dump(report, f, indent=4)
    print(f"Saved regression report to {json_path}")

    txt_path = os.path.join(REPORTS_DIR, "phase15_3_regression_report.txt")
    with open(txt_path, "w") as f:
        f.write("======================================================================\n")
        f.write("PHASE 15.3 ROUTING REGRESSION VALIDATION REPORT\n")
        f.write("======================================================================\n")
        f.write(f"Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Overall Status: {overall_status}\n\n")
        for test_name, res in results.items():
            f.write(f"[{res['status']}] {test_name}\n")
            if res["status"] == "FAIL":
                f.write(f"  Error: {res.get('error')}\n")
            else:
                f.write(f"  Details: {res}\n")
        f.write("======================================================================\n")
    print(f"Saved regression report TXT to {txt_path}")

    return overall_status


if __name__ == '__main__':
    run_regression_suite()
