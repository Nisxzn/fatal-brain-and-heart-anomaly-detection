import numpy as np
import torch
from typing import Dict, Any, Optional, Union

from .model_loader import ModelManager
from .preprocessing import preprocess_image
from .heart_pipeline import run_heart_image_pipeline
from .brain_pipeline import run_brain_pipeline


def analyze_ultrasound_image(
    image_input: Union[str, bytes, np.ndarray],
    force_anatomy: Optional[str] = None,
    model_mgr: Optional[ModelManager] = None
) -> Dict[str, Any]:
    """
    Main entry point for ultrasound image analysis.
    Executes:
      1. Preprocessing (224x224, letterboxing, ImageNet normalization)
      2. Model-based Anatomical Plane Classification (Phase 9)
      3. Conditional / Routed Execution:
         - If Brain or requested: Brain Subplane & Abnormality Analysis (Phase 9 & 10)
         - If Heart / Thorax or requested: Heart Segmentation & Classification (Phase 6 & 7)
      4. Formats structured JSON result with independent Heart and Brain sections.
    """
    if model_mgr is None:
        model_mgr = ModelManager()

    # Preprocessing
    try:
        rgb_disp, tensor = preprocess_image(image_input)
    except Exception as e:
        return {
            "status": "error",
            "error_type": "InvalidImageInput",
            "message": f"Image preprocessing failed: {str(e)}"
        }

    # Step 1: Model-based Anatomical Plane Classification
    brain_result = run_brain_pipeline(rgb_disp, tensor, model_mgr=model_mgr)
    detected_plane = brain_result["anatomical_plane"]["plane"]
    plane_conf = brain_result["anatomical_plane"]["confidence"]
    
    routing_confidence_state = "HIGH"
    if plane_conf < 0.60:
        routing_confidence_state = "UNCERTAIN"
    elif plane_conf < 0.85:
        routing_confidence_state = "ACCEPTABLE"
        
    is_fetal_brain = (detected_plane == 'Fetal brain')
    is_cardiac_candidate = (detected_plane in ['Fetal thorax', 'Other'])

    # Determine execution targets based on anatomical routing or explicit user override
    run_heart = False
    run_brain = False

    if force_anatomy:
        target = force_anatomy.lower().strip()
        if target == 'heart':
            run_heart = True
        elif target == 'brain':
            run_brain = True
        elif target == 'both':
            run_heart = True
            run_brain = True
    else:
        # Automated model-based routing (Phase 15.1)
        if is_fetal_brain:
            run_brain = True
        elif is_cardiac_candidate:
            run_heart = True
        else:
            # Other non-brain planes (Abdomen, Femur, Cervix) default to Heart routing
            run_heart = True

    heart_result = None
    if run_heart:
        try:
            heart_result = run_heart_image_pipeline(rgb_disp, tensor, model_mgr=model_mgr)
        except Exception as e:
            heart_result = {
                "status": "error",
                "message": f"Heart pipeline execution failed: {str(e)}"
            }

    if not run_brain and not force_anatomy:
        # Keep brain summary minimal if not primarily brain
        brain_summary = {
            "anatomical_plane": brain_result["anatomical_plane"],
            "routed_away": True,
            "routing_note": f"Image classified as '{detected_plane}' (Confidence: {round(plane_conf*100, 1)}%). Primary brain analysis bypassed by anatomical router."
        }
    else:
        brain_summary = brain_result

    routing_decision = "Brain analysis" if run_brain and not run_heart else ("Heart analysis" if run_heart and not run_brain else "Dual analysis")
    if run_heart and not run_brain:
        routing_note = "Heart analysis selected based on anatomical routing. Cardiac localization is validated separately before ROI-guided prediction."
    elif run_brain and not run_heart:
        routing_note = f"Image classified as '{detected_plane}' (Confidence: {round(plane_conf*100, 1)}%). Brain analysis selected based on anatomical routing."
    else:
        routing_note = "Dual analysis selected via manual override."

    structured_result = {
        "status": "success",
        "input_type": "image",
        "routing": {
            "mode": "Model-based anatomical classification",
            "detected_plane": detected_plane,
            "plane_confidence": plane_conf,
            "confidence_state": routing_confidence_state,
            "routing_decision": routing_decision,
            "routing_note": routing_note
        },
        "heart": heart_result,
        "brain": brain_summary if run_brain or force_anatomy == "both" else {"routed_away": True, "message": "Brain analysis was not executed because anatomical routing directed this image to Heart analysis."},
        "display_image": rgb_disp,
        "disclaimer": "Research prototype only. Results are exploratory and have not been clinically validated. Model predictions should not be used for medical diagnosis or treatment decisions."
    }

    # Ensure clean heart result when routed to Brain
    if not run_heart and not force_anatomy:
        structured_result["heart"] = None

    return structured_result


