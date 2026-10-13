import os
import io
import time
import uuid
import json
import base64
import numpy as np
import cv2
from typing import Dict, Any, List, Optional
from fastapi import FastAPI, File, UploadFile, Form, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import sys
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app.inference.model_loader import ModelManager
from app.inference.image_pipeline import analyze_ultrasound_image
from app.inference.video_pipeline import run_heart_video_pipeline
from app.inference.preprocessing import is_valid_image_file, is_valid_video_file

app = FastAPI(title="Fatel Risk V2 API", version="1.0.0")

# Setup CORS for the frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Adjust in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize ModelManager once
print("Loading Model Manager...")
model_manager = ModelManager(base_dir=PROJECT_ROOT)
print("Models loaded successfully.")

# In-memory storage for analysis results
ANALYSIS_DB: Dict[str, Any] = {}

def numpy_to_base64(img: np.ndarray) -> str:
    """Convert numpy array (RGB) to base64 string for JSON transmission."""
    if img is None:
        return ""
    if img.dtype != np.uint8:
        img = np.uint8(255 * np.clip(img, 0, 1))
    # cv2 expects BGR for encoding, but our arrays are RGB. Let's assume RGB and convert to BGR for jpeg encoding
    # Check if it's grayscale
    if len(img.shape) == 3 and img.shape[2] == 3:
        img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    else:
        img_bgr = img
        
    _, buffer = cv2.imencode('.jpg', img_bgr)
    b64_str = base64.b64encode(buffer).decode('utf-8')
    return f"data:image/jpeg;base64,{b64_str}"

def serialize_result_images(result: Dict[str, Any]):
    """Recursively search for numpy arrays and convert them to base64 strings."""
    if isinstance(result, dict):
        for k, v in result.items():
            if isinstance(v, np.ndarray):
                result[k] = numpy_to_base64(v)
            elif isinstance(v, list) and len(v) > 0 and isinstance(v[0], np.ndarray):
                result[k] = [numpy_to_base64(img) for img in v]
            else:
                serialize_result_images(v)
    elif isinstance(result, list):
        for item in result:
            serialize_result_images(item)

@app.get("/api/health")
def health_check():
    return {"status": "ok", "models_loaded": len(model_manager.models)}

@app.post("/api/analyze")
async def analyze_endpoint(
    file: UploadFile = File(...),
    force_anatomy: Optional[str] = Form(None),
    sampling_mode: Optional[str] = Form(None)
):
    """
    Accepts an image or video file and routes it to the appropriate ML pipeline.
    Supports 'research' (fixed 10 frames) and 'enhanced' (adaptive sampling) modes for video.
    """
    file_bytes = await file.read()
    filename = file.filename.lower()
    
    # Determine type
    is_video = filename.endswith(('.mp4', '.avi', '.mov'))
    is_image = filename.endswith(('.png', '.jpg', '.jpeg', '.bmp'))
    
    if not is_video and not is_image:
        raise HTTPException(status_code=415, detail="Unsupported file format.")
        
    analysis_id = str(uuid.uuid4())
    start_time = time.time()
    
    try:
        if is_video:
            mode = "research" if sampling_mode and sampling_mode.lower() == "research" else "enhanced"
            raw_result = run_heart_video_pipeline(
                video_input=file_bytes,
                num_samples=10 if mode == "research" else None,
                sampling_mode=mode,
                model_mgr=model_manager
            )
            inputType = "video"
            pathway = "heart"
        else:
            # Force anatomy mapping from frontend strings
            if force_anatomy == "heart":
                fa = "heart"
            elif force_anatomy == "brain":
                fa = "brain"
            elif force_anatomy == "both":
                fa = "both"
            else:
                fa = None
                
            raw_result = analyze_ultrasound_image(
                image_input=file_bytes,
                force_anatomy=fa,
                model_mgr=model_manager
            )
            inputType = "image"
            
            # Determine pathway based on routing
            routing = raw_result.get("routing", {})
            decision = routing.get("routing_decision", "")
            if "Heart" in decision:
                pathway = "heart"
            elif "Brain" in decision:
                pathway = "brain"
            else:
                pathway = "both"
                
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
        
    elapsed = time.time() - start_time
    
    # Serialize images to base64
    serialize_result_images(raw_result)
    
    # Standardize result structure for frontend
    final_result = {
        "analysisId": analysis_id,
        "createdAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "inputType": inputType,
        "pathway": pathway,
        "status": "completed" if raw_result.get("status") == "success" else "failed",
        "processingTimeSec": elapsed,
        "filename": file.filename,
        "raw_backend_result": raw_result
    }
    
    ANALYSIS_DB[analysis_id] = final_result
    return final_result

@app.get("/api/analysis/{analysis_id}")
def get_analysis(analysis_id: str):
    if analysis_id not in ANALYSIS_DB:
        raise HTTPException(status_code=404, detail="Analysis not found")
    return ANALYSIS_DB[analysis_id]

@app.get("/api/analyses")
def list_analyses():
    # Return brief summary for history list
    summaries = []
    for aid, data in ANALYSIS_DB.items():
        summaries.append({
            "id": data["analysisId"],
            "date": data["createdAt"],
            "inputType": data["inputType"],
            "pathway": data["pathway"],
            "status": data["status"],
            "filename": data["filename"]
        })
    # Sort newest first
    summaries.sort(key=lambda x: x["date"], reverse=True)
    return summaries
