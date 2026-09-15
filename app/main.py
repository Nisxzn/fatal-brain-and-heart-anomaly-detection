import os
import sys
import json
import time
import cv2
import numpy as np
import streamlit as st
from PIL import Image

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app.inference.model_loader import ModelManager
from app.inference.image_pipeline import analyze_ultrasound_image
from app.inference.video_pipeline import run_heart_video_pipeline
from app.inference.preprocessing import is_valid_image_file, is_valid_video_file

# =====================================================================
# PAGE CONFIGURATION & STYLING
# =====================================================================
st.set_page_config(
    page_title="Fatel Risk | Fetal Ultrasound Analysis",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for rich aesthetics and clean cards
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.1rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #555;
        margin-bottom: 0.5rem;
    }
    .disclaimer-badge {
        display: inline-block;
        background-color: #fff3cd;
        color: #856404;
        border: 1px solid #ffeeba;
        padding: 0.35rem 0.75rem;
        border-radius: 6px;
        font-size: 0.85rem;
        font-weight: 500;
        margin-bottom: 1.2rem;
    }
    .result-card {
        background: #f8f9fa;
        border: 1px solid #e9ecef;
        border-radius: 10px;
        padding: 1.2rem;
        margin-bottom: 1.2rem;
        box-shadow: 0 2px 5px rgba(0,0,0,0.03);
    }
    .heart-card-header {
        color: #d9383a;
        font-size: 1.25rem;
        font-weight: 600;
        margin-bottom: 0.8rem;
    }
    .brain-card-header {
        color: #2b7a78;
        font-size: 1.25rem;
        font-weight: 600;
        margin-bottom: 0.8rem;
    }
    .status-healthy {
        color: #28a745;
        font-weight: 700;
        font-size: 1.3rem;
    }
    .status-chd {
        color: #dc3545;
        font-weight: 700;
        font-size: 1.3rem;
    }
    .status-normal {
        color: #28a745;
        font-weight: 700;
        font-size: 1.3rem;
    }
    .status-abnormal {
        color: #fd7e14;
        font-weight: 700;
        font-size: 1.3rem;
    }
</style>
""", unsafe_allow_html=True)


# =====================================================================
# CACHED MODEL MANAGER
# =====================================================================
@st.cache_resource(show_spinner="Loading deep learning model checkpoints into memory...")
def get_model_manager():
    return ModelManager(base_dir=PROJECT_ROOT)


# =====================================================================
# SIDEBAR: SYSTEM INFORMATION & LIMITATIONS
# =====================================================================
with st.sidebar:
    st.image("https://img.icons8.com/color/96/ultrasound.png", width=64)
    st.title("Fatel Risk")
    st.caption("Deep Learning Research Platform")
    
    st.markdown("---")
    st.markdown("### 🔬 System Information")
    try:
        mgr = get_model_manager()
        st.success(f"Device: `{mgr.device}`")
        st.write(f"Models Cached: **{len(mgr.models)}**")
        with st.expander("Loaded Checkpoints", expanded=False):
            for name, path in mgr.checkpoint_paths.items():
                st.code(f"{name}:\n{os.path.basename(path)}", language="text")
    except Exception as e:
        st.error(f"Model Loading Error: {str(e)}")

    st.markdown("---")
    st.markdown("### ⚠️ Key Scientific Limitations")
    st.info("""
    - **Exploratory Prototype**: For research and educational evaluation only.
    - **Heart Cohort Constraints**: FeEcho4D dataset contains only 5 CHD patients (1 in test split).
    - **Brain Identification**: Brain dataset lacks longitudinal patient IDs; evaluation is case-partitioned.
    - **Rare Brain Anomalies**: Certain rare classes possess low/zero sample support in test data.
    - **Independent Modalities**: Heart and Brain are evaluated independently; no combined risk score is computed.
    - **No Clinical Diagnosis**: Outputs must not be used for diagnosis or clinical decision-making.
    """)
    st.markdown("---")
    st.caption("Fatel Risk Project © 2026")


# =====================================================================
# MAIN HEADER
# =====================================================================
st.markdown('<div class="main-header">Fatel Risk</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">Deep Learning-Based Detection of Fetal Heart and Brain Abnormalities from Ultrasound Images and Videos</div>', 
    unsafe_allow_html=True
)
st.markdown(
    '<div class="disclaimer-badge">⚠️ Research Prototype — Not for Clinical Diagnosis or Treatment Planning</div>', 
    unsafe_allow_html=True
)

# Tabs
tab_image, tab_video = st.tabs(["📷 [ IMAGE ANALYSIS ]", "🎬 [ VIDEO ANALYSIS ]"])


# =====================================================================
# TAB 1: IMAGE ANALYSIS
# =====================================================================
with tab_image:
    st.subheader("Ultrasound Image Evaluation")
    st.write("Upload a 2D fetal ultrasound image (`.png`, `.jpg`, `.jpeg`, `.bmp`). The system executes model-based anatomical routing to analyze fetal heart and/or brain structures.")

    col_up, col_ctrl = st.columns([3, 1])
    with col_up:
        uploaded_image = st.file_uploader(
            "Choose an ultrasound image", 
            type=["png", "jpg", "jpeg", "bmp"],
            key="image_uploader"
        )
    with col_ctrl:
        routing_override = st.selectbox(
            "Anatomical Analysis Routing",
            options=["Auto (Model-based)", "Force Heart Analysis", "Force Brain Analysis", "Force Dual (Both)"],
            help="By default, Phase 9 anatomical plane classification routes the image to Heart, Brain, or Both."
        )

    if uploaded_image is not None:
        file_bytes = uploaded_image.read()
        file_name = uploaded_image.name

        col_img_prev, col_img_meta = st.columns([1, 2])
        with col_img_prev:
            st.image(file_bytes, caption=f"Uploaded: {file_name}", use_container_width=True)
        with col_img_meta:
            st.write(f"**Filename:** `{file_name}`")
            st.write(f"**File Size:** `{len(file_bytes) / 1024:.1f} KB`")
            st.write(f"**Analysis Mode:** `2D Image Pipeline`")

        if st.button("🚀 Run Image Analysis", type="primary", key="btn_run_image"):
            with st.spinner("Executing image preprocessing, anatomical routing, and deep learning models..."):
                start_time = time.time()
                
                force_mode = None
                if routing_override == "Force Heart Analysis":
                    force_mode = "heart"
                elif routing_override == "Force Brain Analysis":
                    force_mode = "brain"
                elif routing_override == "Force Dual (Both)":
                    force_mode = "both"

                try:
                    mgr = get_model_manager()
                    analysis_result = analyze_ultrasound_image(
                        image_input=file_bytes,
                        force_anatomy=force_mode,
                        model_mgr=mgr
                    )
                except Exception as e:
                    st.error(f"Inference Pipeline Error: {str(e)}")
                    analysis_result = None

                elapsed = time.time() - start_time

            if analysis_result and analysis_result.get("status") != "error":
                st.success(f"Analysis completed in {elapsed:.2f} seconds.")

                # Routing Header
                routing_info = analysis_result.get("routing", {})
                routing_conf_state = routing_info.get('confidence_state', 'HIGH')
                
                detected_plane = routing_info.get('detected_plane', 'Unknown')
                plane_conf = routing_info.get('plane_confidence', 0.0)
                routing_decision = routing_info.get('routing_decision', 'Unknown')
                routing_note = routing_info.get('routing_note', '')

                st.info(
                    f"**Model-Based Anatomical Classification:** `{detected_plane}` "
                    f"(Confidence: {plane_conf*100:.1f}%) "
                    f"| State: **{routing_conf_state}** ➔ Action: **{routing_decision}**"
                )
                
                if routing_conf_state == "UNCERTAIN":
                    st.warning("Anatomical classification is uncertain. Heart prediction should be considered unreliable for this input.")

                heart_data = analysis_result.get("heart")
                brain_data = analysis_result.get("brain")

                show_heart = heart_data is not None and heart_data.get("status") in ["success", "error"]
                show_brain = brain_data is not None and not brain_data.get("routed_away") and brain_data.get("status") in ["success", "error"]

                def render_heart_card():
                    st.markdown('<div class="result-card">', unsafe_allow_html=True)
                    st.markdown('<div class="heart-card-header">❤️ HEART ANALYSIS</div>', unsafe_allow_html=True)
                    
                    if heart_data and heart_data.get("status") == "success":
                        roi = heart_data.get("roi_guided", {})
                        io = heart_data.get("image_only", {})
                        seg = heart_data.get("segmentation", {})
                        
                        seg_status = seg.get("status", "VALID")
                        
                        if seg_status == "INVALID":
                            st.error("⚠️ Heart localization uncertain. ROI-guided prediction unavailable.")
                            st.write(f"**Reason:** {seg.get('reason')}")
                            st.write("**ROI-Guided Prediction:** NOT AVAILABLE")
                            st.warning("Because cardiac localization was unsuccessful, the ROI-guided prediction was not performed.")
                        else:
                            if seg_status == "UNCERTAIN":
                                st.warning(f"⚠️ Heart localization uncertain: {seg.get('reason')}")
                                
                            pred_label = roi.get("predicted_class", "Unknown")
                            pred_prob = roi.get("probability", 0.0)
                            status_css = "status-healthy" if pred_label == "Healthy" else "status-chd"

                            st.markdown(f"**ROI-Guided Prediction:** <span class='{status_css}'>{pred_label}</span>", unsafe_allow_html=True)
                            st.markdown(f"**Probability:** `{pred_prob*100:.1f}%` (CHD: `{roi.get('chd_probability', 0)*100:.1f}%`)")
                            
                        # Image-only final model with version and 0.50 threshold
                        io_thresh = io.get('threshold', 0.50)
                        io_ver = io.get('model_version', 'Phase 10-A Unweighted')
                        st.markdown(f"**Image-Only Prediction [{io_ver}]:** `{io.get('predicted_class')}` (`{io.get('probability', 0)*100:.1f}%` | CHD: `{io.get('chd_probability', 0)*100:.1f}%` | Threshold: `{io_thresh:.2f}`)")
                        
                        st.markdown("---")
                        st.markdown(f"**Cardiac U-Net Segmentation [{seg_status}]:**")
                        st.write(f"- Left Ventricle (LV): `{seg.get('lv_pixel_percentage')}%` area")
                        st.write(f"- Myocardium (MYO): `{seg.get('myo_pixel_percentage')}%` area")
                        st.write(f"- ROI Available: `{seg.get('roi_available', False)}`")

                        seg_col1, seg_col2 = st.columns(2)
                        with seg_col1:
                            st.image(seg["overlay"], caption="Segmentation Overlay", use_container_width=True)
                        with seg_col2:
                            st.image(seg["color_mask"], caption="Raw Mask", use_container_width=True)

                        st.markdown("---")
                        st.markdown("**Explainability (Grad-CAM):**")
                        cam = heart_data.get("explainability", {})
                        if cam.get("success"):
                            st.image(cam["overlay"], caption=f"{cam.get('message', 'Grad-CAM Heatmap Overlay')}", use_container_width=True)
                        else:
                            st.warning(cam.get("message", "Explainability unavailable"))
                    elif heart_data and heart_data.get("status") == "error":
                        st.error(heart_data.get("message"))
                    else:
                        st.write("*Heart analysis bypassed by anatomical router.*")
                    st.markdown('</div>', unsafe_allow_html=True)

                def render_brain_card():
                    st.markdown('<div class="result-card">', unsafe_allow_html=True)
                    st.markdown('<div class="brain-card-header">🧠 BRAIN ANALYSIS</div>', unsafe_allow_html=True)

                    if brain_data and brain_data.get("status") == "success":
                        plane = brain_data.get("anatomical_plane", {})
                        sub = brain_data.get("brain_subplane", {})
                        abn_bin = brain_data.get("abnormality_binary", {})
                        abn_exp = brain_data.get("abnormality_experimental_16class", {})

                        bin_pred = abn_bin.get("prediction", "Unknown")
                        status_css = "status-normal" if bin_pred == "Normal" else "status-abnormal"

                        st.markdown(f"**Abnormality Status:** <span class='{status_css}'>{bin_pred}</span>", unsafe_allow_html=True)
                        st.markdown(f"**Confidence:** `{abn_bin.get('confidence', 0)*100:.1f}%` (Abnormal: `{abn_bin.get('abnormal_probability', 0)*100:.1f}%`)")
                        st.markdown(f"**Detected Brain Subplane:** `{sub.get('subplane')}` (`{sub.get('confidence', 0)*100:.1f}%`)")
                        st.markdown(f"**Anatomical Plane:** `{plane.get('plane')}` (`{plane.get('confidence', 0)*100:.1f}%`)")
                        
                        st.markdown("---")
                        st.markdown(f"**Experimental 16-Class Prediction:** `{abn_exp.get('predicted_class')}` (`{abn_exp.get('confidence', 0)*100:.1f}%`)")
                        st.caption(abn_exp.get("label_note", ""))

                        st.markdown("---")
                        st.markdown("**Explainability (Grad-CAM):**")
                        cam_abn = brain_data.get("explainability", {}).get("abnormality_cam", {})
                        if cam_abn.get("success"):
                            st.image(cam_abn["overlay"], caption=f"Brain Abnormality Grad-CAM ({bin_pred})", use_container_width=True)
                        else:
                            st.warning(cam_abn.get("message", "Explainability unavailable"))
                    elif brain_data and brain_data.get("routed_away"):
                        st.write(brain_data.get("routing_note"))
                    elif brain_data and brain_data.get("status") == "error":
                        st.error(brain_data.get("message"))
                    else:
                        st.write("*Brain analysis not available for this input.*")
                    st.markdown('</div>', unsafe_allow_html=True)

                if show_heart and show_brain:
                    col_res_heart, col_res_brain = st.columns(2)
                    with col_res_heart:
                        render_heart_card()
                    with col_res_brain:
                        render_brain_card()
                elif show_heart:
                    render_heart_card()
                elif show_brain:
                    render_brain_card()

                # Structured JSON Export
                with st.expander("📋 View & Export Structured Analysis JSON", expanded=False):
                    json_export = {k: v for k, v in analysis_result.items() if k != "display_image"}
                    # Clean non-serializable elements
                    if "heart" in json_export and isinstance(json_export["heart"], dict):
                        h = json_export["heart"]
                        if "segmentation" in h and isinstance(h["segmentation"], dict):
                            h["segmentation"] = {k: v for k, v in h["segmentation"].items() if not isinstance(v, np.ndarray)}
                        if "explainability" in h and isinstance(h["explainability"], dict):
                            h["explainability"] = {k: v for k, v in h["explainability"].items() if not isinstance(v, np.ndarray)}
                        if "image_only" in h and isinstance(h["image_only"], dict) and "explainability" in h["image_only"]:
                            if isinstance(h["image_only"]["explainability"], dict):
                                h["image_only"]["explainability"] = {k: v for k, v in h["image_only"]["explainability"].items() if not isinstance(v, np.ndarray)}
                    if "brain" in json_export and isinstance(json_export["brain"], dict):
                        b = json_export["brain"]
                        if "explainability" in b:
                            b["explainability"] = "Generated successfully"

                    json_str = json.dumps(json_export, indent=4)
                    st.code(json_str, language="json")
                    st.download_button(
                        label="💾 Download Structured Result JSON",
                        data=json_str,
                        file_name=f"fatel_risk_result_{int(time.time())}.json",
                        mime="application/json"
                    )
            elif analysis_result and analysis_result.get("status") == "error":
                st.error(analysis_result.get("message", "An unexpected error occurred."))


# =====================================================================
# TAB 2: VIDEO ANALYSIS
# =====================================================================
with tab_video:
    st.subheader("Ultrasound Cineloop / Video Evaluation")
    st.write("Upload a genuine fetal cardiac ultrasound video (`.mp4`, `.avi`, `.mov`). The system extracts ordered temporal frames and applies the Phase 8 temporal model.")

    uploaded_video = st.file_uploader(
        "Choose a genuine ultrasound video",
        type=["mp4", "avi", "mov"],
        key="video_uploader"
    )

    col_vid_ctrl1, col_vid_ctrl2 = st.columns(2)
    with col_vid_ctrl1:
        temporal_samples = st.slider("Temporal Frames Analyzed", min_value=5, max_value=20, value=10, step=1)
    with col_vid_ctrl2:
        st.caption("Temporal sampling preserves chronological cineloop sequence ordering across the cardiac cycle.")

    if uploaded_video is not None:
        video_bytes = uploaded_video.read()
        vid_filename = uploaded_video.name

        col_vprev, col_vmeta = st.columns([1, 1])
        with col_vprev:
            st.video(video_bytes)
        with col_vmeta:
            st.write(f"**Filename:** `{vid_filename}`")
            st.write(f"**Size:** `{len(video_bytes) / (1024*1024):.2f} MB`")
            st.write(f"**Analysis Target:** `Phase 8 Temporal Model (EfficientNet-B0)`")

        if st.button("🚀 Run Video Temporal Analysis", type="primary", key="btn_run_video"):
            with st.spinner("Extracting ordered temporal frames and evaluating cardiac temporal model..."):
                start_time = time.time()
                try:
                    mgr = get_model_manager()
                    vid_result = run_heart_video_pipeline(
                        video_input=video_bytes,
                        num_samples=temporal_samples,
                        model_mgr=mgr
                    )
                except Exception as e:
                    st.error(f"Video Analysis Error: {str(e)}")
                    vid_result = None
                elapsed = time.time() - start_time

            if vid_result and vid_result.get("status") == "success":
                st.success(f"Video analysis completed in {elapsed:.2f} seconds.")

                meta = vid_result.get("video_metadata", {})
                pred = vid_result.get("temporal_prediction", {})
                pred_label = pred.get("predicted_class", "Unknown")
                status_css = "status-healthy" if pred_label == "Healthy" else "status-chd"

                st.markdown('<div class="result-card">', unsafe_allow_html=True)
                st.markdown('<div class="heart-card-header">❤️ TEMPORAL HEART VIDEO RESULT</div>', unsafe_allow_html=True)
                
                st.markdown(f"**Temporal Model Prediction:** <span class='{status_css}'>{pred_label}</span>", unsafe_allow_html=True)
                st.markdown(f"**CHD Probability:** `{pred.get('chd_probability', 0)*100:.1f}%` (Healthy: `{pred.get('healthy_probability', 0)*100:.1f}%`)")
                st.markdown(f"**Frames Extracted & Analyzed:** `{meta.get('frames_analyzed')}` / `{meta.get('total_frames_in_video')}` total frames")
                st.caption(meta.get("note", ""))
                st.markdown('</div>', unsafe_allow_html=True)

                # Display Representative Frames and Grad-CAM Overlays
                st.markdown("### 🎞️ Temporal Frames & Grad-CAM Heatmaps")
                cam = vid_result.get("explainability", {})
                frames = vid_result.get("frames", {}).get("representative_frames", [])

                if cam.get("success") and "overlays" in cam:
                    overlays = cam["overlays"]
                    num_disp = min(len(frames), 5)
                    st.write(f"Displaying {num_disp} evenly spaced sequence frames with Grad-CAM activation:")
                    cols = st.columns(num_disp)
                    for i in range(num_disp):
                        with cols[i]:
                            st.image(frames[i], caption=f"Frame {i+1} (Raw)", use_container_width=True)
                            st.image(overlays[i], caption=f"Frame {i+1} (Grad-CAM)", use_container_width=True)
                else:
                    st.warning(cam.get("message", "Temporal explainability visualization unavailable."))

                # Structured JSON Export
                with st.expander("📋 View & Export Structured Video Analysis JSON", expanded=False):
                    v_export = {k: v for k, v in vid_result.items() if k != "frames"}
                    if "explainability" in v_export:
                        v_export["explainability"] = "Generated successfully across temporal frames"
                    
                    v_json_str = json.dumps(v_export, indent=4)
                    st.code(v_json_str, language="json")
                    st.download_button(
                        label="💾 Download Structured Video JSON",
                        data=v_json_str,
                        file_name=f"fatel_risk_video_{int(time.time())}.json",
                        mime="application/json"
                    )


# =====================================================================
# PERSISTENT RESEARCH DISCLAIMER
# =====================================================================
st.markdown("---")
st.markdown("""
<div style="background-color: #f8d7da; color: #721c24; border: 1px solid #f5c6cb; padding: 1rem; border-radius: 8px; font-size: 0.9rem;">
    <strong>MANDATORY SCIENTIFIC & CLINICAL DISCLAIMER:</strong><br>
    The Fatel Risk prototype is an exploratory academic research system designed solely for technical benchmarking, algorithm validation, and scientific reproducibility. 
    The predictions, probabilities, segmentations, and heatmaps generated by this tool <strong>HAVE NOT BEEN CLINICALLY VALIDATED</strong> and <strong>MUST NOT</strong> be used as a substitute for professional medical diagnosis, prenatal advice, or treatment decisions.
</div>
""", unsafe_allow_html=True)
